"""End-to-end check of the pipeline on PUBLIC data: MyoSegmenTUM thigh database (Schlaeger et al., PLoS One 2018,
doi:10.1371/journal.pone.0198200; data https://osf.io/svwa7/?view_only=c2c980c17b3a40fca35d088a3cdd83e2). Adults, 3T, 6-echo Dixon.

The pipeline expects T1-weighted axial DICOM. MyoSegmenTUM gives WATER, FAT and PDFF (FATFRACTION) maps, so the input here is a
T1-LIKE in-phase image = WATER + FAT (same approach as the team's earlier check). This is NOT a T1 TSE: contrast differs, so fat-proxy
numbers here are only indicative [I].

  make-tree DATA OUT [--subjects HV001_1 P002_1 ...]  write OUT/<subject>/stack<k>/IM*.dcm (one series per stack, synthetic UIDs)
  eval DATA OUT [--config config] [--json results.json]  run run_case on each subject (MuscleMap env) and print aggregate metrics:
      - Dice per muscle group (QF, HS, SA, GR) and side, pipeline masks vs the manual masks, per model;
      - fat proxy of every graded row vs the median PDFF inside the same pipeline mask (MAE, bias, Spearman);
      - report audit (statements, unsupported) and seconds per stage.

Geometry [I]: the patient NIfTI headers are broken (1x1x1 mm, shifted origins) and their enhanced-DICOM frame positions repeat, so
in-plane spacing comes from the DICOM PixelMeasures and slice spacing = stack length / slices (120 mm / 30 = 4 mm); the NIfTI arrays
of WATER, FAT, FATFRACTION and the masks are on one grid (checked by the team by correlation). Healthy volunteers' headers are intact.
Public data only: no private case is read.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np

GROUPS = {"QF": ["rectus_femoris", "vastus_lateralis", "vastus_intermedius", "vastus_medialis"],
          "HS": ["biceps_femoris_long", "biceps_femoris_short", "semitendinosus", "semimembranosus"],
          "SA": ["sartorius"], "GR": ["gracilis"]}


def _stacks(data, subj):
    return sorted({int(m.group(1)) for f in glob.glob(os.path.join(data, subj, "ImageData", f"{subj}_WATER", "*_stack*.nii"))
                   for m in [re.search(r"_stack(\d+)\.nii$", f)] if m})


def _geometry(data, subj, k, n_slices):
    """(spacing_zyx, origin_lps of slice 0) from the enhanced DICOM of the WATER stack."""
    import pydicom
    d = pydicom.dcmread(os.path.join(data, subj, "ImageData", f"{subj}_WATER", f"{subj}_WATER_stack{k}.dcm"), stop_before_pixels=True)
    f0 = d.PerFrameFunctionalGroupsSequence[0]
    ps = [float(v) for v in f0.PixelMeasuresSequence[0].PixelSpacing]
    zs = sorted({round(float(f.PlanePositionSequence[0].ImagePositionPatient[2]), 3) for f in d.PerFrameFunctionalGroupsSequence})
    if len(zs) == n_slices:
        dz = float(np.median(np.diff(zs)))
    else:                                    # repeated frame positions (patients): positions span the stack in coarse steps
        step = float(np.median(np.diff(zs)))
        dz = len(zs) * step / n_slices
    ipp = [float(v) for v in f0.PlanePositionSequence[0].ImagePositionPatient]
    return (dz, ps[0], ps[1]), (ipp[0], ipp[1], min(zs))


def load_stack(data, subj, k):
    """(inphase, pdff[0..1], {(group, side): mask}) as (z, y, x) arrays, plus spacing and origin."""
    import nibabel as nib
    import SimpleITK as sitk
    base = os.path.join(data, subj, "ImageData")
    arr = {c: np.asarray(nib.load(os.path.join(base, f"{subj}_{c}", f"{subj}_{c}_stack{k}.nii")).dataobj, np.float32).transpose(2, 1, 0)
           for c in ("WATER", "FAT", "FATFRACTION")}
    ff = arr["FATFRACTION"]
    scale = 100.0 if np.percentile(ff, 99) > 1.5 else 1.0          # FF is stored in percent (team's earlier scale bug)
    pdff = np.clip(ff / scale, 0, 1)
    masks = {}
    for f in glob.glob(os.path.join(data, subj, "SegmentationMasks", f"{subj}_stack{k}_*_*.mha")):
        side, grp = re.search(r"_stack\d+_([LR])_(\w+)\.mha$", f).groups()
        masks[(grp, side)] = sitk.GetArrayFromImage(sitk.ReadImage(f)) > 0
    sp, org = _geometry(data, subj, k, arr["WATER"].shape[0])
    return arr["WATER"] + arr["FAT"], pdff, masks, sp, org


def make_tree(data, out, subjects):
    import pydicom
    from pydicom.uid import generate_uid
    from musclecode.synth_dicom import make_datasets
    done = {}
    for subj in subjects:
        study, frame = generate_uid(), generate_uid()
        for k in _stacks(data, subj):
            vol, _, _, sp, org = load_stack(data, subj, k)
            mx = float(vol.max())
            if mx > 60000:
                vol = vol * (60000.0 / mx)
            dss = make_datasets(vol, sp, patient_name="PUBLIC^MYOSEGMENTUM", patient_id="PUBLIC")
            sid = generate_uid()
            for i, ds in enumerate(dss):
                ds.SeriesDescription = "T1-like in-phase (water+fat) thigh, MyoSegmenTUM"
                ds.StudyInstanceUID, ds.FrameOfReferenceUID, ds.SeriesInstanceUID = study, frame, sid
                ds.ImagePositionPatient = [org[0], org[1], org[2] + i * sp[0]]
            d = os.path.join(out, subj.lower(), f"stack{k}")
            os.makedirs(d, exist_ok=True)
            for i, ds in enumerate(dss):
                pydicom.dcmwrite(os.path.join(d, f"IM{i:04d}.dcm"), ds, enforce_file_format=True)
            done.setdefault(subj, []).append(f"stack{k}: {vol.shape} spacing {tuple(round(s, 3) for s in sp)}")
    return done


def _dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else float("nan")


def evaluate(data, out, cfg_dir="config"):
    from scipy.stats import spearmanr
    from musclecode.casetree import scan_tree, set_config_dir
    from musclecode.case_run import run_case
    from musclecode.case_report import build_case_report
    from musclecode.config import load_config
    from musclecode.report import build_report, verify_report
    from musclecode.segmentation import masks_from_labelmap
    set_config_dir(cfg_dir)
    cfg = load_config(cfg_dir)
    res_all = {"dice": [], "fat": [], "audit": [], "timings": {}, "stations": []}
    for g in scan_tree(out):
        subj = g.disease.upper()
        store, tm = {}, {}
        t0 = time.perf_counter()
        res = run_case(g, cfg, store=store, timings=tm)
        tm["total"] = time.perf_counter() - t0
        res_all["timings"][subj] = {k: round(v, 1) for k, v in tm.items()}
        # entries were numbered station by station (cranial -> caudal), one per model
        entry, entry_stack = 0, {}
        for st in res["stations"]:
            res_all["stations"].append({"subject": subj, "folder": st["folder"], "region": st["region"], "used": st["used"],
                                        "gradable": st.get("gradable"), "scale": st.get("scale")})
            if not st["used"]:
                continue
            k = int(st["folder"].replace("stack", ""))
            _, pdff, man, _, _ = load_stack(data, subj, k)
            for mdl in st["models"]:
                s = store[(g.disease, entry)]; entry_stack[entry] = k; entry += 1
                pm = masks_from_labelmap(s["labelmap"], s["names"], cfg)
                for grp, members in GROUPS.items():
                    for side in ("L", "R"):
                        if (grp, side) not in man or not man[(grp, side)].any():
                            continue
                        pred = np.zeros_like(man[(grp, side)])
                        for m in members:
                            if (m, side) in pm:
                                pred |= pm[(m, side)]
                        res_all["dice"].append({"subject": subj, "stack": k, "model": mdl, "group": grp, "side": side,
                                                "dice": round(_dice(pred, man[(grp, side)]), 3)})
                for (m, side), mk in pm.items():
                    if mk.sum() >= 50:
                        res_all["fat"].append({"subject": subj, "stack": k, "model": mdl, "muscle": m, "side": side,
                                               "pdff_median": float(np.median(pdff[mk]))})
        # fat proxy of the merged table vs the median PDFF inside the SAME mask (same station entry and model)
        pd_by = {(f["stack"], f["model"], f["muscle"], f["side"]): f["pdff_median"] for f in res_all["fat"] if f["subject"] == subj}
        for r in res["rows"]:
            if r["grade"] is not None and r.get("station") in entry_stack:
                r["_pdff"] = pd_by.get((entry_stack[r["station"]], r.get("model"), r["muscle"], r["side"]))
        rows = [r for r in res["rows"] if r["grade"] is not None and r.get("_pdff") is not None]
        res_all.setdefault("fat_rows", []).extend({"subject": subj, "muscle": r["muscle"], "side": r["side"], "grade": r["grade"],
                                                   "proxy": r["fat_fraction"], "pdff": r["_pdff"]} for r in rows)
        rep = build_report(res["rows"], cfg)
        v = verify_report(rep, res["rows"], cfg)
        cr = build_case_report(res, cfg)
        res_all["audit"].append({"subject": subj, "statements": v["n_statements"], "unsupported": len(v["unsupported"]),
                                 "n_rows": cr["n_rows"], "n_graded": cr["n_graded"],
                                 "top3": [x.get("disease") for x in res["ranked"][:3]]})
        del store
    fr = res_all.get("fat_rows", [])
    if fr:
        p, q = np.array([r["proxy"] for r in fr]), np.array([r["pdff"] for r in fr])
        res_all["fat_summary"] = {"n": len(fr), "mae": round(float(np.mean(np.abs(p - q))), 3), "bias_proxy_minus_pdff": round(float(np.mean(p - q)), 3),
                                  "spearman": round(float(spearmanr(p, q).statistic), 3)}
    if res_all["dice"]:
        by = {}
        for d in res_all["dice"]:
            by.setdefault((d["model"], d["group"]), []).append(d["dice"])
        res_all["dice_summary"] = {f"{m}/{gp}": {"n": len(v), "median": round(float(np.nanmedian(v)), 3), "min": round(float(np.nanmin(v)), 3)}
                                   for (m, gp), v in sorted(by.items())}
    return res_all


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("make-tree"); a1.add_argument("data"); a1.add_argument("out"); a1.add_argument("--subjects", nargs="+", required=True)
    a2 = sub.add_parser("eval"); a2.add_argument("data"); a2.add_argument("out"); a2.add_argument("--config", default="config"); a2.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "make-tree":
        print(json.dumps(make_tree(a.data, a.out, a.subjects), indent=1))
    else:
        r = evaluate(a.data, a.out, a.config)
        if a.json:
            with open(a.json, "w", encoding="utf-8") as f:
                json.dump(r, f, indent=1, default=float)
        print(json.dumps({k: r[k] for k in ("dice_summary", "fat_summary", "audit", "timings", "stations") if k in r}, indent=1, default=float))


if __name__ == "__main__":
    sys.exit(main())
