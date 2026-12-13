"""Glue: volume + masks -> table -> report, and a fully synthetic benchmark (no real data, no disk writes)."""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi

from .dicom_io import study_from_datasets
from .evaluate import (dice, grade_agreement, grade_pairs, identification, report_audit, topk_and_balanced)
from .grading import build_table
from .report import build_report, verify_report
from .synth_dicom import make_case


def analyze(volume, spacing, masks, cfg, case="case", age_years=None) -> dict:
    table = build_table(volume, masks, spacing, cfg, case=case, expected_muscles=list(cfg["muscles"]))
    report = build_report(table, cfg, age_years=age_years)
    return {"table": table, "report": report, "verify": verify_report(report, table, cfg, age_years)}


def perturb_masks(masks: dict, shift_vox: int = 0, erode: int = 0, seed: int = 0) -> dict:
    """Emulate segmentation error (in-plane shift and/or erosion) to separate mask error from grading error."""
    rng = np.random.default_rng(seed)
    out = {}
    for k, m in masks.items():
        mm = m
        if erode:
            mm = ndi.binary_erosion(mm, structure=np.ones((1, 3, 3), bool), iterations=erode)
        if shift_vox:
            dy, dx = rng.integers(-shift_vox, shift_vox + 1, 2)
            mm = np.roll(mm, (int(dy), int(dx)), axis=(1, 2))
        out[k] = mm
    return out


def synthetic_benchmark(cfg, diseases=None, n_per_disease=3, noise=0.1, shift_vox=0, erode=0, seed=0, via_dicom=True, image_noise=35.0, bias=0.0) -> dict:
    """Generate phantom cases per disease, grade them, match to the atlas, and score against the phantom's truth.

    Measures an algorithm on its own synthetic world: it shows the plumbing works and where it breaks, NOT clinical performance.
    """
    diseases = diseases or [d for d in cfg["atlas"] if len(cfg["atlas"][d]["age_bands"]["all"]["cells"]) >= cfg["thresholds"]["matching"]["min_shared_muscles"]]
    pairs, labels, ranked, ident, dices, audits, unsupported = [], [], [], [], [], [], 0
    for di, d in enumerate(diseases):
        for j in range(n_per_disease):
            s = seed + 1000 * di + j
            c = make_case(cfg, d, seed=s, noise=noise, image_noise=image_noise, bias=bias)
            vol, spacing = c.volume, c.spacing
            if via_dicom:
                st = study_from_datasets(c.to_datasets()); vol, spacing = st.volume, st.spacing
            masks = perturb_masks(c.labels, shift_vox, erode, s) if (shift_vox or erode) else c.labels
            res = analyze(vol, spacing, masks, cfg, case=f"{d}-{j}")
            pairs.append(grade_pairs([dict(r, grade=r.get("grade_v3", r["grade"])) for r in res["table"]], c.truth))   # phantom truth is on the raw (v3) scale; the v4 severity shift is calibrated to human grades of real scans
            labels.append(d)
            ranked.append([r["disease"] for r in res["report"]["differential"] if r.get("disease")])
            keys = {(r["muscle"], r["side"]) for r in res["table"] if r["grade"] is not None}
            ident.append(identification(keys, {(t["muscle"], t["side"]) for t in c.truth if t["grade"] is not None}))
            dices += [dice(masks[k], c.labels[k]) for k in c.labels]
            audits.append(report_audit(res["report"], c.truth, res["table"], cfg["thresholds"]["grading"]["affected_min_grade"]))
            unsupported += len(res["verify"]["unsupported"])
    return {
        "n_cases": len(labels), "diseases": diseases, "mask_perturbation": {"shift_vox": shift_vox, "erode": erode}, "image": {"noise_sd": image_noise, "bias": bias},
        "grade_agreement": grade_agreement(pairs, n_boot=500, seed=seed),
        "differential": topk_and_balanced(labels, ranked, k=3, n_boot=500, seed=seed),
        "identification_recall_mean": float(np.mean([i["recall"] for i in ident])),
        "dice_mean": float(np.mean(dices)),
        "omitted_findings_total": int(sum(a["omitted"] for a in audits)),
        "truth_affected_total": int(sum(a["n_truth_affected"] for a in audits)),
        "unsupported_statements_total": unsupported,
    }
