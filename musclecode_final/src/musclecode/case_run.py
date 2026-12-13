"""One case (= one disease folder / patient, several stations) end to end, in RAM: segment -> mask -> grade -> table -> match.

Run inside the `musclecode` env (torch/monai). Returns table rows and the ranked differential, never images or masks.
Rules: stations whose region is trunk/foot are skipped; a station that fails the fat-grading gate keeps its muscle names but every
grade is None ("unable to assess", reason in qc); a muscle seen in several stations or by several models keeps the gradable row with more slices.
Segmentation model modes (config segmentation_model): wholebody | auto (dedicated thigh/leg model per station) | union (dedicated AND whole-body,
rows merged per muscle-side, so the dedicated model's group labels and the whole-body model's single muscles can coexist).
"""
from __future__ import annotations

import numpy as np

from .casetree import CaseGroup, fat_grading_applicable, load_rules, load_series, resolve_regions
from .grading import build_table
from .mm_inmemory import auto_scale, limb_diameter_mm
from .matching import match
from .segmentation import masks_from_labelmap


import random as _random
_POOL = list(range(1, 100)); _random.SystemRandom().shuffle(_POOL)       # a fresh random number per run, so numbers cannot be matched to alphabetical folder order
_CASE_INDEX: dict = {}          # progress lines use an anonymous number, never the disease folder name


def _better(a: dict, b: dict, priority: str = "most_slices") -> dict:
    """Pick one row for a muscle-side. 'most_slices' (default, the run of 2026-12-12 15:33): gradable first, then more slices.
    'validated_first': a gradable whole-body row wins over any dedicated-model row, because the v4 grader was validated on whole-body masks."""
    if priority == "validated_first":
        ka = (a["grade"] is not None, a.get("model") == "wholebody", a["n_slices"]); kb = (b["grade"] is not None, b.get("model") == "wholebody", b["n_slices"])
    else:
        ka = (a["grade"] is not None, a["n_slices"]); kb = (b["grade"] is not None, b["n_slices"])
    return a if ka >= kb else b


def models_for(ref_region: str, mode: str) -> list[str]:
    """MuscleMap models to run on a station. thigh / leg stations have a dedicated single-limb model; everything else uses the whole-body model."""
    dedicated = {"thigh": "thigh", "leg": "leg"}.get(ref_region)
    if mode == "auto":
        return [dedicated or "wholebody"]
    if mode == "union":
        return [dedicated, "wholebody"] if dedicated else ["wholebody"]
    return [mode]


def model_for(ref_region: str, mode: str) -> str:
    return models_for(ref_region, mode)[0]


def adaptive_min_voxels(cfg: dict, limb_mm: float) -> int | None:
    """Smaller limbs have smaller muscles: scale the minimum mask size with limb cross-section (reference width = a limb where the model worked),
    never below a floor, never above the fixed limit. None = use the fixed limit. Fewer voxels means a noisier fat estimate (flagged in qc)."""
    q = cfg["thresholds"]["grading"]["qc"]
    ad = q.get("adaptive_min_voxels")
    if not ad or limb_mm <= 0:
        return None
    return int(max(ad.get("floor", 60), q["min_voxels"] * min(1.0, (limb_mm / ad.get("reference_diameter_mm", 110.0)) ** 2)))


def run_case(group: CaseGroup, cfg: dict, rules: dict | None = None, region: str | None = None, store: dict | None = None, collect: list | None = None,
             baseline: bool = False, timings: dict | None = None) -> dict:
    """store: optional dict filled with per-station arrays IN RAM ({(disease, entry): {volume, labelmap, names, spacing, model}}) for the viewers."""
    from .mm_inmemory import label_names, segment_array
    rules = rules or load_rules()
    import time as _t
    tm = timings if timings is not None else {}
    def _add(k, t0): tm[k] = tm.get(k, 0.0) + (_t.perf_counter() - t0)
    t0 = _t.perf_counter(); resolve_regions(group, rules); _add("regions_and_load", t0)
    mode = region or rules.get("segmentation_model", "wholebody")
    priority = rules.get("merge_priority", "most_slices")
    merged: dict = {}
    stations = []
    baseline_rows: list = []                                           # whole-body rows at the OLD size targets (comparison only, never merged)
    entry = 0
    for ref in sorted(group.series, key=lambda r: -r.z_range[1]):
        if ref.region in ("trunk",):
            stations.append({"folder": ref.folder, "region": ref.region, "used": False, "why": "region not segmented"})
            continue
        ok, why = fat_grading_applicable(ref, rules)
        t0 = _t.perf_counter(); st = load_series(ref, check_pixels=False); _add("regions_and_load", t0)
        sc, _ = auto_scale(st.volume, st.spacing, ref.region, rules)
        gvol = st.volume                                              # grading volume: N4-corrected copy (segmentation uses the raw volume)
        if cfg["thresholds"]["grading"]["fat_threshold"].get("bias_correct", "none") == "n4":
            from .bias import n4_correct
            t0 = _t.perf_counter(); gvol, _ = n4_correct(st.volume, st.spacing); _add("bias_correction", t0)
        min_vox = adaptive_min_voxels(cfg, limb_diameter_mm(st.volume, st.spacing))
        models = models_for(ref.region, mode)
        import sys
        print(f"  [case {_CASE_INDEX.setdefault(group.disease, _POOL[len(_CASE_INDEX)])}] {ref.region} station, models {models}" + (" + whole-body at old scale" if baseline else "") + f", device {'cuda' if __import__('torch').cuda.is_available() else 'CPU (no CUDA!)'}",
              file=sys.stderr, flush=True)
        n_ok = 0
        for mdl in models:
            names = label_names(mdl)
            t0 = _t.perf_counter(); seg = segment_array(st.volume, st.spacing, mdl, affine=st.ras_affine, scale=sc); _add("segmentation", t0)
            t0 = _t.perf_counter()
            masks = masks_from_labelmap(seg, names, cfg)
            table = build_table(gvol, masks, st.spacing, cfg, case=ref.disease, min_voxels=min_vox); _add("grading", t0)
            for r in table:
                r["station"] = entry; r["model"] = mdl
                if not ok:
                    r["grade"], r["fat_fraction"], r["qc"] = None, None, f"fat grading not valid: {why}"
                k = (r["muscle"], r["side"])
                merged[k] = _better(r, merged[k], priority) if k in merged else r
            n_ok += sum(r["grade"] is not None for r in table)
            if collect is not None:                      # (region, model, table) before merging, for model comparison
                collect.append((ref.region, mdl, [dict(r) for r in table]))
            if store is not None:
                store[(ref.disease, entry)] = {"volume": gvol, "labelmap": seg, "names": names, "spacing": st.spacing, "fat_gate": ok, "model": mdl}
            entry += 1
            del seg, masks
        if baseline:                                                   # same station, whole-body model, old size targets (rules['segmentation_scale_baseline'])
            import copy
            r0 = copy.deepcopy(rules); r0["segmentation_scale"] = rules.get("segmentation_scale_baseline", {"target_limb_diameter_mm": {"thigh": 100, "leg": 80, "default": 90}, "max_scale": 2.5})
            sc0, _ = auto_scale(st.volume, st.spacing, ref.region, r0)
            names0 = label_names("wholebody")
            seg0 = segment_array(st.volume, st.spacing, "wholebody", affine=st.ras_affine, scale=sc0)
            tab0 = build_table(gvol, masks_from_labelmap(seg0, names0, cfg), st.spacing, cfg, case=ref.disease, min_voxels=min_vox)
            for r in tab0:
                r["station"] = entry; r["model"] = "wholebody_oldscale"
                if not ok:
                    r["grade"] = None
            if store is not None:
                store[(ref.disease, entry)] = {"volume": gvol, "labelmap": seg0, "names": names0, "spacing": st.spacing, "fat_gate": ok, "model": "wholebody_oldscale"}
            entry += 1
            baseline_rows += [r for r in tab0 if r["grade"] is not None]
            del seg0
        del st
        stations.append({"folder": ref.folder, "region": ref.region, "used": True, "models": models, "scale": round(sc, 2), "fat_gate": ok,
                         "gradable": n_ok, "sequence": ref.sequence, "fat_note": (why if (not ok or ref.sequence == "stir_tirm") else "")})
    for muscle, meta in cfg["muscles"].items():                      # anything never segmented is "unable to assess", not "spared"
        for side in ("L", "R") if not meta.get("group") else ():      # group-level muscles only appear when the leg model returns them
            merged.setdefault((muscle, side), {"case": group.disease, "muscle": muscle, "side": side, "grade": None, "fat_fraction": None,
                                               "volume_ml": 0.0, "n_slices": 0, "qc": "not segmented / outside coverage", "atrophy_flag": False})
    for g, members in (cfg.get("groups") or {}).items():             # union mode: a group row would double count muscles already graded individually
        for side in ("L", "R"):
            if (g, side) in merged and any((merged.get((m, side)) or {}).get("grade") is not None for m in members):
                del merged[(g, side)]
    for r in merged.values():
        if r["muscle"] in (cfg.get("groups") or {}):
            r["reliability"] = "group"                               # dedicated leg-model group label: a mix of muscles and fascia, less reliable
    rows = list(merged.values())
    t0 = _t.perf_counter(); ranked = match(rows, cfg); _add("matching", t0)
    return {"disease": group.disease, "stations": stations, "rows": rows, "ranked": ranked, "baseline_rows": baseline_rows}
