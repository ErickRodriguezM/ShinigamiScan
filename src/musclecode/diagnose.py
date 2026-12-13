"""Per-station diagnosis of why muscles are missing. Prints STRUCTURAL counts and public MuscleMap label names only (no per-voxel data).
Run in the musclemap env, in RAM. `mode` = wholebody | auto | union; `sweep` = {region: [targets mm]} re-runs those stations at each size target and
prints only the gradable counts, to choose a target BY LOOKING AT the outlines afterwards (seg-view), not by any match score."""
from __future__ import annotations
import copy

import numpy as np

from .casetree import fat_grading_applicable, load_rules, load_series, resolve_regions
from .case_run import adaptive_min_voxels, models_for
from .mm_inmemory import auto_scale, label_names, limb_diameter_mm, segment_array
from .segmentation import masks_from_labelmap


def _count(seg, names, cfg, min_vox):
    qc = cfg["thresholds"]["grading"]["qc"]
    masks = masks_from_labelmap(seg, names, cfg)
    real = {k: v for k, v in masks.items() if k[0] != "__unmapped__"}
    sizes = {k: int(v.sum()) for k, v in real.items()}
    slices = {k: int(v.any(axis=(1, 2)).sum()) for k, v in real.items()}
    lim = min_vox or qc["min_voxels"]
    c = {"mapped": len(real), "absent": sum(1 for s in sizes.values() if s == 0), "small": sum(1 for s in sizes.values() if 0 < s < lim),
         "thin": sum(1 for k, s in sizes.items() if s >= lim and slices[k] < qc["min_slices"]),
         "gradable": sum(1 for k, s in sizes.items() if s >= lim and slices[k] >= qc["min_slices"]), "limit": lim}
    unm = sorted({n for (m, n) in masks if m == "__unmapped__" and (seg == next(k for k, v in names.items() if v == n)).any()})
    return c, unm


def diagnose_case(group, cfg: dict, mode: str = "wholebody", sweep: dict | None = None) -> list[str]:
    rules = load_rules(); resolve_regions(group, rules)
    out = []
    for i, ref in enumerate(sorted(group.series, key=lambda r: -r.z_range[1])):
        ok, why = fat_grading_applicable(ref, rules)
        head = f"station {i + 1}: region {ref.region}, {ref.n_slices} slices, fat gate {'open' if ok else 'CLOSED (' + why[:50] + ')'}"
        if ref.region in ("trunk",):
            out.append(head + " -> skipped (region not segmented)"); continue
        st = load_series(ref, check_pixels=False)
        diam = limb_diameter_mm(st.volume, st.spacing)
        v1, v50, v99 = np.percentile(st.volume, [1, 50, 99])
        min_vox = adaptive_min_voxels(cfg, diam)
        iop = tuple(round(v, 2) for v in st.iop) if st.iop else None
        out.append(head + f"\n   geometry: slice spacing {st.spacing[0]:.2f} mm, pixel spacing {st.spacing[1]:.3f} x {st.spacing[2]:.3f} mm, matrix {st.volume.shape[1]} x {st.volume.shape[2]}, "
                          f"field of view {st.spacing[1] * st.volume.shape[1]:.0f} x {st.spacing[2] * st.volume.shape[2]:.0f} mm"
                          f"\n   signal percentiles 1/50/99: {v1:.0f} / {v50:.0f} / {v99:.0f}; limb diameter about {diam:.0f} mm; orientation tag {iop}"
                          f"\n   mask size limit used: {min_vox or cfg['thresholds']['grading']['qc']['min_voxels']} voxels")
        targets = (sweep or {}).get(ref.region)
        runs = [(None, mode)] if not targets else [(t, mode) for t in targets]
        for tgt, md in runs:
            r2 = rules
            if tgt is not None:
                r2 = copy.deepcopy(rules); r2.setdefault("segmentation_scale", {}).setdefault("target_limb_diameter_mm", {})[ref.region] = tgt
            sc, _ = auto_scale(st.volume, st.spacing, ref.region, r2)
            for mdl in models_for(ref.region, md):
                seg = segment_array(st.volume, st.spacing, mdl, affine=st.ras_affine, scale=sc)
                c, unm = _count(seg, label_names(mdl), cfg, min_vox)
                labs = len([v for v in np.unique(seg) if v]); pct = 100.0 * (seg > 0).mean()
                tag = f"target {tgt} mm, " if tgt is not None else ""
                out.append(f"   {tag}scale {sc:.2f}, model {mdl}: {labs} labels ({pct:.1f}% of voxels), mapped {c['mapped']} (absent {c['absent']}, small {c['small']}, thin {c['thin']}, GRADABLE {c['gradable']})"
                           + ("" if tgt is not None else f"\n   labels found but not mapped ({len(unm)}): " + (", ".join(unm[:12]) + (" ..." if len(unm) > 12 else "") if unm else "none")))
                del seg
        del st
    return out
