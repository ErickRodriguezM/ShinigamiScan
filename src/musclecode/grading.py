"""Stage 2: per-muscle fat proxy, modified-Mercuri grade, volume, QC -> one per-muscle table (list of dict rows).

Row: case, muscle, side, grade (config.GRADES or None), fat_fraction, volume_ml, n_slices, qc, atrophy_flag.
Fat and atrophy are kept separate: grade/fat_fraction describe fat only; volume_ml and atrophy_flag describe size.
Grade is "unable to assess" (None) when the muscle is not segmented, too small, or spans too few slices; the reason is in qc.
Intensities are T1-weighted-like (fat bright). Voxel indices (z, y, x) are 0-based. Method is a documented proxy [I]:
a threshold-based fat fraction is not a Dixon PDFF, and the grade cuts in thresholds.yaml need calibration.
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi

from .config import GRADES


def otsu(values: np.ndarray, bins: int = 256) -> tuple[float, float]:
    """Return (threshold, separation) for a 2-class split; separation = |m2-m1| / pooled SD within classes."""
    v = np.asarray(values, dtype=np.float64)
    hist, edges = np.histogram(v, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    w = np.cumsum(hist).astype(float); w2 = w[-1] - w
    s = np.cumsum(hist * centers); m1 = s / np.maximum(w, 1); m2 = (s[-1] - s) / np.maximum(w2, 1)
    between = w * w2 * (m1 - m2) ** 2
    k = int(np.argmax(between[:-1]))
    t = float(centers[k])
    lo, hi = v[v <= t], v[v > t]
    if len(lo) < 2 or len(hi) < 2:
        return t, 0.0
    pooled = np.sqrt((lo.var() * len(lo) + hi.var() * len(hi)) / (len(lo) + len(hi)))
    return t, float(abs(hi.mean() - lo.mean()) / max(pooled, 1e-6))


def fat_threshold(volume: np.ndarray, masks: dict, cfg_grading: dict, body_fg: np.ndarray | None = None) -> dict:
    """Study-level fat/muscle intensity threshold from pooled muscle voxels. Method is reported for audit.

    method 'reference' (default, [I] design): two references from the same station, so the cut does not depend on absolute scanner units:
      fat_ref    = median of the brightest 10% of body-foreground voxels (subcutaneous fat, marrow);
      muscle_ref = median of the darkest quarter of the pooled muscle voxels, capped at `muscle_ref_cap` x fat_ref (a severely
                   replaced patient has no clean muscle left, and an uncapped reference would then read replaced muscle as muscle);
      threshold  = midpoint between them (50% fat-water crossing).
    method 'otsu' keeps the earlier pooled-muscle Otsu / robust-SD rule (comparison and fallback).
    """
    p = cfg_grading["fat_threshold"]
    pooled = np.concatenate([volume[m] for m in masks.values() if m.any()]) if masks else np.array([])
    if pooled.size < 100:
        return {"threshold": float("nan"), "method": "none", "separation": 0.0}
    sub = pooled if pooled.size <= 500_000 else pooled[:: pooled.size // 500_000 + 1]
    if p.get("method", "reference") == "reference":
        from .bias import body_mask
        sm = ndi.gaussian_filter(volume, (0, 1.0, 1.0))          # references are tail statistics, so estimate them on a lightly smoothed copy (noise would bias them)
        body = sm[body_fg if body_fg is not None else body_mask(volume)]
        if body.size > 1000:
            fat_ref = float(np.median(body[body >= np.quantile(body, 0.90)]))
            smp = np.concatenate([sm[m] for m in masks.values() if m.any()])
            smp = smp if smp.size <= 500_000 else smp[:: smp.size // 500_000 + 1]
            dark = smp[smp <= np.quantile(smp, 0.25)]
            muscle_ref = min(float(np.median(dark)), p.get("muscle_ref_cap", 0.5) * fat_ref)
            if fat_ref > muscle_ref * 1.2:                                   # references must be separated, else fall through to Otsu
                return {"threshold": muscle_ref + 0.5 * (fat_ref - muscle_ref), "method": "reference",
                        "separation": float((fat_ref - muscle_ref) / max(np.std(dark), 1e-6)), "fat_ref": fat_ref, "muscle_ref": muscle_ref}
    t, sep = otsu(sub)
    frac_hi = float((sub > t).mean())
    if sep >= p["min_class_separation"] and frac_hi > 0.02:
        return {"threshold": t, "method": "otsu", "separation": sep}
    med = float(np.median(sub)); mad = float(np.median(np.abs(sub - med))) * 1.4826
    return {"threshold": med + p["fallback_robust_sd"] * mad, "method": "robust_sd", "separation": sep}


def grade_from_fraction(f: float, cuts: dict) -> str:
    g = "0"
    for name in GRADES[1:]:
        if f >= cuts[name]:
            g = name
    return g


def _erode_inplane(mask: np.ndarray) -> np.ndarray:
    er = ndi.binary_erosion(mask, structure=np.ones((1, 3, 3), bool))
    return er if er.sum() >= 0.3 * mask.sum() else mask


def build_table(volume: np.ndarray, masks: dict, spacing: tuple, cfg: dict, case: str = "case", expected_muscles=None, min_voxels: int | None = None) -> list[dict]:
    """masks: {(muscle, side): bool array like volume}. expected_muscles: canonical muscles to list as 'unable to assess' if absent."""
    g = cfg["thresholds"]["grading"]
    qc = g["qc"]
    masks = {k: m for k, m in masks.items() if k[0] != "__unmapped__"}
    from .bias import body_mask
    body_fg = body_mask(volume)                                           # computed once: used for the fat reference and for the 'mask on background' check
    thr = fat_threshold(volume, masks, g, body_fg)
    vox_ml = spacing[0] * spacing[1] * spacing[2] / 1000.0
    rows = []
    for (muscle, side), m in sorted(masks.items()):
        n = int(m.sum()); nz = int(m.any(axis=(1, 2)).sum())
        row = {"case": case, "muscle": muscle, "side": side, "grade": None, "fat_fraction": None,
               "volume_ml": round(n * vox_ml, 2), "n_slices": nz, "qc": "ok", "atrophy_flag": False,
               "csa_mm2": None, "csa_share": None, "grade_v3": None}
        if nz:                                   # median in-plane area over the slices that contain the muscle (size axis, separate from fat)
            per_slice = m.sum(axis=(1, 2))[m.any(axis=(1, 2))]
            row["csa_mm2"] = round(float(np.median(per_slice)) * spacing[1] * spacing[2], 1)
        lim = min_voxels if min_voxels is not None else qc["min_voxels"]
        if n == 0:
            row["qc"] = "not present in this station (0 voxels)"
        elif qc.get("min_inside_body") and float((m & body_fg).sum()) / n < qc["min_inside_body"]:
            row["qc"] = f"mask mostly outside the body (background): {float((m & body_fg).sum()) / n:.0%} inside"
        elif n < lim:
            row["qc"] = f"mask too small ({n} voxels < {lim})"
        elif nz < qc["min_slices"]:
            row["qc"] = f"insufficient coverage ({nz} slices < {qc['min_slices']})"
        elif thr["method"] == "none":
            row["qc"] = "no fat threshold (too few muscle voxels in study)"
        else:
            core = _erode_inplane(m)
            if g["fat_threshold"].get("estimate", "fraction") == "mean_intensity" and thr["method"] == "reference":
                # signal fat fraction: mean brightness placed between the muscle and fat references (grey, diffusely infiltrated muscle counts as partly fat)
                f = float(np.clip((volume[core].mean() - thr["muscle_ref"]) / (thr["fat_ref"] - thr["muscle_ref"]), 0.0, 1.0))
            else:
                f = float((volume[core] > thr["threshold"]).mean())
            row["fat_fraction"] = round(f, 4)
            if n < qc["min_voxels"]:
                row["qc"] = f"ok (small mask, {n} voxels: noisier fat estimate)"
            row["grade"] = row["grade_v3"] = grade_from_fraction(f, g["fat_fraction_cuts"])
            cal = g.get("severity_calibration") or {}
            if cal and row["grade"] in cal:       # v4: monotone shift of the severity axis only (keeps the affected/spared gate at 2a)
                row["grade"] = cal[row["grade"]]
        rows.append(row)
    for side in ("L", "R"):                     # share of the summed muscle CSA of that side in this station (relative size, no norm values yet [I])
        tot = sum(r["csa_mm2"] for r in rows if r["side"] == side and r["csa_mm2"])
        for r in rows:
            if r["side"] == side and r["csa_mm2"] and tot > 0:
                r["csa_share"] = round(r["csa_mm2"] / tot, 4)
    by = {(r["muscle"], r["side"]): r for r in rows}
    for (muscle, side), r in by.items():       # atrophy: size vs contralateral side, never mixed into the fat grade
        other = by.get((muscle, "R" if side == "L" else "L"))
        if other and other["volume_ml"] > 0 and str(r["qc"]).startswith("ok") and str(other["qc"]).startswith("ok"):
            r["atrophy_flag"] = r["volume_ml"] < qc["atrophy_ratio"] * other["volume_ml"]
    have = {r["muscle"] for r in rows}
    for muscle in (expected_muscles or []):
        if muscle not in have:
            for side in ("L", "R"):
                rows.append({"case": case, "muscle": muscle, "side": side, "grade": None, "fat_fraction": None,
                             "volume_ml": 0.0, "n_slices": 0, "qc": "not segmented / outside coverage", "atrophy_flag": False,
                             "csa_mm2": None, "csa_share": None, "grade_v3": None})
    for r in rows:
        r["threshold_method"] = thr["method"]
    return rows
