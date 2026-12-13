"""MuscleMap-style fat estimate, reimplemented in memory (their `mm_extract_metrics -m gmm/kmeans` writes files).

Follows scripts/mm_util.py (apply_clustering, calculate_thresholds, calculate_metrics_thresholding) of the installed MuscleMap:
for EACH segmented muscle, cluster the voxel intensities inside the mask into 2 or 3 groups (Gaussian mixture, init from k-means);
2 groups: muscle_max = highest voxel of the darker group, fat share = voxels above muscle_max;
3 groups: the middle group is 'undefined' (grey, mixed); fat share = voxels at or above the lowest voxel of the brightest group.
Differences from the original: n_init 3 (not 20) for speed, a fixed random_state, voxel subsampling above 30k voxels for the fit only,
and no interactive QC window. The fat share then goes through the SAME grade cut-offs as our method (config thresholds), so the
two differ only in how the fat fraction is estimated. Not our method and NOT a validated grader: MuscleMap itself gives no Mercuri grade.
"""
from __future__ import annotations
import numpy as np

from .grading import grade_from_fraction


def mm_fat_share(vals: np.ndarray, components: int = 2, method: str = "gmm", seed: int = 0) -> float | None:
    v = np.asarray(vals, np.float64).ravel()
    if v.size < 50 or np.ptp(v) <= 0:
        return None
    fit = v if v.size <= 30_000 else np.random.default_rng(seed).choice(v, 30_000, replace=False)
    X = fit.reshape(-1, 1)
    if method == "gmm":
        from sklearn.mixture import GaussianMixture
        model = GaussianMixture(n_components=components, covariance_type="full", init_params="kmeans", tol=1e-3, n_init=3,
                                max_iter=200, random_state=seed).fit(X)
    else:
        from sklearn.cluster import KMeans
        model = KMeans(n_clusters=components, init="k-means++", tol=1e-3, n_init=3, max_iter=300, random_state=seed).fit(X)
    lab = model.predict(v.reshape(-1, 1))
    order = np.argsort([v[lab == k].mean() if (lab == k).any() else np.inf for k in range(components)])
    if components == 2:
        low = v[lab == order[0]]
        return float(np.mean(v > low.max())) if low.size else None
    hi = v[lab == order[2]]
    return float(np.mean(v >= hi.min())) if hi.size else None


def mm_grade(vals: np.ndarray, cfg: dict, components: int = 2, method: str = "gmm") -> str | None:
    f = mm_fat_share(vals, components, method)
    return None if f is None else grade_from_fraction(f, cfg["thresholds"]["grading"]["fat_fraction_cuts"])
