"""N4 bias-field correction, in memory (SimpleITK). Coil sensitivity makes the same tissue bright in one place and dark in another, which
would shift a muscle's fat fraction. Applied to a copy of the volume used for GRADING only; segmentation keeps the raw volume.
Coordinates: (z, y, x) voxel indices; spacing (dz, dy, dx) mm. Correction is multiplicative and estimated on the body foreground."""
from __future__ import annotations
import numpy as np


def fill_holes_fast(m: np.ndarray) -> np.ndarray:
    """Same result as scipy.ndimage.binary_fill_holes (6-connected background) in one labelling pass instead of iterating to convergence:
    a hole is a background component that does not touch the volume border."""
    from scipy import ndimage as ndi
    bg = ~m
    lab, n = ndi.label(bg)
    if n == 0:
        return m.copy()
    border = set()
    for ax in range(m.ndim):
        for idx in (0, -1):
            border |= set(np.unique(np.take(lab, idx, axis=ax)).tolist())
    border.discard(0)
    keep_bg = np.isin(lab, list(border)) if border else np.zeros_like(m)
    return m | (bg & ~keep_bg)


def body_mask(volume: np.ndarray) -> np.ndarray:
    from scipy import ndimage as ndi
    from .grading import otsu
    t, _ = otsu(volume.ravel())
    m = ndi.gaussian_filter(volume, (0, 1.0, 1.0)) > 0.5 * t
    return fill_holes_fast(ndi.binary_opening(m, iterations=1))


def n4_correct(volume: np.ndarray, spacing, shrink: int = 4, iterations=(40, 30, 20)) -> tuple[np.ndarray, dict]:
    """Return (corrected volume float32, info). Falls back to the input if N4 fails or the foreground is tiny; info says which."""
    import SimpleITK as sitk
    mask = body_mask(volume)
    if mask.sum() < 1000:
        return volume, {"n4": "skipped: tiny foreground"}
    img = sitk.GetImageFromArray(np.asarray(volume, np.float32))
    img.SetSpacing((float(spacing[2]), float(spacing[1]), float(spacing[0])))     # sitk order is (x, y, z)
    msk = sitk.GetImageFromArray(mask.astype(np.uint8)); msk.CopyInformation(img)
    try:
        corr = sitk.N4BiasFieldCorrectionImageFilter()
        corr.SetMaximumNumberOfIterations(list(iterations))
        small = sitk.Shrink(img, [shrink, shrink, 1]); smask = sitk.Shrink(msk, [shrink, shrink, 1])
        corr.Execute(small, smask)
        log_bias = corr.GetLogBiasFieldAsImage(img)                              # full-resolution field from the shrunken fit
        out = sitk.GetArrayFromImage(img / sitk.Exp(log_bias)).astype(np.float32)
    except Exception as exc:                                                     # never block the run on N4
        return volume, {"n4": f"failed: {type(exc).__name__}"}
    return out, {"n4": "ok"}
