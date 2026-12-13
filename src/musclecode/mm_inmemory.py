"""MuscleMap inference WITHOUT touching disk for case data (rules: no persistent images/masks/temp files).

`mm_segment` reads a NIfTI path and writes a NIfTI + JSON, so we re-assemble its pipeline (mm_segment.py main(), same transforms, UNet and
SliceInferer, MuscleMap v1.4 config) around an in-memory MetaTensor. Only the cached model + config are read. Needs the `musclemap`
conda env (torch, monai); run musclecode there:  conda run -n musclemap env PYTHONPATH=src python ...
Coordinates: input volume is (z, y, x) 0-based voxel, DICOM LPS with z toward the head; we feed MuscleMap (x, y, z) with a RAS affine
diag(-dx, -dy, +dz) [assumes ImageOrientationPatient = axial identity: left/right labels are WRONG if the series is flipped or coronal;
check on a real image before trusting L/R] [I].
Output: int16 label volume (z, y, x) and {label_id: name}.
"""
from __future__ import annotations
import glob
import gc
import json
import os

import numpy as np

from . import privacy  # noqa: F401


_MODEL_CACHE: dict = {}


def _retrace(obj, _seen=None) -> None:
    """Turn MONAI transform tracing back on for obj and every transform it holds. MONAI's trace_transform() context manager has no
    try/finally, so an exception inside an inverse (e.g. an out-of-memory) leaves the inner resampler with tracing off, and the retry
    then fails with 'Transform Tracing must be enabled'."""
    from monai.transforms.inverse import TraceableTransform
    seen = _seen if _seen is not None else set()
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, TraceableTransform):
        obj.tracing = True
    children = getattr(obj, "transforms", None) or []
    for v in list(children) + [v for v in vars(obj).values() if hasattr(v, "__dict__")] if hasattr(obj, "__dict__") else children:
        if hasattr(v, "__dict__") and type(v).__module__.startswith("monai"):
            _retrace(v, seen)


def _is_oom(exc: BaseException) -> bool:
    """True if exc or anything in its cause/context chain is an out-of-memory error, GPU or CPU. MONAI wraps the real error in
    RuntimeError('applying transform ...') (sometimes twice), and torch's CPU allocator says 'not enough memory', not 'out of memory';
    before, a CPU OOM in the inverse resampling (e.g. a 672 x 672 public Dixon stack on a 16 GB PC) was not retried smaller."""
    seen = set()
    e = exc
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        msg = f"{e!r} {e}".lower()
        if ("out of memory" in msg or "outofmemory" in msg or "not enough memory" in msg or "defaultcpuallocator" in msg
                or type(e).__name__ in ("OutOfMemoryError", "MemoryError")):
            return True
        e = e.__cause__ or e.__context__
    return False


def _model_files(region: str, models_root: str | None = None):
    root = models_root or os.environ.get("MUSCLEMAP_MODELS")
    if not root:
        import scripts  # MuscleMap package installed in the musclemap env
        if getattr(scripts, "__file__", None) is None:
            # Windows: pywin32 (pulled in by MuscleMap's portalocker) puts site-packages/win32 on sys.path, and its 'scripts' folder
            # shadows an EDITABLE MuscleMap install as an empty namespace package. Install MuscleMap non-editable, or set MUSCLEMAP_MODELS.
            raise ImportError(f"'scripts' resolves to a namespace package {list(scripts.__path__)}, not MuscleMap: install MuscleMap with "
                              "'pip install <MuscleMap folder>' (not -e) or set MUSCLEMAP_MODELS to its models folder")
        root = os.path.join(os.path.dirname(scripts.__file__), "models")
    pth = sorted(glob.glob(os.path.join(root, region, "v*", "*.pth")))
    if not pth:
        raise FileNotFoundError(f"no cached MuscleMap '{region}' model under {root}; download it BEFORE touching case data")
    p = pth[-1]
    return p, os.path.splitext(p)[0] + ".json"


def label_names(region: str = "wholebody", models_root: str | None = None) -> dict:
    _, cfg_path = _model_files(region, models_root)
    with open(cfg_path) as f:
        cfg = json.load(f)
    return {int(e["value"]): f'{e["anatomy"]}_{e["side"]}' for e in cfg["labels"]}     # e.g. "levator scapulae_left"


def segment_array(volume_zyx: np.ndarray, spacing_zyx, region: str = "wholebody", overlap: float = 0.5, chunk: int = 12, device: str | None = None, affine: np.ndarray | None = None, scale: float = 1.0,
                  models_root: str | None = None, invert_device: str | None = None) -> np.ndarray:
    """invert_device: where the inverse resampling of the class probabilities runs (Invertd). Default CPU (the frozen behaviour).
    'same' = the inference device: on a GPU this is most of the time saved per station (profiled on a synthetic station: ~22 of ~31 s
    were this step on CPU); labels can differ from the CPU run only where two classes tie to float precision (checked in tools/)."""
    import torch
    from monai.data import MetaTensor
    from monai.inferers import SliceInferer
    from monai.networks.layers import Norm
    from monai.networks.nets import UNet
    from monai.transforms import (AsDiscreted, Compose, CropForegroundd, EnsureTyped, Invertd, NormalizeIntensityd, Orientationd,
                                  Spacingd, SpatialPadd)
    from scripts.mm_util import RemapLabels, SqueezeTransform

    pth, cfg_path = _model_files(region, models_root)
    with open(cfg_path) as f:
        cfg = json.load(f)
    prm, mdl = cfg["parameters"], cfg["model"]
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    want = invert_device or os.environ.get("MUSCLECODE_INVERT_DEVICE") or "cpu"
    inv_dev = dev if want == "same" else torch.device(want)

    pre = Compose([
        Orientationd(keys=["image"], axcodes="RAS"),
        Spacingd(keys=["image"], pixdim=tuple(prm["pix_dim"]), mode="bilinear"),
        NormalizeIntensityd(keys=["image"], nonzero=True),
        CropForegroundd(keys=["image"], source_key="image", margin=20),
        SpatialPadd(keys=["image"], spatial_size=(256, 256, 1), method="end", mode="constant"),
        EnsureTyped(keys=["image"]),
    ])
    labels = sorted({e["value"] for e in cfg["labels"]})
    inv_id_map = {new: orig for new, orig in enumerate(labels, start=1)} | {0: 0}
    post = [Invertd(keys="pred", transform=pre, orig_keys="image", meta_keys="pred_meta_dict", orig_meta_keys="image_meta_dict",
                    meta_key_postfix="meta_dict", nearest_interp=False, to_tensor=True, device=inv_dev),
            AsDiscreted(keys="pred", argmax=True), SqueezeTransform(keys=["pred"])]
    if region == "wholebody":
        post.append(RemapLabels(keys=["pred"], id_map=inv_id_map))
    post = Compose(post)

    key = (pth, str(dev))
    model = _MODEL_CACHE.get(key)
    if model is None:                      # load weights once per process (stations of a case share the model); RAM/GPU only
        model = UNet(spatial_dims=mdl["spatial_dims"], in_channels=mdl["in_channels"], out_channels=mdl["out_channels"], channels=mdl["channels"],
                     act=mdl["act"], strides=mdl["strides"], num_res_units=mdl["num_res_units"], norm=Norm.INSTANCE)
        model.load_state_dict(torch.load(pth, map_location="cpu", weights_only=True))
        model = model.to(dev).eval()
        if len(_MODEL_CACHE) >= int(os.environ.get("MUSCLECODE_MODEL_CACHE", "1")):   # union mode alternates models per station: a cache of 3
            _MODEL_CACHE.clear()                                                    # (wholebody, thigh, leg) avoids reloading weights each time
        _MODEL_CACHE[key] = model
    inferer = SliceInferer(roi_size=tuple(prm["roi_size"]), sw_batch_size=prm["spatial_window_batch_size"], spatial_dim=2,
                           mode="gaussian", overlap=overlap)

    dz, dy, dx = (float(s) for s in spacing_zyx)
    A = np.diag([-dx, -dy, dz, 1.0]) if affine is None else np.asarray(affine, float)           # index -> RAS mm (identity-axial unless the series' own orientation is passed)
    if scale != 1.0:                    # pretend the in-plane voxels are `scale` times bigger: a small child's limb then looks adult-sized to the model;
        A = A.copy(); A[:3, 0] *= scale; A[:3, 1] *= scale          # the inverse transform returns the labels to the ORIGINAL voxel grid
    affine = torch.as_tensor(A, dtype=torch.float64)
    vol = np.asarray(volume_zyx, np.float32)
    Z = vol.shape[0]

    def run_chunk(sub_zyx):
        arr = np.ascontiguousarray(sub_zyx.transpose(2, 1, 0))                                  # (x, y, z)
        img = MetaTensor(torch.from_numpy(arr)[None], affine=affine)
        data = pre({"image": img})
        data["image_meta_dict"] = dict(data["image"].meta)
        t = data["image"].unsqueeze(0).float().to(dev)
        with torch.inference_mode():
            pred = inferer(t, model).squeeze(0).squeeze(0)
            if inv_dev.type == "cpu":
                pred = pred.cpu()                                                               # off the GPU before the heavy inversion
        del t
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        out = post({"pred": pred, "image": data["image"].to(inv_dev) if inv_dev.type != "cpu" else data["image"], "image_meta_dict": data["image_meta_dict"]})
        return out["pred"].detach().cpu().to(torch.int16).numpy().copy().transpose(2, 1, 0)     # (z, y, x)

    seg = np.zeros(vol.shape, np.int16)
    start, size = 0, int(chunk)
    while start < Z:
        end = min(start + size, Z)
        try:
            seg[start:end] = run_chunk(vol[start:end]); start = end
        except Exception as exc:                                                                 # OOM: retry this chunk smaller
            if not _is_oom(exc):
                raise
            if size == 1:
                raise
            size = max(1, size // 2)
            _retrace(pre)
            gc.collect(); torch.cuda.empty_cache()
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return seg


def limb_diameter_mm(volume_zyx: np.ndarray, spacing_zyx) -> float:
    """Median equivalent diameter (mm) of the tissue blobs (limbs) over the slices, from an Otsu foreground. Rough size gauge only."""
    from scipy import ndimage as ndi
    from .grading import otsu
    dz, dy, dx = spacing_zyx
    d = []
    for sl in volume_zyx[:: max(1, volume_zyx.shape[0] // 8)]:
        if sl.max() <= sl.min():
            continue
        t, _ = otsu(sl.ravel())
        fg = ndi.binary_fill_holes(ndi.binary_opening(ndi.gaussian_filter(sl, 1.0) > t))
        lab, n = ndi.label(fg)
        if n == 0:
            continue
        sizes = np.array(ndi.sum(fg, lab, range(1, n + 1)))
        keep = sizes[sizes >= 0.2 * sizes.max()]
        d += [2.0 * np.sqrt(a * dy * dx / np.pi) for a in keep]
    return float(np.median(d)) if d else 0.0


def auto_scale(volume_zyx: np.ndarray, spacing_zyx, region: str, rules: dict) -> tuple[float, float]:
    """(scale, measured diameter mm). scale = target / measured for the region, never below 1 and capped, so adult-sized limbs are untouched [I]."""
    cfg = (rules or {}).get("segmentation_scale", {})
    tgt = cfg.get("target_limb_diameter_mm", {})
    target = float(tgt.get(region, tgt.get("default", 90)))
    d = limb_diameter_mm(volume_zyx, spacing_zyx)
    if d <= 0:
        return 1.0, d
    return float(np.clip(target / d, 1.0, cfg.get("max_scale", 2.5))), d
