"""In-memory, read-only DICOM loading + a privacy check that flags (never saves) identifying content.

Coordinates: volume array is (z, y, x) in voxel indices (0-based); spacing is (dz, dy, dx) in mm.
Nothing here writes to disk: files are opened 'rb', parsed from bytes, and the pixel data lives only in the returned Study.
Importing this module also imports `privacy`, which enforces the write/network block when MUSCLECODE_PRIVATE=1.

Check output contains tag NAMES and pixel locations only, never tag values or image content.
"""
from __future__ import annotations
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pydicom
from scipy import ndimage as ndi

from . import privacy  # noqa: F401  (side effect: private mode when MUSCLECODE_PRIVATE=1)

# Tags whose non-placeholder content suggests the file is not fully anonymised. Only the names are ever reported.
IDENTIFYING_KEYWORDS = [
    "PatientName", "PatientBirthDate", "PatientAddress", "PatientTelephoneNumbers", "OtherPatientIDs",
    "OtherPatientNames", "PatientMotherBirthName", "InstitutionName", "InstitutionAddress",
    "ReferringPhysicianName", "PerformingPhysicianName", "OperatorsName", "AccessionNumber",
    "StationName", "DeviceSerialNumber",
]
_PLACEHOLDER = re.compile(r"^(x+|0+|anon\w*|synth\w*|n/?a|unknown|none|removed|deid\w*)$", re.I)


@dataclass
class Study:
    volume: np.ndarray                      # float32 (z, y, x), rescaled
    spacing: tuple[float, float, float]     # (dz, dy, dx) mm
    series_uid: str
    n_slices: int
    meta: dict = field(default_factory=dict)       # non-identifying acquisition fields only
    flags: dict = field(default_factory=dict)      # privacy findings: {"identifying_tags": [...], "burned_in_tag": bool, "burned_in_pixels": [...]}
    iop: tuple | None = None                       # ImageOrientationPatient (6 floats: row direction, column direction), DICOM LPS
    ipp0: tuple | None = None                      # ImagePositionPatient of the first sorted slice (mm, LPS)

    @property
    def ras_affine(self) -> np.ndarray:
        """4x4 affine from array indices (x = column, y = row, z = slice) of volume[z, y, x] to RAS mm, from the stored orientation.
        Falls back to the identity-axial assumption (right-handed LPS->RAS flip) when the tags are missing."""
        dz, dy, dx = self.spacing
        if self.iop is None or self.ipp0 is None:
            return np.diag([-dx, -dy, dz, 1.0])
        r, c = np.array(self.iop[:3], float), np.array(self.iop[3:], float)
        n = np.cross(r, c)
        lps = np.eye(4)
        lps[:3, 0], lps[:3, 1], lps[:3, 2], lps[:3, 3] = r * dx, c * dy, n * dz, np.array(self.ipp0, float)
        return np.diag([-1.0, -1.0, 1.0, 1.0]) @ lps

    @property
    def needs_mentor_review(self) -> bool:
        f = self.flags
        return bool(f.get("identifying_tags") or f.get("burned_in_tag") or f.get("burned_in_pixels"))


def _is_placeholder(value) -> bool:
    """True if every '^'-separated token is empty or a known anonymisation placeholder (e.g. 'ANONYMOUS^SYNTHETIC')."""
    toks = [t.strip() for t in str(value).split("^")]
    return all(not t or _PLACEHOLDER.match(t) for t in toks)


def identifying_tags(ds: pydicom.Dataset) -> list[str]:
    """Names of identifying tags that hold a non-placeholder value (values are not returned)."""
    out = []
    for kw in IDENTIFYING_KEYWORDS:
        if kw in ds:
            v = ds.get(kw)
            if v is not None and str(v).strip() and not _is_placeholder(v):
                out.append(kw)
    return out


def burned_in_pixels(img: np.ndarray, margin: float = 0.12) -> list[dict]:
    """Heuristic for burned-in text: a thin band of near-saturated pixels with many separate runs in an image border strip.

    Returns [{"strip": "top|bottom|left|right", "n_runs": int}] (empty = nothing found). Text shows up as >= 5 separate
    runs along the strip within a band of <= 35 px, holding >= 40 pixels within 1% of the image maximum. Heuristic, tuned only on synthetic
    images [I]; a negative result is NOT proof of absence, and a positive one may be an annotation, a marker or noise.
    """
    a = np.asarray(img, dtype=np.float32)
    if a.ndim != 2 or a.max() <= a.min():
        return []
    mask = a >= a.max() - 0.01 * (a.max() - a.min())     # burned-in text is typically drawn at one saturated value
    H, W = a.shape
    mh, mw = max(2, int(H * margin)), max(2, int(W * margin))
    strips = {"top": mask[:mh, :], "bottom": mask[H - mh:, :], "left": mask[:, :mw].T, "right": mask[:, W - mw:].T}
    found = []
    for name, m in strips.items():           # m: (band axis, long axis)
        if m.sum() < 40:
            continue
        rows = np.where(m.any(axis=1))[0]
        if rows.max() - rows.min() + 1 > 35:
            continue
        occ = m.any(axis=0).astype(np.int8)
        runs = int(np.sum(np.diff(np.concatenate([[0], occ])) == 1))
        if runs >= 5:
            found.append({"strip": name, "n_runs": runs})
    return found


def _check_dataset(ds: pydicom.Dataset) -> dict:
    return {"identifying_tags": identifying_tags(ds),
            "burned_in_tag": str(ds.get("BurnedInAnnotation", "")).upper() == "YES"}


def _scaled(ds: pydicom.Dataset) -> np.ndarray:
    px = ds.pixel_array.astype(np.float32)
    return px * float(ds.get("RescaleSlope", 1)) + float(ds.get("RescaleIntercept", 0))


def study_from_datasets(datasets: Iterable[pydicom.Dataset], series_uid: str | None = None, check_pixels: bool = True) -> Study:
    """Build a Study from already-parsed datasets (one series). Sorts slices by position along the slice normal."""
    dss = list(datasets)
    if not dss:
        raise ValueError("no DICOM slices given")
    if series_uid is None:
        uids = {str(d.get("SeriesInstanceUID", "")) for d in dss}
        if len(uids) > 1:
            raise ValueError(f"{len(uids)} series mixed; pass one series or use group_series()")
        series_uid = uids.pop()
    shapes = {(int(d.Rows), int(d.Columns)) for d in dss}
    if len(shapes) > 1:
        raise ValueError(f"slices differ in shape: {sorted(shapes)}")

    def key(d):
        ipp, iop = d.get("ImagePositionPatient"), d.get("ImageOrientationPatient")
        if ipp is not None and iop is not None:
            r, c = np.array(iop[:3], float), np.array(iop[3:], float)
            return float(np.dot(np.cross(r, c), np.array(ipp, float)))
        return float(d.get("InstanceNumber", 0))

    dss.sort(key=key)
    vol = np.stack([_scaled(d) for d in dss])
    pos = np.array([key(d) for d in dss])
    dz = float(np.median(np.diff(pos))) if len(pos) > 1 else float(dss[0].get("SliceThickness", 1.0))
    dz = abs(dz) or float(dss[0].get("SliceThickness", 1.0))
    ps = [float(v) for v in dss[0].get("PixelSpacing", [1.0, 1.0])]
    flags = {"identifying_tags": sorted({t for d in dss for t in identifying_tags(d)}),
             "burned_in_tag": any(_check_dataset(d)["burned_in_tag"] for d in dss), "burned_in_pixels": []}
    if check_pixels:
        for i in sorted({0, len(dss) // 2, len(dss) - 1}):
            for hit in burned_in_pixels(vol[i]):
                flags["burned_in_pixels"].append({"slice": i, **hit})
    meta = {k: str(dss[0].get(k)) for k in ("Modality", "SeriesDescription", "MagneticFieldStrength", "RepetitionTime", "EchoTime")
            if dss[0].get(k) is not None}
    iop, ipp = dss[0].get("ImageOrientationPatient"), dss[0].get("ImagePositionPatient")
    return Study(vol, (dz, ps[0], ps[1]), series_uid, len(dss), meta, flags,
                 tuple(float(v) for v in iop) if iop is not None else None, tuple(float(v) for v in ipp) if ipp is not None else None)


def group_series(datasets: Iterable[pydicom.Dataset]) -> dict[str, list[pydicom.Dataset]]:
    out: dict[str, list] = {}
    for d in datasets:
        out.setdefault(str(d.get("SeriesInstanceUID", "")), []).append(d)
    return out


def read_blobs(blobs: Iterable[bytes]) -> list[pydicom.Dataset]:
    """Parse DICOM from in-memory bytes (e.g. Streamlit uploads). Non-DICOM blobs are skipped."""
    out = []
    for b in blobs:
        try:
            out.append(pydicom.dcmread(io.BytesIO(b), force=False))
        except Exception:
            continue
    return out


def read_dir(path: str | Path) -> list[pydicom.Dataset]:
    """Read every .dcm under path, read-only ('rb'), parsed from memory."""
    blobs = []
    for p in sorted(Path(path).rglob("*")):
        if p.is_file() and p.suffix.lower() in (".dcm", ""):
            with open(p, "rb") as f:
                blobs.append(f.read())
    return read_blobs(blobs)


def load_series_dir(path: str | Path, check_pixels: bool = True) -> dict[str, Study]:
    return {uid: study_from_datasets(d, uid, check_pixels) for uid, d in group_series(read_dir(path)).items()}
