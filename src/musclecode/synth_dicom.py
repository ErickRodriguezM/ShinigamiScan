"""Synthetic T1-like axial MRI phantom + DICOM datasets for dev, tests and PUBLIC demos. No real data involved.

Not anatomical: each leg is a disc whose muscle ring is cut into angular sectors (one per muscle, width ~ weight).
Slices 0..n_thigh-1 are a 'thigh level', the rest a 'calf level'. Muscles outside the phantom (gluteal, TFL, ...) are
simply not imaged, which exercises the 'unable to assess' path. Truth grades drive a clumped fat-replacement field.
Coordinates: (z, y, x) 0-based voxel indices; spacing in mm.
"""
from __future__ import annotations
import datetime
import random
from dataclasses import dataclass, field

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid
from scipy import ndimage as ndi

from .config import GRADES, atlas_cells

THIGH = [("rectus_femoris", 1.0), ("vastus_lateralis", 2.0), ("biceps_femoris_short", 1.0), ("biceps_femoris_long", 1.2),
         ("semitendinosus", 1.0), ("semimembranosus", 1.3), ("adductor_magnus", 1.8), ("gracilis", 0.8),
         ("adductor_longus", 0.9), ("sartorius", 0.8), ("vastus_medialis", 1.5), ("vastus_intermedius", 1.0)]
LEG = [("tibialis_anterior", 1.5), ("extensor_digitorum_longus", 1.0), ("peroneus", 1.2), ("soleus", 2.5),
       ("gastrocnemius_lateral", 1.5), ("gastrocnemius_medial", 1.8), ("tibialis_posterior", 1.2)]
FAT_TARGET = {"0": 0.0, "1": 0.06, "2a": 0.20, "2b": 0.45, "3": 0.75, "4": 0.95}   # fat fraction used to paint each grade
SIDES = {"R": 96, "L": 288}     # side -> x centre; image is 192 x 384, 'R' on the left of the image (radiological display)
MUSCLE_I, FAT_I, BONE_I = 400.0, 1000.0, 700.0


@dataclass
class SynthCase:
    volume: np.ndarray                  # float32 (z, y, x)
    labels: dict                        # (muscle, side) -> bool mask (z, y, x)
    truth: list                         # rows: {muscle, side, grade} (grade None = not imaged)
    spacing: tuple                      # (dz, dy, dx) mm
    disease: str
    meta: dict = field(default_factory=dict)

    def to_datasets(self, patient_name: str = "ANONYMOUS^SYNTHETIC", patient_id: str = "SYNTH0001") -> list[Dataset]:
        return make_datasets(self.volume, self.spacing, patient_name, patient_id)


def _sector_masks(shape_yx, cx, cy, order, r_in, r_out, offset=0.0):
    yy, xx = np.mgrid[0:shape_yx[0], 0:shape_yx[1]]
    r = np.hypot(yy - cy, xx - cx)
    ang = (np.arctan2(yy - cy, xx - cx) - offset) % (2 * np.pi)
    w = np.array([w for _, w in order]); edges = np.concatenate([[0], np.cumsum(w) / w.sum() * 2 * np.pi])
    ring = (r >= r_in) & (r < r_out)
    return {m: ring & (ang >= edges[i]) & (ang < edges[i + 1]) for i, (m, _) in enumerate(order)}, r


def make_case(cfg, disease: str, age_years: float | None = None, seed: int = 0, noise: float = 0.1,
              n_thigh: int = 12, n_leg: int = 12, dz: float = 8.0, truth_grades: dict | None = None,
              image_noise: float = 35.0, bias: float = 0.0) -> SynthCase:
    """Phantom whose per-muscle truth grades follow the disease atlas (cells flipped with prob `noise`).

    truth_grades: optional {(muscle, side): grade} to force specific grades.
    """
    rnd = random.Random(seed)
    rng = np.random.default_rng(seed)
    cells = atlas_cells(cfg["atlas"][disease], age_years=age_years)
    H, W, Z = 192, 384, n_thigh + n_leg
    R_OUT, R_BONE = 70.0, 13.0
    vol = np.full((Z, H, W), 20.0, dtype=np.float32)
    labels, truth = {}, []
    for side, cx in SIDES.items():
        for lo, hi, order in ((0, n_thigh, THIGH), (n_thigh, Z, LEG)):
            sectors, r = _sector_masks((H, W), cx, H / 2, order, R_BONE + 4, R_OUT)
            skin = (r >= R_OUT) & (r < R_OUT + 8)
            bone_core, bone_cortex = r < R_BONE - 3, (r >= R_BONE - 3) & (r < R_BONE)
            for z in range(lo, hi):
                vol[z][skin] = FAT_I; vol[z][bone_core] = BONE_I; vol[z][bone_cortex] = 100.0
            for muscle, _ in order:
                g = (truth_grades or {}).get((muscle, side))
                if g is None:
                    c = cells.get(muscle)
                    if c is not None:
                        aff = c["value"] == 1
                        if rnd.random() < noise:
                            aff = not aff
                        g = rnd.choice(["2b", "3", "4"]) if aff else rnd.choice(["0", "1"])
                    else:
                        g = rnd.choice(GRADES)
                m3 = np.zeros((Z, H, W), bool); m3[lo:hi] = sectors[muscle]
                labels[(muscle, side)] = m3
                truth.append({"muscle": muscle, "side": side, "grade": g})
                f = FAT_TARGET[g]
                field_ = ndi.gaussian_filter(rng.normal(size=(hi - lo, H, W)).astype(np.float32), sigma=(0.6, 2.0, 2.0))
                idx = m3[lo:hi]
                vals = field_[idx]
                cut = np.quantile(vals, f) if f > 0 else -np.inf
                fatmask = np.zeros_like(idx); fatmask[idx] = vals <= cut
                sub = vol[lo:hi]; sub[idx] = MUSCLE_I; sub[fatmask] = FAT_I
    # muscles never imaged: truth is 'not assessable'
    imaged = {(t["muscle"], t["side"]) for t in truth}
    for m in cfg["muscles"]:
        for side in SIDES:
            if (m, side) not in imaged:
                truth.append({"muscle": m, "side": side, "grade": None})
    vol = ndi.gaussian_filter(vol, sigma=(0, 0.7, 0.7))
    if bias:      # multiplicative low-frequency intensity field (coil inhomogeneity), +-bias at most
        f = ndi.gaussian_filter(rng.normal(size=(Z, H, W)).astype(np.float32), sigma=(8, 50, 50))
        vol *= 1 + bias * (f / np.abs(f).max())
    vol += rng.normal(0, image_noise, vol.shape).astype(np.float32)
    return SynthCase(vol.astype(np.float32), labels, truth, (dz, 1.0, 1.0), disease,
                     {"age_years": age_years, "seed": seed})


def add_burned_in_text(volume: np.ndarray, text: str = "SYNTH TEXT 12345", where: str = "top") -> np.ndarray:
    """Return a copy with saturated text drawn on every slice (for testing the burned-in check)."""
    from PIL import Image, ImageDraw
    out = volume.copy()
    hi = float(out.max()) * 1.3
    for z in range(out.shape[0]):
        im = Image.new("L", (out.shape[2], 20), 0)
        ImageDraw.Draw(im).text((4, 2), text, fill=255)
        t = np.asarray(im) > 0
        rows = slice(0, 20) if where == "top" else slice(out.shape[1] - 20, out.shape[1])
        out[z][rows][t] = hi
    return out


def make_datasets(volume: np.ndarray, spacing, patient_name="ANONYMOUS^SYNTHETIC", patient_id="SYNTH0001") -> list[Dataset]:
    """In-memory DICOM datasets (one per slice) for a volume. Pixel data is stored as uint16."""
    study_uid, series_uid, frame_uid = generate_uid(), generate_uid(), generate_uid()
    lo = float(volume.min()); arr = np.clip(volume - lo, 0, 65535).astype(np.uint16)
    out = []
    for z in range(volume.shape[0]):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = MRImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = Dataset(); ds.file_meta = meta
        ds.SOPClassUID, ds.SOPInstanceUID = MRImageStorage, meta.MediaStorageSOPInstanceUID
        ds.Modality, ds.SeriesDescription = "MR", "SYNTHETIC T1 axial phantom"
        ds.PatientName, ds.PatientID = patient_name, patient_id
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study_uid, series_uid, frame_uid
        ds.StudyDate = datetime.date(2000, 1, 1).strftime("%Y%m%d")
        ds.InstanceNumber = z + 1
        ds.ImagePositionPatient = [0.0, 0.0, float(z * spacing[0])]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.PixelSpacing = [spacing[1], spacing[2]]
        ds.SliceThickness = spacing[0]
        ds.Rows, ds.Columns = volume.shape[1], volume.shape[2]
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated = ds.BitsStored = 16; ds.HighBit = 15; ds.PixelRepresentation = 0
        ds.RescaleIntercept, ds.RescaleSlope = lo, 1.0
        ds.PixelData = arr[z].tobytes()
        ds["PixelData"].VR = "OW"
        out.append(ds)
    return out


def write_series(datasets, directory) -> None:
    """Write synthetic datasets to a directory (PUBLIC demo material only; blocked in private mode by design)."""
    import os
    os.makedirs(directory, exist_ok=True)
    for i, ds in enumerate(datasets):
        pydicom.dcmwrite(os.path.join(directory, f"slice_{i:03d}.dcm"), ds, enforce_file_format=True)
