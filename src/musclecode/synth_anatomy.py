"""Synthetic axial lower-limb stations with a bone layout closer to anatomy than synth_dicom's discs (PUBLIC/synthetic only).

Purpose: test station-region resolution (casetree.assign_regions) when limb AREA does not decrease from thigh to leg, e.g. calf
pseudohypertrophy in DMD. Each station shows both limbs; the thigh has ONE bone (femur) plus medial femoral vessels (dark flow voids),
the leg has TWO bones (tibia anteromedial, smaller fibula lateral) plus small posterior vessels. Sizes are rough paediatric guesses [I];
nothing here comes from real images.
Coordinates: volume (z, y, x) 0-based voxel; spacing (dz, dy, dx) mm; image left = patient right (radiological display); y grows
posterior (DICOM LPS rows), so 'anterior' is smaller y.
"""
from __future__ import annotations

import os

import numpy as np
from scipy import ndimage as ndi

FAT, MUSCLE, CORTEX, AIR = 1000.0, 420.0, 40.0, 15.0


def _disk(yy, xx, cy, cx, ry, rx=None):
    rx = ry if rx is None else rx
    return ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0


def _bone(img, yy, xx, cy, cx, r, marrow):
    img[_disk(yy, xx, cy, cx, r)] = CORTEX
    img[_disk(yy, xx, cy, cx, r * 0.55)] = marrow


def make_station(region: str, limb_radius_mm: float, n_slices: int = 20, spacing=(6.0, 0.8, 0.8), sequence: str = "t1",
                 seed: int = 0, noise: float = 25.0, taper: float = 0.12, with_vessels: bool = True) -> np.ndarray:
    """One station (both limbs). region: 'thigh' | 'leg'. sequence 't1' (bright marrow) or 'tirm' (marrow dark, fat kept bright: a
    possible look of an inversion-recovery series [I]). The limb radius shrinks linearly by `taper` (fraction) from the first to the last slice."""
    rng = np.random.default_rng(seed)
    dz, dy, dx = spacing
    H, W = 288, 448
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    marrow = 900.0 if sequence == "t1" else 60.0
    vol = np.full((n_slices, H, W), AIR, np.float32)
    for z in range(n_slices):
        R = limb_radius_mm * (1 - taper * z / max(n_slices - 1, 1)) / dy          # px
        img = vol[z]
        cy = H / 2
        for side, sgn in (("R", -1), ("L", +1)):                                  # sgn: direction of LATERAL along x for this limb
            cx = W / 2 + sgn * (R * 1.08 + 6)
            img[_disk(yy, xx, cy, cx, R * 0.95, R)] = FAT                         # skin + subcutaneous fat
            img[_disk(yy, xx, cy, cx, R * 0.83, R * 0.87)] = MUSCLE
            f = ndi.gaussian_filter(rng.normal(size=(H, W)), 2.0)
            streaks = f > 2.2 * f.std()
            img[_disk(yy, xx, cy, cx, R * 0.8, R * 0.84) & streaks] = FAT * 0.8   # a little intramuscular fat
            if region == "thigh":
                _bone(img, yy, xx, cy - 0.05 * R, cx, 0.19 * R, marrow)                       # femur
                if with_vessels:                                                            # femoral artery + vein, medial and anterior
                    for k in (0, 1):
                        img[_disk(yy, xx, cy - 0.35 * R, cx - sgn * (0.32 + 0.09 * k) * R, 0.04 * R)] = AIR
            elif region == "leg":
                _bone(img, yy, xx, cy - 0.30 * R, cx - sgn * 0.12 * R, 0.22 * R, marrow)       # tibia, anteromedial
                _bone(img, yy, xx, cy + 0.02 * R, cx + sgn * 0.48 * R, 0.095 * R, marrow)      # fibula, lateral
                if with_vessels:
                    img[_disk(yy, xx, cy + 0.15 * R, cx - sgn * 0.05 * R, 0.025 * R)] = AIR   # posterior tibial vessels (small)
            else:
                raise ValueError(region)
    vol = ndi.gaussian_filter(vol, sigma=(0, 0.6, 0.6))
    vol += rng.normal(0, noise, vol.shape).astype(np.float32)
    return vol.astype(np.float32)


def write_tree(root, cases: dict, spacing=(6.0, 0.8, 0.8), gap_mm: float = 20.0) -> dict:
    """Write {disease: [(series folder, SeriesDescription, volume), ...cranial->caudal]} as an organiser-style tree.
    z of the first station is highest (DICOM z grows toward the head). Synthetic only; blocked in private mode like synth_tree."""
    import pydicom
    from pydicom.uid import generate_uid
    from .synth_dicom import make_datasets
    out = {}
    for dis, stations in cases.items():
        study_uid, frame_uid = generate_uid(), generate_uid()
        z_top = 2000.0
        for name, desc, vol in stations:
            dss = make_datasets(vol, spacing, patient_id="SYNTHANAT")
            sid = generate_uid()
            n = vol.shape[0]
            for i, ds in enumerate(dss):                       # slice 0 = most cranial
                ds.SeriesDescription, ds.StudyInstanceUID, ds.FrameOfReferenceUID, ds.SeriesInstanceUID = desc, study_uid, frame_uid, sid
                ds.ImagePositionPatient = [0.0, 0.0, z_top - i * spacing[0]]
            z_top -= n * spacing[0] + gap_mm
            d = os.path.join(root, dis, name)
            os.makedirs(d, exist_ok=True)
            for i, ds in enumerate(dss):
                pydicom.dcmwrite(os.path.join(d, f"IM{i:04d}.dcm"), ds, enforce_file_format=True)
        out[dis] = [s[0] for s in stations]
    return out
