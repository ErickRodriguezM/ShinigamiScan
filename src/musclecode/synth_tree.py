"""Synthetic replica of the organiser tree shape (<root>/<disease>/<series>/*.dcm; folder names, descriptions and slice counts are generic, not the real ones). PUBLIC/synthetic only: writes files,
so it is blocked in private mode by design. Used to test casetree on a layout identical to the real one without seeing it.
"""
from __future__ import annotations
import os
import numpy as np
import pydicom
from pydicom.uid import generate_uid

from .synth_dicom import make_case, make_datasets

# disease folder -> list of (series folder, region token placed in SeriesDescription, slices, which phantom part)
LAYOUT = {
    "col6":  [("SER_T1_A", "T1 TSE AX", 40, "thigh"), ("SER_T1_B", "T1 TSE AX", 48, "leg"), ("SER_T1_C", "T1 TSE AX", 40, "leg")],
    "dmd":   [("SER_IR_A", "AXIAL T1 TIRM thigh", 40, "leg"), ("SER_IR_B", "AXIAL T1 TIRM calf", 40, "leg")],
    "lama2": [("SER_T1_A", "T1 TSE", 40, "thigh"), ("SER_T1_B", "T1 TSE", 40, "leg")],
    "lmna":  [("SER_T1_A", "T1 TSE", 40, "thigh"), ("SER_T1_B", "T1 TSE", 48, "thigh"), ("SER_T1_C", "T1 TSE", 48, "leg")],
    "ryr1":  [("SER_T1_A", "T1 TSE", 48, "thigh"), ("SER_T1_B", "T1 TSE", 48, "leg")],
    "sepn1": [],
    "sma":   [("SER_T1_A", "T1 TSE", 40, "thigh"), ("SER_T1_B", "T1 TSE", 40, "leg")],
    "tk2":   [("SER_T1_thigh", "T1 TSE thigh", 40, "thigh"), ("SER_T1_calf", "T1 TSE calf", 40, "leg"),
              ("SER_T1_calf-2", "T1 TSE calf", 40, "leg"), ("SER_T1_thorax", "T1 TSE thorax", 40, "leg")],
    "tpm3":  [("SER_T1_A", "T1 TSE", 48, "thigh")],
    "ttn":   [("SER_T1_A", "T1 TSE", 48, "thigh")],
}
DISEASE_ATLAS = {"col6": "COL6", "dmd": "DMD", "lama2": "LAMA2", "lmna": "LMNA", "ryr1": "RYR1", "sma": "SMA", "tk2": "TK2", "tpm3": "TPM3", "ttn": "TTN"}


def make_replica(root, cfg, seed: int = 0, dz: float = 8.0) -> dict:
    """Write the tree under root (one synthetic patient per disease folder, stations stacked along z, shared study/frame UIDs)."""
    summary = {}
    for k, (dis, series) in enumerate(LAYOUT.items()):
        os.makedirs(os.path.join(root, dis), exist_ok=True)
        if not series:
            continue
        case = make_case(cfg, DISEASE_ATLAS[dis], seed=seed + k, noise=0.0, n_thigh=24, n_leg=24, dz=dz)
        study_uid, frame_uid = generate_uid(), generate_uid()
        pid = f"SYNTH{k:04d}"
        z0 = 0.0
        for name, desc, n, part in series:
            lo = 0 if part == "thigh" else 24
            vol = case.volume[lo:lo + min(n, 24)]
            reps = int(np.ceil(n / vol.shape[0]))
            vol = np.concatenate([vol] * reps)[:n]                 # pad to the layout slice count (synthetic repetition)
            dss = make_datasets(vol, case.spacing, patient_id=pid)
            sid = generate_uid()
            for i, ds in enumerate(dss):
                ds.SeriesDescription, ds.StudyInstanceUID, ds.FrameOfReferenceUID, ds.SeriesInstanceUID = desc, study_uid, frame_uid, sid
                ds.ImagePositionPatient = [0.0, 0.0, z0 + i * dz]
            z0 += n * dz + 30.0                                     # 30 mm gap between stations
            d = os.path.join(root, dis, name); os.makedirs(d, exist_ok=True)
            for i, ds in enumerate(dss):
                pydicom.dcmwrite(os.path.join(d, f"IM{i:04d}.dcm"), ds, enforce_file_format=True)
        summary[dis] = [s[0] for s in series]
    return summary
