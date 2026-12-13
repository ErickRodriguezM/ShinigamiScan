"""Synthetic per-muscle tables (no real data). Used for dev, tests and public slides."""
import random
from .config import GRADES, atlas_cells


def synth_table(cfg, disease, band=None, seed=0, noise=0.1, age_years=None):
    rnd = random.Random(seed)
    cells = atlas_cells(cfg["atlas"][disease], age_years=age_years, band=band)
    rows = []
    for m in cfg["muscles"]:
        for side in ("L", "R"):
            if m in cells:
                aff = cells[m]["value"] == 1
                if rnd.random() < noise:
                    aff = not aff
                g = rnd.choice(["2b", "3", "4"]) if aff else rnd.choice(["0", "1"])
            else:
                g = rnd.choice(GRADES + [None])
            rows.append({"muscle": m, "side": side, "grade": g})
    return rows
