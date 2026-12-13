"""Stage 1 adapter: turn ANY segmentation (MuscleMap output, organiser masks, hand ROIs) into {(muscle, side): bool mask}.

This module does not run a segmenter. MuscleMap lives in its own conda env (`musclemap`); its CLI writes NIfTI files,
which the closed-server rules forbid for case data, so the intended route is calling its Python API in-process and passing
the label array here. That route is NOT verified (see docs/BUILD-STATUS.md).

Label maps are integer arrays (z, y, x), 0-based voxel indices. `label_names` maps integer -> external label string;
the crosswalk (config/muscles.yaml) maps external label -> canonical muscle name(s).
"""
from __future__ import annotations
import numpy as np


def split_sides(label_name: str) -> tuple[str, str | None]:
    """'vastus_lateralis_left' / 'L_vastus_lateralis' / 'vastus lateralis R' -> (base name, 'L'|'R'|None)."""
    n = label_name.strip().lower().replace(" ", "_")
    for tok, side in (("_none", None), ("_left", "L"), ("_right", "R"), ("left_", "L"), ("right_", "R"), ("l_", "L"), ("r_", "R"), ("_l", "L"), ("_r", "R")):
        if n.startswith(tok) and tok.endswith("_"):
            return n[len(tok):], side
        if n.endswith(tok) and tok.startswith("_"):
            return n[: -len(tok)], side
    return n, None


def masks_from_labelmap(labelmap: np.ndarray, label_names: dict[int, str], cfg: dict, default_side: str | None = None) -> dict:
    """{(canonical muscle, side): mask}. Unknown external labels are skipped and listed under key ('__unmapped__', label)."""
    out: dict = {}
    cross = cfg["crosswalk"]
    canon = set(cfg["muscles"])
    for val, name in label_names.items():
        base, side = split_sides(name)
        side = side or default_side
        targets = cross.get(name) or cross.get(base) or ([base] if base in canon else None)
        if not targets or side is None:
            out[("__unmapped__", name)] = np.zeros(labelmap.shape, bool)
            continue
        for t in (targets if isinstance(targets, list) else [targets]):
            m = labelmap == val
            out[(t, side)] = out.get((t, side), np.zeros(labelmap.shape, bool)) | m
    return out


def names_from_musclemap_json(path) -> dict[int, str]:
    """MuscleMap model label table (JSON, public metadata) -> {label value: 'anatomy_side'} for masks_from_labelmap."""
    import json
    with open(path) as f:
        labels = json.load(f)["labels"]
    return {int(l["value"]): f"{l['anatomy'].strip().lower().replace(' ', '_')}_{l['side'].replace('no side', 'none').replace(' ', '_')}"
            for l in labels}
