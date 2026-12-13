import numpy as np
from musclecode.grading import build_table
from musclecode.segmentation import masks_from_labelmap, names_from_musclemap_json

JSON = "config/musclemap_wholebody_v1.4_labels.json"


def test_crosswalk_covers_every_canonical_muscle_both_sides(cfg):
    names = names_from_musclemap_json(JSON)
    lm = np.zeros((1, 1, len(names)), int); lm[0, 0] = list(names)
    masks = masks_from_labelmap(lm, names, cfg)
    got = {k for k in masks if k[0] != "__unmapped__"}
    want = {(m, s) for m, meta in cfg["muscles"].items() if not meta.get("group") for s in ("L", "R")}     # group muscles come from the leg model only
    assert got == want, sorted(want ^ got)
    assert any(k[0] == "__unmapped__" for k in masks)            # neck, arm, bones ... are reported, not silently dropped


def test_musclemap_labelmap_roundtrip_matches_phantom_table(cfg, ttn_case):
    names = names_from_musclemap_json(JSON)
    inv = {}
    for val, n in names.items():
        for (m, s), _ in [((cfg["crosswalk"].get(n.rsplit("_", 1)[0]), n.rsplit("_", 1)[1][0].upper()), None)]:
            if m and n.endswith(("_left", "_right")):
                inv[(m, s)] = val
    lm = np.zeros(ttn_case.volume.shape, np.int32)
    for key, mask in ttn_case.labels.items():
        lm[mask] = inv[key]
    masks = masks_from_labelmap(lm, names, cfg)
    a = build_table(ttn_case.volume, ttn_case.labels, ttn_case.spacing, cfg)
    b = build_table(ttn_case.volume, {k: v for k, v in masks.items() if k in ttn_case.labels}, ttn_case.spacing, cfg)
    assert [(r["muscle"], r["side"], r["grade"]) for r in a] == [(r["muscle"], r["side"], r["grade"]) for r in b]
