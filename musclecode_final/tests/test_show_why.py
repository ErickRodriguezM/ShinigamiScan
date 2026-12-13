import numpy as np
from musclecode.case_report import build_case_report, render_case_report
from musclecode.show_why import WhyView, render


def _fake(cfg):
    names = {1: "vastus lateralis_left", 2: "soleus_right", 3: "sartorius_left"}
    lm = np.zeros((4, 20, 20), np.int16); lm[:, 2:8, 2:8] = 1; lm[:, 10:16, 2:8] = 2; lm[:, 2:8, 12:18] = 3
    rows = []
    for m in cfg["muscles"]:
        for sd in ("L", "R"):
            rows.append({"case": "x", "muscle": m, "side": sd, "grade": None, "fat_fraction": None, "volume_ml": 0.0, "n_slices": 0,
                         "qc": "not present in this station (0 voxels)", "atrophy_flag": False, "station": 0, "grade_v3": None})
    for r in rows:
        if (r["muscle"], r["side"]) == ("vastus_lateralis", "L"):
            r.update(grade="3", grade_v3="2b", fat_fraction=0.5, volume_ml=40.0, n_slices=4, qc="ok")
        if (r["muscle"], r["side"]) == ("soleus", "R"):
            r.update(grade="0", grade_v3="0", fat_fraction=0.01, volume_ml=60.0, n_slices=4, qc="ok")
    res = {"disease": "x", "rows": rows, "stations": [{"folder": "f", "region": "thigh", "used": True, "fat_gate": True}],
           "ranked": [{"disease": "RYR1", "p": 0.2, "q": 0.5, "n": 2, "score": 1.0, "supports": ["soleus"], "contradicts": ["vastus_lateralis"],
                       "significant": False, "rules": []}]}
    store = {("x", 0): {"volume": np.random.default_rng(0).random(lm.shape).astype(np.float32) + 1, "labelmap": lm, "names": names, "spacing": (6, 1, 1)}}
    return res, store


def test_overlay_colours_and_describe(cfg):
    res, store = _fake(cfg)
    v = WhyView(res, store, cfg)
    assert v.overlay("grade").shape == (20, 20, 4) and v.overlay(0).shape == (20, 20, 4)
    assert v.colour(("soleus", "R"), 0) == (0.1, 0.75, 0.2) and v.colour(("vastus_lateralis", "L"), 0) == (0.9, 0.1, 0.1)
    assert v.colour(("sartorius", "L"), 0) == (0.35, 0.35, 0.35)                      # not graded: unable to assess
    txt = v.describe(4, 4)
    assert "vastus lateralis (L)" in txt and "severe" in txt and "contradicts" in txt and "atlas" in txt
    assert "no muscle" in v.describe(19, 19)


def test_render_figure(cfg):
    import matplotlib; matplotlib.use("Agg")
    res, store = _fake(cfg)
    v = WhyView(res, store, cfg)
    fig = render(v)
    assert len(fig.axes) == 2 and "RYR1" in v.table_text()


def test_case_report_traceable_and_bands(cfg):
    res, _ = _fake(cfg)
    rep = build_case_report(res, cfg)
    txt = render_case_report(rep, cfg)
    assert "severe [3]" in txt and "RYR1" in txt and "not present in this station" in txt
    assert rep["audit"]["unsupported"] == []
    assert "Limitations" in txt and "not a diagnosis" in txt


def test_opens_on_the_station_that_has_graded_muscle(cfg):
    res, store = _fake(cfg)
    empty = {"volume": np.ones((4, 20, 20), np.float32), "labelmap": np.zeros((4, 20, 20), np.int16), "names": store[("x", 0)]["names"], "spacing": (6, 1, 1)}
    store2 = {("x", 0): empty, ("x", 1): store[("x", 0)]}                  # station 0 empty, station 1 has the muscles
    for r in res["rows"]:
        r["station"] = 1
    v = WhyView(res, store2, cfg)
    assert v.st == 1 and "graded: 2" in v.status()


def test_report_lists_not_assessed_and_pdff_line(cfg):
    res, _ = _fake(cfg)
    rep = build_case_report(res, cfg)
    txt = render_case_report(rep, cfg)
    assert "## Not assessed" in txt and "not present in this station" in txt
    assert "proton-density fat fraction (PDFF)" in txt.split("## Limitations")[1]
    assert rep["audit"]["unsupported"] == []
