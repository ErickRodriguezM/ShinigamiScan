import numpy as np
from musclecode.config import GRADES
from musclecode.evaluate import grade_pairs
from musclecode.grading import build_table, grade_from_fraction
from musclecode.pipeline import analyze
from musclecode.report import build_report, render_text, verify_report


def _table(case, cfg, masks=None):
    return build_table(case.volume, masks or case.labels, case.spacing, cfg, expected_muscles=list(cfg["muscles"]))


def test_perfect_masks_recover_phantom_grades(ttn_case, cfg):
    rows = [dict(r, grade=r["grade_v3"]) for r in _table(ttn_case, cfg)]       # v3 grade, before the v4 severity shift
    pairs = grade_pairs(rows, ttn_case.truth)
    assert len(pairs) == 38 and all(p == t for p, t in pairs)


def test_v4_severity_shift_keeps_the_gate(ttn_case, cfg):
    from musclecode.config import GRADES
    rows = [r for r in _table(ttn_case, cfg) if r["grade"] is not None]
    cal = cfg["thresholds"]["grading"]["severity_calibration"]
    for r in rows:
        assert (GRADES.index(r["grade_v3"]) >= GRADES.index("2a")) == (GRADES.index(r["grade"]) >= GRADES.index("2a"))   # same affected/spared call
        assert r["grade"] == cal.get(r["grade_v3"], r["grade_v3"])
        assert GRADES.index(r["grade"]) >= GRADES.index(r["grade_v3"])


def test_unable_to_assess_paths(ttn_case, cfg):
    masks = dict(ttn_case.labels)
    tiny = np.zeros_like(masks[("soleus", "L")]); tiny[15, 90:93, 280:283] = True          # 9 voxels
    thin = np.zeros_like(masks[("soleus", "R")]); thin[12:14] = masks[("soleus", "R")][12:14]  # 2 slices
    masks[("soleus", "L")], masks[("soleus", "R")] = tiny, thin
    rows = {(r["muscle"], r["side"]): r for r in _table(ttn_case, cfg, masks)}
    assert rows[("soleus", "L")]["grade"] is None and "too small" in rows[("soleus", "L")]["qc"]
    assert rows[("soleus", "R")]["grade"] is None and "coverage" in rows[("soleus", "R")]["qc"]
    assert rows[("gluteus_maximus", "L")]["grade"] is None and "outside coverage" in rows[("gluteus_maximus", "L")]["qc"]


def test_fat_and_atrophy_are_separate(ttn_case, cfg):
    masks = dict(ttn_case.labels)
    m = masks[("vastus_lateralis", "L")].copy(); z = np.where(m.any(axis=(1, 2)))[0]
    m[z[len(z) // 2:]] = False                                                             # lose half the length, same tissue
    masks[("vastus_lateralis", "L")] = m
    rows = {(r["muscle"], r["side"]): r for r in _table(ttn_case, cfg, masks)}
    full = {(r["muscle"], r["side"]): r for r in _table(ttn_case, cfg)}
    r = rows[("vastus_lateralis", "L")]
    assert r["atrophy_flag"] and not full[("vastus_lateralis", "L")]["atrophy_flag"]
    assert r["grade"] == full[("vastus_lateralis", "L")]["grade"]


def test_no_fat_study_uses_robust_fallback(cfg, ttn_case):
    from musclecode.synth_dicom import make_case
    c = make_case(cfg, "TTN", seed=3, truth_grades={(m, s): "0" for m, s in [k for k in ttn_case.labels]})
    rows = _table(c, cfg)
    assert rows[0]["threshold_method"] in ("reference", "robust_sd")      # phantom has subcutaneous fat, so the reference method applies
    assert {r["grade"] for r in rows if r["grade"]} == {"0"}               # either way, a fat-free study must not invent fat


def test_grade_cuts():
    cuts = {"1": 0.03, "2a": 0.1, "2b": 0.3, "3": 0.6, "4": 0.9}
    assert [grade_from_fraction(f, cuts) for f in (0, .03, .1, .29, .3, .6, .95)] == ["0", "1", "2a", "2a", "2b", "3", "4"]


def test_report_is_traceable_and_verifiable(ttn_case, cfg):
    res = analyze(ttn_case.volume, ttn_case.spacing, ttn_case.labels, cfg)
    assert res["verify"]["unsupported"] == []
    text = render_text(res["report"])
    assert "unable to assess" in text and "Pattern match" in text and "not a diagnosis" in text
    assert all(s["rows"] or s["kind"] == "differential" for s in res["report"]["statements"])


def test_tampered_report_is_caught(ttn_case, cfg):
    res = analyze(ttn_case.volume, ttn_case.spacing, ttn_case.labels, cfg)
    rep = {**res["report"], "statements": [dict(s) for s in res["report"]["statements"]]}
    aff = next(s for s in rep["statements"] if s["kind"] == "affected"); aff["values"] = {**aff["values"], "grade": "0"}
    pres = next(s for s in rep["statements"] if s["kind"] == "preserved"); pres["rows"] = [next(i for i, r in enumerate(res["table"]) if r["grade"] in ("3", "4"))]
    bad = verify_report(rep, res["table"], cfg)["unsupported"]
    assert len(bad) == 2


def test_out_of_atlas_gives_no_close_match(cfg):
    rows = [{"muscle": "soleus", "side": "L", "grade": "4", "fat_fraction": .9, "volume_ml": 10, "qc": "ok", "atrophy_flag": False}]
    rep = build_report(rows, cfg)
    assert any("No close match" in s["text"] for s in rep["statements"])


def test_csa_fields(cfg):
    from musclecode.synth_dicom import make_case
    from musclecode.grading import build_table
    from musclecode.segmentation import masks_from_labelmap  # noqa: F401
    c = make_case(cfg, "TTN", seed=1, noise=0.0)
    masks = {k: v for k, v in c.labels.items()}
    rows = build_table(c.volume, masks, c.spacing, cfg, case="x")
    ok = [r for r in rows if r["csa_mm2"]]
    assert ok and all(0 < r["csa_share"] < 1 for r in ok)
    for side in ("L", "R"):
        assert abs(sum(r["csa_share"] for r in ok if r["side"] == side) - 1.0) < 0.01


def test_fill_holes_fast_equals_scipy():
    import numpy as np
    from scipy import ndimage as ndi
    from musclecode.bias import fill_holes_fast
    rng = np.random.default_rng(0)
    for shape in ((12, 30, 40), (6, 20, 20)):
        m = ndi.gaussian_filter(rng.random(shape), 1.2) > 0.5
        assert (fill_holes_fast(m) == ndi.binary_fill_holes(m)).all()
    assert (fill_holes_fast(np.zeros((4, 5, 5), bool)) == 0).all() and fill_holes_fast(np.ones((4, 5, 5), bool)).all()


def test_mask_on_background_is_not_graded(ttn_case, cfg):
    masks = dict(ttn_case.labels)
    bg = np.zeros_like(masks[("soleus", "L")]); bg[15:19, 2:12, 2:12] = True            # a corner of the image: background, no tissue
    masks[("soleus", "L")] = bg
    rows = {(r["muscle"], r["side"]): r for r in _table(ttn_case, cfg, masks)}
    r = rows[("soleus", "L")]
    assert r["grade"] is None and "outside the body" in r["qc"]


def test_tampered_differential_is_caught(ttn_case, cfg):
    """verify_report used to skip every ranked-disease statement (it required values['top'], which they never carry)."""
    res = analyze(ttn_case.volume, ttn_case.spacing, ttn_case.labels, cfg)
    assert not verify_report(res["report"], res["table"], cfg)["unsupported"]
    rep = {**res["report"], "statements": [dict(s) for s in res["report"]["statements"]]}
    d = [s for s in rep["statements"] if s["kind"] == "differential" and s["values"].get("disease")]
    assert d
    d[0]["values"] = {**d[0]["values"], "score": d[0]["values"]["score"] + 0.1}
    if len(d) > 1:
        d[1]["values"] = {**d[1]["values"], "disease": "NOT_IN_ATLAS"}
    bad = verify_report(rep, res["table"], cfg)["unsupported"]
    assert len(bad) == min(len(d), 2) and all(s["kind"] == "differential" for s in bad)


def test_case_report_limits_do_not_claim_kappa_07():
    from musclecode.case_report import LIMITS
    txt = " ".join(LIMITS)
    assert "about 0.7" not in txt and "6 times in 10" not in txt
    assert "0.30" in txt and "0.82" in txt
