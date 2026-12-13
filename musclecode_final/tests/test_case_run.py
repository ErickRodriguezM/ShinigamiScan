import pytest
pytest.importorskip("torch"); pytest.importorskip("monai")      # needs the musclemap env


def test_run_case_on_replica(cfg, tmp_path):
    from musclecode import casetree
    from musclecode.case_run import run_case
    from musclecode.synth_tree import make_replica
    make_replica(tmp_path / "casos", cfg)
    g = [g for g in casetree.scan_tree(tmp_path / "casos") if g.disease == "ryr1"][0]
    res = run_case(g, cfg)
    assert res["rows"] and res["ranked"] and any(s["used"] for s in res["stations"])
    assert all("volume" not in r for r in res["rows"])                 # tables only, no image data


def test_series_orientation_is_used(cfg):
    import numpy as np
    from musclecode.dicom_io import Study
    from musclecode.mm_inmemory import segment_array
    from musclecode.synth_dicom import make_case
    c = make_case(cfg, "TTN", seed=1, noise=0.0)
    dz, dy, dx = c.spacing
    base = segment_array(c.volume, c.spacing)
    vt = np.ascontiguousarray(c.volume.transpose(0, 2, 1))                # rows and columns swapped
    st = Study(vt, (dz, dx, dy), "u", vt.shape[0], iop=(0.0, 1.0, 0.0, 1.0, 0.0, 0.0), ipp0=(0.0, 0.0, 0.0))
    out = segment_array(vt, (dz, dx, dy), affine=st.ras_affine)
    assert (out == base.transpose(0, 2, 1)).mean() > 0.99


def test_union_mode_drops_double_counted_group_rows(cfg, tmp_path):
    from musclecode import casetree
    from musclecode.case_run import run_case
    from musclecode.synth_tree import make_replica
    make_replica(tmp_path / "casos", cfg)
    g = [g for g in casetree.scan_tree(tmp_path / "casos") if g.disease == "tk2"][0]
    res = run_case(g, cfg, region="union")
    rows = {(r["muscle"], r["side"]): r for r in res["rows"]}
    for grp, members in cfg["groups"].items():
        for side in ("L", "R"):
            if any((rows.get((m, side)) or {}).get("grade") is not None for m in members):
                assert (grp, side) not in rows


def test_folder_names_do_not_change_the_ranking(cfg, tmp_path):
    """Same synthetic cases under their original disease-folder names and under anonymous names: grades and ranking must be identical.
    (Manual overrides keyed by folder name are cleared in both runs: those are the one documented place where a folder name can matter.)"""
    import shutil
    from musclecode import casetree
    from musclecode.case_run import run_case
    from musclecode.synth_tree import make_replica
    a, b = tmp_path / "a", tmp_path / "b"
    make_replica(a, cfg)
    shutil.copytree(a, b)
    keep = ["tk2", "ryr1", "lmna"]
    for i, d in enumerate(keep):
        (b / d).rename(b / f"anon{i}")
    rules = casetree.load_rules(); rules["station_overrides"] = {}; rules["fat_visual_check"] = {}
    for i, d in enumerate(keep):
        ga = [g for g in casetree.scan_tree(a, rules) if g.disease == d][0]
        gb = [g for g in casetree.scan_tree(b, rules) if g.disease == f"anon{i}"][0]
        ra, rb = run_case(ga, cfg, rules=rules), run_case(gb, cfg, rules=rules)
        ka = sorted((r["muscle"], r["side"], r["grade"]) for r in ra["rows"]); kb = sorted((r["muscle"], r["side"], r["grade"]) for r in rb["rows"])
        assert ka == kb
        assert [(x.get("disease"), round(x.get("p", 0), 12)) for x in ra["ranked"]] == [(x.get("disease"), round(x.get("p", 0), 12)) for x in rb["ranked"]]


def test_inversion_recovery_series_is_unable_to_assess_unless_manually_cleared(cfg, tmp_path):
    from musclecode import casetree
    from musclecode.case_report import build_case_report, render_case_report
    from musclecode.case_run import run_case
    from musclecode.synth_tree import make_replica
    make_replica(tmp_path / "casos", cfg)
    g = lambda: [x for x in casetree.scan_tree(tmp_path / "casos") if x.disease == "dmd"][0]
    rules = casetree.load_rules(); rules["fat_visual_check"] = {}
    res = run_case(g(), cfg, rules=rules)                                    # no manual check: gate closed
    assert all(r["grade"] is None for r in res["rows"]) and any("fat grading not valid" in r["qc"] for r in res["rows"])
    assert "fat grading" in render_case_report(build_case_report(res, cfg), cfg) and "unable to assess" in render_case_report(build_case_report(res, cfg), cfg)
    rules["fat_visual_check"] = {"dmd/SER_IR_A": "bright", "dmd/SER_IR_B": "bright"}
    res2 = run_case(g(), cfg, rules=rules)                                   # manual on-screen check: graded, and the report says why
    assert any(r["grade"] is not None for r in res2["rows"])
    assert "manual check" in render_case_report(build_case_report(res2, cfg), cfg)
