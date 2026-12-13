import numpy as np
from musclecode import casetree
from musclecode.synth_tree import make_replica, LAYOUT


def test_replica_roundtrip(cfg, tmp_path):
    root = tmp_path / "casos"
    make_replica(root, cfg)
    rules = casetree.load_rules()
    groups = casetree.scan_tree(root, rules)
    s = casetree.summarise(groups)
    assert set(s) == {d for d, v in LAYOUT.items() if v}                      # sepn1 empty -> absent
    assert all(e["patients"] == 1 for e in s.values())
    n = {d: [x["slices"] for x in e["series"]] for d, e in s.items()}
    assert n["tk2"] == [40, 40, 40, 40] and n["col6"] == [40, 48, 40]
    assert all(x["axial"] for e in s.values() for e in [e] for x in e["series"])
    regions = {x["folder"]: x["region"] for x in s["tk2"]["series"]}
    assert regions["SER_T1_thigh"] == "thigh" and regions["SER_T1_thorax"] == "trunk"
    assert {x["region"] for x in s["dmd"]["series"]} == {"thigh", "leg"}      # region words in SeriesDescription
    assert "z_mm" not in s["tk2"]["series"][0]                                # per-patient numbers off by default


def test_unknown_region_falls_back_to_z_order(cfg, tmp_path):
    root = tmp_path / "casos"
    make_replica(root, cfg)
    g = [g for g in casetree.scan_tree(root) if g.disease == "col6"][0]
    st = casetree.order_stations(g.series)
    assert [r.region for r in st] == ["station_1", "station_2", "station_3"]
    cov = casetree.coverage(g.series)
    assert cov["same_frame"] and all(x > 0 for x in cov["gaps_mm"])


def test_stitch_and_load(cfg, tmp_path):
    root = tmp_path / "casos"
    make_replica(root, cfg)
    g = [g for g in casetree.scan_tree(root) if g.disease == "col6"][0]
    st = casetree.order_stations(g.series)
    studies = [casetree.load_series(r, check_pixels=False) for r in st]
    big = casetree.stitch(studies, st)
    assert big.volume.shape[0] == 40 + 48 + 40
    assert big.volume.dtype == np.float32


def test_fat_suppression_gate():
    from pydicom.dataset import Dataset
    from musclecode.casetree import fat_suppression, fat_grading_applicable, SeriesRef, load_rules
    rules = load_rules()
    ds = Dataset(); ds.InversionTime = 150.0
    assert fat_suppression(ds, "stir_tirm", rules)["verdict"] == "suppressed"
    ds.InversionTime = 450.0
    assert fat_suppression(ds, "t1", rules)["verdict"] == "not_suppressed"
    assert fat_suppression(Dataset(), "stir_tirm", rules)["verdict"] == "likely_suppressed"
    assert fat_suppression(Dataset(), "t1", rules)["verdict"] == "not_suppressed"
    ref = SeriesRef("dmd", "SER_IR_A", [], "k", "f", 40, (0, 1), "legs", "stir_tirm", True, (1, 1), {"verdict": "likely_suppressed"})
    ok, why = fat_grading_applicable(ref)
    assert not ok and "unable to assess" in why


def test_tirm_text_not_read_as_plain_t1(cfg, tmp_path):
    from musclecode import casetree
    from musclecode.synth_tree import make_replica
    make_replica(tmp_path / "casos", cfg)
    s = casetree.summarise(casetree.scan_tree(tmp_path / "casos"))
    assert {x["sequence"] for x in s["dmd"]["series"]} == {"stir_tirm"}
    assert {x["sequence"] for x in s["tk2"]["series"]} == {"t1"}


def _st(zmin, zmax, nc, area):
    return {"z_min": zmin, "z_max": zmax, "n_components": nc, "limb_area_cm2": area}


def test_assign_regions_rules():
    from musclecode.casetree import assign_regions, load_rules
    cfg = load_rules()["anatomy"]
    r = assign_regions([_st(0, 300, 2, 40), _st(400, 700, 2, 90), _st(800, 1100, 1, 600)], cfg)
    assert [x["region"] for x in r] == ["trunk", "thigh", "leg"] and r[1]["confidence"] == "consistent"
    r = assign_regions([_st(0, 300, 2, 40), _st(310, 600, 2, 42)], cfg)             # contiguous, same area -> one block
    assert {x["region"] for x in r} == {"limb_unresolved"}
    r = assign_regions([_st(0, 300, 2, 40), _st(400, 700, 2, 95)], cfg)             # cranial larger -> thigh over leg
    assert [x["region"] for x in r] == ["thigh", "leg"]
    r = assign_regions([_st(0, 300, 2, 95), _st(400, 700, 2, 40)], cfg)             # cranial SMALLER than caudal -> reject
    assert all(x["region"] == "limb_unresolved" for x in r)


def test_resolve_regions_on_phantom(cfg, tmp_path):
    from musclecode import casetree
    from musclecode.synth_tree import make_replica
    make_replica(tmp_path / "casos", cfg)
    g = [g for g in casetree.scan_tree(tmp_path / "casos") if g.disease == "lmna"][0]
    out = casetree.resolve_regions(g)
    # phantom limbs have equal area in every station, so contiguous stations merge into one unresolved block
    assert all(r.region in ("limb_unresolved", "thigh", "leg") for r in out) and all("confidence" in r.features for r in out)


def test_topk_check_exact():
    from musclecode.evaluate import topk_check
    r = topk_check(["A", "B", "C"], [["A", "X"], ["Y", "B"], ["Q", "R"]], n_classes=10, k=2)
    assert r["hits"] == 2 and r["n"] == 3 and abs(r["chance"] - 0.2) < 1e-12 and 0 < r["p_one_sided_vs_chance"] < 1


def test_zero_inversion_time_is_placeholder():
    from pydicom.dataset import Dataset
    from musclecode.casetree import fat_suppression, load_rules
    ds = Dataset(); ds.InversionTime = 0.0
    r = fat_suppression(ds, "stir_tirm", load_rules())
    assert r["verdict"] == "likely_suppressed" and r["ti_ms"] is None


def test_fat_signal_on_phantom_is_bright(cfg, tmp_path):
    from musclecode import casetree
    from musclecode.synth_tree import make_replica
    make_replica(tmp_path / "casos", cfg)
    g = [g for g in casetree.scan_tree(tmp_path / "casos") if g.disease == "ryr1"][0]
    casetree.resolve_regions(g)
    assert all(r.features["fat_signal"] == "fat_bright" for r in g.series)           # phantom skin ring is fat-intensity


def test_auto_scale_only_enlarges_small_limbs(cfg):
    from musclecode.mm_inmemory import auto_scale, limb_diameter_mm
    from musclecode.synth_dicom import make_case
    from musclecode.casetree import load_rules
    c = make_case(cfg, "TTN", seed=1, noise=0.0)
    rules = load_rules()
    d = limb_diameter_mm(c.volume, c.spacing)
    assert 120 < d < 190                                                 # phantom limb about 156 mm
    assert auto_scale(c.volume, c.spacing, "thigh", rules)[0] == 1.0      # adult-sized: untouched
    s, _ = auto_scale(c.volume, (8.0, 0.4, 0.4), "thigh", rules)          # declared at 40% size: enlarged, within the cap
    assert 1.5 < s <= rules["segmentation_scale"]["max_scale"]
