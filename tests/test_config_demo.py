"""config_demo/ (blind held-out demo): same as config/ except the manual blocks keyed by folder name are empty and the
bone-count region fallback is on,
and --config must also switch the region / fat-check rules (series_regions.yaml), not only atlas + thresholds."""
import yaml
from pathlib import Path


def _yaml(p):
    return yaml.safe_load(open(p, encoding="utf-8"))


def test_config_demo_only_differs_in_manual_blocks():
    a, b = _yaml("config/series_regions.yaml"), _yaml("config_demo/series_regions.yaml")
    assert b["station_overrides"] == {} and b["fat_visual_check"] == {}
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} <= {"station_overrides", "fat_visual_check", "anatomy"}
    a["anatomy"].pop("bone_rule"); b["anatomy"].pop("bone_rule")
    assert a["anatomy"] == b["anatomy"]                              # only the bone-count fallback switch differs
    for f in Path("config").rglob("*"):
        if f.is_file() and f.name != "series_regions.yaml":
            assert (Path("config_demo") / f.relative_to("config")).read_bytes() == f.read_bytes(), f


def test_config_flag_switches_region_rules():
    from musclecode import casetree
    from musclecode.__main__ import main
    old = casetree.RULES_PATH
    try:
        main(["validate", "--config", "config_demo"])
        assert casetree.load_rules()["fat_visual_check"] == {}
        main(["validate", "--config", "config"])
        assert casetree.load_rules()["station_overrides"]
    finally:
        casetree.RULES_PATH = old


def test_demo_rules_close_the_ir_gate_on_the_replica(cfg, tmp_path):
    from musclecode import casetree
    from musclecode.synth_tree import make_replica
    make_replica(tmp_path / "casos", cfg)
    rules = casetree.load_rules("config_demo/series_regions.yaml")
    g = [x for x in casetree.scan_tree(tmp_path / "casos", rules) if x.disease == "dmd"][0]
    ir = [r for r in g.series if r.sequence == "stir_tirm"]
    assert ir
    for r in ir:
        ok, why = casetree.fat_grading_applicable(r, rules)
        assert not ok or "manual check" not in why
