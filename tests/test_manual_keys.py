"""Manual config entries (station_overrides, fat_visual_check) keyed by hashed SeriesInstanceUID instead of the folder name."""
from musclecode import casetree
from musclecode.synth_tree import make_replica


def test_series_key_wins_and_does_not_leak_to_same_named_folders(cfg, tmp_path):
    make_replica(tmp_path / "a", cfg, seed=0)
    make_replica(tmp_path / "b", cfg, seed=0)                     # same folder names, new UIDs (like a blind case reusing names)
    rules = casetree.load_rules("config_demo/series_regions.yaml")
    ga = [g for g in casetree.scan_tree(tmp_path / "a", rules) if g.disease == "dmd"][0]
    gb = [g for g in casetree.scan_tree(tmp_path / "b", rules) if g.disease == "dmd"][0]
    ra, rb = ga.series[0], gb.series[0]
    assert ra.series_key.startswith("uid:") and ra.series_key != rb.series_key and ra.folder == rb.folder
    rules["fat_visual_check"] = {ra.series_key: "bright"}
    assert casetree.fat_grading_applicable(ra, rules)[0]
    assert not casetree.fat_grading_applicable(rb, rules)[0]       # folder name alone no longer carries the manual check
    rules["station_overrides"] = {ra.series_key: "leg", f"{ra.disease}/{ra.folder}": "thigh"}
    casetree.resolve_regions(ga, rules)
    assert ra.region == "leg"                                       # hashed-UID key beats the folder key
    casetree.resolve_regions(gb, rules)
    assert rb.region == "thigh"                                     # old folder keys still work


def test_manual_keys_cli_prints_uid_keys(cfg, tmp_path, capsys):
    from musclecode.__main__ import main
    make_replica(tmp_path / "r", cfg)
    old = casetree.RULES_PATH
    try:
        main(["manual-keys", str(tmp_path / "r"), "--config", "config"])
    finally:
        casetree.RULES_PATH = old
    out = capsys.readouterr().out
    assert "station_overrides:" in out and '"uid:' in out
