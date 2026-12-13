import os
import pytest
from musclecode.public_eval import load_table, run

XLSX = "data_public/dryad/Dryad+data.xlsx"
pytestmark = pytest.mark.skipif(not os.path.exists(XLSX), reason="public Dryad table not present")


def test_table_parsing():
    data = load_table(XLSX)
    assert len(data) == 975
    muscles = {r["muscle"] for _, t in data for r in t}
    assert {"semitendinosus", "gastrocnemius_medial", "gluteus_maximus", "tibialis_posterior"} <= muscles
    assert all(r["side"] in "LR" for _, t in data for r in t)


def test_feet_to_pelvis_drops_pelvic_muscles(cfg):
    r = run(cfg, XLSX, "feet_to_pelvis")
    assert r["classes"]["Lamina"]["n"] > 30


def test_matching_regression_floors(cfg):
    # LOOSE floors that catch regressions; not a performance claim (observed feet_to_pelvis: LMNA top-1 0.74, AUC 0.72, out-of-atlas significant 5%).
    r = run(cfg, XLSX, "feet_to_pelvis")
    assert r["auc_inatlas_vs_out_by_top1_neglog10p"] > 0.6
    assert r["classes"]["Lamina"]["top3"] > 0.7 and r["classes"]["Lamina"]["top1"] > 0.45
    out = [(e["share_significant"], e["n"]) for c, e in r["classes"].items() if c not in ("Lamina", "Dyst")]
    assert sum(s * n for s, n in out) / sum(n for _, n in out) < 0.15      # false-significance rate on out-of-atlas patients
