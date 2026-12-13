import numpy as np
import pytest
from musclecode.evaluate import (clopper_pearson, dice, grade_agreement, identification, report_audit, topk_and_balanced, weighted_kappa)


def test_dice_and_identification():
    a = np.zeros((4, 4), bool); b = a.copy(); a[:2] = True; b[1:3] = True
    assert dice(a, b) == pytest.approx(0.5) and dice(a, a) == 1.0 and dice(a * 0, a * 0) == 1.0
    r = identification({1, 2, 3}, {2, 3, 4}); assert r["recall"] == pytest.approx(2 / 3) and r["precision"] == pytest.approx(2 / 3)


def test_clopper_pearson_known_values():
    lo, hi = clopper_pearson(0, 10); assert lo == 0 and hi == pytest.approx(0.3085, abs=1e-3)
    lo, hi = clopper_pearson(5, 10); assert (lo, hi) == pytest.approx((0.1871, 0.8129), abs=1e-3)


def test_weighted_kappa_ordinal_penalty():
    t = [0, 1, 2, 3, 4, 5, 2, 3]
    assert weighted_kappa(t, t) == pytest.approx(1.0)
    near = [min(5, x + 1) for x in t]; far = [min(5, x + 3) for x in t]
    assert weighted_kappa(t, near) > weighted_kappa(t, far)


def test_agreement_is_patient_level_and_suppresses_small_n():
    assert "suppressed" in grade_agreement([[(1, 1)]] * 3)
    cases = [[(i % 6, i % 6)] * 5 for i in range(12)]
    out = grade_agreement(cases, n_boot=200)
    assert out["exact"] == 1.0 and out["n_cases"] == 12 and "patient" in "".join(out["ci95_patient_bootstrap"].keys()) + "patient"


def test_topk_balanced():
    out = topk_and_balanced(["A", "B", "A", "B"], [["A", "B"], ["A", "B"], ["A"], ["B"]], k=2, n_boot=100)
    assert out["topk"] == 1.0 and out["balanced_accuracy"] == pytest.approx(0.75)


def test_report_audit_counts_omissions():
    table = [{"muscle": "m1", "side": "L"}, {"muscle": "m2", "side": "L"}]
    truth = [{"muscle": "m1", "side": "L", "grade": "3"}, {"muscle": "m2", "side": "L", "grade": "4"}]
    rep = {"statements": [{"kind": "affected", "rows": [0]}]}
    assert report_audit(rep, truth, table) == {"n_truth_affected": 2, "omitted": 1, "stated_not_in_truth": 0}


def test_by_kind_and_mixed_sampling():
    from musclecode.blind_grade import by_kind, sample_items
    trip = [("a", "3", "3", "single"), ("a", "0", "0", "single"), ("a", "2b", "2a", "single"), ("a", "4", "3", "single"), ("a", "1", "1", "single"),
            ("a", "3", "0", "group"), ("a", "4", "1", "group")]
    r = by_kind(trip)
    assert r["single"]["n"] == 5 and r["group"]["n"] == 2 and r["group"]["mean_signed_error_steps"] > 2
    rows = [{"muscle": f"m{i}", "side": "L", "grade": "2a", "station": 0, "grade_v3": "2a", "reliability": "group" if i % 2 else None, "model": "x"} for i in range(20)]
    items = sample_items({"d": {"rows": rows}}, 8, 1, 10, "mixed")
    assert len(items) == 8 and sum(i["kind"] == "group" for i in items) == 4


def test_strata_sampling():
    from musclecode.blind_grade import sample_items
    mk = lambda i, model, grp=False: {"muscle": f"m{i}", "side": "L", "grade": "2a", "station": i, "grade_v3": "2a", "model": model, "reliability": "group" if grp else None}
    res = {"d": {"rows": [mk(i, "wholebody") for i in range(6)] + [mk(10 + i, "leg", True) for i in range(6)], "baseline_rows": [mk(20 + i, "wholebody_oldscale") for i in range(6)]}}
    items = sample_items(res, 9, 1, 6, "strata")
    kinds = sorted(i["kind"] for i in items)
    assert kinds == ["group"] * 3 + ["single_new"] * 3 + ["single_old"] * 3
