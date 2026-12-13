"""Evaluation: the measures named by the organisers + the project's statistics rules. Emits AGGREGATES ONLY.

* % muscles correctly identified (set recall/precision/F1 of segmented muscle-sides vs truth), Dice per muscle
* agreement with expert grades: exact, within one step, quadratic-weighted kappa, Spearman (grades are ORDINAL: 0,1,2a,2b,3,4)
* report audit: omitted findings (truth-affected muscles not stated as affected) and unsupported statements
* differential: top-k hit rate, balanced accuracy and macro-F1 over diseases
Intervals: Clopper-Pearson for proportions, patient-level percentile bootstrap (resample CASES, never muscles) for the rest.
`aggregate_only` suppresses any cell with fewer than `min_n` cases so a per-patient number cannot leave the machine.
"""
from __future__ import annotations
import numpy as np
from scipy import stats

from .config import GRADES


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k == 0 else stats.beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


def dice(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2 * (a & b).sum() / s)


def identification(pred_keys: set, truth_keys: set) -> dict:
    tp = len(pred_keys & truth_keys)
    prec = tp / len(pred_keys) if pred_keys else float("nan")
    rec = tp / len(truth_keys) if truth_keys else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
    return {"tp": tp, "n_pred": len(pred_keys), "n_truth": len(truth_keys), "precision": prec, "recall": rec, "f1": f1}


def _ord(g):
    return GRADES.index(g)


def weighted_kappa(a: list[int], b: list[int], k: int = len(GRADES)) -> float:
    """Quadratic-weighted Cohen kappa for ordinal codes 0..k-1."""
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0:
        return float("nan")
    O = np.zeros((k, k))
    for i, j in zip(a, b):
        O[i, j] += 1
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / (k - 1) ** 2
    den = (W * E).sum()
    return float(1 - (W * O).sum() / den) if den > 0 else float("nan")


def grade_pairs(pred_rows: list[dict], truth_rows: list[dict]) -> list[tuple[int, int]]:
    """(pred, truth) ordinal codes over muscle-sides where BOTH have a grade. Rows keyed by (muscle, side)."""
    t = {(r["muscle"], r["side"]): r["grade"] for r in truth_rows if r["grade"] is not None}
    return [(_ord(r["grade"]), _ord(t[(r["muscle"], r["side"])])) for r in pred_rows
            if r["grade"] is not None and (r["muscle"], r["side"]) in t]


def _stats(pairs):
    p = np.array([x[0] for x in pairs]); t = np.array([x[1] for x in pairs])
    return {"exact": float((p == t).mean()), "within1": float((np.abs(p - t) <= 1).mean()),
            "kappa_w": weighted_kappa(list(p), list(t)),
            "spearman": float(stats.spearmanr(p, t)[0]) if len(set(p)) > 1 and len(set(t)) > 1 else float("nan")}


def grade_agreement(per_case_pairs: list[list[tuple[int, int]]], n_boot: int = 2000, seed: int = 0, min_n: int = 5) -> dict:
    """Pooled agreement with a PATIENT-LEVEL bootstrap CI. per_case_pairs: one list of (pred, truth) per case."""
    ncase = len(per_case_pairs)
    if ncase < min_n:
        return {"n_cases": ncase, "suppressed": f"fewer than {min_n} cases"}
    pooled = [p for c in per_case_pairs for p in c]
    point = _stats(pooled)
    rng = np.random.default_rng(seed)
    boots = {k: [] for k in point}
    for _ in range(n_boot):
        idx = rng.integers(0, ncase, ncase)
        s = _stats([p for i in idx for p in per_case_pairs[i]])
        for k, v in s.items():
            boots[k].append(v)
    ci = {k: tuple(np.nanpercentile(v, [2.5, 97.5]).round(4)) for k, v in boots.items()}
    k_ex = int(round(point["exact"] * len(pooled)))
    return {"n_cases": ncase, "n_muscle_sides": len(pooled), **{k: round(v, 4) for k, v in point.items()},
            "ci95_patient_bootstrap": ci, "exact_clopper_pearson_naive": clopper_pearson(k_ex, len(pooled)),
            "note": "Clopper-Pearson treats muscle-sides as independent (optimistic); use the patient bootstrap interval."}


def report_audit(report: dict, truth_rows: list[dict], table: list[dict], affected_min: str = "2a") -> dict:
    """Omitted = truth-affected muscle-sides the report does not state as affected; unsupported = statements not backed by the table."""
    thr = _ord(affected_min)
    truth_aff = {(r["muscle"], r["side"]) for r in truth_rows if r["grade"] is not None and _ord(r["grade"]) >= thr}
    stated = {(table[i]["muscle"], table[i]["side"]) for s in report["statements"] if s["kind"] == "affected" for i in s["rows"]}
    return {"n_truth_affected": len(truth_aff), "omitted": len(truth_aff - stated), "stated_not_in_truth": len(stated - truth_aff)}


def topk_and_balanced(true_labels: list[str], ranked: list[list[str]], k: int = 3, n_boot: int = 2000, seed: int = 0) -> dict:
    """Top-k hit rate, balanced accuracy and macro-F1 (top-1) with a patient-level bootstrap. ranked[i] = ordered diseases for case i."""
    n = len(true_labels)
    classes = sorted(set(true_labels))

    def calc(idx):
        t = [true_labels[i] for i in idx]; p1 = [(ranked[i][0] if ranked[i] else "none") for i in idx]
        topk = np.mean([true_labels[i] in ranked[i][:k] for i in idx])
        rec, f1 = [], []
        for c in classes:
            tp = sum(1 for a, b in zip(t, p1) if a == c and b == c); fn = sum(1 for a in t if a == c) - tp
            fp = sum(1 for a, b in zip(t, p1) if a != c and b == c)
            if tp + fn:
                rec.append(tp / (tp + fn)); f1.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
        return topk, float(np.mean(rec)), float(np.mean(f1))
    point = calc(range(n))
    rng = np.random.default_rng(seed)
    bs = np.array([calc(rng.integers(0, n, n)) for _ in range(n_boot)])
    names = ["topk", "balanced_accuracy", "macro_f1"]
    return {"n_cases": n, "k": k, **{nm: round(v, 4) for nm, v in zip(names, point)},
            "ci95_patient_bootstrap": {nm: tuple(np.percentile(bs[:, i], [2.5, 97.5]).round(4)) for i, nm in enumerate(names)}}


def topk_check(true_labels: list[str], ranked: list[list[str]], n_classes: int, k: int = 3, alpha: float = 0.05) -> dict:
    """Small-n check (n ~ 9, one case per disease): top-k hits with exact Clopper-Pearson interval and exact one-sided binomial p vs chance.
    Chance per case = k / n_classes (n_classes = atlas size) [I: assumes a uniform guess]. With n=9 power is tiny: a non-significant
    result is NOT evidence of failure and a significant one is NOT evidence of clinical validity. Per-case results only; no balanced accuracy."""
    from scipy.stats import binomtest
    n = len(true_labels)
    hits = [t in r[:k] for t, r in zip(true_labels, ranked)]
    kk = int(sum(hits)); p0 = min(1.0, k / n_classes)
    return {"n": n, "k": k, "hits": kk, "hit_rate": kk / n if n else None, "chance": p0,
            "ci95": clopper_pearson(kk, n, alpha) if n else None,
            "p_one_sided_vs_chance": float(binomtest(kk, n, p0, alternative="greater").pvalue) if n else None,
            "per_case_hit": dict(zip(true_labels, hits))}
