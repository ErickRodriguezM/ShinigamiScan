"""Stage 4: match a per-muscle table to atlas vectors.

Only muscles observed in BOTH patient and reference are compared (ternary atlas);
n shared muscles is returned next to each score. Prov: design decision [I].
Table rows: dict(muscle, side, grade) with grade in config.GRADES or None (unable to assess).
Atlas cells are filtered by prov (thresholds.matching.use_prov, default E only).
"""
from .config import GRADES, atlas_cells


def patient_vector(rows, affected_min="2a"):
    """Return {muscle: 0/1} using the worse side; muscles with no gradable row are omitted."""
    thr = GRADES.index(affected_min)
    out = {}
    for r in rows:
        if r.get("grade") is None:
            continue
        g = GRADES.index(r["grade"])
        out[r["muscle"]] = max(out.get(r["muscle"], 0), int(g >= thr))
    return out


def patient_vector_rank(rows):
    """Within-patient relative vector: 1 if a muscle's mean grade (over sides) is above the patient's median, 0 if below, omitted if equal.

    Removes the patient's overall severity, so adult-severe and mild patients are compared on pattern, not on level.
    """
    g: dict = {}
    for r in rows:
        if r.get("grade") is not None:
            g.setdefault(r["muscle"], []).append(GRADES.index(r["grade"]))
    m = {k: sum(v) / len(v) for k, v in g.items()}
    if not m:
        return {}
    med = sorted(m.values())[len(m) // 2] if len(m) % 2 else sum(sorted(m.values())[len(m) // 2 - 1: len(m) // 2 + 1]) / 2
    lo, hi = min(m.values()), max(m.values())
    out = {}
    for k, v in m.items():
        if v > med:
            out[k] = 1
        elif v < med:
            out[k] = 0
        elif lo < hi and med == lo:       # ties at the LOW end of the patient's range are 'relatively spared' (mild patient: most muscles tie at 0)
            out[k] = 0
        elif lo < hi and med == hi:       # ties at the HIGH end are 'affected' (end-stage patient)
            out[k] = 1
        # all muscles equal (lo == hi) or tie strictly inside the range: no contrast, omitted
    return out


def eval_rules(rows, rules, use_prov=("E",)):
    """Pairwise rules on per-muscle mean ordinal grades. status: satisfied | violated | not_assessable. Evidence only; not in the p-value."""
    g: dict = {}
    for r in rows:
        if r.get("grade") is not None:
            g.setdefault(r["muscle"], []).append(GRADES.index(r["grade"]))
    mean = {k: sum(v) / len(v) for k, v in g.items()}
    out = []
    for r in rules or []:
        if r["prov"] not in use_prov:
            continue
        if r["a"] not in mean or r["b"] not in mean:
            st, diff = "not_assessable", None
        else:
            diff = mean[r["a"]] - mean[r["b"]]
            m = r.get("margin", 0)
            ok = diff >= m if r["op"] == "ge" else (diff >= m and diff > 0)      # gt needs a strictly positive gap
            st = "satisfied" if ok else "violated"
        out.append({"id": r["id"], "text": r["text"], "status": st, "diff": diff})
    return out


def _bh(ps):
    """Benjamini-Hochberg adjusted q-values for a list of p-values (order preserved)."""
    n = len(ps)
    order = sorted(range(n), key=lambda i: ps[i])
    q, prev = [0.0] * n, 1.0
    for rank, i in zip(range(n, 0, -1), reversed(order)):
        prev = min(prev, ps[i] * n / rank)
        q[i] = prev
    return q


def match(rows, cfg, band=None, age_years=None, mode=None):
    """Rank atlas diseases by a one-sided Fisher exact test of atlas-vs-patient agreement over shared muscles.

    Fisher is chance-corrected: an atlas with many cells, or a patient with a generic pattern, no longer wins by agreeing by luck.
    Each result: disease, p, q (BH across diseases), score (plain agreement), n, supports, contradicts, significant (q < matching.alpha).
    mode: 'rank' (default if thresholds.matching.rank_based) or 'absolute' (affected = worse side >= affected_min_grade).
    If no disease is significant the list is still returned (weak evidence) but every entry has significant=False.
    """
    from scipy.stats import fisher_exact
    th = cfg["thresholds"]
    use_prov = set(th["matching"].get("use_prov", ["E"]))
    alpha = th["matching"].get("alpha", 0.05)
    mode = mode or ("rank" if th["matching"].get("rank_based") else "absolute")
    if not th["matching"].get("use_group_rows", True):
        rows = [r for r in rows if r.get("reliability") != "group"]
    pv = patient_vector_rank(rows) if mode == "rank" else patient_vector(rows, th["grading"]["affected_min_grade"])
    res = []
    for disease, a in cfg["atlas"].items():
        cells = {m: c for m, c in atlas_cells(a, age_years=age_years, band=band, groups=cfg.get("groups")).items() if c["prov"] in use_prov}
        shared = [m for m in cells if m in pv]
        if len(shared) < th["matching"]["min_shared_muscles"]:
            continue
        t = [[0, 0], [0, 0]]
        for m in shared:
            t[cells[m]["value"]][pv[m]] += 1
        agree = [m for m in shared if cells[m]["value"] == pv[m]]
        p = float(fisher_exact(t, alternative="greater")[1])
        res.append({"disease": disease, "p": p, "score": len(agree) / len(shared), "n": len(shared),
                    "supports": agree, "contradicts": [m for m in shared if m not in agree],
                    "rules": eval_rules(rows, a.get("rules"), tuple(use_prov))})
    if not res:
        return [{"disease": None, "note": "no close match"}]
    for r, q in zip(res, _bh([r["p"] for r in res])):
        r["q"] = q
        r["significant"] = q < alpha
    res.sort(key=lambda r: (r["p"], -r["score"], -r["n"], r["disease"]))
    return res[: th["matching"]["top_k"]]
