"""Stages 3 + 5: affected/spared pattern and a templated, verifiable report.

Every statement carries `rows`: indices into the per-muscle table it was derived from, plus `kind` and the exact values used.
`verify_report` re-derives each statement from the table and counts those that are unsupported, so a reworded (e.g. LLM) report
can be audited against the same table. Statements never name a diagnosis as fact; the differential is a ranked similarity list.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict

from .config import GRADES
from .matching import match

DISCLAIMER = ("Research prototype. Grades are an automated proxy for the modified Mercuri scale and the atlas match is a ranked "
              "similarity to literature patterns, not a diagnosis. A clinician must review every finding.")


@dataclass
class Statement:
    kind: str                 # affected | preserved | unassessable | atrophy | differential | asymmetry
    text: str
    rows: list[int]           # indices into the table
    values: dict = field(default_factory=dict)


def _label(r) -> str:
    return f"{r['muscle'].replace('_', ' ')} ({r['side']})"


def _rules_txt(rk) -> str:
    rs = [r for r in rk.get("rules", []) if r["status"] != "not_assessable"]
    return (" Pairwise rules: " + "; ".join(f"{r['id']} {r['status']}" for r in rs) + ".") if rs else ""


def build_report(table: list[dict], cfg: dict, age_years: float | None = None) -> dict:
    th = cfg["thresholds"]
    uta = th["report"]["unable_to_assess_text"]
    aff_min = GRADES.index(th["grading"]["affected_min_grade"])
    pres_max = GRADES.index(th["report"]["preserved_max_grade"])
    stm: list[Statement] = []
    graded = [(i, r) for i, r in enumerate(table) if r["grade"] is not None]
    aff = [(i, r) for i, r in graded if GRADES.index(r["grade"]) >= aff_min]
    for i, r in sorted(aff, key=lambda x: -GRADES.index(x[1]["grade"])):
        stm.append(Statement("affected", f"{_label(r)}: fatty infiltration grade {r['grade']} (fat fraction {r['fat_fraction']:.0%}).",
                             [i], {"grade": r["grade"], "fat_fraction": r["fat_fraction"]}))
    if len(aff) >= 3:
        for i, r in graded:
            if GRADES.index(r["grade"]) <= pres_max:
                stm.append(Statement("preserved", f"{_label(r)}: relatively preserved (grade {r['grade']}) while other muscles are affected.",
                                     [i], {"grade": r["grade"]}))
    for i, r in enumerate(table):
        if r["grade"] is None:
            stm.append(Statement("unassessable", f"{_label(r)}: {uta} ({r['qc']}).", [i], {"qc": r["qc"]}))
        elif r.get("atrophy_flag"):
            stm.append(Statement("atrophy", f"{_label(r)}: volume {r['volume_ml']} mL, below the atrophy cut-off vs the contralateral side (reported separately from fat).",
                                 [i], {"volume_ml": r["volume_ml"]}))
    by = {(r["muscle"], r["side"]): (i, r) for i, r in enumerate(table)}
    for m in sorted({r["muscle"] for r in table}):
        a, b = by.get((m, "L")), by.get((m, "R"))
        if a and b and a[1]["grade"] and b[1]["grade"] and abs(GRADES.index(a[1]["grade"]) - GRADES.index(b[1]["grade"])) >= 2:
            stm.append(Statement("asymmetry", f"{m.replace('_', ' ')}: grade {a[1]['grade']} (L) vs {b[1]['grade']} (R), a difference of 2 or more steps.",
                                 [a[0], b[0]], {"L": a[1]["grade"], "R": b[1]["grade"]}))
    ranked = match(table, cfg, age_years=age_years)
    diff = []
    for rk in ranked:
        if rk.get("disease") is None:
            stm.append(Statement("differential", "No close match to any atlas pattern with enough shared muscles.", [], {"top": None}))
            break
        rows = [i for m in rk["supports"] + rk["contradicts"] for i, r in enumerate(table) if r["muscle"] == m and r["grade"] is not None]
        sig = "significant" if rk["significant"] else "NOT significant (weak evidence)"
        stm.append(Statement("differential",
                             f"{rk['disease']}: agreement {rk['score']:.0%} over {rk['n']} shared muscles, exact p={rk['p']:.3f}, q={rk['q']:.3f} ({sig}); "
                             f"supporting: {', '.join(rk['supports']) or 'none'}; contradicting: {', '.join(rk['contradicts']) or 'none'}." + _rules_txt(rk), rows,
                             {"disease": rk["disease"], "score": rk["score"], "n": rk["n"], "p": rk["p"]}))
        diff.append(rk)
    return {"statements": [asdict(s) for s in stm], "differential": diff, "disclaimer": DISCLAIMER}


def render_text(report: dict) -> str:
    sec = {"affected": "Affected muscles", "preserved": "Relatively preserved", "atrophy": "Reduced volume",
           "asymmetry": "Asymmetry", "unassessable": "Unable to assess", "differential": "Pattern match (ranked, not a diagnosis)"}
    out = []
    for kind, title in sec.items():
        items = [s for s in report["statements"] if s["kind"] == kind]
        if items:
            out.append(f"## {title}")
            out += [f"- {s['text']} [rows {','.join(map(str, s['rows'])) or '-'}]" for s in items]
    out.append(f"\n{report['disclaimer']}")
    return "\n".join(out)


def verify_report(report: dict, table: list[dict], cfg: dict, age_years: float | None = None) -> dict:
    """Re-check every statement against the table. Returns {n_statements, unsupported: [...]}."""
    th = cfg["thresholds"]
    aff_min = GRADES.index(th["grading"]["affected_min_grade"])
    pres_max = GRADES.index(th["report"]["preserved_max_grade"])
    bad = []
    ranked_all = None
    for s in report["statements"]:
        ok = True
        rows = [table[i] for i in s["rows"] if 0 <= i < len(table)]
        if len(rows) != len(s["rows"]):
            ok = False
        elif s["kind"] == "affected":
            ok = len(rows) == 1 and rows[0]["grade"] == s["values"]["grade"] and rows[0]["grade"] is not None and GRADES.index(rows[0]["grade"]) >= aff_min
        elif s["kind"] == "preserved":
            ok = len(rows) == 1 and rows[0]["grade"] is not None and GRADES.index(rows[0]["grade"]) <= pres_max
        elif s["kind"] == "unassessable":
            ok = len(rows) == 1 and rows[0]["grade"] is None
        elif s["kind"] == "atrophy":
            ok = len(rows) == 1 and bool(rows[0].get("atrophy_flag"))
        elif s["kind"] == "asymmetry":
            ok = (len(rows) == 2 and all(r["grade"] is not None for r in rows) and abs(GRADES.index(rows[0]["grade"]) - GRADES.index(rows[1]["grade"])) >= 2
                  and [rows[0]["grade"], rows[1]["grade"]] == [s["values"].get("L"), s["values"].get("R")])
        elif s["kind"] == "differential":
            # Before: the condition required values['top'], which only the "no close match" statement has (and there it is None),
            # so ranked-disease statements were never re-checked and always counted as supported.
            if ranked_all is None:
                ranked_all = match(table, cfg, age_years=age_years)
            if s["values"].get("disease"):
                r = {x["disease"]: x for x in ranked_all if x.get("disease")}.get(s["values"]["disease"])
                ok = (r is not None and abs(r["score"] - s["values"]["score"]) < 1e-9 and abs(r["p"] - s["values"]["p"]) < 1e-12
                      and r["n"] == s["values"].get("n"))
            else:                                                  # "no close match": the re-run must also end without a match
                ok = "top" in s["values"] and any(x.get("disease") is None for x in ranked_all)
        if not ok:
            bad.append(s)
    return {"n_statements": len(report["statements"]), "unsupported": bad}
