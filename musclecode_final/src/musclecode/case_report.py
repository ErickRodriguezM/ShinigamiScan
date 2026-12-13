"""One-page structured report for a case, built ONLY from the per-muscle table, the stations list and the matcher output.

Every finding keeps its table row index (traceable) and the report is audited with report.verify_report. Real-case reports are printed to
the screen; nothing here writes files. The differential is a ranked similarity list with the muscles that drive it, never a diagnosis.
Severity is shown as a band (config report.severity_bands): v4 grades are calibrated against one grader and never print 2a.
"""
from __future__ import annotations

from .config import GRADES, atlas_cells
from .report import build_report, verify_report, DISCLAIMER

LIMITS = [
    # Figures from docs/BUILD-STATUS.md, sessions 6 and 7 (final masks, one grader). The earlier "kappa about 0.7" came from whole-body
    # masks before the locked configuration and no longer describes the pipeline that produces this report.
    "Fat grades come from an automated proxy of the modified Mercuri scale. Against one human grader, two sessions with the final "
    "segmentation gave weighted kappa 0.30 (40 muscle-sides) and 0.82 (34); the difference is not explained, so no single agreement "
    "figure is claimed. In the first, only 8 of the 20 muscles the grader called spared were called spared by the tool. "
    "Severity is shown as a band for that reason.",
    "The atlas is built from published MRI series that are partly adult or mixed-age, and has few cells for some diseases (SMA, TK2, TTN). "
    "Muscles outside the scanned region are 'unable to assess', never 'spared'.",
    "A single patient cannot be validated against a disease label; the ranked list is evidence for a clinician to weigh, not a result.",
]


def _band(grade: str | None, cfg: dict) -> str:
    return "unable to assess" if grade is None else cfg["thresholds"]["report"]["severity_bands"].get(grade, grade)


def _short_source(cell: dict) -> str:
    return (cell.get("source") or "").split(";")[0].split("(")[0].strip()[:70]


def build_case_report(res: dict, cfg: dict) -> dict:
    rows = res["rows"]
    base = build_report(rows, cfg)
    audit = verify_report(base, rows, cfg)
    th = cfg["thresholds"]["report"]
    graded = [r for r in rows if r["grade"] is not None]
    reasons: dict = {}
    for r in rows:
        if r["grade"] is None:
            key = r["qc"].split(" (")[0].split(":")[0]
            reasons[key] = reasons.get(key, 0) + 1
    affected = sorted([r for r in graded if GRADES.index(r["grade"]) >= GRADES.index(cfg["thresholds"]["grading"]["affected_min_grade"])],
                      key=lambda r: -GRADES.index(r["grade"]))
    preserved = [r for r in graded if GRADES.index(r["grade"]) <= GRADES.index(th["preserved_max_grade"])] if len(affected) >= 3 else []
    na: dict = {}                                                       # muscle-sides we could not assess, grouped by reason
    for r in rows:
        if r["grade"] is None and not (cfg["muscles"].get(r["muscle"]) or {}).get("group"):
            reason = r["qc"].split(" (")[0].split(":")[0]
            na.setdefault(reason, {}).setdefault(r["muscle"], set()).add(r["side"])
    not_assessed = {reason: sorted(f"{m.replace('_', ' ')} ({'/'.join(sorted(sides))})" for m, sides in ms.items()) for reason, ms in na.items()}
    cands = []
    for rk in res["ranked"]:
        if rk.get("disease") is None:
            cands.append({"disease": None, "note": "no close match: too few muscles shared with any atlas pattern"})
            continue
        cells = atlas_cells(cfg["atlas"][rk["disease"]], groups=cfg.get("groups"))
        cands.append({"disease": rk["disease"], "p": rk["p"], "q": rk["q"], "n": rk["n"], "agree": len(rk["supports"]), "significant": rk["significant"],
                      "supports": [(m + (" (group, inferred from members)" if m in (cfg.get("groups") or {}) else ""), _short_source(cells[m])) for m in rk["supports"] if m in cells],
                      "contradicts": [(m + (" (group, inferred from members)" if m in (cfg.get("groups") or {}) else ""), _short_source(cells[m])) for m in rk["contradicts"] if m in cells],
                      "rules": [r for r in rk.get("rules", []) if r["status"] != "not_assessable"]})
    return {"stations": res["stations"], "n_rows": len(rows), "n_graded": len(graded), "reasons": reasons, "affected": affected, "preserved": preserved,
            "candidates": cands, "audit": audit, "statements": base["statements"], "not_assessed": not_assessed,
            "limits": [th.get("pdff_line", "")] + LIMITS + list(th.get("limitations_extra") or []), "disclaimer": DISCLAIMER}


def render_case_report(rep: dict, cfg: dict, title: str = "Case report") -> str:
    L = [f"# {title}", ""]
    L.append("## Technique")
    for s in rep["stations"]:
        L.append(f"- {s['folder']}: {s['region']}, " + ("segmented" if s["used"] else f"not used ({s.get('why', '')})")
                 + (f"; fat grading: {s['fat_note']}" if s.get("fat_note") else ("" if s.get("fat_gate", True) else "; fat grading not valid for this series")))
    L.append("")
    L.append(f"## Coverage\n- {rep['n_graded']} of {rep['n_rows']} muscle-sides could be graded. Unable to assess: " +
             (", ".join(f"{v} {k}" for k, v in sorted(rep["reasons"].items(), key=lambda kv: -kv[1])) or "none") + ".")
    L.append("")
    if rep["not_assessed"]:
        L.append("## Not assessed (unable to assess, with the reason)")
        for reason, ms in sorted(rep["not_assessed"].items(), key=lambda kv: -len(kv[1])):
            L.append(f"- {reason}: " + ", ".join(ms))
        L.append("")
    L.append("## Findings")
    if rep["affected"]:
        L.append("Affected muscles (severity band; grade in brackets):")
        for r in rep["affected"]:
            L.append(f"- {r['muscle'].replace('_', ' ')} ({r['side']}): {_band(r['grade'], cfg)} [{r['grade']}], fat {r['fat_fraction']:.0%}")
    else:
        L.append("No muscle graded as affected.")
    if rep["preserved"]:
        L.append("Relatively preserved: " + ", ".join(f"{r['muscle'].replace('_', ' ')} ({r['side']})" for r in rep["preserved"]) + ".")
    L.append("")
    L.append("## Pattern match (ranked, not a diagnosis)")
    for c in rep["candidates"]:
        if c["disease"] is None:
            L.append(f"- {c['note']}")
            continue
        L.append(f"- **{c['disease']}**: agreement {c['agree']}/{c['n']} shared muscles, p={c['p']:.3f}, q={c['q']:.3f} "
                 f"({'significant' if c['significant'] else 'not significant: weak evidence'})")
        if c["supports"]:
            L.append("  - supports: " + "; ".join(f"{m.replace('_', ' ')} [{s}]" for m, s in c["supports"]))
        if c["contradicts"]:
            L.append("  - contradicts: " + "; ".join(f"{m.replace('_', ' ')} [{s}]" for m, s in c["contradicts"]))
        if c["rules"]:
            L.append("  - rules: " + "; ".join(f"{r['id']} {r['status']}" for r in c["rules"]))
    L.append("")
    L.append("## Limitations")
    L += [f"- {x}" for x in rep["limits"] if x]
    L.append("")
    L.append(f"Traceability: {rep['audit']['n_statements']} statements checked against the table, {len(rep['audit']['unsupported'])} unsupported.")
    L.append(rep["disclaimer"])
    return "\n".join(L)
