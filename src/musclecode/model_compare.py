"""Do the segmentation models give different fat grades for the SAME muscle? No human grading needed.

For every muscle-side that two models both graded on a station (dedicated thigh/leg model vs whole-body), compare the raw (v3-scale) grade
steps. Output is totals over all cases per region (no per-case lines): pairs compared, mean signed difference (dedicated minus whole-body),
share differing by 2 or more steps, and, for each model, the mean grade of the rows it produced and how many of its rows are group labels.
A model whose masks include fat or fascia will show systematically higher grades for the same muscle.
"""
from __future__ import annotations
import numpy as np

from .case_run import run_case
from .casetree import scan_tree
from .config import GRADES


def compare(root, cfg) -> dict:
    per = {}
    for g in scan_tree(root):
        coll: list = []
        run_case(g, cfg, region="union", collect=coll)
        by = {}
        for region, mdl, table in coll:
            by.setdefault(region, {}).setdefault(mdl, []).append({(r["muscle"], r["side"]): r for r in table if r["grade_v3"] is not None})
        for region, mods in by.items():
            e = per.setdefault(region, {"diff": [], "mean": {}, "n": {}, "group": {}})
            ded = [m for m in mods if m != "wholebody"]
            for mdl, tabs in mods.items():
                vals = [GRADES.index(r["grade_v3"]) for t in tabs for r in t.values()]
                e["mean"].setdefault(mdl, []).extend(vals)
                e["group"][mdl] = e["group"].get(mdl, 0) + sum(1 for t in tabs for (m, _) in t if m in (cfg.get("groups") or {}))
            if ded and "wholebody" in mods:
                for d in ded:
                    for td, tw in zip(mods[d], mods["wholebody"]):
                        for k in set(td) & set(tw):
                            e["diff"].append(GRADES.index(td[k]["grade_v3"]) - GRADES.index(tw[k]["grade_v3"]))
    out = {}
    for region, e in per.items():
        d = np.array(e["diff"])
        out[region] = {"pairs_compared": int(d.size),
                       "mean_signed_diff_dedicated_minus_wholebody": float(d.mean()) if d.size else None,
                       "share_differing_by_2_or_more": float(np.mean(np.abs(d) >= 2)) if d.size else None,
                       "mean_grade_step_by_model": {m: round(float(np.mean(v)), 2) for m, v in e["mean"].items()},
                       "graded_rows_by_model": {m: len(v) for m, v in e["mean"].items()},
                       "of_which_group_labels": e["group"]}
    return out
