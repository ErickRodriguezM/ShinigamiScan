"""Blinded reference grading: a person grades a random sample of muscle-sides WITHOUT seeing the tool's grade; agreement is computed locally.

Everything stays in RAM and on the person's screen. The grading config is hashed at the start so it is visible if the cut-offs change
between sessions (do not retune after seeing the agreement). Only one aggregate line is meant to be shared: n and the weighted kappa.
Sampling: random with a per-case cap, from muscle-sides that have a tool grade (fat-gated stations are excluded: no grade, nothing to compare).
"""
from __future__ import annotations
import hashlib
import json
import random

import numpy as np

from .config import GRADES
from .evaluate import weighted_kappa, grade_agreement
from .segmentation import masks_from_labelmap


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg["thresholds"]["grading"], sort_keys=True).encode()).hexdigest()[:10]


def sample_items(results: dict, n: int, seed: int, per_case_cap: int, rows: str = "all") -> list[dict]:
    """results: {disease: run_case output}. Returns shuffled items {disease, station, muscle, side, tool, kind, model}.
    rows: 'all' | 'single' (no group labels) | 'group' | 'mixed' (half single, half group labels, per-case cap applied to each kind)."""
    rnd = random.Random(seed)
    items = []
    for dis, res in results.items():
        pool = [r for r in res["rows"] if r["grade"] is not None and r.get("station") is not None]
        rnd.shuffle(pool)
        kinds = {"single": [r for r in pool if r.get("reliability") != "group"], "group": [r for r in pool if r.get("reliability") == "group"]}
        if rows == "strata":      # three strata: whole-body single muscles at the NEW size targets, leg-model group labels, whole-body single muscles at the OLD targets
            new = [r for r in kinds["single"] if r.get("model") == "wholebody"][:per_case_cap]
            old = [r for r in res.get("baseline_rows", []) if r["grade"] is not None and r.get("station") is not None]
            rnd.shuffle(old)
            for lab, rs in (("single_new", new), ("group", kinds["group"][:per_case_cap]), ("single_old", old[:per_case_cap])):
                items += [{"disease": dis, "station": r["station"], "muscle": r["muscle"], "side": r["side"], "tool": r["grade"], "tool_v3": r.get("grade_v3"),
                           "kind": lab, "model": r.get("model")} for r in rs]
            continue
        take = {"all": pool[:per_case_cap], "single": kinds["single"][:per_case_cap], "group": kinds["group"][:per_case_cap],
                "mixed": kinds["single"][:per_case_cap] + kinds["group"][:per_case_cap]}[rows]
        items += [{"disease": dis, "station": r["station"], "muscle": r["muscle"], "side": r["side"], "tool": r["grade"], "tool_v3": r.get("grade_v3"),
                   "kind": "group" if r.get("reliability") == "group" else "single", "model": r.get("model")} for r in take]
    rnd.shuffle(items)
    if rows == "strata":                                  # balance: about n/3 of each stratum
        third = max(1, n // 3)
        items = [i for lab in ("single_new", "group", "single_old") for i in [x for x in items if x["kind"] == lab][:third]]
        rnd.shuffle(items)
    if rows == "mixed":                                   # balance: up to n/2 of each kind
        half = n // 2
        a = [i for i in items if i["kind"] == "single"][:half]; b = [i for i in items if i["kind"] == "group"][:half]
        items = a + b; rnd.shuffle(items)
    return items[:n]


def show_item(it: dict, store: dict, cfg: dict, k: int, total: int):
    """Window with three slices of the muscle: left = image only, right = same slice with the outline. No tool output is shown."""
    d = store[(it["disease"], it["station"])]
    masks = masks_from_labelmap(d["labelmap"], d["names"], cfg)
    return show_mask(masks[(it["muscle"], it["side"])], d["volume"], f"item {k}/{total}")


def show_mask(m: np.ndarray, vol: np.ndarray, label: str):
    import matplotlib.pyplot as plt
    z = np.where(m.any(axis=(1, 2)))[0]
    areas = m.sum(axis=(1, 2))
    biggest = int(z[np.argmax(areas[z])])
    zs = sorted({biggest, int(z[len(z) // 4]), int(z[(3 * len(z)) // 4])})
    ys, xs = np.where(m.any(axis=0))
    y0, y1, x0, x1 = max(ys.min() - 20, 0), ys.max() + 20, max(xs.min() - 20, 0), xs.max() + 20
    lo, hi = np.percentile(vol[vol > 0], [1, 99.5])
    fig, axs = plt.subplots(2, len(zs), figsize=(3.6 * len(zs), 7), squeeze=False)
    for j, zz in enumerate(zs):
        sl = vol[zz, y0:y1, x0:x1]
        axs[0, j].imshow(sl, cmap="gray", vmin=lo, vmax=hi); axs[0, j].axis("off"); axs[0, j].set_title(f"slice {zz}" + ("  LARGEST CROSS-SECTION (counts most)" if zz == biggest else "  (end of muscle, counts less)") + "  image only", fontsize=7)
        axs[1, j].imshow(sl, cmap="gray", vmin=lo, vmax=hi)
        axs[1, j].contour(m[zz, y0:y1, x0:x1].astype(float), levels=[0.5], colors="r", linewidths=0.8); axs[1, j].axis("off")
    fig.suptitle(f"{label}: grade the fat replacement INSIDE the red outline   (fat = bright on T1)")
    plt.show(block=False); plt.pause(0.5)
    return fig


def ask() -> str | None:
    while True:
        a = input("grade [0 / 1 / 2a / 2b / 3 / 4]   u = unable to assess   q = stop and score : ").strip().lower()
        if a in GRADES or a in ("u", "q"):
            return a


def by_kind(trip: list[tuple[str, str, str, str]]) -> dict:
    """Agreement within each kind of row (single muscle vs leg-model group label): n, exact, within-one, mean signed error (tool minus human), and the
    affected (>= 2a) vs spared counts. trip: (disease, tool, human, kind)."""
    out = {}
    for kind in sorted({k for *_, k in trip}):
        p = [(GRADES.index(t), GRADES.index(h)) for _, t, h, k in trip if k == kind]
        if not p:
            continue
        tp = sum(1 for a, b in p if a >= 2 and b >= 2); fn = sum(1 for a, b in p if a < 2 and b >= 2)
        fp = sum(1 for a, b in p if a >= 2 and b < 2); tn = sum(1 for a, b in p if a < 2 and b < 2)
        out[kind] = {"n": len(p), "exact": round(float(np.mean([a == b for a, b in p])), 3), "within1": round(float(np.mean([abs(a - b) <= 1 for a, b in p])), 3),
                     "mean_signed_error_steps": round(float(np.mean([a - b for a, b in p])), 3),
                     "kappa_w": round(float(weighted_kappa([a for a, _ in p], [b for _, b in p])), 3) if len(p) > 4 else None,
                     "affected_tp_fn_fp_tn": [tp, fn, fp, tn]}
    return out


def score(pairs: list[tuple[str, str, str]]) -> dict:
    """pairs: (disease, tool grade, human grade). Returns on-screen detail and the shareable aggregate."""
    per_case: dict = {}
    for dis, tool, hum in pairs:
        per_case.setdefault(dis, []).append((GRADES.index(tool), GRADES.index(hum)))
    pooled = [p for v in per_case.values() for p in v]
    p = [a for a, _ in pooled]; t = [b for _, b in pooled]
    k = len(GRADES)
    conf = np.zeros((k, k), int)
    for a, b in pooled:
        conf[b, a] += 1                                         # rows = human, columns = tool
    agg = grade_agreement(list(per_case.values()), min_n=3)
    return {"n": len(pooled), "cases": len(per_case), "kappa_w": weighted_kappa(p, t),
            "exact": float(np.mean(np.array(p) == np.array(t))), "within1": float(np.mean(np.abs(np.array(p) - np.array(t)) <= 1)),
            "mae_steps": float(np.mean(np.abs(np.array(p) - np.array(t)))), "confusion_human_rows_tool_cols": conf.tolist(), "bootstrap": agg}


def practice(cfg: dict, n: int, seed: int, reveal: bool = True, ask_fn=None, show_fn=None) -> dict:
    """Practice on SYNTHETIC phantoms with KNOWN fat fractions (public/safe). Shows the true grade after each answer when reveal=True.
    Compares you with the truth (and, separately, the tool with the truth)."""
    import random as _r
    from .synth_dicom import make_case, FAT_TARGET, THIGH, LEG
    from .grading import build_table
    ask_fn = ask_fn or ask
    show_fn = show_fn or show_mask
    rnd = _r.Random(seed)
    diseases = list(cfg["atlas"])
    items = []
    for c in range(max(2, n // 12 + 1)):
        case = make_case(cfg, rnd.choice(diseases), seed=seed * 100 + c, noise=0.3, bias=rnd.choice([0.0, 0.3]), image_noise=45.0)
        tool = {(r["muscle"], r["side"]): r["grade_v3"] for r in build_table(case.volume, case.labels, case.spacing, cfg, case="p")}   # raw scale: phantom truth is not on the v4 (human-calibrated) scale
        for t in case.truth:
            if t["grade"] is not None:
                items.append((case, t["muscle"], t["side"], t["grade"], tool.get((t["muscle"], t["side"]))))
    rnd.shuffle(items)
    pairs = []
    for k, (case, mu, sd, truth, tool_g) in enumerate(items[:n], 1):
        fig = show_fn(case.labels[(mu, sd)], case.volume, f"practice {k}/{min(n, len(items))}")
        ans = ask_fn()
        try:
            import matplotlib.pyplot as plt; plt.close(fig)
        except Exception:
            pass
        if ans == "q":
            break
        if ans == "u":
            continue
        pairs.append((truth, ans, tool_g))
        if reveal:
            print(f"   true grade {truth} (fat about {int(FAT_TARGET[truth] * 100)}% of the muscle); you said {ans}")
    h = [(GRADES.index(t), GRADES.index(a)) for t, a, _ in pairs]
    tl = [(GRADES.index(t), GRADES.index(g)) for t, _, g in pairs if g is not None]
    out = {"n": len(pairs)}
    if len(h) >= 5:
        out["you_vs_truth_kappa_w"] = weighted_kappa([b for _, b in h], [a for a, _ in h])
        out["you_exact"] = float(np.mean([a == b for a, b in h])); out["you_mean_signed_error_steps"] = float(np.mean([b - a for a, b in h]))
    if len(tl) >= 5:
        out["tool_vs_truth_kappa_w"] = weighted_kappa([b for _, b in tl], [a for a, _ in tl])
    return out


# ----------------------------------------------------------------------------- paired comparison of grading methods
METHODS = ("v3", "mm_gmm2", "mm_gmm3")      # fixed BEFORE any grading: our method and two MuscleMap-style variants


def alt_grades(it: dict, store: dict, cfg: dict, mode: str = "mm") -> dict:
    if mode == "v4":                         # paired v3 vs v4 on the same muscle-side (v4 = it['tool'], v3 = raw grade before calibration)
        return {"v3": it.get("tool_v3"), "v4": it["tool"]}
    """Grades of the same muscle-side from our method (already in `it['tool']`) and the MuscleMap-style variants (full mask, same cuts)."""
    from .mm_fat import mm_grade
    d = store[(it["disease"], it["station"])]
    m = masks_from_labelmap(d["labelmap"], d["names"], cfg)[(it["muscle"], it["side"])]
    vals = d["volume"][m]
    return {"v3": it["tool"], "mm_gmm2": mm_grade(vals, cfg, 2), "mm_gmm3": mm_grade(vals, cfg, 3)}


def _kappa(pairs):
    return weighted_kappa([a for a, _ in pairs], [b for _, b in pairs])


def _binary(pairs, thr=2):
    tp = sum(1 for a, b in pairs if a >= thr and b >= thr); fn = sum(1 for a, b in pairs if a < thr and b >= thr)
    fp = sum(1 for a, b in pairs if a >= thr and b < thr); tn = sum(1 for a, b in pairs if a < thr and b < thr)
    return {"recall": tp / (tp + fn) if tp + fn else None, "precision": tp / (tp + fp) if tp + fp else None,
            "specificity": tn / (tn + fp) if tn + fp else None, "tp_fn_fp_tn": [tp, fn, fp, tn]}


def score_methods(rows: list[tuple[str, dict, str]], n_boot: int = 2000, seed: int = 0, methods: tuple = METHODS) -> dict:
    """rows: (case, {method: grade|None}, human grade). Paired comparison of every method with v3, patient-level bootstrap."""
    O = GRADES.index
    by_case: dict = {}
    for case, g, h in rows:
        by_case.setdefault(case, []).append(({m: (O(x) if x is not None else None) for m, x in g.items()}, O(h)))
    cases = list(by_case)
    def pairs(method, sel):
        return [(g[method], h) for c in sel for g, h in by_case[c] if g.get(method) is not None]
    out = {"n_items": sum(len(v) for v in by_case.values()), "n_cases": len(cases), "methods": {}}
    for m in methods:
        p = pairs(m, cases)
        out["methods"][m] = {"n": len(p), "kappa_w": _kappa(p) if len(p) > 4 else None,
                             "exact": float(np.mean([a == b for a, b in p])) if p else None,
                             "within1": float(np.mean([abs(a - b) <= 1 for a, b in p])) if p else None,
                             "mean_signed_error_steps": float(np.mean([a - b for a, b in p])) if p else None, "affected_ge_2a": _binary(p)}
    rng = np.random.default_rng(seed)
    for m in methods[1:]:
        diffs = []
        for _ in range(n_boot):
            sel = [cases[i] for i in rng.integers(0, len(cases), len(cases))]
            a, b = pairs("v3", sel), pairs(m, sel)
            if len(a) > 4 and len(b) > 4:
                diffs.append(_kappa(a) - _kappa(b))
        out[f"kappa_v3_minus_{m}"] = {"point": out["methods"]["v3"]["kappa_w"] - out["methods"][m]["kappa_w"] if out["methods"][m]["kappa_w"] is not None else None,
                                      "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))] if diffs else None}
    return out
