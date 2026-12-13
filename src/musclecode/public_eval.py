"""Evaluate stages 3-4 on the PUBLIC MYO-Share Mercuri table (Dryad xlsx, 975 patients, mostly adults, 4-point scale).

Scores 0-4 are mapped to our 6-point scale as 0->0, 1->1, 2->2a, 3->2b, 4->3 (4-point: 2 <30%, 3 30-60%, 4 >60% [digest, I]).
Only LMNA ('Lamina') and dystrophinopathy ('Dyst', mapped to DMD; includes Becker/adults [I]) overlap the atlas; the other classes are
out-of-atlas and test whether the matcher over-claims. Domain shift (adult vs paediatric atlas) is part of what is measured.
Scenario 'feet_to_pelvis' drops gluteal/pelvic-girdle muscles (our images stop at the pelvis).
"""
from __future__ import annotations
import re
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

from .config import GRADES
from .evaluate import clopper_pearson
from .matching import match

COLMAP = {  # column base name (side letter stripped) -> canonical muscle; None = not in canonical list
    "Glutei Maximum": "gluteus_maximus", "Glutei Medius": "gluteus_medius", "Glutei Minor": "gluteus_minimus",
    "Tensor fasciae": "tensor_fasciae_latae", "Quadratus femoris": "quadratus_femoris", "Adductor longus": "adductor_longus",
    "Adductor major": "adductor_magnus", "Rectus femoris": "rectus_femoris", "Vastus lateralis": "vastus_lateralis",
    "Vastus intermedius": "vastus_intermedius", "Vastus medialis": "vastus_medialis", "Sartorius": "sartorius",
    "Gracillis": "gracilis", "Semimembranosus": "semimembranosus", "Semitendinosus": "semitendinosus",
    "Biceps  long head": "biceps_femoris_long", "Biceps short head": "biceps_femoris_short", "Tibialis anterior": "tibialis_anterior",
    "Extensor digitorum": "extensor_digitorum_longus", "Peroneus longus": "peroneus", "Gastrocnemius medialis": "gastrocnemius_medial",
    "Gastrocnemius lateralis": "gastrocnemius_lateral", "Gastrocnemius laterallis": "gastrocnemius_lateral", "Soleus": "soleus",
    "Flexor digitorum": "flexor_digitorum_longus", "Tibialis Posterior": "tibialis_posterior"}
PELVIC = {"gluteus_maximus", "gluteus_medius", "gluteus_minimus", "tensor_fasciae_latae", "quadratus_femoris"}
CLASS_TO_ATLAS = {"Lamina": "LMNA", "Dyst": "DMD"}
G4 = {0: "0", 1: "1", 2: "2a", 3: "2b", 4: "3"}


def load_table(path):
    import openpyxl
    rows = list(openpyxl.load_workbook(path, read_only=True)["Sheet1"].iter_rows(values_only=True))
    head, seen, cols = rows[0], Counter(), []
    for j, h in enumerate(head[1:], 1):
        h = str(h).strip() if h is not None else ""
        m = re.match(r"^(.*?)\s*([RL])$", str(head[j]).rstrip()) if head[j] else None
        base, side = (m.group(1).strip(), m.group(2)) if m else (h, None)
        if side is None:                                    # duplicated unsided names: first = R, second = L
            seen[h] += 1; base, side = h, ("R" if seen[h] == 1 else "L")
        cols.append((j, COLMAP.get(base.strip()) or COLMAP.get(base), side))
    out = []
    for r in rows[1:]:
        cls = re.sub(r"\d+$", "", str(r[0])).strip()
        t = []
        for j, mus, side in cols:
            v = r[j]
            if mus and v is not None and str(v).strip() in "01234" and str(v).strip():
                t.append({"muscle": mus, "side": side, "grade": G4[int(v)]})
        out.append((cls, t))
    return out


def scenario(table, kind, rng):
    if kind == "feet_to_pelvis":
        table = [r for r in table if r["muscle"] not in PELVIC]
    elif kind == "hard":         # feet_to_pelvis + 30% of muscles missing + grades off by one step with p=0.2
        table = [dict(r) for r in table if r["muscle"] not in PELVIC and rng.random() > 0.3]
        for r in table:
            if rng.random() < 0.2:
                r["grade"] = GRADES[int(np.clip(GRADES.index(r["grade"]) + rng.choice([-1, 1]), 0, 5))]
    return table


def run(cfg, path, kind="full", seed=0):
    rng = np.random.default_rng(seed)
    per = defaultdict(list)
    for cls, t in load_table(path):
        t = scenario(t, kind, rng)
        if len({r["muscle"] for r in t}) < 4:
            continue
        top = match(t, cfg)
        per[cls].append((top[0].get("disease"), -np.log10(top[0]["p"]) if top[0].get("disease") else None, [x.get("disease") for x in top], top[0].get("q")))
    res = {"scenario": kind, "classes": {}}
    for cls, v in per.items():
        n = len(v)
        e = {"n": n, "median_top1_neglog10p": float(np.median([s for _, s, _, _ in v if s is not None] or [np.nan]))}
        e["share_significant"] = round(float(np.mean([q is not None and q < cfg["thresholds"]["matching"]["alpha"] for *_, q in v])), 3)
        if cls in CLASS_TO_ATLAS:
            tgt = CLASS_TO_ATLAS[cls]
            for k in (1, 3):
                hit = sum(tgt in d[:k] for _, _, d, _ in v)
                e[f"top{k}"] = round(hit / n, 3); e[f"top{k}_ci95_exact"] = tuple(round(x, 3) for x in clopper_pearson(hit, n))
        else:
            e["top1_atlas_disease"] = dict(Counter(d for d, _, _, _ in v).most_common(3))
        res["classes"][cls] = e
    ins = [s for c, v in per.items() if c in CLASS_TO_ATLAS for _, s, _, _ in v if s is not None]
    outs = [s for c, v in per.items() if c not in CLASS_TO_ATLAS for _, s, _, _ in v if s is not None]
    if ins and outs:   # AUC of top-1 -log10 p for in-atlas vs out-of-atlas (Mann-Whitney U / (n1*n2))
        u = stats.mannwhitneyu(ins, outs, alternative="two-sided").statistic
        res["auc_inatlas_vs_out_by_top1_neglog10p"] = round(float(u / (len(ins) * len(outs))), 3)
    return res
