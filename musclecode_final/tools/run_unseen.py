"""Run the final code with config and config_demo on UNSEEN series folders (no ground truth). Screen output only, nothing written.
ROOT holds series folders directly (<ROOT>/<series folder>/*.dcm), e.g. .../Problemas. Variants: each folder alone, and ALL folders together as one case
(only meaningful if they are one patient: the script prints yes/no for same patient/study identifier and same frame of reference, hashes only).
No privacy check runs in the CLI path: identifying tags are NOT tested here. Nothing leaves the laptop.

  MUSCLECODE_PRIVATE=1 ~/miniconda3/envs/musclemap/bin/python tools/run_unseen.py "/path/with spaces/Problemas" [--versions config,config_demo] [--variants single,all]
"""
import argparse, os, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUNS = {"config": (REPO, "config"), "config_demo": (REPO, "config_demo")}
CHILD = r'''
import sys
root, cfgdir, variants = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
from pathlib import Path
from musclecode import casetree
if hasattr(casetree, "set_config_dir"):
    casetree.set_config_dir(cfgdir)
from musclecode.config import load_config
from musclecode.case_run import run_case
cfg = load_config(cfgdir); rules = casetree.load_rules()
refs = []
for d in sorted(p for p in Path(root).iterdir() if p.is_dir()):
    r = casetree.scan_series_dir("unseen", d, rules, "u")
    if r is not None: refs.append(r)
print(f"  series found: {len(refs)}; slices {[r.n_slices for r in refs]}")
if len(refs) > 1:
    print(f"  same patient/study identifier: {len({r.patient_key for r in refs}) == 1}; same frame of reference: {len({r.frame_uid for r in refs}) == 1}")
def show(label, group):
    res = run_case(group, cfg, rules=rules)
    gr = sum(r["grade"] is not None for r in res["rows"])
    print(f"  [{label}] graded muscle-sides {gr}/{len(res['rows'])}; stations: " + "; ".join(f"{s['region']} models={s.get('models')} gradable={s.get('gradable')}" for s in res["stations"]))
    for i, m in enumerate(res["ranked"], 1):
        if m.get("disease") is None: print("     no close match"); continue
        print(f"     #{i} {m['disease']:6s} agree {len(m['supports'])}/{m['n']}  p={m['p']:.3f} q={m['q']:.3f} sig={m['significant']}")
if "single" in variants:
    for k, r in enumerate(refs, 1):
        show(f"folder {k} alone", casetree.CaseGroup("unseen", r.patient_key, [r]))
if "all" in variants and len(refs) > 1:
    show("all folders as ONE case", casetree.CaseGroup("unseen", refs[0].patient_key, list(refs)))
'''
ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("--versions", default="config,config_demo"); ap.add_argument("--variants", default="single,all")
a = ap.parse_args()
for v in a.versions.split(","):
    cwd, cfg = RUNS[v]
    print(f"\n=== {v} ({cfg})")
    env = dict(os.environ, PYTHONPATH=str(cwd / "src"), MUSCLECODE_PRIVATE="1")
    subprocess.run([sys.executable, "-c", CHILD, a.root, cfg, a.variants], cwd=cwd, env=env)
