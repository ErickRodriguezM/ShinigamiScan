"""CLI. Prints aggregates and config findings only; never per-patient values.

  python -m musclecode validate [--config config]
  python -m musclecode benchmark [--n 2] [--shift 0] [--erode 0]     (synthetic phantoms)
  python -m musclecode public-eval [--scenario full|feet_to_pelvis|hard]   (public Dryad MYO-Share score table)
  python -m musclecode scan-tree ROOT [--include-z]         (organiser layout <root>/<disease>/<series>/*.dcm: headers only, aggregate summary)
  python -m musclecode make-replica OUT                              (synthetic replica of that layout; public mode only)
  python -m musclecode manual-keys ROOT [--config c]                 (headers only: re-key the folder-keyed manual entries by hashed SeriesInstanceUID)
  python -m musclecode label-stations ROOT                           (shows unresolved stations one by one, asks region in the terminal, prints YAML to paste)
  python -m musclecode show-why ROOT --disease d                       (musclemap env: click-through window, why each candidate disease is proposed)
  python -m musclecode model-compare ROOT                              (musclemap env: grades of the same muscle from the dedicated vs whole-body model, totals only)
  python -m musclecode time-case ROOT --disease d                      (musclemap env: seconds per stage for one case, end to end)
  python -m musclecode demo ROOT                                       (musclemap env: all cases computed once in RAM, then pick a case to show instantly)
  python -m musclecode diagnose ROOT --disease d                       (musclemap env: per station, why muscles are missing; counts only)
  python -m musclecode case-report ROOT [--disease d]                  (musclemap env: one-page report printed on screen)
  python -m musclecode grade-practice [--n 30]                         (synthetic phantoms, true grade shown after each answer: calibrate your eye)
  python -m musclecode blind-grade ROOT [--n 40]                      (musclemap env: you grade random muscles blind; agreement with the tool on screen)
  python -m musclecode analyze-tree ROOT                             (musclemap env: whole pipeline per case in RAM, results on screen only)
  python -m musclecode seg-view SERIES_DIR [--region wholebody|thigh|leg]   (musclemap env: segment in RAM and overlay on a local window; saves nothing)
  python -m musclecode view SERIES_DIR                               (local window with a slice slider; shows only, saves nothing)
  python -m musclecode acq-params SERIES_DIR                         (acquisition parameters of one series: TR/TE/TI, scan options; no patient fields)
  python -m musclecode check-dicom DIR                               (privacy flags per series: tag names + counts only)
"""
import argparse
import json
import sys

from .config import load_config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="musclecode")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate"); v.add_argument("--config", default="config")
    b = sub.add_parser("benchmark"); b.add_argument("--config", default="config")
    b.add_argument("--n", type=int, default=2); b.add_argument("--shift", type=int, default=0); b.add_argument("--erode", type=int, default=0)
    st = sub.add_parser("scan-tree"); st.add_argument("root"); st.add_argument("--include-z", action="store_true"); st.add_argument("--features", action="store_true", help="also print per-station image features (LOCAL ONLY: per-patient numbers)"); st.add_argument("--resolve", action="store_true", help="infer station regions from image geometry (loads one series at a time in RAM)")
    mr = sub.add_parser("make-replica"); mr.add_argument("out"); mr.add_argument("--config", default="config")
    ls = sub.add_parser("label-stations"); ls.add_argument("root")
    mk = sub.add_parser("manual-keys", help="headers only: print the series-key (hashed SeriesInstanceUID) version of the folder-keyed manual entries in --config")
    mk.add_argument("root"); mk.add_argument("--config", default="config")
    cr = sub.add_parser("case-report"); cr.add_argument("root"); cr.add_argument("--disease", default=None); cr.add_argument("--config", default="config")
    mc = sub.add_parser("model-compare"); mc.add_argument("root"); mc.add_argument("--config", default="config")
    tc = sub.add_parser("time-case"); tc.add_argument("root"); tc.add_argument("--disease", required=True); tc.add_argument("--config", default="config")
    dm = sub.add_parser("demo"); dm.add_argument("root"); dm.add_argument("--config", default="config")
    dg = sub.add_parser("diagnose"); dg.add_argument("root"); dg.add_argument("--disease", required=True); dg.add_argument("--config", default="config"); dg.add_argument("--models", default="wholebody", choices=["wholebody", "auto", "union"]); dg.add_argument("--sweep", default=None, help="e.g. thigh=100,115,130;leg=70,80,95 : re-run those regions at each size target, print gradable counts")
    sw = sub.add_parser("show-why"); sw.add_argument("root"); sw.add_argument("--disease", required=True); sw.add_argument("--config", default="config")
    gp = sub.add_parser("grade-practice"); gp.add_argument("--n", type=int, default=30); gp.add_argument("--seed", type=int, default=1); gp.add_argument("--config", default="config")
    bg = sub.add_parser("blind-grade"); bg.add_argument("root"); bg.add_argument("--n", type=int, default=40); bg.add_argument("--seed", type=int, default=1); bg.add_argument("--cap", type=int, default=6); bg.add_argument("--rows", default="all", choices=["all", "single", "group", "mixed", "strata"], help="which rows to sample: mixed = half single muscles, half leg-model group labels; strata = thirds: whole-body single muscles at the NEW size targets, group labels, whole-body single muscles at the OLD targets"); bg.add_argument("--compare-v4", action="store_true", help="paired v3 vs v4 (severity-calibrated) against your grades"); bg.add_argument("--compare", action="store_true", help="also score MuscleMap-style GMM fat estimates against your grades (paired with our method)"); bg.add_argument("--config", default="config")
    at = sub.add_parser("analyze-tree"); at.add_argument("root"); at.add_argument("--config", default="config"); at.add_argument("--summary", action="store_true", help="print ONLY case-count totals (no disease names, no per-case lines)")
    sv = sub.add_parser("seg-view"); sv.add_argument("dir"); sv.add_argument("--region", default="wholebody"); sv.add_argument("--target", type=float, default=None, help="override the limb-size target in mm for this view (preview, does not change the config)")
    vw = sub.add_parser("view"); vw.add_argument("dir")
    ap_ = sub.add_parser("acq-params"); ap_.add_argument("dir")
    c = sub.add_parser("check-dicom"); c.add_argument("dir")
    pe = sub.add_parser("public-eval"); pe.add_argument("--xlsx", default="data_public/dryad/Dryad+data.xlsx"); pe.add_argument("--config", default="config")
    pe.add_argument("--scenario", default="feet_to_pelvis", choices=["full", "feet_to_pelvis", "hard"]); pe.add_argument("--mode", default=None)
    a = ap.parse_args(argv)
    if getattr(a, "config", None):              # region / fat-check rules follow --config too (not only atlas + thresholds)
        from .casetree import set_config_dir
        set_config_dir(a.config)
    if a.cmd == "validate":
        cfg = load_config(a.config)
        for d, at in sorted(cfg["atlas"].items()):
            cells = at["age_bands"]["all"]["cells"]
            print(f"{d:6s} cells={len(cells):2d} E={sum(c['prov'] == 'E' for c in cells.values()):2d} I={sum(c['prov'] == 'I' for c in cells.values()):2d} bands={list(at['age_bands'])}")
        print("config OK")
    elif a.cmd == "benchmark":
        from .pipeline import synthetic_benchmark
        print(json.dumps(synthetic_benchmark(load_config(a.config), n_per_disease=a.n, shift_vox=a.shift, erode=a.erode), indent=1, default=float))
    elif a.cmd == "public-eval":
        from .public_eval import run
        print(json.dumps(run(load_config(a.config), a.xlsx, a.scenario), indent=1, default=float))
    elif a.cmd == "scan-tree":
        from .casetree import scan_tree, summarise, resolve_regions
        groups = scan_tree(a.root)
        if a.resolve:
            for g in groups:
                resolve_regions(g)
        print(json.dumps(summarise(groups, include_z=a.include_z, include_features=a.features), indent=1))
    elif a.cmd == "make-replica":
        from .synth_tree import make_replica
        print(json.dumps(make_replica(a.out, load_config(a.config)), indent=1))
    elif a.cmd == "manual-keys":       # local only: reads headers, prints the same entries re-keyed by series (no values beyond what the config holds)
        from .casetree import scan_tree, load_rules
        rules = load_rules()
        for block in ("station_overrides", "fat_visual_check"):
            ent = rules.get(block) or {}
            print(f"{block}:" + ("" if ent else " {}"))
            for g in scan_tree(a.root, rules):
                for r in g.series:
                    k = f"{r.disease}/{r.folder}"
                    if k in ent and r.series_key:
                        print(f'  "{r.series_key}": {ent[k]}   # {k}')
    elif a.cmd == "label-stations":
        import matplotlib.pyplot as plt
        from .casetree import scan_tree, resolve_regions, load_series
        print("For each station: thigh = two big round limbs, ONE central bone; leg = two smaller limbs, TWO bones each (thick tibia + thin fibula);\n"
              "foot/ankle = small, many small bones; pelvis/trunk = ONE wide body. Answer: thigh / leg / foot / trunk / skip.")
        out = []
        for g in scan_tree(a.root):
            resolve_regions(g)
            for r in g.series:
                if r.region in ("limb_unresolved", "unknown"):
                    st = load_series(r, check_pixels=False)
                    n = st.volume.shape[0]
                    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
                    for ax, k in zip(axs, (n // 4, n // 2, 3 * n // 4)):
                        ax.imshow(st.volume[k], cmap="gray"); ax.axis("off")
                    fig.suptitle(f"{r.disease} / {r.folder}"); plt.show(block=False); plt.pause(0.5)
                    try:
                        ans = input(f"{r.disease}/{r.folder} -> ").strip().lower()
                    except EOFError:
                        ans = "skip"
                    plt.close(fig); del st
                    if ans in ("thigh", "leg", "foot", "trunk"):
                        out.append(f'  "{r.series_key or r.disease + "/" + r.folder}": {ans}' + (f'   # {r.disease}/{r.folder}' if r.series_key else ""))
        print("\nPaste this under `station_overrides:` in config/series_regions.yaml (replace the `{}`). Keys are hashed SeriesInstanceUIDs, so they\n"
              "apply to these exact series only (not to another case that reuses the folder name); the comment is for the person editing:")
        print("\n".join(out) if out else "  (nothing labelled)")
    elif a.cmd == "model-compare":     # musclemap env; totals over all cases, no per-case lines
        from .model_compare import compare
        print(json.dumps(compare(a.root, load_config(a.config)), indent=1, default=float))
    elif a.cmd == "time-case":          # musclemap env; stage timings only (no case names, no values)
        import time
        from .casetree import scan_tree
        from .case_run import run_case
        from .case_report import build_case_report, render_case_report
        from .show_why import WhyView, render
        import matplotlib; matplotlib.use("Agg")
        cfg = load_config(a.config)
        g = next(g for g in scan_tree(a.root) if g.disease == a.disease.lower())
        tm, store = {}, {}
        t_all = time.perf_counter()
        res = run_case(g, cfg, store=store, timings=tm)
        t0 = time.perf_counter(); render_case_report(build_case_report(res, cfg), cfg); tm["report"] = time.perf_counter() - t0
        t0 = time.perf_counter(); render(WhyView(res, store, cfg)); tm["picture"] = time.perf_counter() - t0
        tot = time.perf_counter() - t_all
        print(f"stations used {sum(s['used'] for s in res['stations'])}, model passes {len(store)}")
        for k, v in sorted(tm.items(), key=lambda kv: -kv[1]):
            print(f"  {k:18s} {v:7.1f} s")
        print(f"  {'TOTAL':18s} {tot:7.1f} s  ({tot / 60:.1f} min)")
    elif a.cmd == "demo":               # musclemap env: everything in RAM, then pick cases instantly
        from .casetree import scan_tree
        from .case_run import run_case
        from .case_report import build_case_report, render_case_report
        from .show_why import launch
        cfg = load_config(a.config)
        cases = {}
        for g in scan_tree(a.root):
            store = {}
            cases[g.disease] = (run_case(g, cfg, store=store), store)
        names = sorted(cases)
        while True:
            for i, n in enumerate(names, 1):
                print(f"  {i}: {n}")
            ans = input("case number to show (r + number = report, q = quit): ").strip().lower()
            if ans in ("q", ""):
                break
            rep = ans.startswith("r")
            try:
                k = names[int(ans.lstrip("r")) - 1]
            except (ValueError, IndexError):
                continue
            res, store = cases[k]
            if rep:
                print(render_case_report(build_case_report(res, cfg), cfg, title="Case report")); print()
            else:
                launch(res, store, cfg)
    elif a.cmd == "diagnose":         # musclemap env; structural counts and public label names only
        from .casetree import scan_tree
        from .diagnose import diagnose_case
        cfg = load_config(a.config)
        for g in scan_tree(a.root):
            if g.disease == a.disease.lower():
                sweep = None
                if a.sweep:
                    sweep = {part.split("=")[0]: [float(x) for x in part.split("=")[1].split(",")] for part in a.sweep.split(";") if "=" in part}
                print("\n".join(diagnose_case(g, cfg, a.models, sweep)))
    elif a.cmd in ("case-report", "show-why"):     # musclemap env; real-case output goes to THIS screen only
        from .casetree import scan_tree
        from .case_run import run_case
        cfg = load_config(a.config)
        for g in scan_tree(a.root):
            if a.disease and g.disease != a.disease.lower():
                continue
            store = {}
            res = run_case(g, cfg, store=store)
            if a.cmd == "case-report":
                from .case_report import build_case_report, render_case_report
                print(render_case_report(build_case_report(res, cfg), cfg, title=f"Case report ({g.disease} folder; label used only for evaluation)")); print()
            else:
                from .show_why import launch
                launch(res, store, cfg)
    elif a.cmd == "grade-practice":     # synthetic phantoms with KNOWN fat fractions: safe to share results
        from .blind_grade import practice
        r = practice(load_config(a.config), a.n, a.seed)
        print(json.dumps(r, indent=1, default=float))
        print("signed error: positive = you graded HIGHER than the true grade, negative = lower")
    elif a.cmd == "blind-grade":      # musclemap env; all in RAM, on screen only
        import matplotlib.pyplot as plt
        from .casetree import scan_tree
        from .case_run import run_case
        from .blind_grade import config_hash, sample_items, show_item, ask, score
        cfg = load_config(a.config)
        print(f"grading config hash: {config_hash(cfg)}   <- write it down; if it differs next time, the cut-offs changed (do not retune after seeing agreement)")
        store, results = {}, {}
        print("segmenting and grading all cases in memory (a few minutes)...")
        for g in scan_tree(a.root):
            results[g.disease] = run_case(g, cfg, store=store, baseline=(a.rows == "strata"))
        items = sample_items(results, a.n, a.seed, a.cap, a.rows)
        print(f"\n{len(items)} muscle-sides to grade, in random order. You will NOT see the tool's grade.\n")
        pairs, cmp_rows, kinds = [], [], []
        for k, it in enumerate(items, 1):
            fig = show_item(it, store, cfg, k, len(items))
            ans = ask(); plt.close(fig)
            if ans == "q":
                break
            if ans != "u":
                pairs.append((it["disease"], it["tool"], ans)); kinds.append((it["disease"], it["tool"], ans, it["kind"]))
                if a.compare or a.compare_v4:
                    from .blind_grade import alt_grades
                    cmp_rows.append((it["disease"], alt_grades(it, store, cfg, "v4" if a.compare_v4 else "mm"), ans))
        if a.compare_v4 and cmp_rows:
            from .blind_grade import score_methods
            print("\nPAIRED v3 vs v4 (on screen; v4 fixed before grading):")
            print(json.dumps(score_methods(cmp_rows, methods=("v3", "v4")), indent=1, default=float))
        elif a.compare and cmp_rows:
            from .blind_grade import score_methods
            print("\nPAIRED COMPARISON OF METHODS (on screen; methods fixed before grading: v3, MuscleMap-style GMM 2-class, GMM 3-class):")
            print(json.dumps(score_methods(cmp_rows), indent=1, default=float))
        if pairs:
            r = score(pairs)
            print("\nON-SCREEN DETAIL (do not share):")
            print(json.dumps(r, indent=1, default=float))
            from .blind_grade import by_kind
            print("\nBY KIND OF ROW (single muscle vs leg-model group label):")
            print(json.dumps(by_kind(kinds), indent=1, default=float))
            print("\nSHAREABLE AGGREGATE:")
            print(f"graded {r['n']} muscle-sides; quadratic-weighted kappa {r['kappa_w']:.2f}; config hash {config_hash(cfg)}")
    elif a.cmd == "analyze-tree":     # run inside the musclemap env; per-case results are printed on THIS screen only
        from .casetree import scan_tree
        from .case_run import run_case
        from .evaluate import topk_check
        cfg = load_config(a.config)
        truth, ranked, diag, qc_hist = [], [], [], {}
        say = (lambda *x, **k: None) if a.summary else print
        for g in scan_tree(a.root):
            res = run_case(g, cfg)
            gr = sum(r["grade"] is not None for r in res["rows"])
            say(f"\n== {g.disease}: stations used {sum(s['used'] for s in res['stations'])}/{len(res['stations'])}, gradable muscle-sides {gr}/{len(res['rows'])}")
            for s in res["stations"]:
                say("   ", s)
            for r in res["ranked"]:
                if r.get("disease") is None:
                    say("   no close match"); continue
                say(f"   {r['disease']:6s} p={r['p']:.3g} q={r['q']:.3g} agree {len(r['supports'])}/{r['n']} sig={r['significant']}"
                    f"  supports={r['supports'][:5]} against={r['contradicts'][:5]}")
            truth.append(g.disease.upper()); ranked.append([r["disease"] for r in res["ranked"] if r.get("disease")])
            from copy import deepcopy
            from .matching import match as _match
            full_cfg = deepcopy(cfg); full_cfg["thresholds"]["matching"]["top_k"] = 99          # diagnostic only: rank of the true disease among all
            allr = [r for r in _match(res["rows"], full_cfg) if r.get("disease")]
            pos = next((i + 1 for i, r in enumerate(allr) if r["disease"] == g.disease.upper()), None)
            tr = next((r for r in allr if r["disease"] == g.disease.upper()), None)
            say(f"   DIAG true disease rank {pos if pos else 'not compared'} of {len(allr)} compared"
                f"; muscles compared for it: {tr['n'] if tr else 0}; max compared for any disease: {max((r['n'] for r in allr), default=0)}")
            for r in res["rows"]:
                q = r["qc"].split(" (")[0].split(":")[0]            # reason category only
                qc_hist[q] = qc_hist.get(q, 0) + 1
            diag.append({"hit": truth[-1] in ranked[-1][:3], "n_true": tr["n"] if tr else None, "grad": gr,
                         "st_used": sum(s["used"] for s in res["stations"]), "st_all": len(res["stations"])})
        tk = topk_check(truth, ranked, n_classes=len(cfg["atlas"]), k=3)
        if a.summary:
            def cnt(f): return sum(1 for d in diag if f(d))
            def sup(k): return "<3" if k < 3 else str(k)           # small-cell suppression: counts under 3 are not printed
            n = len(diag)
            print("SUMMARY (coarse totals; counts under 3 suppressed; no disease names, no per-case lines)")
            print(f"cases: {n}   top-3 hits: {sup(tk['hits'])}   chance rate: {tk['chance']:.2f}")
            low = cnt(lambda d: d["n_true"] is None or d["n_true"] <= 4)
            print(f"true disease compared on <=4 muscles or not at all: {sup(low)} of {n}   compared on >=5 muscles: {sup(n - low)} of {n}")
            gs = [d["grad"] for d in diag]
            print(f"gradable muscle-sides per case (of 50): about {int(round(min(gs), -1))}-{int(round(max(gs), -1))}")
            print(f"stations used: {sup(sum(d['st_used'] for d in diag))} of {sum(d['st_all'] for d in diag)}")
            tot = sum(qc_hist.values())
            print("muscle-sides over all cases by quality-check outcome (rounded to 10, <3 suppressed): " +
                  "; ".join(f"{k}: {('<3' if v < 3 else str(int(round(v, -1))))}" for k, v in sorted(qc_hist.items(), key=lambda kv: -kv[1])) + f"  (total {tot})")
        else:
            print("\n", json.dumps(tk, indent=1, default=float))
    elif a.cmd == "seg-view":       # run inside the musclemap env; segmentation + display are in RAM only
        import numpy as np
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Slider
        from .dicom_io import load_series_dir
        from .mm_inmemory import segment_array, label_names
        st = list(load_series_dir(a.dir, check_pixels=False).values())[0]
        from .mm_inmemory import auto_scale
        from .casetree import load_rules
        rules_ = load_rules(); reg_ = a.region if a.region in ("thigh", "leg") else "default"
        if a.target:
            rules_.setdefault("segmentation_scale", {}).setdefault("target_limb_diameter_mm", {})[reg_] = a.target
        sc, _ = auto_scale(st.volume, st.spacing, reg_, rules_)
        print(f"size matching scale applied: {sc:.2f}")
        seg = segment_array(st.volume, st.spacing, a.region, affine=st.ras_affine, scale=sc)
        names = label_names(a.region)
        ids = [int(i) for i in np.unique(seg) if i]
        print(f"{len(ids)} labels found: " + ", ".join(sorted({names.get(i, str(i)) for i in ids})))
        import colorsys
        from matplotlib.patches import Patch
        lut = np.zeros((int(seg.max()) + 1, 3), np.float32)
        for j, i in enumerate(ids):                                   # golden-ratio hues: neighbouring labels get clearly different colours
            lut[i] = colorsys.hsv_to_rgb((j * 0.618034) % 1.0, 0.85, 0.95)
        vol = st.volume; lo, hi = np.percentile(vol, [1, 99.5])
        fig, ax = plt.subplots(figsize=(11, 6)); plt.subplots_adjust(bottom=0.12, right=0.68)
        def show(k):
            ax.clear(); ax.imshow(vol[k], cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
            rgba = np.zeros(seg[k].shape + (4,), np.float32)          # explicit RGBA: transparent where no label, 40% colour where labelled
            rgba[..., :3] = lut[seg[k]]; rgba[..., 3] = 0.4 * (seg[k] > 0)
            ax.imshow(rgba, interpolation="nearest"); ax.axis("off")
            here = [int(i) for i in np.unique(seg[k]) if i]
            ax.set_title(f"slice {k}: {len(here)} labels, {int((seg[k] > 0).sum())} labelled pixels")
            ax.legend(handles=[Patch(facecolor=lut[i], label=names.get(i, str(i))) for i in here], loc="center left",
                      bbox_to_anchor=(1.02, 0.5), fontsize=7, ncol=1, frameon=False)
        show(0)
        sl = Slider(plt.axes([0.2, 0.04, 0.6, 0.03]), "slice", 0, vol.shape[0] - 1, valinit=0, valstep=1)
        sl.on_changed(lambda v: (show(int(v)), fig.canvas.draw_idle()))
        plt.show()
    elif a.cmd == "view":
        import numpy as np
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Slider
        from .dicom_io import load_series_dir
        studies = list(load_series_dir(a.dir, check_pixels=False).values())
        vol = studies[0].volume                      # in RAM only; the window shows slices, nothing is saved
        fig, ax = plt.subplots(); plt.subplots_adjust(bottom=0.15)
        lo, hi = np.percentile(vol, [1, 99.5])
        im = ax.imshow(vol[0], cmap="gray", vmin=lo, vmax=hi); ax.axis("off")
        sl = Slider(plt.axes([0.2, 0.04, 0.6, 0.03]), "slice", 0, vol.shape[0] - 1, valinit=0, valstep=1)
        sl.on_changed(lambda v: (im.set_data(vol[int(v)]), fig.canvas.draw_idle()))
        plt.show()
    elif a.cmd == "acq-params":
        from pathlib import Path
        import pydicom
        keys = ["SeriesDescription", "ProtocolName", "SequenceName", "ScanningSequence", "SequenceVariant", "ScanOptions", "MRAcquisitionType",
                "RepetitionTime", "EchoTime", "InversionTime", "FlipAngle", "EchoTrainLength", "MagneticFieldStrength", "SliceThickness",
                "SpacingBetweenSlices", "PixelSpacing", "ImageOrientationPatient", "PatientPosition", "ImageType", "Manufacturer"]
        f = next(p for p in sorted(Path(a.dir).rglob("*")) if p.is_file())
        with open(f, "rb") as fh:
            ds = pydicom.dcmread(fh, stop_before_pixels=True)
        for k in keys:                      # acquisition parameters only: no patient, institution, date or ID fields
            if k in ds:
                print(f"{k}: {ds.get(k)}")
    elif a.cmd == "check-dicom":
        from .dicom_io import load_series_dir
        for uid, s in load_series_dir(a.dir).items():
            f = s.flags
            print(f"series ...{uid[-6:]}: slices={s.n_slices} identifying_tags={f['identifying_tags']} burned_in_tag={f['burned_in_tag']} "
                  f"pixel_text_hits={len(f['burned_in_pixels'])} -> {'TELL MENTORS' if s.needs_mentor_review else 'clean (heuristic)'}")


if __name__ == "__main__":
    sys.exit(main())
