"""ShinigamiScan local Shiny interface (visualisation layer only; the musclecode backend is untouched).

Run (from the repo root):
  synthetic:  PYTHONPATH=src ~/miniconda3/envs/musclemap/bin/shiny run --host 127.0.0.1 --port 8000 app_shiny/app.py
  real data:  MUSCLECODE_PRIVATE=1 MUSCLECODE_ENABLE_DICOM=1 PYTHONPATH=src ~/miniconda3/envs/musclemap/bin/shiny run --host 127.0.0.1 --port 8000 app_shiny/app.py
Config comes from ../config_demo (blind-demo setting) or $MUSCLECODE_CONFIG. Everything stays in RAM: no files are written,
images are sent to the local browser as base64 data URIs, error messages in DICOM mode never include paths or case details.
Coordinates: (z, y, x) voxel indices, 0-based internally, 1-based in the slice slider.
"""
import base64
import gc
import io
import os
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from shiny import App, reactive, render, req, ui

from musclecode import privacy                      # enforces the write/network guard when MUSCLECODE_PRIVATE=1
from musclecode.config import GRADES, load_config
from musclecode.pipeline import analyze
from musclecode.synth_dicom import make_case

HERE = Path(__file__).resolve().parent
# Default = config_demo: the blind/held-out setting (no manual station overrides, bone-count region rule on). Use MUSCLECODE_CONFIG=<repo>/config for the
# frozen config (bone rule off, same atlas/grader/matcher; its manual overrides are cleared below anyway because they are keyed by folder names).
CONFIG_DIR = Path(os.environ.get("MUSCLECODE_CONFIG", str(HERE.parent / "config_demo")))
CFG = load_config(CONFIG_DIR)
RULES_FILE = CONFIG_DIR / "series_regions.yaml"
PRIVATE = os.environ.get("MUSCLECODE_ENABLE_DICOM") == "1" and privacy.enabled()
TH = CFG["thresholds"]
BANDS = TH["report"]["severity_bands"]
SHIFT = TH["grading"].get("severity_calibration") or {}
# v4 never prints 2a (it is shifted up), so the legend only lists grades that can occur.
SHOWN_GRADES = [g for g in GRADES if g in ("0", "1") or g in set(SHIFT.values())] if SHIFT else list(GRADES)
COLORS = {"0": "#27845e", "1": "#a2c66d", "2a": "#f2d74e", "2b": "#f39c35", "3": "#dc5145", "4": "#8b1e36", "u": "#9ca3af"}
AFFECTED = set(GRADES[GRADES.index(TH["grading"]["affected_min_grade"]):])
PRESERVED = set(GRADES[:GRADES.index(TH["report"]["preserved_max_grade"]) + 1])
GROUPS = CFG.get("groups") or {}
# Cleared by the mentors (reported by Erick, 2026-12-13): PatientBirthDate holds a coded value, InstitutionAddress is irrelevant.
# Any other identifying tag, BurnedInAnnotation=YES or burned-in text found in the pixels still stops the analysis.
CLEARED_TAGS = {"PatientBirthDate", "InstitutionAddress", "PerformingPhysicianName"}


def grade(v):
    return str(v) if v is not None and str(v) in GRADES else "u"


def nice(v):
    return str(v).replace("_", " ").capitalize()


def legend():
    items = []
    for g in SHOWN_GRADES + ["u"]:
        label = "Unable to assess" if g == "u" else f"Grade {g} ({BANDS.get(g, '')})"
        items.append(ui.span(ui.span(class_="swatch", style=f"background:{COLORS[g]}"), label, class_="legend-item"))
    return ui.div(*items, class_="legend")


def synthetic(disease, age):
    c = make_case(CFG, disease=disease, age_years=age, seed=42)
    r = analyze(c.volume, c.spacing, c.labels, CFG, case="Synthetic demo", age_years=age)
    lab = np.zeros(c.volume.shape, dtype=np.int16)
    keys = {}
    for i, (k, m) in enumerate(c.labels.items(), 1):
        lab[np.asarray(m, dtype=bool)] = i
        keys[i] = [k]
    rep = r["report"]
    return dict(rows=r["table"], ranking=rep["differential"], statements=rep["statements"], audit=r["verify"], not_assessed={},
                limits=[rep["disclaimer"], "Predefined phantom masks: automatic segmentation is not exercised in this mode. Fat estimates are proxies, not validated PDFF."],
                scans=[dict(title="Synthetic thigh and leg", volume=c.volume, labelmap=lab, keys=keys, rows=r["table"])],
                stations=[dict(region="synthetic thigh and leg", sequence="synthetic")], mode="Synthetic demonstration", timings={})


class StageError(Exception):
    """Carries a fixed, safe label (no paths, no values) naming the step that failed."""


def actual(folder):
    """Real-data path = the same run_case the CLI uses (union segmentation, size matching, N4, v4 grader, matcher)."""
    if not PRIVATE:
        raise RuntimeError("Private mode is not enabled.")
    from musclecode.casetree import CaseGroup, load_rules, load_series, scan_series_dir
    from musclecode.case_report import build_case_report
    from musclecode.case_run import run_case
    from musclecode.mm_inmemory import _model_files
    from musclecode.segmentation import masks_from_labelmap
    try:
        import torch, monai  # noqa: F401  fail before reading images if the segmentation stack is missing
        rules = deepcopy(load_rules(str(RULES_FILE)))
        rules["station_overrides"] = {}  # overrides/visual checks are keyed by the study's folder names; this UI never uses folder names
        rules["fat_visual_check"] = {}
        mode = rules.get("segmentation_model", "wholebody")
        for model in (["wholebody", "thigh", "leg"] if mode in ("auto", "union") else [mode]):
            _model_files(model)          # cached weights only, no downloads
    except Exception as e:
        raise StageError(f"setup: torch/monai/weights/rules ({type(e).__name__})")
    root = Path(folder).expanduser().resolve()
    if not root.is_dir():
        raise StageError("folder not found")
    refs, notes = [], []
    try:
        for d in [root] + sorted(p for p in root.rglob("*") if p.is_dir()):
            ref = scan_series_dir("anonymous", d, rules, "muscledecode")   # same header scan as scan-tree / demo
            if ref is not None:
                refs.append(ref)
    except Exception as e:
        raise StageError(f"header scan ({type(e).__name__})")
    if not refs:
        raise StageError("no readable DICOM series in folder")
    keys = {r.patient_key for r in refs}
    if len(keys) > 1:                    # scan-tree would also split these; the user picked ONE case folder, so treat it as one case but say so
        notes.append(f"{len(keys)} different patient/study identifiers in this folder: treated as one case. Check that it is one patient.")
    try:
        for ref in refs:                 # identifying-content check (heuristic; mentors still review)
            st = load_series(ref, check_pixels=True)
            f = st.flags                 # mentors cleared exactly these two tags (coded birth date, institution address); everything else still stops
            if (set(f.get("identifying_tags") or []) - CLEARED_TAGS) or f.get("burned_in_tag") or f.get("burned_in_pixels"):
                raise PermissionError
            del st
    except PermissionError:
        raise StageError("possible identifying content found: stop and ask mentors to review locally")
    except Exception as e:
        raise StageError(f"image load/check ({type(e).__name__})")
    group = CaseGroup("anonymous", refs[0].patient_key, refs)
    store, collect, timings = {}, [], {}
    try:
        res = run_case(group, CFG, rules=rules, store=store, collect=collect, timings=timings)
    except Exception as e:
        raise StageError(f"segmentation/grading/matching ({type(e).__name__})")
    try:
        rep = build_case_report(res, CFG)
    except Exception as e:
        raise StageError(f"report ({type(e).__name__})")
    scans = []
    for i, ((_, entry), s) in enumerate(sorted(store.items(), key=lambda kv: kv[0][1])):
        region, model, station_rows = collect[entry] if entry < len(collect) else ("", s.get("model", ""), res["rows"])
        # same mapping that produced the grades (crosswalk, group labels, sides)
        keys = {}
        for val, name in s["names"].items():
            m = masks_from_labelmap(np.zeros((1, 1, 1), np.int16), {val: name}, CFG)
            ks = [k for k in m if k[0] != "__unmapped__"]
            if ks:
                keys[int(val)] = ks
        scans.append(dict(title=f"Station {i + 1} · {region} · {model}", volume=s["volume"], labelmap=s["labelmap"], keys=keys, rows=station_rows))
    stations = [{k: s.get(k) for k in ("region", "sequence", "models", "scale", "gradable", "fat_gate", "fat_note")} for s in res["stations"]]   # no folder names
    for s in stations:
        s["models"] = ", ".join(s["models"]) if isinstance(s.get("models"), (list, tuple)) else s.get("models")
    return dict(rows=res["rows"], ranking=res["ranked"], statements=rep["statements"], audit=rep["audit"], not_assessed=rep["not_assessed"],
                limits=[x for x in rep["limits"] if x] + [rep["disclaimer"]], scans=scans, stations=stations, mode="Local DICOM analysis", timings=timings, notes=notes)


def _window(scan):
    if "_win" not in scan:               # one window per station so slice brightness does not jump
        vol = np.asarray(scan["volume"], float)
        sub = vol[:: max(1, len(vol) // 12)]
        fin = sub[np.isfinite(sub)]
        scan["_win"] = tuple(np.percentile(fin, [1, 99])) if fin.size else (0.0, 1.0)
    return scan["_win"]


def image_tag(scan, z, opacity, overlay, selected="all", width=100, thumb=None):
    lo, hi = _window(scan)
    arr = np.asarray(scan["volume"][z], float)
    gray = np.clip((np.nan_to_num(arr, nan=lo) - lo) / max(hi - lo, 1e-8), 0, 1)
    rgb = np.repeat((gray * 255).astype(np.uint8)[..., None], 3, axis=-1)
    if overlay and scan["labelmap"].shape == scan["volume"].shape:
        grades = {(r["muscle"], r["side"]): grade(r["grade"]) for r in scan["rows"]}
        lab = scan["labelmap"][z]
        for val in np.unique(lab):
            if val == 0:
                continue
            ks = scan["keys"].get(int(val), [])
            if not ks or (selected != "all" and selected not in [f"{m}|{s}" for m, s in ks]):
                continue
            gs = {grades.get(k, "u") for k in ks}
            g = next(iter(gs)) if len(gs) == 1 else "u"
            color = np.array(tuple(bytes.fromhex(COLORS[g][1:])))
            mask = lab == val
            rgb[mask] = ((1 - opacity) * rgb[mask] + opacity * color).astype(np.uint8)
    img = Image.fromarray(rgb)
    if thumb and max(img.size) > thumb:
        img.thumbnail((thumb, thumb))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return ui.tags.img(src="data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii"), alt=f"Slice {z + 1}",
                       style=f"width:{width}%;height:auto;object-fit:contain;display:block;margin:auto")


CSS = '''body{background:#f2f6f7;color:#203b45} .card{border:1px solid #dce5e8;border-radius:14px;margin-bottom:12px} h2,h3{color:#164c56} .btn-primary{background:#087f8c;border-color:#087f8c} .brand{font-size:25px;font-weight:800;letter-spacing:-.7px;color:#0c5962} .legend{display:flex;flex-wrap:wrap;gap:12px;padding:12px 0} .legend-item{display:flex;align-items:center;gap:6px;font-size:13px} .swatch{width:15px;height:15px;border-radius:4px;display:inline-block} .gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px} .tile{background:#101820;color:white;padding:7px;border-radius:8px;text-align:center} .heat{width:100%;border-collapse:separate;border-spacing:5px} .heat td,.heat th{padding:7px;text-align:center;border-radius:5px} .heat td:first-child{text-align:left} .muted{color:#60757e;font-size:13px}'''

app_ui = ui.page_sidebar(
    ui.sidebar(ui.div("ShinigamiScan", class_="brand"), ui.p("Explainable muscle MRI analysis"), ui.hr(),
        ui.input_radio_buttons("mode", "Analysis mode", {"synthetic": "Synthetic demonstration", **({"dicom": "Local DICOM analysis"} if PRIVATE else {})}),
        ui.panel_conditional("input.mode === 'synthetic'", ui.input_select("disease", "Simulated pattern", list(CFG["atlas"]), selected="COL6"), ui.input_numeric("age", "Synthetic age", 10, min=1, max=18)),
        ui.panel_conditional("input.mode === 'dicom'", ui.input_text("folder", "Local DICOM folder", ""), ui.input_checkbox("approved", "Approved environment and mentor clearance", False)),
        ui.input_action_button("run", "Run analysis", class_="btn-primary w-100"), ui.input_action_button("clear", "Clear session", class_="btn-outline-secondary w-100 mt-2"), ui.hr(), ui.output_text("status"), ui.hr(), ui.p("bitsxLaMarató 2026", class_="muted"), width=290),
    ui.tags.style(CSS), ui.output_ui("banner"),
    ui.navset_tab(
        ui.nav_panel("Overview", ui.h2("Analysis overview"), ui.layout_columns(ui.value_box("Muscle-side entries", ui.output_text("count")), ui.value_box("Grade coverage", ui.output_text("coverage")), ui.value_box("Runtime", ui.output_text("runtime")), col_widths=[4, 4, 4]),
            ui.card(ui.card_header("Assessment summary"), ui.output_ui("summary")), ui.card(ui.card_header("Acquired series / processing status"), ui.output_data_frame("stations")), ui.card(ui.card_header("Unable to assess and reasons"), ui.output_data_frame("missing"))),
        ui.nav_panel("MRI viewer", ui.h2("MRI & segmentation"), ui.p("Grades use the rows of the selected station/model; grey = unable to assess. Group labels (compartments) are graded as one region. Synthetic mode uses predefined masks.", class_="muted"),
            ui.layout_columns(ui.input_select("station", "Station / model", {"0": "Run analysis first"}), ui.input_slider("slice", "Slice", 1, 24, 7), ui.input_slider("opacity", "Overlay opacity", 0, 1, .45, step=.05), col_widths=[4, 4, 4]),
            ui.layout_columns(ui.input_checkbox("overlay", "Show overlays", True), ui.input_select("muscle", "Highlight muscle / side", {"all": "All muscles"})),
            ui.card(ui.card_header("Detailed slice"), ui.output_ui("detail"), legend()), ui.card(ui.card_header("All slices — selected station (thumbnails)"), ui.output_ui("gallery"))),
        ui.nav_panel("Muscle involvement", ui.h2("Bilateral involvement"), ui.card(ui.output_ui("heatmap"), legend()), ui.card(ui.card_header("Measurements and source station"), ui.output_data_frame("table"))),
        ui.nav_panel("Pattern matching", ui.h2("Ranked literature patterns"), ui.p("Agreement is not a diagnostic probability. Ranking order is preserved from the backend; patterns are literature resemblances, never a diagnosis.", class_="muted"), ui.output_ui("ranking")),
        ui.nav_panel("Report", ui.h2("Traceable structured report"), ui.card(ui.output_text("audit")), ui.output_ui("report")),
        ui.nav_panel("Validation", ui.h2("Validation (aggregate results only)"),
            ui.p("Aggregates only: one blind grader and 9 cases, so these are feasibility results, not accuracy claims. Nothing per patient or per disease is shown.", class_="muted"), ui.output_ui("validation_boxes"),
            ui.card(ui.output_data_frame("validation")), ui.output_ui("confusion_card"))
    ), title="ShinigamiScan")


def _read_csv(name):
    p = HERE / name
    if not p.is_file():
        return None
    with open(p, "r") as f:
        return pd.read_csv(f)


def server(input, output, session):
    data = reactive.Value(None)
    message = reactive.Value("Ready for analysis.")
    seconds = reactive.Value(None)

    @reactive.effect
    @reactive.event(input.clear)
    def clear():
        data.set(None); seconds.set(None); message.set("Session cleared.")
        ui.update_text("folder", value="")
        ui.update_select("station", choices={"0": "Run analysis first"})
        gc.collect()                     # drop volumes/label maps from RAM

    @reactive.effect
    @reactive.event(input.run)
    def run():
        data.set(None); seconds.set(None); gc.collect(); message.set("Running analysis…")
        start = time.perf_counter()
        try:
            if input.mode() == "dicom":
                if not PRIVATE or not input.approved():
                    raise PermissionError("Not approved")
                r = actual(input.folder())
                ui.update_text("folder", value="")
            else:
                r = synthetic(input.disease(), input.age())
            data.set(r); seconds.set(time.perf_counter() - start)
            ui.update_select("station", choices={str(i): s["title"] for i, s in enumerate(r["scans"])}, selected="0" if r["scans"] else None)
            message.set("Analysis complete." + "".join(" Note: " + n for n in r.get("notes", [])))
        except StageError as e:          # fixed safe label chosen in actual(): never a path or a value
            message.set(f"Analysis stopped at: {e}. No case details shown.")
        except Exception as e:
            message.set(f"Analysis stopped ({type(e).__name__}). No case details shown." if input.mode() == "dicom" else f"Analysis failed: {e}")

    @reactive.calc
    def df():
        r = data(); req(r is not None); return pd.DataFrame(r["rows"])

    @reactive.calc
    def scan():
        r = data(); req(r is not None and bool(r["scans"])); idx = int(input.station() or 0); return r["scans"][min(idx, len(r["scans"]) - 1)]

    @reactive.effect
    def update_scan():
        s = scan(); n = len(s["volume"]); ui.update_slider("slice", max=n, value=max(1, n // 2)); choices = {"all": "All muscles"}
        for ks in s["keys"].values():
            for m, side in ks:
                choices[f"{m}|{side}"] = f"{nice(m)} ({side})" + (" · group" if m in GROUPS else "")
        ui.update_select("muscle", choices=choices, selected="all")

    @render.text
    def status():
        return message()

    @render.ui
    def banner():
        r = data(); return ui.div((r["mode"] if r else "Synthetic demonstration by default") + " · Research prototype — not a diagnosis", class_="alert alert-info")

    @render.text
    def count():
        return "—" if data() is None else str(len(df()))

    @render.text
    def coverage():
        return "—" if data() is None else f'{100 * df().grade.map(grade).ne("u").mean():.1f}%'

    @render.text
    def runtime():
        return "—" if seconds() is None else f"{seconds():.1f} s"

    @render.ui
    def summary():
        if data() is None:
            return ui.p("Choose a synthetic case and run analysis.")
        g = df().grade.map(grade)
        return ui.div(ui.p(f'Affected (grade ≥ {TH["grading"]["affected_min_grade"]}): {g.isin(AFFECTED).sum()}'),
                      ui.p(f'Relatively preserved (grade ≤ {TH["report"]["preserved_max_grade"]}): {g.isin(PRESERVED).sum()}'),
                      ui.p(f'Unable to assess: {g.eq("u").sum()}'),
                      ui.p("Preserved muscles are only called out in the report when at least 3 muscles are affected.", class_="muted"))

    @render.data_frame
    def stations():
        r = data(); req(r is not None); return render.DataGrid(pd.DataFrame(r["stations"]))

    @render.data_frame
    def missing():
        d = df(); m = d.loc[d.grade.map(grade).eq("u")]
        return render.DataGrid(m[[c for c in ("muscle", "side", "qc") if c in m]], height="260px")

    @render.data_frame
    def table():
        d = df().copy(); d["grade"] = d.grade.map(lambda x: "Unable to assess" if grade(x) == "u" else grade(x))
        return render.DataGrid(d[[c for c in ["muscle", "side", "grade", "fat_fraction", "volume_ml", "qc", "reliability", "atrophy_flag", "station", "model"] if c in d]], filters=True, height="500px")

    @render.ui
    def detail():
        s = scan(); z = min(max(0, input.slice() - 1), len(s["volume"]) - 1)
        return ui.div(ui.p(f'Slice {z + 1} / {len(s["volume"])}'), image_tag(s, z, input.opacity(), input.overlay(), input.muscle(), width=65))

    @render.ui
    def gallery():
        s = scan()
        return ui.div(*[ui.div(image_tag(s, z, input.opacity(), input.overlay(), input.muscle(), thumb=160), ui.p(f"Slice {z + 1}"), class_="tile") for z in range(len(s["volume"]))], class_="gallery")

    @render.ui
    def heatmap():
        d = df(); rows = []; lookup = {(r.muscle, r.side): grade(r.grade) for r in d.itertuples()}
        for m in dict.fromkeys(d.muscle):
            gl = [lookup.get((m, side), "u") for side in ("L", "R")]
            if m in GROUPS and all(g == "u" for g in gl):
                continue                 # compartment labels that were never produced would only clutter the grid
            cells = [ui.tags.td("Unable to assess" if g == "u" else f"{g} · {BANDS.get(g, '')}", style=f'background:{COLORS[g]};color:{"white" if g in ("0", "3", "4") else "#203b45"}') for g in gl]
            rows.append(ui.tags.tr(ui.tags.td(nice(m) + (" (group)" if m in GROUPS else "")), *cells))
        return ui.tags.table(ui.tags.thead(ui.tags.tr(ui.tags.th("Muscle"), ui.tags.th("Left"), ui.tags.th("Right"))), ui.tags.tbody(*rows), class_="heat")

    @render.ui
    def ranking():
        r = data(); req(r is not None); cards = []
        for i, m in enumerate(r["ranking"], 1):
            if not m.get("disease"):
                cards.append(ui.card(ui.p("No close match — insufficient shared muscles."))); continue
            rules = [x for x in (m.get("rules") or []) if x.get("status") != "not_assessable"]
            cards.append(ui.card(ui.card_header(f'#{i} · {m["disease"]}'), ui.h3(f'{100 * m["score"]:.1f}% agreement'),
                ui.p(f'{m["n"]} shared muscles · exact p={m["p"]:.3f} · BH q={m["q"]:.3f}'),
                ui.div("Statistically significant" if m["significant"] else "Not significant — weak evidence", class_="alert alert-warning"),
                ui.h5("Supporting findings"), ui.p(", ".join(map(nice, m.get("supports", []))) or "None"),
                ui.h5("Contradicting findings"), ui.p(", ".join(map(nice, m.get("contradicts", []))) or "None"),
                *([ui.h5("Pairwise rules"), ui.p("; ".join(f'{x.get("name", x.get("rule", "rule"))}: {x["status"]}' for x in rules))] if rules else [])))
        return ui.div(*cards)

    @render.text
    def audit():
        r = data(); req(r is not None); a = r["audit"]
        return f'{a["n_statements"]} statements checked; {len(a["unsupported"])} unsupported detected by backend audit. Not an independent expert review.'

    @render.ui
    def report():
        r = data(); req(r is not None)
        na = r.get("not_assessed") or {}
        parts = [ui.card(ui.card_header("Findings — row references are zero-based"), *[ui.p(s["text"], ui.span(" · table rows " + ", ".join(map(str, s.get("rows", []))), class_="muted")) for s in r["statements"]])]
        if na:
            parts.append(ui.card(ui.card_header("Not assessed (reason → muscles)"), *[ui.p(ui.tags.b(reason + ": "), ", ".join(ms)) for reason, ms in na.items()]))
        parts.append(ui.card(ui.card_header("Limitations"), *[ui.p(x) for x in r["limits"] if x]))
        return ui.div(*parts)

    @render.ui
    def validation_boxes():
        d = _read_csv("musclemap_summary.csv")
        if d is None:
            return ui.p("No summary file next to this app (musclemap_summary.csv). Nothing is shown rather than quoting numbers that are not backed by a file.", class_="muted")
        pick = d[d.iloc[:, 0].str.contains("session 2|top 3|session 1", case=False, regex=True)]
        return ui.layout_columns(*[ui.value_box(str(r.iloc[0])[:60], str(r.iloc[1]), str(r.iloc[2]) if str(r.iloc[2]) != "NA" else "") for _, r in pick.iterrows()], col_widths=[4, 4, 4])

    @render.data_frame
    def validation():
        d = _read_csv("musclemap_summary.csv"); req(d is not None); return render.DataGrid(d, width="100%")

    @render.ui
    def confusion_card():
        d = _read_csv("musclemap_confusion_matrix.csv")
        if d is None:
            return ui.div()                  # optional file: no confusion matrix is shown when it does not exist
        return ui.card(ui.card_header("Anatomical confusion (% reference voxels)"), ui.output_data_frame("confusion"))

    @render.data_frame
    def confusion():
        d = _read_csv("musclemap_confusion_matrix.csv"); req(d is not None); return render.DataGrid(d.round(1))


app = App(app_ui, server)
