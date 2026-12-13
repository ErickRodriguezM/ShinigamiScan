"""Streamlit viewer. Run (private mode):  MUSCLECODE_PRIVATE=1 streamlit run src/musclecode/app.py

Everything lives in st.session_state / memory. No st.cache_*, no file writes. Uploads stay in memory (BytesIO).
Demo data is synthetic. Uploaded DICOM is shown with the privacy check; grading needs masks, which no segmenter feeds yet.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from musclecode.config import GRADES, load_config            # noqa: E402
from musclecode.dicom_io import group_series, read_blobs, study_from_datasets   # noqa: E402
from musclecode.pipeline import analyze, synthetic_benchmark  # noqa: E402
from musclecode.report import render_text                      # noqa: E402
from musclecode.synth_dicom import make_case                   # noqa: E402
from musclecode import privacy                                 # noqa: E402

CFG_DIR = os.environ.get("MUSCLECODE_CONFIG", os.path.join(os.path.dirname(__file__), "..", "..", "config"))
CMAP = plt.get_cmap("YlOrRd")


def grade_color(g):
    return (0.8, 0.8, 0.8, 1.0) if g is None else CMAP(GRADES.index(g) / (len(GRADES) - 1))


def overlay(slice_img, masks_z, table_by_key, alpha=0.45):
    lo, hi = np.percentile(slice_img, [1, 99.5])
    g = np.clip((slice_img - lo) / max(hi - lo, 1e-6), 0, 1)
    rgb = np.stack([g, g, g], -1)
    for key, m in masks_z.items():
        if m.any():
            col = np.array(grade_color(table_by_key.get(key, {}).get("grade"))[:3])
            rgb[m] = (1 - alpha) * rgb[m] + alpha * col
    return rgb


@st.cache_resource(show_spinner=False)   # in-memory only: config, never case data
def cfg_loaded():
    return load_config(CFG_DIR)


def main():
    st.set_page_config(page_title="MuscleDecode", layout="wide")
    cfg = cfg_loaded()
    st.title("MuscleDecode: muscle MRI grading and report")
    st.caption("Research prototype. Synthetic demo data. Private mode: " + ("ON" if privacy.enabled() else "off (set MUSCLECODE_PRIVATE=1 for case data)"))
    with st.sidebar:
        src = st.radio("Source", ["Synthetic demo", "Upload DICOM (in memory)"])
        if src == "Synthetic demo":
            disease = st.selectbox("Simulated disease", sorted(cfg["atlas"]), index=sorted(cfg["atlas"]).index("TTN"))
            seed = st.number_input("Seed", 0, 9999, 1)
            noise = st.slider("Atlas noise (flip prob.)", 0.0, 0.5, 0.1, 0.05)
            age = st.number_input("Age (years, for atlas bands)", 0.0, 90.0, 8.0)
            key = (disease, seed, noise, age)
            if st.session_state.get("key") != key:
                with st.spinner("Generating phantom and grading..."):
                    c = make_case(cfg, disease, age_years=age, seed=int(seed), noise=noise)
                    res = analyze(c.volume, c.spacing, c.labels, cfg, case="synthetic", age_years=age)
                st.session_state.update(key=key, case=c, res=res, vol=c.volume, masks=c.labels, flags=None)
        else:
            up = st.file_uploader("DICOM slices of ONE series", accept_multiple_files=True)
            if up:
                dss = read_blobs([f.getvalue() for f in up])
                series = group_series(dss)
                if series:
                    uid = st.selectbox("Series", list(series))
                    stdy = study_from_datasets(series[uid], uid)
                    st.session_state.update(key=("upload", uid), case=None, res=None, vol=stdy.volume, masks={}, flags=stdy.flags)
    if "vol" not in st.session_state:
        st.info("Choose a source in the sidebar.")
        return
    vol, masks, res, flags = st.session_state["vol"], st.session_state["masks"], st.session_state["res"], st.session_state["flags"]
    if flags and (flags["identifying_tags"] or flags["burned_in_tag"] or flags["burned_in_pixels"]):
        st.error("Possible identifying content found. Tell the mentors; nothing was saved. Findings: " +
                 f"tags {flags['identifying_tags']}, BurnedInAnnotation={flags['burned_in_tag']}, pixel text {flags['burned_in_pixels']}")
    tab_view, tab_heat, tab_rep, tab_eval = st.tabs(["Viewer", "Heatmap", "Report", "Evaluation (synthetic)"])
    with tab_view:
        z = st.slider("Slice", 0, vol.shape[0] - 1, vol.shape[0] // 4)
        by = {(r["muscle"], r["side"]): r for r in res["table"]} if res else {}
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(overlay(vol[z], {k: m[z] for k, m in masks.items()}, by)); ax.axis("off")
        st.pyplot(fig); plt.close(fig)
        st.caption("Overlay colour = grade (yellow 0 to dark red 4, grey = unable to assess). Image left is the patient's R side in this phantom.")
    with tab_heat:
        if res:
            muscles = [m for m in cfg["muscles"]]
            by = {(r["muscle"], r["side"]): r for r in res["table"]}
            M = np.full((len(muscles), 2), np.nan)
            for i, m in enumerate(muscles):
                for j, s in enumerate(("L", "R")):
                    g = by.get((m, s), {}).get("grade")
                    if g is not None:
                        M[i, j] = GRADES.index(g)
            fig, ax = plt.subplots(figsize=(4, 9))
            im = ax.imshow(M, cmap="YlOrRd", vmin=0, vmax=5, aspect="auto")
            ax.set_yticks(range(len(muscles)), muscles, fontsize=7); ax.set_xticks([0, 1], ["L", "R"])
            cb = fig.colorbar(im, ax=ax, ticks=range(6)); cb.ax.set_yticklabels(GRADES)
            st.pyplot(fig); plt.close(fig)
            st.caption("Blank cells = unable to assess (not imaged, too small, or too few slices).")
        else:
            st.info("No table: uploaded DICOM has no segmentation attached yet.")
    with tab_rep:
        if res:
            st.markdown(render_text(res["report"]))
            st.write(f"Statements: {res['verify']['n_statements']}; unsupported by the table: {len(res['verify']['unsupported'])}")
            st.dataframe(res["table"], width="stretch")
        else:
            st.info("No report without a per-muscle table.")
    with tab_eval:
        st.write("Runs the full pipeline on phantom cases and scores it against the phantom's own truth. Plumbing check, not clinical validation.")
        n = st.slider("Cases per disease", 1, 3, 1)
        shift = st.slider("Mask shift (voxels)", 0, 8, 0)
        if st.button("Run synthetic benchmark"):
            with st.spinner("Running..."):
                st.session_state["bench"] = synthetic_benchmark(cfg, n_per_disease=n, shift_vox=shift, erode=1 if shift else 0)
        if "bench" in st.session_state:
            st.json(st.session_state["bench"], expanded=False)


main()
