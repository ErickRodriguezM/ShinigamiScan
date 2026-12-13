import os
import pytest
from musclecode.pipeline import synthetic_benchmark


def test_benchmark_clean_and_degraded(cfg):
    clean = synthetic_benchmark(cfg, diseases=["TTN", "LMNA", "TK2", "TPM3", "DMD"], n_per_disease=1)
    assert clean["grade_agreement"]["exact"] == 1.0 and clean["unsupported_statements_total"] == 0
    assert clean["differential"]["topk"] >= 0.8
    bad = synthetic_benchmark(cfg, diseases=["TTN", "LMNA", "TK2", "TPM3", "DMD"], n_per_disease=1, shift_vox=8, erode=2)
    assert bad["dice_mean"] < clean["dice_mean"] and bad["grade_agreement"]["exact"] < 1.0   # mask error shows up, separately from grading


def test_streamlit_app_runs():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(os.path.join(os.path.dirname(__file__), "..", "src", "musclecode", "app.py"), default_timeout=180).run()
    assert not at.exception and len(at.tabs) == 4
