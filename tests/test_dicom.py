import random
import subprocess
import sys
import numpy as np
import pytest
from musclecode.dicom_io import burned_in_pixels, identifying_tags, load_series_dir, study_from_datasets
from musclecode.synth_dicom import add_burned_in_text, make_datasets, write_series


def test_roundtrip_order_and_spacing(ttn_case):
    dss = ttn_case.to_datasets()
    random.Random(0).shuffle(dss)                       # slice order must come from position, not file order
    st = study_from_datasets(dss)
    assert st.volume.shape == ttn_case.volume.shape and st.spacing == (8.0, 1.0, 1.0)
    assert np.abs(st.volume - ttn_case.volume).max() < 1.5       # uint16 quantisation only
    assert not st.needs_mentor_review


def test_identifying_metadata_flagged_by_name_only(ttn_case):
    dss = make_datasets(ttn_case.volume[:4], ttn_case.spacing, patient_name="Smith^John", patient_id="X1")
    dss[0].PatientBirthDate = "19800101"
    st = study_from_datasets(dss)
    assert "PatientName" in st.flags["identifying_tags"] and "PatientBirthDate" in st.flags["identifying_tags"]
    assert "Smith" not in str(st.flags) and "1980" not in str(st.flags)       # values never leave the check
    assert st.needs_mentor_review


def test_burned_in_annotation_tag(ttn_case):
    dss = make_datasets(ttn_case.volume[:4], ttn_case.spacing); dss[1].BurnedInAnnotation = "YES"
    assert study_from_datasets(dss).flags["burned_in_tag"]


@pytest.mark.parametrize("where", ["top", "bottom"])
def test_burned_in_pixel_text_detected(ttn_case, where):
    vol = add_burned_in_text(ttn_case.volume[:6], where=where)
    assert burned_in_pixels(vol[3]), "text-like row of saturated blobs should be found"
    assert not burned_in_pixels(ttn_case.volume[3])


def test_placeholder_names_not_flagged():
    from pydicom.dataset import Dataset
    for v in ("", "ANONYMOUS", "anon^anon", "XXXX", "ANONYMOUS^SYNTHETIC"):
        ds = Dataset(); ds.PatientName = v
        assert identifying_tags(ds) == [], v


def test_dir_loading_in_private_mode_is_read_only(tmp_path, ttn_case):
    write_series(make_datasets(ttn_case.volume[:5], ttn_case.spacing), tmp_path / "s")
    code = ("import musclecode.privacy as p\nfrom musclecode.dicom_io import load_series_dir\n"
            f"s=load_series_dir(r'{tmp_path / 's'}'); print(p.enabled(), [v.n_slices for v in s.values()])\n"
            "try:\n open('x.txt','w')\nexcept PermissionError: print('blocked')")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=tmp_path,
                       env={"PYTHONPATH": "src_placeholder", "PATH": "/usr/bin", "MUSCLECODE_PRIVATE": "1"} | {"PYTHONPATH": str(__import__("pathlib").Path("src").resolve())})
    assert "True [5]" in r.stdout and "blocked" in r.stdout, r.stderr
    assert not (tmp_path / "x.txt").exists()


def test_mixed_series_rejected(ttn_case):
    a = make_datasets(ttn_case.volume[:2], ttn_case.spacing); b = make_datasets(ttn_case.volume[:2], ttn_case.spacing)
    with pytest.raises(ValueError, match="series"):
        study_from_datasets(a + b)
