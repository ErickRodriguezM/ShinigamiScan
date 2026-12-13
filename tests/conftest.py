import pytest
from musclecode.config import load_config
from musclecode.synth_dicom import make_case


@pytest.fixture(scope="session")
def cfg():
    return load_config("config")


@pytest.fixture(scope="session")
def ttn_case(cfg):
    return make_case(cfg, "TTN", seed=1, noise=0.0)
