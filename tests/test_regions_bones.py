"""Station regions when the leg is as thick as or thicker than the thigh (calf pseudohypertrophy, DMD): bone-count fallback.
Synthetic stations only (synth_anatomy): thigh = femur + medial femoral vessels, leg = tibia + lateral fibula."""
import copy

import pytest

from musclecode import casetree
from musclecode.dicom_io import Study
from musclecode.synth_anatomy import make_station, write_tree

SP = (6.0, 0.8, 0.8)


def _anat(bone_rule):
    a = copy.deepcopy(casetree.load_rules("config/series_regions.yaml")["anatomy"])
    a["bone_rule"] = bone_rule
    return a


def _feat(region, radius, seq="t1", seed=0):
    v = make_station(region, radius, n_slices=12, spacing=SP, sequence=seq, seed=seed)
    return casetree.limb_features(Study(v, SP, "u", v.shape[0]), _anat(True))


def _stations(*feats, n=12, gap=20.0):
    out, z = [], 2000.0
    for f in feats:
        out.append({"z_max": z, "z_min": z - n * SP[0], **{k: f[k] for k in ("n_components", "limb_area_cm2", "bone_count", "bone_agreement")}})
        z -= n * SP[0] + gap
    return out


@pytest.mark.parametrize("seq", ["t1", "tirm"])
@pytest.mark.parametrize("radius", [25, 40, 55])
def test_thigh_never_counts_two_bones(seq, radius):
    f = _feat("thigh", radius, seq, seed=radius)
    assert f["bone_count"] == 1                    # medial femoral vessels are not taken for a second bone


@pytest.mark.parametrize("seq", ["t1", "tirm"])
@pytest.mark.parametrize("radius", [40, 55])
def test_leg_counts_tibia_and_fibula(seq, radius):
    assert _feat("leg", radius, seq, seed=radius)["bone_count"] == 2


def test_dmd_like_thick_calf_is_resolved_only_with_bone_rule():
    thigh, leg = _feat("thigh", 40, "tirm", 1), _feat("leg", 52, "tirm", 2)
    assert leg["limb_area_cm2"] > thigh["limb_area_cm2"]
    old = casetree.assign_regions(_stations(thigh, leg), _anat(False))
    assert [s["region"] for s in old] == ["limb_unresolved"] * 2          # the bug: area rule cannot place them
    new = casetree.assign_regions(_stations(thigh, leg), _anat(True))
    assert [s["region"] for s in new] == ["thigh", "leg"] and {s["confidence"] for s in new} == {"bone_count"}


def test_normal_anatomy_still_uses_the_area_rule():
    thigh, leg = _feat("thigh", 48, "t1", 3), _feat("leg", 36, "t1", 4)
    for rule in (False, True):
        r = casetree.assign_regions(_stations(thigh, leg), _anat(rule))
        assert [s["region"] for s in r] == ["thigh", "leg"] and {s["confidence"] for s in r} == {"consistent"}


def test_single_station():
    leg, thigh = _feat("leg", 45, "t1", 5), _feat("thigh", 45, "t1", 6)
    assert casetree.assign_regions(_stations(leg), _anat(True))[0]["region"] == "leg"
    assert casetree.assign_regions(_stations(thigh), _anat(True))[0]["region"] == "limb_unresolved"   # 1 bone could be a missed fibula
    assert casetree.assign_regions(_stations(leg), _anat(False))[0]["region"] == "limb_unresolved"


def test_missed_fibula_stays_unresolved_not_wrong():
    """Very small T1 leg: the fibula is under the detection limit -> the station looks like 1 bone. Must stay unresolved, never 'thigh'."""
    thigh, leg = _feat("thigh", 24, "t1", 7), _feat("leg", 26, "t1", 8)
    assert leg["bone_count"] != 2
    thigh["limb_area_cm2"] = leg["limb_area_cm2"] * 0.9                    # force the non-monotonic (DMD-like) situation
    r = casetree.assign_regions(_stations(thigh, leg), _anat(True))
    assert [s["region"] for s in r] == ["limb_unresolved"] * 2


def test_resolve_regions_end_to_end_on_a_written_tree(tmp_path):
    cases = {"dmdlike": [("SER A", "AXIAL T1 TIRM", make_station("thigh", 40, 12, SP, "tirm", 11)),
                         ("SER B", "AXIAL T1 TIRM", make_station("leg", 52, 12, SP, "tirm", 12))]}
    write_tree(tmp_path / "t", cases, spacing=SP)
    for path, want in (("config/series_regions.yaml", ["limb_unresolved"] * 2), ("config_demo/series_regions.yaml", ["thigh", "leg"])):
        rules = casetree.load_rules(path)
        g = casetree.scan_tree(tmp_path / "t", rules)[0]
        assert [r.region for r in casetree.resolve_regions(g, rules)] == want
