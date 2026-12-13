import shutil
import pytest
import yaml
from musclecode.config import atlas_cells, load_config
from musclecode.matching import match
from musclecode.synth import synth_table

MENTOR = {"COL6", "DMD", "LAMA2", "LMNA", "RYR1", "SEPN1", "SMA", "TK2", "TPM3", "TTN"}


def test_all_mentor_diseases_present_and_cited(cfg):
    assert set(cfg["atlas"]) == MENTOR
    for d, a in cfg["atlas"].items():
        for band in a["age_bands"].values():
            for m, c in band["cells"].items():
                assert c["prov"] in ("E", "I") and len(c["source"]) > 10, (d, m)


def test_known_cells(cfg):
    g = lambda d, m, **k: atlas_cells(cfg["atlas"][d], **k).get(m, {}).get("value")
    assert g("TTN", "semitendinosus") == 1 and g("TTN", "sartorius") == 0 and g("TTN", "gracilis") == 0
    assert g("LMNA", "gastrocnemius_medial") == 1 and g("LMNA", "gastrocnemius_lateral") is None   # conflicting in adults
    assert g("LMNA", "gastrocnemius_lateral", age_years=9) == 0 and g("LMNA", "gastrocnemius_lateral", age_years=40) is None
    assert g("TK2", "gracilis") == 1 and g("TK2", "sartorius") == 1          # unlike the other paediatric entities
    assert g("TPM3", "tibialis_posterior") == 1 and g("TPM3", "rectus_femoris") == 0
    assert g("RYR1", "gastrocnemius_lateral") == 1 and g("RYR1", "gastrocnemius_medial") == 0
    assert g("DMD", "semimembranosus") is None                                # conflicting sources: deliberately omitted
    assert g("COL6", "rectus_femoris") is None                                # intra-muscle sign, not a scalar


def test_age_band_overlay(cfg):
    assert atlas_cells(cfg["atlas"]["DMD"], age_years=3)["adductor_longus"]["value"] == 0
    assert "adductor_longus" not in atlas_cells(cfg["atlas"]["DMD"], age_years=10)


def test_inferred_cells_excluded_from_matching_by_default(cfg):
    th = cfg["thresholds"]["matching"]
    assert th["use_prov"] == ["E"]
    rows = [{"muscle": "gastrocnemius_medial", "side": "L", "grade": "4"}, {"muscle": "gastrocnemius_lateral", "side": "L", "grade": "4"}]
    # TPM3 gastrocnemii are prov I: they must not count as shared muscles
    res = match(rows, cfg)
    assert res[0].get("disease") is None or all(r["disease"] != "TPM3" or "gastrocnemius_lateral" not in r["supports"] + r["contradicts"] for r in res)


def test_each_atlas_ranks_itself_in_top3_without_noise(cfg):
    for d in cfg["atlas"]:
        if len(atlas_cells(cfg["atlas"][d])) < cfg["thresholds"]["matching"]["min_shared_muscles"]:
            continue
        top = [r["disease"] for r in match(synth_table(cfg, d, noise=0.0), cfg)]
        assert d in top, (d, top)


def _write(tmp_path, atlas):
    root = tmp_path / "config"; shutil.copytree("config", root)
    (root / "atlas" / "bad.yaml").write_text(yaml.safe_dump(atlas))
    return root


@pytest.mark.parametrize("atlas,frag", [
    ({"disease": "X", "age_bands": {"all": {"cells": {"soleus": {"value": 1, "prov": "E"}}}}}, "source"),
    ({"disease": "X", "age_bands": {"all": {"cells": {"soleus": {"value": 2, "prov": "E", "source": "s"}}}}}, "value"),
    ({"disease": "X", "age_bands": {"child": {"cells": {}}}}, "'all'"),
    ({"disease": "X", "age_bands": {"all": {"cells": {}}, "c": {"age_years": [9, 3], "cells": {}}}}, "age_years"),
])
def test_validator_names_file_and_problem(tmp_path, atlas, frag):
    with pytest.raises(ValueError) as e:
        load_config(_write(tmp_path, atlas))
    assert "bad.yaml" in str(e.value) and frag in str(e.value)


def test_bad_fat_cuts_rejected(tmp_path):
    root = tmp_path / "config"; shutil.copytree("config", root)
    t = yaml.safe_load((root / "thresholds.yaml").read_text())
    t["grading"]["fat_fraction_cuts"]["2b"] = 0.01
    (root / "thresholds.yaml").write_text(yaml.safe_dump(t))
    with pytest.raises(ValueError, match="increasing"):
        load_config(root)


def test_compartment_expansions_are_inferred_not_extracted(cfg):
    c = atlas_cells(cfg["atlas"]["DMD"])
    assert c["soleus"]["prov"] == "I" and c["peroneus"]["prov"] == "I" and c["tibialis_anterior"]["prov"] == "I"
    assert c["vastus_lateralis"]["prov"] == "E"        # 'quadriceps' is a group name that lists its members


def test_pairwise_rules(cfg):
    from musclecode.matching import eval_rules
    def rows(**g):
        return [{"muscle": m, "side": "L", "grade": v} for m, v in g.items()]
    rules = cfg["atlas"]["TTN"]["rules"]
    ev = {r["id"]: r["status"] for r in eval_rules(rows(semitendinosus="3", semimembranosus="1", biceps_femoris_long="2a"), rules)}
    assert ev == {"ST_gt_SM": "satisfied", "ST_gt_BF": "satisfied"}
    ev = {r["id"]: r["status"] for r in eval_rules(rows(semitendinosus="2a", semimembranosus="2a"), rules)}
    assert ev == {"ST_gt_SM": "violated", "ST_gt_BF": "not_assessable"}
    ev = {r["id"]: r["status"] for r in eval_rules(rows(semimembranosus="3", semitendinosus="1", gastrocnemius_medial="2a", gastrocnemius_lateral="2a"), cfg["atlas"]["LMNA"]["rules"])}
    assert ev["SM_gt_ST"] == "satisfied" and ev["GM_ge_GL"] == "satisfied"


def test_bad_rule_rejected(tmp_path):
    root = tmp_path / "config"; shutil.copytree("config", root)
    (root / "atlas" / "bad.yaml").write_text(yaml.safe_dump({"disease": "X", "age_bands": {"all": {"cells": {}}},
                                                           "rules": [{"id": "r", "a": "soleus", "b": "nope", "op": "gt", "prov": "E", "source": "s"}]}))
    with pytest.raises(ValueError, match="rule r"):
        load_config(root)
