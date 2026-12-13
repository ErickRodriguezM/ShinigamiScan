import pytest
from musclecode.config import load_config
from musclecode.matching import match
from musclecode.synth import synth_table
import yaml, pathlib

def _cfg(tmp_path):
    import shutil
    root = tmp_path / "config"; shutil.copytree("config", root)
    for f in (root/"atlas").glob("*.yaml"): f.unlink()   # isolate from the real atlases
    cells = {m: {"value": v, "prov": "E", "source": "synthetic test"} for m, v in
             {"sartorius": 1, "gracilis": 0, "rectus_femoris": 0, "soleus": 1, "gluteus_maximus": 1, "adductor_magnus": 1}.items()}
    (root/"atlas"/"toyA.yaml").write_text(yaml.safe_dump({"disease": "toyA", "age_bands": {"all": {"cells": cells}}}))
    inv = {m: {**c, "value": 1 - c["value"]} for m, c in cells.items()}
    (root/"atlas"/"toyB.yaml").write_text(yaml.safe_dump({"disease": "toyB", "age_bands": {"all": {"cells": inv}}}))
    return load_config(root)

def test_match_ranks_true_class_first(tmp_path):
    cfg = _cfg(tmp_path)
    top = match(synth_table(cfg, "toyA", noise=0.0), cfg)
    assert top[0]["disease"] == "toyA" and top[0]["n"] >= 4

def test_bad_muscle_rejected(tmp_path):
    cfg = _cfg(tmp_path)
    p = tmp_path/"config"/"atlas"/"bad.yaml"
    p.write_text(yaml.safe_dump({"disease": "bad", "age_bands": {"all": {"cells": {"nope": {"value": 1, "prov": "E", "source": "x"}}}}}))
    with pytest.raises(ValueError):
        load_config(tmp_path/"config")

def test_private_mode_blocks_write():
    import subprocess, sys
    r = subprocess.run([sys.executable, "-c", "import musclecode.privacy as p; p.enforce(); open('/tmp/x_test','w')"],
                       env={"PYTHONPATH": "src", "PATH": "/usr/bin"}, capture_output=True, text=True)
    assert "write blocked" in r.stderr


def test_group_cells_derived_only_when_members_agree(cfg):
    from musclecode.config import atlas_cells
    g = cfg["groups"]
    tpm3 = atlas_cells(cfg["atlas"]["TPM3"], groups=g)
    assert tpm3["gastrocnemius"]["value"] == 0                      # both heads spared in TPM3
    ryr1 = atlas_cells(cfg["atlas"]["RYR1"], groups=g)
    assert "gastrocnemius" not in ryr1                              # lateral affected, medial spared: no group cell
    assert ryr1["lateral_compartment"]["value"] == 1
