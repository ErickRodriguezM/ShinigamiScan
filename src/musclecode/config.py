"""Load and validate editable config. Errors name the file and the cell.

Atlas schema (config/atlas/<disease>.yaml): age_bands.<name>.cells.<muscle> = {value: 0|1, prov: E|I, source, note}.
A band may carry age_years: [lo, hi]. The band named "all" is the base; other bands overlay it.
"""
from pathlib import Path
import yaml

GRADES = ["0", "1", "2a", "2b", "3", "4"]


def _load(p: Path):
    with open(p) as f:
        return yaml.safe_load(f)


def _validate_atlas(p: Path, a: dict, names: set) -> None:
    if not isinstance(a, dict) or "disease" not in a:
        raise ValueError(f"{p.name}: missing 'disease'")
    bands = a.get("age_bands") or {}
    if "all" not in bands:
        raise ValueError(f"{p.name}: needs an 'all' age band (base cells)")
    for band, b in bands.items():
        ar = b.get("age_years")
        if ar is not None and not (isinstance(ar, list) and len(ar) == 2 and ar[0] < ar[1]):
            raise ValueError(f"{p.name}: band '{band}' age_years must be [lo, hi] with lo < hi")
        for m, c in (b.get("cells") or {}).items():
            if m not in names:
                raise ValueError(f"{p.name}: unknown muscle '{m}' in band '{band}'")
            if c.get("value") not in (0, 1):
                raise ValueError(f"{p.name}: {m} value must be 0 or 1 (band '{band}')")
            if c.get("prov") not in ("E", "I") or not c.get("source"):
                raise ValueError(f"{p.name}: {m} needs prov E/I and a source (band '{band}')")


def _validate_rules(p: Path, a: dict, names: set) -> None:
    for r in a.get("rules") or []:
        rid = r.get("id", "?")
        if r.get("op") not in ("gt", "ge") or r.get("a") not in names or r.get("b") not in names:
            raise ValueError(f"{p.name}: rule {rid} needs op gt/ge and known muscles a, b")
        if r.get("prov") not in ("E", "I") or not r.get("source") or not isinstance(r.get("margin", 0), (int, float)):
            raise ValueError(f"{p.name}: rule {rid} needs prov E/I, a source and a numeric margin")


def _with_group_cells(cells: dict, groups: dict | None) -> dict:
    """Add a cell for each group whose members ALL have a cell and all agree; prov E only if every member is E. Conflicting groups get no cell."""
    for g, members in (groups or {}).items():
        if g in cells or not all(m in cells for m in members):
            continue
        vals = {cells[m]["value"] for m in members}
        if len(vals) == 1:
            src = "; ".join(sorted({(cells[m].get("source") or "").split(";")[0].split("(")[0].strip() for m in members}))[:120]
            cells[g] = {"value": vals.pop(), "prov": "E" if all(cells[m]["prov"] == "E" for m in members) else "I",
                        "source": f"derived: all of {', '.join(members)} agree ({src})", "note": "group cell, derived at load"}
    return cells


def atlas_cells(atlas: dict, age_years: float | None = None, band: str | None = None, groups: dict | None = None) -> dict:
    """Cells for one disease: base 'all' overlaid by the named band, or by every band whose age_years contains age_years."""
    bands = atlas["age_bands"]
    cells = dict(bands["all"].get("cells") or {})
    if band is not None and band != "all":
        if band not in bands:
            raise KeyError(f"{atlas['disease']}: no band '{band}'")
        cells.update(bands[band].get("cells") or {})
    elif age_years is not None:
        for name, b in bands.items():
            ar = b.get("age_years")
            if name != "all" and ar and ar[0] <= age_years < ar[1]:
                cells.update(b.get("cells") or {})
    return _with_group_cells(cells, groups)


def load_config(root: str | Path = "config") -> dict:
    root = Path(root)
    mfile = root / "muscles.yaml"
    muscles = _load(mfile)
    names = set(muscles["muscles"])
    for ext, target in (muscles.get("crosswalk") or {}).items():
        for t in (target if isinstance(target, list) else [target]):
            if t not in names:
                raise ValueError(f"muscles.yaml: crosswalk '{ext}' -> unknown muscle '{t}'")
    atlas = {}
    for p in sorted((root / "atlas").glob("*.yaml")):
        if p.name.startswith("_"):
            continue
        a = _load(p)
        _validate_atlas(p, a, names)
        _validate_rules(p, a, names)
        atlas[a["disease"]] = a
    th = _load(root / "thresholds.yaml")
    g = th["grading"]
    if g["affected_min_grade"] not in GRADES:
        raise ValueError("thresholds.yaml: affected_min_grade not a valid grade")
    cuts = g.get("fat_fraction_cuts")
    if cuts is not None:
        if list(cuts) != GRADES[1:]:
            raise ValueError(f"thresholds.yaml: fat_fraction_cuts keys must be exactly {GRADES[1:]}")
        vals = [cuts[k] for k in GRADES[1:]]
        if vals != sorted(vals) or not all(0 <= v <= 1 for v in vals):
            raise ValueError("thresholds.yaml: fat_fraction_cuts must be increasing values in [0, 1]")
    groups = muscles.get("groups") or {}
    for gname, members in groups.items():
        if gname not in names or any(m not in names for m in members):
            raise ValueError(f"muscles.yaml: group '{gname}' or one of its members is not in the muscle list")
    return {"muscles": muscles["muscles"], "crosswalk": muscles.get("crosswalk", {}),
            "atlas": atlas, "thresholds": th, "groups": groups}
