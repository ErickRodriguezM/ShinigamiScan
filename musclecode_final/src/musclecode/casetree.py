"""Loader for the organiser layout  <root>/<disease>/<series folder>/*.dcm  (all read in memory, read-only).

Rules this module enforces (hackathon security doc): files opened 'rb' only; one series in RAM at a time; nothing is written;
output of `summarise()` is aggregate (counts, region labels, coverage in mm) and never carries tag VALUES, names or ids.
The disease label comes from the folder name (organiser convention); region comes from DICOM text fields via
config/series_regions.yaml, falling back to z-order. Patient grouping uses a salted hash of PatientID|StudyInstanceUID that
is never printed in full (only its index within the disease).
Coordinates: z in mm along the patient axis (DICOM LPS, 0-based voxel indices in volumes).
"""
from __future__ import annotations
import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
import pydicom

from . import privacy  # noqa: F401
from .dicom_io import study_from_datasets, Study


@dataclass
class SeriesRef:
    disease: str
    folder: str                      # series folder name (free text from organisers; not patient data)
    paths: list                      # file paths (not read until load())
    patient_key: str                 # salted hash, internal
    frame_uid: str
    n_slices: int
    z_range: tuple                   # (min, max) mm along the patient z axis
    region: str
    sequence: str
    axial: bool
    shape: tuple
    fat: dict = field(default_factory=dict)          # fat-suppression evidence (acquisition parameters only)
    features: dict = field(default_factory=dict)     # image-derived anatomy features (filled by resolve_regions)
    series_key: str = ""                             # "uid:" + salted hash of SeriesInstanceUID: key for manual config entries (manual_entry)


def series_key(series_instance_uid: str, salt: str = "mc-series") -> str:
    """Stable key for one series that does not depend on the folder name and does not put the raw UID in the config."""
    return "uid:" + hashlib.sha256((salt + str(series_instance_uid)).encode()).hexdigest()[:16]


def manual_entry(block: dict | None, ref: "SeriesRef"):
    """Look up a manual config entry (station_overrides, fat_visual_check) for a series. The series key (hashed SeriesInstanceUID)
    is tried first, so an entry survives renamed folders and cannot hit a different case that reuses a folder name (e.g. the
    synthetic replica, or a blind case with the same naming); the old "disease/folder" key still works for existing configs."""
    b = block or {}
    if ref.series_key and ref.series_key in b:
        return b[ref.series_key]
    return b.get(f"{ref.disease}/{ref.folder}")


@dataclass
class CaseGroup:
    disease: str
    patient_key: str
    series: list = field(default_factory=list)


# Where load_rules() looks when no path is given. `python -m musclecode ... --config DIR` points this at DIR/series_regions.yaml
# (set_config_dir), so a demo config (e.g. config_demo/ with empty manual overrides) also controls the region/fat rules.
# Before this, every command read config/series_regions.yaml from the working directory whatever --config said.
RULES_PATH = "config/series_regions.yaml"


def set_config_dir(config_dir) -> str:
    global RULES_PATH
    RULES_PATH = str(Path(config_dir) / "series_regions.yaml")
    return RULES_PATH


def load_rules(path=None) -> dict:
    with open(path or RULES_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _first_match(text: str, rules) -> str:
    t = text.lower()
    for r in rules:
        if any(k.lower() in t for k in r["any"]):
            return r["region"]
    return "unknown"


def _z_and_axial(ds, tol_deg):
    ipp, iop = ds.get("ImagePositionPatient"), ds.get("ImageOrientationPatient")
    if ipp is None or iop is None:
        return None, False
    n = np.cross(np.array(iop[:3], float), np.array(iop[3:], float))
    cosang = abs(n[2]) / (np.linalg.norm(n) or 1.0)
    return float(ipp[2]), bool(np.degrees(np.arccos(min(1.0, cosang))) <= tol_deg)


def fat_suppression(ds, seq: str, rules: dict) -> dict:
    """Is fat probably nulled? Evidence from acquisition tags only [I: thresholds are physics-based guesses, field-strength dependent].
    Fat T1 ~ 250-300 ms, so an inversion time near 0.69*T1 (~150-250 ms) nulls it (STIR/TIRM). TI >> 300 ms (or none) leaves fat bright.
    Returns {"verdict": suppressed|likely_suppressed|not_suppressed|unknown, "ti_ms": float|None, "evidence": [...]}."""
    lo, hi = rules.get("fat_null_ti_ms", [100, 260])
    ti = ds.get("InversionTime")
    ti = float(ti) if ti not in (None, "") else None
    ti_zero = ti is not None and ti <= 0          # 0 ms is not a physical inversion time: placeholder or anonymiser zeroing [I]
    if ti_zero:
        ti = None
    scan = " ".join(str(x) for x in (ds.get("ScanOptions", "") or [])) + " " + str(ds.get("SequenceName", ""))
    ev = []
    if "FS" in scan.upper().split() or "FAT_SAT" in scan.upper() or "SPAIR" in scan.upper():
        ev.append("ScanOptions/SequenceName indicate fat saturation")
    if seq == "stir_tirm":
        ev.append("series text says STIR/TIRM")
    if "IR" in [str(x).upper() for x in (ds.get("ScanningSequence", []) or [])]:
        ev.append("ScanningSequence includes IR (inversion recovery confirmed by tags; TI value may be scrubbed)")
        if seq == "other":
            seq = "stir_tirm"          # IR without fat-null evidence still blocks T1 fat grading
    if ti_zero:
        ev.append("InversionTime tag present but 0 ms (placeholder; cannot judge fat nulling from it)")
    if ti is not None:
        ev.append(f"InversionTime={ti:g} ms " + ("(in fat-null range)" if lo <= ti <= hi else "(outside fat-null range)"))
    if ti is not None and lo <= ti <= hi or any("saturation" in e for e in ev):
        v = "suppressed"
    elif seq == "stir_tirm" and ti is None:
        v = "likely_suppressed"
    elif ti is not None:
        v = "not_suppressed"
    else:
        v = "unknown" if seq == "stir_tirm" else "not_suppressed"
    return {"verdict": v, "ti_ms": ti, "evidence": ev}


def fat_grading_applicable(ref: "SeriesRef", rules: dict | None = None) -> tuple[bool, str]:
    """Gate for T1 fat grading. Fat-suppressed / inversion-recovery series must report 'unable to assess' for fat infiltration."""
    v = ref.fat.get("verdict", "unknown")
    seen = manual_entry((rules or {}).get("fat_visual_check"), ref)
    if seen == "bright" and ref.sequence == "stir_tirm":
        return True, "inversion-recovery series, but a person saw fat bright on screen (manual check, config); fat grading allowed with a caveat in the report [I]"
    if seen == "dark":
        return False, "a person saw fat dark on screen (manual check, config): fat-nulled series, report 'unable to assess' for fat"
    if ref.sequence == "stir_tirm" and v != "suppressed" and ref.features.get("fat_signal") == "fat_bright":
        return True, "TIRM-labelled but fat is bright in the image (subcutaneous ring brighter than core); fat grading allowed with a caveat [I]"
    if v in ("suppressed", "likely_suppressed", "unknown") and ref.sequence == "stir_tirm":
        return False, f"fat-suppressed or inversion-recovery series ({v}); T1 fat grading not valid, report 'unable to assess'"
    return True, "ok"


def scan_series_dir(disease: str, d: Path, rules: dict, salt: str) -> SeriesRef | None:
    """Read headers only (stop_before_pixels) of every file in one series folder."""
    paths, zs, axial_flags, hdr0, keys = [], [], [], None, set()
    for p in sorted(d.iterdir()):
        if not p.is_file():
            continue
        try:
            with open(p, "rb") as f:
                ds = pydicom.dcmread(f, stop_before_pixels=True)
        except Exception:
            continue
        z, ax = _z_and_axial(ds, rules.get("axial_tolerance_deg", 20))
        paths.append(p); axial_flags.append(ax)
        if z is not None:
            zs.append(z)
        keys.add(f"{ds.get('PatientID', '')}|{ds.get('StudyInstanceUID', '')}")
        hdr0 = hdr0 or ds
    if not paths:
        return None
    text = " ".join(str(hdr0.get(k, "")) for k in ("SeriesDescription", "ProtocolName", "BodyPartExamined")) + " " + d.name
    seq = "other"
    for name in ("stir_tirm", "dixon", "t1"):                 # specific contrast first: 'T1 TIRM' must not read as plain t1
        if any(k in text.lower() for k in rules.get("sequence_hints", {}).get(name, [])):
            seq = name; break
    fat = fat_suppression(hdr0, seq, rules)
    key = hashlib.sha256((salt + sorted(keys)[0]).encode()).hexdigest()[:12]
    return SeriesRef(disease, d.name, paths, key, str(hdr0.get("FrameOfReferenceUID", "")), len(paths),
                     (min(zs), max(zs)) if zs else (float("nan"),) * 2, _first_match(text, rules["rules"]), seq,
                     all(axial_flags), (int(hdr0.get("Rows", 0)), int(hdr0.get("Columns", 0))), fat,
                     series_key=series_key(hdr0.get("SeriesInstanceUID", "")) if hdr0.get("SeriesInstanceUID") else "")


def scan_tree(root: str | Path, rules: dict | None = None, salt: str = "mc") -> list[CaseGroup]:
    """Headers only. One CaseGroup per (disease folder, patient key)."""
    rules = rules or load_rules()
    groups: dict[tuple, CaseGroup] = {}
    for dis in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        for sd in sorted(p for p in dis.iterdir() if p.is_dir()):
            ref = scan_series_dir(dis.name.lower(), sd, rules, salt)
            if ref:
                groups.setdefault((ref.disease, ref.patient_key), CaseGroup(ref.disease, ref.patient_key)).series.append(ref)
    return list(groups.values())


def order_stations(series: list[SeriesRef]) -> list[SeriesRef]:
    """Sort by z (feet to head) and relabel 'unknown'/blocked regions as station_k when no text rule matched."""
    s = sorted(series, key=lambda r: r.z_range[0])
    for k, r in enumerate(s):
        if r.region == "unknown":
            r.region = f"station_{k + 1}"
    return s


def load_series(ref: SeriesRef, check_pixels: bool = True) -> Study:
    """Load ONE series into RAM (read-only). Caller must drop the Study when done."""
    dss = []
    for p in ref.paths:
        with open(p, "rb") as f:
            dss.append(pydicom.dcmread(f))
    return study_from_datasets(dss, check_pixels=check_pixels)


def coverage(series: list[SeriesRef]) -> dict:
    """z coverage of a patient's series and gaps/overlaps between consecutive stations (mm). Aggregate only."""
    s = sorted(series, key=lambda r: r.z_range[0])
    gaps = [round(b.z_range[0] - a.z_range[1], 1) for a, b in zip(s, s[1:])]   # >0 gap, <0 overlap
    return {"z_min": s[0].z_range[0], "z_max": s[-1].z_range[1], "stations": len(s),
            "gaps_mm": gaps, "same_frame": len({r.frame_uid for r in s}) == 1}


def stitch(studies: list[Study], refs: list[SeriesRef]) -> Study:
    """Concatenate stations along z when they share in-plane shape and spacing. Overlapping slices: keep the first station's.
    Only valid if the series share a frame of reference [I]; otherwise raises."""
    pairs = sorted(zip(refs, studies), key=lambda t: t[0].z_range[0])
    if len({r.frame_uid for r, _ in pairs}) > 1:
        raise ValueError("series do not share a FrameOfReference; refusing to stitch")
    if len({(s.volume.shape[1:], s.spacing[1:]) for _, s in pairs}) > 1:
        raise ValueError("in-plane shape/spacing differ between stations")
    vols, last_z = [], -np.inf
    for r, s in pairs:
        dz = s.spacing[0]
        z = r.z_range[0] + dz * np.arange(s.n_slices)
        keep = z > last_z + 0.5 * dz
        if keep.any():
            vols.append(s.volume[keep]); last_z = z[keep][-1]
    first = pairs[0][1]
    return Study(np.concatenate(vols), first.spacing, first.series_uid, int(sum(v.shape[0] for v in vols)), first.meta, 
                 {k: (sorted({x for _, s in pairs for x in s.flags[k]}) if k == "identifying_tags" else
                      any(s.flags[k] for _, s in pairs) if k == "burned_in_tag" else
                      [h for _, s in pairs for h in s.flags[k]]) for k in first.flags})


def summarise(groups: list[CaseGroup], include_z: bool = False, include_features: bool = False) -> dict:
    """Aggregate view: per disease, #patient groups, #series, slices per series, regions, axial/sequence.
    z positions are per-patient numbers: off by default; keep them on the closed machine."""
    out: dict = {}
    for g in groups:
        e = out.setdefault(g.disease, {"patients": 0, "series": []})
        e["patients"] += 1
        for r in sorted(g.series, key=lambda r: -r.z_range[1]):   # cranial first
            e["series"].append({"folder": r.folder, "slices": r.n_slices, "region": r.region, "sequence": r.sequence,
                                "axial": r.axial, "shape": r.shape,
                                "fat_suppression": r.fat.get("verdict"), "ti_ms": r.fat.get("ti_ms"),
                                **({"confidence": r.features["confidence"]} if "confidence" in r.features else {}),
                                **({"fat_signal": r.features["fat_signal"]} if "fat_signal" in r.features else {}),
                                **({"features": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.features.items() if k in ("n_components", "limb_area_cm2", "periphery_ratio")}} if include_features else {}),
                                **({"z_mm": [round(r.z_range[0], 1), round(r.z_range[1], 1)]} if include_z else {})})
    return out


# ---------------------------------------------------------------- anatomy-based station regions
def limb_features(study: Study, cfg_anat: dict) -> dict:
    """Image geometry of one station, in RAM only: median number of separate tissue components per slice and the median area of a
    component (cm^2). Components are connected foreground blobs after Otsu on the slice; tiny blobs are dropped.
    Coordinates (z, y, x) 0-based voxel; spacing mm. Heuristic [I]: tuned on synthetic phantoms only."""
    from scipy import ndimage as ndi
    from .grading import otsu
    dz, dy, dx = study.spacing
    n_comp, areas, per = [], [], []
    nb = []
    Z = study.volume.shape[0]
    bone_z = set(range(Z // 4, max(Z // 4 + 1, 3 * Z // 4), 2))           # central half, every 2nd slice
    for zi, sl in enumerate(study.volume):
        if sl.max() <= sl.min():
            continue
        t, _ = otsu(sl.ravel())
        fg = ndi.binary_opening(ndi.gaussian_filter(sl, 1.0) > t, iterations=1)
        fg = ndi.binary_fill_holes(fg)
        lab, n = ndi.label(fg)
        if n == 0:
            continue
        sizes = np.array(ndi.sum(fg, lab, range(1, n + 1)))
        keep = sizes >= cfg_anat.get("min_component_frac", 0.05) * sizes.max()
        big = np.isin(lab, 1 + np.where(keep)[0])
        core = ndi.binary_erosion(big, iterations=6)
        ring = big & ~ndi.binary_erosion(big, iterations=3)
        if core.sum() > 50 and ring.sum() > 50 and np.median(sl[core]) > 0:
            per.append(float(np.median(sl[ring]) / np.median(sl[core])))
        n_comp.append(int(keep.sum())); areas.extend((sizes[keep] * dy * dx / 100.0).tolist())    # mm^2 -> cm^2
        if zi in bone_z and keep.sum() in (1, 2):
            nb.extend(bones_per_limb(sl, lab, 1 + np.where(keep)[0], t, (dy, dx), cfg_anat))
    out = {"n_components": float(np.median(n_comp)) if n_comp else 0.0, "limb_area_cm2": float(np.median(areas)) if areas else 0.0,
           "periphery_ratio": float(np.median(per)) if per else None}
    out.update(bone_summary(nb))
    return out


def bones_per_limb(sl: np.ndarray, lab: np.ndarray, limb_ids, t: float, spacing_yx, cfg_anat: dict | None = None) -> list[int]:
    """Count long-bone cross-sections in each limb of one axial slice: 1 = femur (thigh), 2 = tibia + fibula (leg).
    Cortical bone is a signal void on T1 and on inversion recovery, so a bone is a compact dark blob inside the limb (dark ring + the
    marrow it encloses, filled). Rejects thin fascia (opening after filling), the dark edge of the limb (erosion), small flow voids (size floor) and,
    when both limbs are visible, any second blob that is not LATERAL to the main bone (femoral / popliteal vessels lie medial or
    posterior; the fibula is lateral). Returns one count per limb (0 = no bone found). Heuristic [I]: synthetic phantoms only."""
    from scipy import ndimage as ndi
    c = cfg_anat or {}
    dy, dx = spacing_yx
    px_cm2 = dy * dx / 100.0
    # size floor: absolute (noise) and relative to the limb (a child's fibula is ~1% of the limb section, a flow void ~0.2%) [I]
    min_cm2, min_limb, min_rel = c.get("bone_min_area_cm2", 0.05), c.get("bone_min_limb_frac", 0.004), c.get("bone_min_rel_area", 0.10)
    sm = ndi.gaussian_filter(sl.astype(np.float32), 0.7)
    cents = [ndi.center_of_mass(lab == i) for i in limb_ids]
    mid_x = float(np.mean([cx for _, cx in cents])) if len(cents) == 2 else None
    out = []
    for i, (cy, cx) in zip(limb_ids, cents):
        limb = lab == i
        inner = ndi.binary_erosion(limb, iterations=max(2, int(round(3.0 / max(dx, 1e-3)))))     # ~3 mm off the skin line
        dark = (sm < t) & inner
        blobs = ndi.binary_opening(ndi.binary_fill_holes(dark), iterations=1)   # fill first (T1: thin dark cortex + bright marrow -> disk), then drop thin lines
        bl, n = ndi.label(blobs)
        if n == 0:
            out.append(0); continue
        idx = np.arange(1, n + 1)
        area = np.array(ndi.sum(blobs, bl, idx)) * px_cm2
        com = ndi.center_of_mass(blobs, bl, idx)
        ok = []
        for k in range(n):
            if area[k] < max(min_cm2, min_limb * limb.sum() * px_cm2):
                continue
            m = bl == k + 1
            yy, xx = np.nonzero(m)
            ext_y, ext_x = (yy.max() - yy.min() + 1) * dy, (xx.max() - xx.min() + 1) * dx
            r_eq = np.sqrt(area[k] * 100.0 / np.pi)                                    # mm
            if max(ext_y, ext_x) > 3.0 * r_eq or min(ext_y, ext_x) < 0.8 * r_eq:      # elongated: fascia / septum, not a bone
                continue
            ok.append(k)
        if not ok:
            out.append(0); continue
        main = max(ok, key=lambda k: area[k])
        cnt = 1
        for k in ok:
            if k == main or area[k] < min_rel * area[main]:
                continue
            if mid_x is not None:
                lateral = np.sign(cx - mid_x)                                          # away from the other limb
                if (com[k][1] - com[main][1]) * lateral <= 0:
                    continue                                                           # medial to the main bone: vessels, not fibula
            cnt += 1
        out.append(cnt)
    return out


def bone_summary(counts: list[int]) -> dict:
    """Aggregate per-limb-per-slice bone counts of one station: the modal count among slices where a bone was found and the
    share of those slices that agree. {'bone_count': None} when fewer than 4 usable observations."""
    v = [x for x in counts if x > 0]
    if len(v) < 4:
        return {"bone_count": None, "bone_agreement": None, "bone_n": len(v)}
    vals, freq = np.unique(v, return_counts=True)
    k = int(np.argmax(freq))
    return {"bone_count": int(vals[k]), "bone_agreement": float(freq[k] / len(v)), "bone_n": len(v)}


def fat_signal_verdict(periphery_ratio: float | None) -> str:
    """Image-based check of fat nulling: ratio of the subcutaneous ring signal to the inner-limb median.
    On T1 TSE fat is the brightest tissue so the ring is brighter than the core (ratio well above 1); after fat nulling the ring is dark
    (ratio <= ~1). Cut-offs 1.3 / 1.0 are guesses [I], tuned on nothing real; read the ratio, do not trust the label blindly."""
    if periphery_ratio is None:
        return "unknown"
    return "fat_bright" if periphery_ratio >= 1.3 else ("fat_dark" if periphery_ratio <= 1.0 else "ambiguous")


def assign_regions(stations: list[dict], cfg_anat: dict) -> list[dict]:
    """Pure decision rule. stations: [{z_min, z_max, n_components, limb_area_cm2}] in any order; returns the same list sorted
    cranial->caudal with 'region' and 'confidence' added. z increases toward the head in DICOM patient coordinates (LPS) [E: DICOM std].
    Rules [I]: 1 component => trunk/pelvis (legs not separated); contiguous stations of similar limb area form one block; blocks are
    named thigh, leg, foot from cranial to caudal; confidence 'consistent' only if block areas strictly decrease cranio-caudally.
    A single limb block cannot be placed (thigh vs leg depends on age and coverage) => 'limb_unresolved'.
    Optional (cfg_anat['bone_rule']: true): when that fails, a bone-count fallback (_bone_names) may still name the blocks
    (confidence 'bone_count'); it never changes a station the area rule already named."""
    st = sorted(stations, key=lambda s: -s["z_max"])
    gap, (lo, hi) = cfg_anat.get("continuation_gap_mm", 25), cfg_anat.get("continuation_area_ratio", [0.8, 1.25])
    blocks = []
    for s in st:
        if s["n_components"] < 1.5:
            blocks.append([s]); s["_trunk"] = True; continue
        prev = blocks[-1][-1] if blocks else None
        if prev and not prev.get("_trunk") and prev["z_min"] - s["z_max"] <= gap and lo <= s["limb_area_cm2"] / max(prev["limb_area_cm2"], 1e-6) <= hi:
            blocks[-1].append(s)
        else:
            blocks.append([s])
    names = list(cfg_anat.get("region_order_cranial_to_caudal", ["thigh", "leg", "foot"]))
    limb = [b for b in blocks if not b[0].get("_trunk")]
    areas = [float(np.mean([s["limb_area_cm2"] for s in b])) for b in limb]
    ok = len(limb) >= 2 and all(a > b for a, b in zip(areas, areas[1:])) and len(limb) <= len(names)
    bone = _bone_names(limb, names, cfg_anat) if (not ok and cfg_anat.get("bone_rule", False)) else None
    out = []
    for b in blocks:
        for s in b:
            if s.get("_trunk"):
                s["region"], s["confidence"] = "trunk", "single_component"
            elif bone is not None:
                s["region"], s["confidence"] = bone[limb.index(b)], "bone_count"
            elif len(limb) == 1:
                s["region"], s["confidence"] = "limb_unresolved", "single_block"
            elif ok:
                s["region"], s["confidence"] = names[limb.index(b)], "consistent"
            else:
                s["region"], s["confidence"] = "limb_unresolved", "areas_not_monotonic_or_too_many_blocks"
            out.append(s)
    return out


def _block_bones(block: list[dict], min_agree: float) -> int | None:
    """Bone count of a block of contiguous stations: the count every station with a confident count agrees on, else None."""
    c = {s["bone_count"] for s in block if s.get("bone_count") and (s.get("bone_agreement") or 0) >= min_agree}
    return c.pop() if len(c) == 1 else None


def _bone_names(limb: list[list[dict]], names: list[str], cfg_anat: dict) -> list[str] | None:
    """Fallback when limb area does not decrease cranio-caudally (e.g. calf pseudohypertrophy in DMD makes the leg as thick as or
    thicker than the thigh). Uses the number of long bones per limb: thigh = 1 (femur), leg = 2 (tibia + fibula).
    Asymmetric on purpose: a small fibula can be missed, so ONE bone is never enough to call a station thigh on its own; TWO bones
    (lateral second bone) is positive evidence of leg. Rules [I]:
      - one limb block: 2 bones -> leg; anything else stays unresolved;
      - 2-3 limb blocks named thigh, leg, foot cranial->caudal (the usual order) only if the thigh block has 1 bone and the leg block
        has 2 bones; otherwise unresolved.
    Returns region names per limb block, or None (keep 'limb_unresolved')."""
    agree = cfg_anat.get("bone_min_agreement", 0.7)
    counts = [_block_bones(b, agree) for b in limb]
    if len(limb) == 1:
        return ["leg"] if counts[0] == 2 else None
    if not 2 <= len(limb) <= len(names):
        return None
    if counts[0] == 1 and counts[1] == 2:
        return names[:len(limb)]
    return None


def resolve_regions(group: CaseGroup, rules: dict | None = None) -> list[SeriesRef]:
    """Fill ref.region from anatomy for stations whose text rule gave 'unknown'. Loads one series at a time (RAM), keeps features only.
    Manual overrides in rules['station_overrides'] ('disease/folder' -> region) win. Text-resolved regions are kept unless overridden."""
    rules = rules or load_rules()
    cfg = rules.get("anatomy", {})
    over = rules.get("station_overrides") or {}
    todo = [r for r in group.series if r.region == "unknown" and manual_entry(over, r) is None]
    feats = []
    for r in group.series:
        st = load_series(r, check_pixels=False)
        r.features = limb_features(st, cfg)
        r.features["fat_signal"] = fat_signal_verdict(r.features.get("periphery_ratio"))
        del st
        if r in todo:
            feats.append({"ref": r, "z_min": r.z_range[0], "z_max": r.z_range[1],
                          **{k: v for k, v in r.features.items() if k in ("n_components", "limb_area_cm2", "bone_count", "bone_agreement")}})
    for s in assign_regions([{k: v for k, v in f.items() if k != "ref"} | {"_i": i} for i, f in enumerate(feats)], cfg):
        r = feats[s["_i"]]["ref"]; r.region = s["region"]; r.features["confidence"] = s["confidence"]
    for r in group.series:
        m = manual_entry(over, r)
        if m is not None:
            r.region = m; r.features["confidence"] = "manual_override"
    return sorted(group.series, key=lambda r: -r.z_range[1])
