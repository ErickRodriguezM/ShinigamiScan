"""Which privacy check fired, and where. Prints tag NAMES, counts, slice indices and image strips only: no tag values, no paths, no pixels.
Usage: MUSCLECODE_PRIVATE=1 PYTHONPATH=src python app_shiny/privacy_report.py CASE_FOLDER
Series are numbered 1..N in sorted folder order (not named). Read-only, nothing is written. Coordinates: slice index is 0-based within the series, sorted by position."""
import sys
from collections import Counter
from pathlib import Path

import pydicom

from musclecode.casetree import load_series, scan_series_dir, load_rules
from musclecode.dicom_io import IDENTIFYING_KEYWORDS, identifying_tags, burned_in_pixels

root = Path(sys.argv[1]).expanduser().resolve()
rules = load_rules(str(Path(__file__).resolve().parent.parent / "config" / "series_regions.yaml"))
n = 0
for d in [root] + sorted(p for p in root.rglob("*") if p.is_dir()):
    ref = scan_series_dir("x", d, rules, "x")
    if ref is None:
        continue
    n += 1
    tagc, bia = Counter(), 0
    for p in ref.paths:
        with open(p, "rb") as f:
            ds = pydicom.dcmread(f, stop_before_pixels=True)
        for t in identifying_tags(ds):
            tagc[t] += 1
        bia += str(ds.get("BurnedInAnnotation", "")).upper() == "YES"
    st = load_series(ref, check_pixels=False)
    # pixel heuristic on EVERY slice here (the app only tests first/middle/last), to see how widespread a hit is
    hits = [(i, h["strip"], h["n_runs"]) for i in range(len(st.volume)) for h in burned_in_pixels(st.volume[i])]
    print(f"series {n}: {len(ref.paths)} slices | identifying tags present (name: slices): {dict(tagc) or 'none'} | BurnedInAnnotation=YES on {bia} slices | "
          f"pixel-text heuristic: {len(hits)} hit(s) on slices {sorted({h[0] for h in hits})[:12]} strips {sorted({h[1] for h in hits})}")
    del st
print("Fired = any of: a tag listed above, BurnedInAnnotation=YES, or a pixel hit on slice first/middle/last. Look at the flagged slices yourself on screen.")
