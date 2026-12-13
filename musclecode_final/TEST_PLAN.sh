#!/usr/bin/env bash
# Ordered test plan for the segmentation fixes. Everything prints on THIS screen only; nothing is written. Press Enter between steps.
# Usage: bash TEST_PLAN.sh [path to casos folder]      (default: <ROOT>)
set -u
DATA="${1:-<ROOT>}"
PY="$HOME/miniconda3/envs/musclemap/bin/python"
cd "$(dirname "$0")"
run() { MUSCLECODE_PRIVATE=1 PYTHONPATH=src "$PY" -m musclecode "$@" 2> >(grep -v -i "warn\|getDeviceCount" >&2); }
pause() { echo; read -r -p "--- press Enter for the next step (Ctrl+C to stop) ---" _; echo; }

echo "STEP 0  unit tests on synthetic data (should end with 'passed')"
PYTHONPATH=src .venv/bin/python -m pytest -q -p no:cacheprovider 2>&1 | tail -3
pause

echo "STEP 1  where does segmentation fail? whole-body model vs union (dedicated + whole-body), per case. Read 'GRADABLE' per model."
for d in col6 dmd lama2 lmna ryr1 sma tk2 tpm3 ttn; do
  echo "=================== $d : whole-body"; run diagnose "$DATA" --disease "$d" --models wholebody | grep -E "^station|scale|labels found"
  echo "=================== $d : union";      run diagnose "$DATA" --disease "$d" --models union     | grep -E "^station|scale|labels found"
done
pause

echo "STEP 2  size-target sweep on the small child (RYR1): how many muscles become gradable at each target? (choose by looking in step 3, not by this number)"
run diagnose "$DATA" --disease ryr1 --models union --sweep "thigh=100,115,130,150;leg=80,95,110" | grep -E "^station|target"
pause

echo "STEP 3  LOOK at the outlines (visual QC). seg-view opens a window per series: close it to continue. Check names fit anatomy, left/right correct, no big drift."
echo "        Thigh series of RYR1 with the thigh model, then its leg series with the leg model:"
T=$(ls -d "$DATA"/ryr1/*/ | head -1); L=$(ls -d "$DATA"/ryr1/*/ | tail -1)
run seg-view "$T" --region thigh
run seg-view "$L" --region leg
echo "Now EDIT config/series_regions.yaml: set the thigh/leg numbers under segmentation_scale and 'segmentation_model: union' (or wholebody / auto) from what you SAW."
echo "LOCK THEM NOW: do not change them after seeing any match result."
pause

echo "STEP 4  full run with the locked settings: coarse totals only (counts under 3 are hidden)"
run analyze-tree "$DATA" --summary
pause

echo "STEP 5  look at one case end to end: picture with the top-3 candidates, then the one-page report"
run show-why "$DATA" --disease lmna
run case-report "$DATA" --disease lmna | head -60
pause

echo "STEP 6 (optional)  re-check the fat grader on the FINAL masks: grade a fresh blind sample (new seed). Print the config hash and note it."
run blind-grade "$DATA" --n 40 --seed 6
