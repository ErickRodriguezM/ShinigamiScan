# ShinigamiScan

ShinigamiScan reads a child's lower-limb T1 muscle MRI (anonymised DICOM) and produces, for each muscle and side, a fat-infiltration grade (modified Mercuri scale), an overlay picture, and the top 3 literature disease patterns the scan resembles, with the muscles that support or contradict each one. It is **decision support, not a diagnosis**.

This folder holds code, configuration and tests only: no scans, masks, per-case results, model weights or environments.

**How we built it.** We both wrote and reviewed the code ourselves and with AI assistant (Claude and Chatgpt); segmentation uses the pretrained MuscleMap models (cached weights, no training on case data). Everything runs on our laptop, offline, with `MUSCLECODE_PRIVATE=1` blocking file writes and non-local network (best effort). Public demos use synthetic images only (`make-replica`, `grade-practice`). The final shiny app was written with AI assistants (such as Claude and ChatGPT) and the results were reviewed by us.

## How it works

| # | Step | What it does |
|---|---|---|
| 1 | Load | Reads the DICOM series in memory, read-only. Checks for identifying tags and burned-in text, groups series into stations and works out which body region each one shows (series text, then image geometry). |
| 2 | Segment | Runs MuscleMap in RAM: dedicated thigh and leg models plus the whole-body model (`segmentation_model: union`). Small limbs are scaled up to adult size first, and masks lying on background are rejected. |
| 3 | Map labels | Converts MuscleMap labels to our muscle list (`config/muscles.yaml`). |
| 4 | Grade fat | Grader v4: N4 bias correction, station reference tissue, mean-signal fat fraction, Mercuri cut-offs, a fixed severity shift and a quality check. Fat-suppressed (inversion-recovery) series report "unable to assess" unless a person has checked them on screen. |
| 5 | Match | Compares the affected/spared muscle pattern with a literature atlas of 10 diseases (Fisher test + Benjamini-Hochberg) and keeps the top 3. |
| 6 | Report | A one-page report (technique, coverage, muscles not assessed, findings, match, limitations) and a picture. `verify_report` re-derives every statement from the table and counts the unsupported ones. |

## Folders

- `src/musclecode/`: the pipeline (entry point `python -m musclecode`).
- `config/`: the frozen configuration. `config_demo/`: the setting for any case we have not looked at (no manual per-series entries, bone-count region rule on).
- `config/atlas/<disease>.yaml`: the literature atlas. Each cell carries its source and is marked E (read directly) or I (inferred).
- `app_shiny/`: the viewer (visualisation only; it calls the same backend).
- `tools/`: `run_unseen.py` (a new folder of series) and `myosegmentum_e2e.py` (end-to-end check on public data).
- `tests/`: unit and synthetic end-to-end tests. `TEST_PLAN.sh` runs the checks in order.

## Running it

Python 3.11 with the packages in `requirements.txt`; MuscleMap is installed from source (github.com/MuscleMap/MuscleMap) with its weights fetched once. `ROOT` is `<root>/<disease>/<series folder>/*.dcm`.

```
# synthetic demo (no real data)
PYTHONPATH=src python -m musclecode make-replica OUT
PYTHONPATH=src shiny run --host 127.0.0.1 --port 8000 app_shiny/app.py

# real data, always in private mode
MUSCLECODE_PRIVATE=1 PYTHONPATH=src python -m musclecode demo ROOT --config config_demo
MUSCLECODE_PRIVATE=1 PYTHONPATH=src python -m musclecode case-report ROOT --disease d --config config_demo
MUSCLECODE_PRIVATE=1 PYTHONPATH=src python tools/run_unseen.py "/path/to/folder/of/series/folders"
MUSCLECODE_PRIVATE=1 MUSCLECODE_ENABLE_DICOM=1 PYTHONPATH=src shiny run --host 127.0.0.1 --port 8000 app_shiny/app.py

# tests (case-level tests need torch and MuscleMap)
PYTHONPATH=src python -m pytest -q -p no:cacheprovider tests
```

On a GPU, `MUSCLECODE_INVERT_DEVICE=same MUSCLECODE_MODEL_CACHE=3` makes a case about 3-4 times faster with identical results.

The viewer stops on burned-in text and on identifying tags other than the two the mentors cleared (`CLEARED_TAGS` in `app_shiny/app.py`). The command-line tool has no identifying-content check.

## Results (aggregate only)

- **Data:** 9 real cases, one patient per disease folder, no expert labels. We evaluate with a top-3 check and blind grading by one team member.
- **Segmentation:** after size matching and the union of models, every case has 40 to 50 gradable muscle-sides.
- **Fat grading vs one blind human grader** (weighted kappa): first version 0.36, v2 0.52, v3 0.63-0.69; v4 on the final masks 0.30 and 0.82 in two sessions (the spread is not explained, so we claim no single figure). The tool finds about 85% of affected muscles but calls about 4 in 10 spared muscles affected.
- **Disease ranking:** the right disease is in the top 3 for 5 of 9 cases (chance 2.7; exact p = 0.10). One patient per disease cannot show accuracy.
- **Public check (MyoSegmenTUM, 5 adults):** runs end to end; whole-body Dice 0.74-0.92 by muscle group; the report audit finds 0 unsupported statements. Against Dixon PDFF the fat proxy over-grades (bias +0.27; almost every muscle with PDFF < 10% is graded 2a or worse), partly because that input is not a real T1 TSE.

## Limits

- n = 9 and a single grader; severity is calibrated to that grader.
- The atlas rests on adult-heavy or mixed-age papers and is thin for some diseases.
- Some cases cover only part of the leg; inversion-recovery series need a manual on-screen check before fat can be graded.
- The fat fraction is estimated from T1 signal, not measured with Dixon; it was not validated in children.
- Left/right was not checked independently.

**Next:** a second reader, Dixon fat fractions in children, and more cases per disease.
