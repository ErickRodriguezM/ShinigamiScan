# ShinigamiScan Shiny viewer

Visualisation only; calls the backend in `src/musclecode` unchanged. Config is read from `../config_demo` (blind-demo setting: no manual station overrides, bone-count region rule on). Override with `MUSCLECODE_CONFIG=<repo>/config` for the frozen config.

Install once (pip is allowed, do it before touching case data): `pip install shiny pillow pandas` in the env you run it from.

Synthetic demo:
```
cd <repo>
PYTHONPATH=src ~/miniconda3/envs/musclemap/bin/shiny run --host 127.0.0.1 --port 8000 app_shiny/app.py
```
Real data (needs the `musclemap` env for torch/monai; DICOM mode appears only with both variables set):
```
MUSCLECODE_PRIVATE=1 MUSCLECODE_ENABLE_DICOM=1 PYTHONPATH=src ~/miniconda3/envs/musclemap/bin/shiny run --host 127.0.0.1 --port 8000 app_shiny/app.py
```
Validation tab shows numbers only if `musclemap_summary.csv` / `musclemap_confusion_matrix.csv` (public adult data) sit next to `app.py`.
