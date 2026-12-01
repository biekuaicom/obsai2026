# Decompile notes — PCB AR Annotator v0.20.38

Recovered on 2026-12-01 from the packaged Windows exe
`/workspace/obsai-v02038/PCB_AR_Annotator.exe` (PyInstaller PYZ, CPython 3.12,
pyc header 16 bytes). No v0.20.38 source tree was available; GitHub
`biekuaicom/obsai2026` is still v0.13.11 and does not contain `probe_detector`.

## Tooling

- Decompiler: **pycdc-rs 0.8.2** (`ejfkdev/pycdc`, prebuilt `pycdc-x86_64-linux`).
  cmake / g++ were not available via apt; this binary was used instead of
  building Decompyle++.
- Bytecode inspected with Python 3.12.16 (`uv` managed CPython). Do not
  unmarshal these pycs with 3.13.
- Third-party libraries in the PYZ (numpy, cv2, PyQt6, onnxruntime, rapidocr,
  …) were **not** decompiled or copied.

## Result

| Item | Count |
|---|---|
| First-party modules (`pcb_ar/**/*.pyc` + package `__main__`) | 58 |
| `.py` files written under `src/pcb_ar/` | 58 |
| `python3.12 -m py_compile` | 58/58 OK |
| pycdc “Decompyle incomplete” warnings | 6 files (see below) |

Raw pycdc output is kept on the box at
`/workspace/obsai-v02038/decompile_raw/` (not in the tarball).

Version string recovered from `pcb_ar/__init__.py`: originally **0.20.38**.
The probe-release patch in this tree bumps it to **0.20.39**.

`pyproject.toml` is **reconstructed** (it was not in the bundle). Package
name, version, and dependencies were taken from `__init__.py` / `app.py` /
imports (`numpy`, `opencv-python`, `PyQt6`; optional `onnxruntime` +
`rapidocr`). AppConfig fields were recovered from `config.pyc`. Path helpers
were recovered from `paths.pyc`.

## High-confidence modules (edited / verified)

| File | Confidence | Notes |
|---|---|---|
| `pcb_ar/core/probe_detector.py` | **high after repair** | pycdc dropped the body of `ProbeDetector._update` after the first motion check (it became an unconditional “板子在动” return). The missing ~100 lines were reconstructed from 3.12 bytecode (`dis`) and match the original co_varnames / constants / call sequence. `_decide`, `_judge`, `ProbeConfig` decompiled cleanly and were then patched (see `PROBE_FIX.md`). A few older helpers (`_score_regions_inner`) still show awkward `continue` / unreachable-looking lines; they are not on the current tip-based path. |
| `pcb_ar/core/probe_regions.py` | high | Readable; `score_sample` already drops shadow-like pixels and computes NCC. Light typography artifacts (`m[(2, 0)]` instead of `m[2, 0]`) still run. |
| `pcb_ar/ui/main_window.py` probe methods | high | All MainWindow methods listed in the pyc are present. pycdc emitted `None(...)` in place of several method calls (including `statusBar().showMessage` and `QMessageBox.warning`); those in this file were restored from bytecode / neighbouring branches. Trailing `# WARNING: Decompyle incomplete` remains; method inventory is complete through `showEvent`. |
| `pcb_ar/config.py`, `paths.py`, `__init__.py`, `__main__.py`, `app.py` | high | Small cleanups: `AppConfig.load` return annotation; duplicate `return path` in `default_project_dir`. |

## Files with pycdc “incomplete” marker

Method names in the pyc were compared to the `.py` tree (top-level + class methods).

| File | Confidence | What failed |
|---|---|---|
| `core/geo.py` | medium-high | Warning at EOF. All 35 functions/classes present. Possible leftover bytecode or a trailing statement pycdc could not emit. |
| `core/bom.py` | medium-high | Same; 14/14 names present. |
| `core/structural_map.py` | medium-high | 31/31 names present. One failed-match return was `None(...)` instead of `StructuralMatch(...)`; restored to `ok=False` with the computed scores. |
| `ui/overlay.py` | medium-high | 79/80 name match (likely a nested helper). `set_stale` had `None(1.0)` → restored to `self.setOpacity(1.0)`. |
| `ui/main_window.py` | medium-high | See above; probe path cleaned. Other areas may still have decompiler style (`continue` at end of loops, stringy annotations). |
| `core/sparse_capture.py` | medium | Largest module (~226 KB / 4422 lines). Top-level methods are present; pycdc missed some **nested** helpers (`_estimate_k1.cost`, `_masked_ncc.corr` / `.fft`, `_refine_poses_global._rms`, `_text_anchor_points._usable`). Treat photo/scan capture code as needing a careful review before a PR that touches stitching. |

## Other residual decompiler style (not exhaustively cleaned)

- Quoted annotations (`x: 'int' = 1`) and occasional `hsv[(..., 1)]` / `m[(0, 0)]` indexing.
- `continue` as the last statement of a loop.
- Unusual `if not a: if b: continue` that almost certainly meant `if a or b: continue` in a few places (e.g. `_ensure_samples` mask setup). Behaviour of those spots was not re-verified against bytecode except `ProbeDetector._update` and `_decide`.
- No original comments, type comments, tests, or packaging files existed in the pycs; comments in edited probe files were added in this recovery.

## What is not in this tree

- Packaged assets (`assets/app.png`, models, sounds) were not inside the PYZ pyc extract used here.
- Tests, scripts, and docs other than the two already copied (`docs/03_使用指南.md`, `docs/19_AI.md`) were not invented from bytecode.
