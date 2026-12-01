# Probe (表笔) detection fix — v0.20.39

## User report

AR-mode probe detection was about 80% accurate, with many false reports.
After the probes had already left the view for a long time, the UI still
showed that probes were detected.

## Root causes (verified in recovered v0.20.38 source)

1. **Status bar hold was not tied to presence.**
   `MainWindow._on_probe_done` called
   `statusBar().showMessage("表笔：…", 6000)` on a new hit, then returned
   immediately when later frames had `hit is None`. The “表笔：R12（左右两端）”
   text therefore stayed for a fixed 6 seconds after the tips left.

2. **Latch release counted worker frames, not wall-clock time.**
   `ProbeConfig.release_grace_frames = 2` incremented only inside
   `ProbeDetector._decide`, which runs in the background worker.
   Combined with “if the previous frame is still running, skip”, two missed
   *detector* frames can span a long wall-clock interval, so `_latched`
   stayed set and the UI could keep treating the component as pressed.

3. **pycdc dropped the second half of `ProbeDetector._update`.**
   The decompiled method always dropped the reference and returned
   `moving` after the shift check. That body was reconstructed from
   bytecode before the behaviour patch (see `DECOMPILE_NOTES.md`).
   Shipping the raw decompile would have broken detection entirely.

Accept thresholds (`ncc_press=0.9`, `confirm_pct=1.0`, `cover_pct=40`,
`tip_margin_px=6`, dwell 0.15 s / 3 frames) were **not** loosened.

## Behaviour changes

Public names, menu item「输入 → AR模式：表笔定位元件」, and 简体中文
strings are unchanged.

### Detector (`pcb_ar/core/probe_detector.py`)

- New `ProbeConfig.release_grace_s = 0.3` (documented “leave ~0.3 s then
  the same component may be reported again”).
- `_decide` unlatches when `now - last_seen_candidate >= release_grace_s`,
  even if only one “no tip” worker result arrives after a long skip.
- Two fast misses inside 0.3 s no longer unlatch early (the old
  `release_grace_frames = 2` would have).
- A late first miss after a busy/skip gap longer than 0.3 s unlatches on
  that single frame.
- Changing to another component still clears the latch immediately.
- `release_grace_frames` is kept on the config object for compatibility
  but is no longer the release authority.

### UI (`pcb_ar/ui/main_window.py`)

- On a hit, the status bar shows `表笔：…` with timeout **0** (stays only
  while we manage it). A short confirmation flash of the box is unchanged.
- When a completed probe frame has no candidate and no hit (tips gone),
  `_clear_probe_hit_ui()` immediately clears that status-bar message and
  `probe_target`. The left-hand debug label「表笔检测：…」still updates
  to the current state (e.g. 就绪); it is a diagnostic overlay, not a
  “detected” lock.
- `_update_probe` also expires a leftover “表笔：…” on wall-clock time
  (`release_grace_s`) when the worker is still busy and no new result has
  arrived. This covers “probes left long ago, UI never got a no-tip
  frame”.
- `_reset_probe` / detect-off / no-project also clear the hit message.
- pycdc `None(...)` artifacts in this file were restored (including
  「AR模式表笔定位已关闭。」).

### Docs / version

- Package version: **0.20.39** (`pcb_ar/__init__.py`, reconstructed
  `pyproject.toml`).
- `docs/03_使用指南.md`: one added bullet under 笔尖判定 describing the
  clearer release behaviour. No unrelated rewrite.

## Tests

`tests/test_probe_release.py` — plain Python, no GUI / OpenCV (the
`_decide` method is loaded from source via AST so the module’s `cv2`
import is not required).

```
python3.12 tests/test_probe_release.py -v
```

11 tests, all passed (2026-12-01, Asia/Shanghai):

- dwell + min frames required before first hit
- repeat only after `repeat_s`
- brief miss inside 0.3 s keeps latch
- **single late miss (0.5 s) unlatches** (this is the old 2-frame bug)
- two fast misses do not unlatch before 0.3 s
- same component can be reported again after release + dwell
- other component unlatches immediately
- UI policy: no tip → clear immediately; candidate/hit → keep
- stale status clears on wall-clock even if the worker is busy

## Residual risk

- **Shadow-as-tip** is still a documented limitation (悬空影子落在两端).
  `score_sample` already zeros shadow-like pixels before the raw / NCC
  confirm; accept thresholds were not tightened further, so faint
  shadow-plus-NCC confirms can still get through. Prefer reject-not-force;
  a future pass can require raw change after shadow removal more strictly.
- Shaft-on-other-pads is already rejected by tip-in-red-box ownership in
  `_judge`; not changed. Residual false reports there would be tip-finder
  errors, not the latch/UI bug.
- `_on_probe_done` still shows the debug overlay whenever a result
  arrives; only the “表笔：…” status and `probe_target` are cleared on
  leave. If a user reads the debug overlay as “detected”, that is
  expected live diagnostics (笔尖 0, 就绪).
- `ProbeDetector._update` was reconstructed from bytecode with high
  confidence, but it has not been run on-camera in this environment (no
  GUI / OpenCV in the test runner). A live AR pass on the original 10
  photos / microscope feed is the real acceptance test.
- The recovered tree is v0.20.38 + this patch. Opening a GitHub PR onto
  `biekuaicom/obsai2026` (still v0.13.11) is a **large** delta: AR mode,
  probe detector, many UI/core modules that do not exist upstream.
  Decompiled modules outside the probe path may still contain pycdc
  artifacts (see `DECOMPILE_NOTES.md`, especially `sparse_capture.py`).
  Do not merge this as a small “probe-only” commit on top of 0.13.11
  without a dedicated import/review plan.
- This work was **not** pushed and **not** merged.
