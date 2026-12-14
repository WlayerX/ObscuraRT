# Changelog

## Unreleased (towards v0.2.0)

### Safety
- **`--unsafe-debug` gate.** Options that show or store unanonymized frames, or weaken anonymization, are refused without it: `--side-by-side`, `--dump-raw`, `--record`, `--detector none`, and pixelation blocks below 8 px. The Space (anonymization off) and S (side by side) window keys do nothing without it, and the window title says `[UNSAFE DEBUG]` when it is on.
- **No more silent "hide nothing".** Before, `--block 1` (and `--block 0`) produced the raw frame, a negative `--pad` deleted every box, and a `static:` box outside the frame hid nothing, all with exit code 0. Now `--block` must be 1–256 (8–256 without `--unsafe-debug`), `--pad` ≥ 0, `--fill` 0–255, and a `static:` box outside the frame is an error at start.
- **Fail closed on detector errors.** If the detector throws on a frame, that whole frame is hidden (`--on-detector-error full`, default) or the run stops (`exit`). Counted in the new `det_error` CSV column and in the summary.
- Readable errors for malformed numbers (`--frames: expected a whole number (0 or more), got 'abc'` instead of `stoull`).

### Output
- **`--output SPEC`** sends every anonymized frame on: `file:PATH` (raw YUYV), `file:-` (stdout, e.g. into ffmpeg; logs then go to stderr) or `v4l2:/dev/videoN` (a v4l2loopback virtual camera). A new compute pass (`shaders/rgba_to_yuyv.comp`) encodes the **anonymized** image to YUYV on the GPU; the raw image is never encoded. The frame is handed over as soon as its GPU work finishes (new `sink_ms` column). A reader that closes the pipe ends the run cleanly. The v4l2loopback path has not been tried on a device yet.

### Cameras
- **More cameras:** NV12 and YU12 (I420) input (`--pixfmt nv12|yu12`, or picked automatically when the camera offers neither YUYV nor MJPEG at the size), and YUYV with padded rows (`bytesperline > width × 2`, which was refused). These are repacked to compact YUYV on the CPU (timed in `decode_ms`); plain YUYV stays zero-copy. `--input file:` also reads raw NV12 / YU12 recordings (`--pixfmt nv12|yu12`); CI checks that an NV12 file and the same frames as YUYV give identical output. Converters unit-tested; not yet tried on such a camera.
- **Reconnect** (`--reconnect S`, default 10 s): when a camera stops delivering frames, it is reopened with backoff; the frame size must stay the same. Nothing is shown or sent while it is gone.
- **Capture thread** (`--capture-thread auto|on|off`, auto = cameras): capture and MJPEG decode overlap detection and GPU work. A slow pipeline drops the oldest queued camera frame. Files and the test pattern stay on the main thread by default, so benchmarks are unchanged.

### Unattended operation
- **`--config PATH`**: options from a file (`key value` or `key = value`, `#` comments, double quotes); later command-line options win. Nested `config` lines are refused.
- **`--event-log PATH`** (JSON Lines, appended and flushed per event) and **`--event-interval S`** (default 60, 0 = no status events): `start` with every setting that decides what gets hidden, periodic `status` (frames, fps, mean boxes, frames without boxes, detector errors, GPU ms), rate-limited `detector_error`, `input_lost` / `input_reconnected` / `input_gave_up` from the reconnecting camera, and `stop` with its reason (frame limit, signal, window closed, input ended/lost, output closed, or the error). No image content and no box coordinates.
- **`cmake --install` and `cpack -G DEB`**: binaries, systemd unit, config (a conffile), docs and the YuNet model when present; the unit and config get the install prefix's paths.
- **`packaging/`**: a hardened systemd unit (`DynamicUser`, only `video4linux` and `drm` devices, no network, read-only system) and a commented example config for camera → v4l2loopback.

### Anonymization
- **Combined detectors** (`--detector yunet+static:x,y,w,h`): the union of what each part hides, e.g. faces plus fixed privacy zones; every part is validated at start, `none` cannot be combined, and a failing part hides the whole frame. Works in `obscura_eval` too.
- **`--mode blur`**: block averages on the image-aligned grid, bilinearly interpolated inside the boxes (two passes: `anonymize.comp` stores the averages of the blocks in and around the boxes, `anonymize_blur.comp` interpolates). It keeps exactly the information pixelation with the same block keeps (a self-test reorders pixels inside every block and checks the output does not change); blocks below 4 px are raised to 4, and below 8 px still need `--unsafe-debug`. The M key cycles pixelate → fill → blur.

### Detection
- **YuNet input is resized bilinearly** (OpenCV `INTER_LINEAR` pixel-centre convention) instead of nearest-neighbour: a 1280×720 → 640×360 downscale now averages 2×2 pixels instead of dropping three of four, so fine detail no longer aliases into the model input. +0.6 ms on the CPU (1.4 → 2.0 ms). `yunet:resize=nearest` keeps the old sampling; the live numbers in the README were measured with it. Not yet compared on labelled faces (`obscura_eval`). The preprocessing moved to `yunetPreprocess()` and is unit-tested without ncnn.
- **`--hold` follows motion.** A held box used to stay where the face was last detected, so a face moving on was uncovered until the next detection. Now a held box widens each missed frame by the face's last measured speed (per axis, in both directions, since people stop and turn; a slower measurement only lowers it by a quarter per detection) and grows by `--hold-grow` % of its size (default 10). Test pattern, subjects moving 3–5 px/frame, detections only on every 4th frame, `--hold 3`: the least-covered subject was 95.6 % covered with speed alone and 100 % with speed + 10 % growth (self-test).
- `yunet:` options are checked: `score` and `nms` must be numbers in [0, 1] (before, `score=abc` failed with a bare `stof`), unknown options are named in the error.

### Fixes
- **One corrupt MJPEG frame stopped the camera.** With libjpeg-turbo 2.1, a TurboJPEG handle that hit a corrupt stream stayed broken, so every following, valid frame was dropped too until the camera was reopened (after 3 s without frames, or never with `--reconnect 0`). The decoder handle is now replaced after any error or warning. A self-test feeds 400 damaged frames (bit flips, truncation, garbage, damaged headers) and checks that a good frame decodes after each one; it runs under ASan in CI.
- Random detector specs and WIDER label files only ever raise a normal error (self-test with 2 000 random inputs).
- **MJPEG colour range.** Webcam MJPEG frames are full-range JPEG (Y and C 0..255, `V4L2_COLORSPACE_JPEG`), but they were passed on as if they were limited-range BT.601 YUYV, which crushed blacks and clipped whites in the shown frame and in the face detector's input. They are now rescaled to limited range when decoded (a lookup table per sample).

### Evaluation
- **`obscura_eval`**: runs any detector (and `--pad`) on JPEG images with WIDER FACE style labels. Per face height it reports the share of faces fully hidden (≥ 95 % covered by the union of hidden boxes), mean coverage and IoU ≥ 0.5 recall, plus how much of the image is hidden outside faces, so `score` and `--pad` can be tuned for privacy rather than for detection IoU.

### Performance
- **`--direct-upload on`**: the convert pass reads the frame straight from host-visible memory and the upload copy is skipped (for integrated GPUs). Tested against the CPU reference; off by default until measured on an iGPU (on lavapipe it is a wash).

### Long runs
- The CSV is streamed as frames complete instead of being written at exit, and the exit summary uses a fixed-size random sample (exact up to 131 072 frames), so memory no longer grows with the run. 200 000 frames: peak RSS 101 MB, against 91 MB for 2 000.

### Tests, CI and supply chain
- Self-test: `--output` encode vs a CPU reference (and fill-colour check inside boxes), YuNet decode + NMS on hand-made tensors (`src/yunet_decode.cpp`, now independent of ncnn), fail-closed detector errors, static-box validation, summary statistics. With `--validation`, any validation-layer error fails the test.
- CI: validation layers on, an output smoke run, a check that unsafe options are refused, an ASan + UBSan job, and an ncnn job that builds the YuNet backend and runs it on the test pattern.
- `tools/get_yunet.sh` verifies the pnnx archive's SHA-256 before running it; `tools/build_ncnn.sh` checks that the release tag still points at the pinned commit.
- `OBSCURA_SANITIZE` CMake option.

### Docs
- README, ARCHITECTURE, BUILD, QUICKSTART, MEASUREMENT and ROADMAP updated; stale "ncnn planned / no detector backend yet" statements removed.

### CSV format
- Two new columns at the end: `det_error`, `sink_ms`. `tools/summarize.py` reads columns by name and is unaffected.
