# Roadmap

The status table in [README.md](README.md#status) is the source of truth. This file holds the detail behind each milestone. Dates are targets, not promises.

## Done

### M0 · Honest docs (30 Nov 2026)
- README rewritten around a status table checked against the code. Earlier versions said "Phase 1 is fully completed" and listed performance figures that were never measured; those statements are gone.
- ROADMAP, BUILD, QUICKSTART and ARCHITECTURE describe the same code as the README.

### M1 · Dispatch works (Dec 2026)
- [x] Staging buffer → device-local buffer copy with correct barriers
- [x] `vkCmdDispatch` for YUYV → RGBA and for anonymization
- [x] Output in a window (GLFW + swapchain, `vkCmdBlitImage`)
- [x] Per-stage GPU timestamps (`vkCmdWriteTimestamp`) → CSV, with a mean/p50/p95/p99 summary
- [x] Fixed FPS reporting: monotonic clock, nanosecond resolution, measured window after warm-up
- [x] Block size as a push constant, CLI (`--res`, `--frames`, …), CI build, device report script
- [x] GPU vs CPU reference self-test, run in CI on Mesa lavapipe

### M2 · Real input (Dec 2026)
- [x] V4L2 memory-mapped streaming (4 buffers), driver CLOCK_MONOTONIC timestamps, timestamp source reported
- [x] YUYV → RGBA on the GPU
- [x] Raw YUYV file replay (`--input file:`) and recording (`--record`) for camera-independent benchmarks
- [x] `--list-formats` for checking what a camera can deliver
- [x] MJPEG input: CPU decode with libjpeg-turbo into YUYV, timed as `decode_ms`, picked automatically or with `--pixfmt`, round-trip self-test
- [x] MJPEG decode off the main thread: capture + decode run on a capture thread (`--capture-thread`, on for cameras); speed-up still to be measured on a real camera

### Safety, output and robustness (Dec 2026)
- [x] `--unsafe-debug` gate: side-by-side, raw dumps, raw recording, `--detector none`, pixelation below 8 px and the Space/S keys need it
- [x] Option checks: `--pad` ≥ 0, `--block` 1–256, `--fill` 0–255, whole-number checks with readable errors; a `static:` box outside the frame is an error
- [x] Fail closed on detector errors (`--on-detector-error full|exit`, `det_error` column)
- [x] `--output`: raw YUYV file, stdout (into ffmpeg) and v4l2loopback, encoded on the GPU from the anonymized image only
- [ ] Try `--output v4l2:` with v4l2loopback on real hardware (browser, OBS, a video call)
- [x] Streamed CSV and fixed-memory summary for long runs
- [x] CI: validation layers fail the self-test, ASan + UBSan job, ncnn + YuNet job; YuNet decode/NMS unit tests without ncnn
- [x] Pinned downloads: pnnx archive SHA-256, ncnn tag → commit check
- [x] `--direct-upload on`: skip the staging copy on unified memory (tested; to be measured on the 760M / Pi 5 before it becomes a default)
- [x] Camera reconnect after a USB drop (`--reconnect S`); still to be tried with a real unplug
- [x] Replay pacing (`--fps` for file/test input)
- [x] Unattended operation: `--config FILE`, JSON Lines `--event-log` (start/stop with settings, periodic status, detector errors, camera lost/reconnected; no pixels, no box positions), hardened systemd unit and example config in `packaging/`
- [ ] Run the systemd unit for a few days on a real camera + v4l2loopback
- [x] NV12 / YU12 and padded-row YUYV camera input (CPU repack); to be tried on a Pi camera / capture card
- [x] `cmake --install` rules and a .deb (CPack) with the unit and a conffile
- [x] `--hold` boxes widen by the last measured speed and grow (`--hold-grow`), so a face that moves while the detector misses it stays covered
- [x] Combined detectors (`yunet+static:…`): faces plus fixed privacy zones
- [x] `--mode blur` (interpolated block averages: as private as pixelate with the same block), GPU vs CPU tested

### Performance pass (Dec 2026)
- [x] Workgroup-per-block anonymize kernel with shared-memory reduction; the serial kernel is kept for ≤ 8 px blocks (crossover measured on both GPUs)
- [x] Convert pass writes the output image directly, so the full-frame `vkCmdCopyImage` is gone
- [x] Anonymize dispatches only the boxes' bounding rectangle
- Result at 1080p, whole frame pixelated, GPU total p50: RTX 4060 Laptop 0.623 → 0.496 ms, Radeon 760M 1.845 → 1.151 ms (logs in `bench/results/`)

## Next

### M3 · Detection on the shared device (target: mid–late Dec 2026)
- [x] ncnn as an optional dependency (BSD-3-Clause, release 20261020), built with Vulkan by `tools/build_ncnn.sh`
- [x] **Main risk validated (headless):** ObscuraRT's pipelines run on the `VkDevice` that ncnn creates, on a queue taken with `acquire_queue()`, next to an ncnn network on the same device. `obscura_selftest --ncnn-device N` passes on the RTX 4060 Laptop and the Radeon 760M with validation layers and no validation errors.
- [ ] **Windowed mode on the shared device is blocked by two facts about ncnn's device:** it creates only a compute-only queue family on both GPUs here (no graphics queue, so no `vkCmdBlitImage` to the swapchain), and its instance has no X11/Wayland surface extension, so GLFW cannot make a surface on it. Options: (a) headless/recording on the shared device, window on ObscuraRT's own device with a small CPU hop for the model input; (b) an upstream ncnn change to accept an external `VkInstance`/`VkDevice` or extra extensions; (c) write the swapchain from a compute pass (still needs (b) for the surface).
- Preprocess on the GPU: RGBA → model input (resize/letterbox) as another compute pass.
- [x] YuNet (OpenCV Zoo `face_detection_yunet_2023mar.onnx`, MIT) converts to ncnn with pnnx 20261020 (`tools/get_yunet.sh`, fp32 weights, fixed 640×640 input). On a synthetic 640×640 input, all 12 outputs match onnxruntime 1.32 within 1e-4 on the ncnn CPU and on the RTX 4060 Laptop in fp32. With fp16 arithmetic (RTX 4060, Radeon 760M) the face score differs by at most 0.0045. **Not yet checked on images with real faces** (the synthetic input has none, so `obj` is about 0 everywhere).
- [x] `--detector yunet`: YuNet on ncnn (Vulkan or CPU), CPU preprocessing (YUYV → BGR letterbox, nearest), one command buffer for all 12 outputs, CPU decode + NMS. Live: one face in every frame on all four device/precision runs; no box on 300 test-pattern frames.
- [x] Bilinear (anti-aliased) model input instead of nearest-neighbour; `resize=nearest` for comparison
- [ ] Preprocess on the GPU, and use the shared device in the app (headless first), so the model input never goes through the CPU.
- [x] Evaluation tool: `obscura_eval` (WIDER FACE format; fully hidden / coverage / recall by face size, over-hiding)
- [ ] Accuracy check on a public face set with known boxes (license to be checked first), not only a live demo: run `obscura_eval` with YuNet, tune `score` and `--pad` for "fully hidden" rather than for IoU.
- [ ] YOLO26n person as an optional AGPL backend.
- [ ] Profile YuNet inference: live at 15 fps it is about 10 ms p50 on the RTX 4060 Laptop (no faster than the CPU) and 6.3 ms on the 760M; an unpaced run is about 3 ms. Suspects: GPU clock-down between frames, the 640×640 fp32 upload, per-layer dispatch overhead (about 97 layers).
- Box decode on the CPU on the small output tensor; frame pixels are not read back.
- Inference timed on the CPU around ncnn's `extract()` (ncnn records its own command buffers), as its own CSV column.

### M4 · Region anonymization from detections (target: late Dec 2026)
- The GPU side already exists and is tested (`anonymize.comp`). What's left is feeding it model boxes.
- Box padding (`--pad`) and temporal hold (`--hold N`, IoU matching) are done and unit-tested; they need a real detector to be tuned.
- Miss rate on a consented test clip: the share of sampled frames where a visible face is left uncovered, counted by hand.

### M5 · First measured demo (target: 31 Dec 2026)
- `tools/bench.sh` on the RTX 4060 and the Raspberry Pi 5 (ncnn Vulkan, plus ncnn CPU as a reference on the Pi).
- Recorded YUYV clip replayed on both devices; a live-camera run reported separately.
- Demo clip, release v0.2.0.

## Later (2027)
- Permissive default detector decided (licensing, see README)
- Encoded video file output inside ObscuraRT, Vulkan Video encode (until then `--output file:-` into ffmpeg)
- `VK_KHR_present_wait` "present completed" timing, calibrated CPU/GPU timestamps
- Investigate importing V4L2 buffers directly (dma-buf → `VK_EXT_external_memory_dma_buf`) to remove the staging memcpy

## Not planned
- Windows / macOS (capture is V4L2)
- CUDA backends
