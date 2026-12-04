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
- [ ] MJPEG decode off the capture thread (1080p decode is about 10 ms inline)
- [x] Replay pacing (`--fps` for file/test input)

### Performance pass (Dec 2026)
- [x] Workgroup-per-block anonymize kernel with shared-memory reduction; the serial kernel is kept for ≤ 8 px blocks (crossover measured on both GPUs)
- [x] Convert pass writes the output image directly, so the full-frame `vkCmdCopyImage` is gone
- [x] Anonymize dispatches only the boxes' bounding rectangle
- Result at 1080p, whole frame pixelated, GPU total p50: RTX 4060 Laptop 0.623 → 0.496 ms, Radeon 760M 1.845 → 1.151 ms (logs in `bench/results/`)

## Next

### M3 · Detection on the shared device (target: mid–late Dec 2026)
- ncnn as a dependency (BSD-3-Clause), built with Vulkan.
- **First, validate the main risk:** build ObscuraRT's pipelines on the `VkDevice` that ncnn creates (`ncnn::VulkanDevice::vkdevice()`, `acquire_queue()`). If that can't be made to work, the fallback is two devices with a GPU→CPU→GPU hop for the small input tensor only.
- Preprocess on the GPU: RGBA → model input (resize/letterbox) as another compute pass.
- `NcnnDetector : Detector`, with YOLO26n person first. YuNet face if the ONNX → ncnn conversion keeps its accuracy.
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
- Blur mode
- Video file output, Vulkan Video encode
- `VK_KHR_present_wait` "present completed" timing, calibrated CPU/GPU timestamps
- Investigate importing V4L2 buffers directly (dma-buf → `VK_EXT_external_memory_dma_buf`) to remove the staging memcpy

## Not planned
- Windows / macOS (capture is V4L2)
- CUDA backends
