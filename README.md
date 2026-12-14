# ObscuraRT

**An open-source Vulkan compute pipeline for on-device video anonymization. No CUDA dependency.**

[![ci](https://github.com/WlayerX/ObscuraRT/actions/workflows/ci.yml/badge.svg)](https://github.com/WlayerX/ObscuraRT/actions/workflows/ci.yml)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](LICENSE)
![Platform: Linux](https://img.shields.io/badge/platform-Linux-informational)

ObscuraRT takes a camera feed, hides the sensitive regions of each frame on the GPU, and only then shows the frame or hands it on (to a file, a pipe or a virtual camera), so raw pixels never have to leave the device. The motivation is privacy by design for camera systems that fall under KVKK/GDPR. ObscuraRT does not make a system compliant. Compliance is a legal assessment, not a software feature.

> **Status (December 2026):** the GPU pipeline runs end to end. V4L2 webcam (YUYV or MJPEG), raw-file or test-pattern input is uploaded, converted from YUYV to RGBA, and pixelated or filled inside rectangles on Vulkan compute. The result is shown in a window and/or sent to an output sink (raw file, stdout into ffmpeg, or a v4l2loopback virtual camera), and per-stage GPU timings go to a CSV. **Face detection works as a first version**: YuNet on ncnn (Vulkan or CPU) finds faces and only those boxes are hidden. It is optional (ncnn and the model are fetched by scripts), slower than it should be, and checked live with one person so far, not on a benchmark. Without it, ObscuraRT hides the whole frame, fixed rectangles, or the test pattern's own subject rectangles. Options that show or store raw frames, or weaken anonymization, are refused unless `--unsafe-debug` is given, and a detector that fails on a frame makes ObscuraRT hide that whole frame. The status table below is the source of truth; if any other file disagrees, the table wins.

## Status

Checked against the code on this branch on 14 Dec 2026.

| Area | State | Where / notes |
|---|---|---|
| Vulkan instance, device selection (prefers discrete, `--device N`), one graphics+compute(+present) queue | **Working** | `src/vulkan_context.cpp` |
| Upload: host staging buffer → device-local buffer | **Working** | `src/frame_pipeline.cpp` |
| YUYV → RGBA (BT.601 limited range) on the GPU | **Working, tested** | `shaders/yuyv_to_rgba.comp`; matches the CPU reference within ±1 per channel |
| Region anonymization: pixelate (block average) / blur (interpolated block averages) / solid fill inside boxes | **Working, tested** | `shaders/anonymize.comp` (one workgroup per block) and `anonymize_serial.comp` (≤ 8 px blocks), picked by block size; only the boxes' bounding rectangle is dispatched. Pixels outside boxes are bit-identical to the input. |
| Box hold (`--hold N`, `--hold-grow P`): keep a box N frames after the detector loses it | **Working, unit-tested** | `BoxHold` in `src/detector.cpp`. A held box widens by the face's last measured speed and grows P % per missed frame; on moving test-pattern subjects with 3 of 4 detections missing the worst coverage is 100 %. Still to be tuned on real faces. |
| Per-stage GPU timestamps → CSV, run summary (mean / p50 / p95 / p99) | **Working** | `vkCmdWriteTimestamp`; see [docs/MEASUREMENT.md](docs/MEASUREMENT.md) |
| Window: GLFW + swapchain, blit, side-by-side debug view (`--unsafe-debug`), box outlines | **Working** | `src/presenter.cpp` |
| Output sinks (`--output`): raw YUYV file, stdout (`file:-`, e.g. into ffmpeg), v4l2loopback virtual camera | **Working: file and stdout tested; v4l2loopback written, not yet tried on a device** | `src/frame_sink.cpp`, `shaders/rgba_to_yuyv.comp`. The GPU converts the **anonymized** image back to YUYV (BT.601 limited range, checked against a CPU reference); the raw image is never encoded. The frame is handed over as soon as its GPU work is done, so the sink adds no frames of latency. A reader that closes the pipe ends the run cleanly. |
| Safe defaults (`--unsafe-debug`) | **Working, CI-checked** | Without `--unsafe-debug`: `--side-by-side`, `--dump-raw`, `--record`, `--detector none` and pixelation blocks below 8 px are refused, and the Space/S window keys do nothing. Always: `--pad` must be ≥ 0, `--block` 1–256, `--fill` 0–255, and a `static:` box outside the frame is an error instead of hiding nothing. |
| Fail-closed detection (`--on-detector-error full\|exit`) | **Working, unit-tested** | If the detector throws on a frame, that whole frame is hidden (default) or the run stops; counted in the `det_error` CSV column. |
| Combined detectors (`yunet+static:…`) | **Working, unit-tested** | faces plus fixed privacy zones; the union is hidden |
| Direct upload (`--direct-upload on`) | **Working, tested; off by default until measured on an iGPU** | The convert pass reads the frame straight from host-visible memory and the upload copy is skipped. On lavapipe it is a wash (upload −0.34 ms, convert +0.26 ms at 720p); the Radeon 760M and the Pi 5 are where it should matter. |
| Bounded memory for long runs | **Working** | CSV rows are streamed as they complete; the exit summary uses a fixed-size sample (exact up to 131 072 frames). 200 000 frames: peak RSS 101 MB vs 91 MB for 2 000. |
| Unattended operation: `--config`, `--event-log` (JSON Lines, no pixels), systemd unit, `cmake --install` / .deb | **Working, tested here; not yet run for days on a real camera** | `src/event_log.cpp`, `packaging/`, BUILD.md |
| V4L2 webcam input (mmap streaming, driver timestamps) | **Working: YUYV, and MJPEG decoded on the CPU; NV12 / YU12 / padded YUYV repacked on the CPU (unit-tested, not yet tried on such a camera)** | `src/frame_source.cpp`, `src/mjpeg.cpp`. MJPEG is decoded with libjpeg-turbo to YUYV, so the GPU path is the same; the decode is timed as its own column. Picked automatically when the camera has no YUYV mode at the requested size (`--pixfmt` overrides). Needs `libturbojpeg0-dev` at build time; without it the build still works, YUYV only. |
| Camera reconnect (`--reconnect S`, default 10 s) and capture thread (`--capture-thread`, on for cameras) | **Working, unit-tested; not yet tried with a real unplug** | `ReconnectingSource`, `ThreadedSource` in `src/frame_source.cpp`. After frames stop, the camera is reopened with backoff (same size required); nothing is shown or sent meanwhile. Capture and MJPEG decode run on their own thread, overlapping detection and GPU work; a slow pipeline drops the oldest queued camera frame, never the newest. |
| Raw YUYV file replay / recording (`--input file:`, `--record` with `--unsafe-debug`), replay pacing (`--fps`) | **Working** | for benchmarks that must not depend on the camera; `--record` stores raw frames |
| GPU self-test vs CPU reference (runs on lavapipe in CI) | **Working** | `tests/selftest.cpp`, `.github/workflows/ci.yml`. CI runs it with validation layers (an error fails it), again under ASan + UBSan, and builds the ncnn/YuNet backend in a third job. YuNet's box decode + NMS (`src/yunet_decode.cpp`) is unit-tested without ncnn. |
| Face detection: YuNet on ncnn (`--detector yunet`) | **Working, first version (M3)** | `src/yunet_detector.cpp`. Optional: `tools/build_ncnn.sh` + `tools/get_yunet.sh`. The converted model matches onnxruntime within 1e-4 (fp32). Live: one face found in every frame, and no false box on 300 test-pattern frames (see below). **Not an accuracy benchmark.** Preprocessing is on the CPU and ncnn runs on its own `VkDevice`; sharing ObscuraRT's device works headless in the self-test (`--ncnn-device N`) but is not used by the app yet. |
| Detector evaluation tool (`obscura_eval`) | **Working, unit-tested; not yet run on a real face set** | `src/eval_main.cpp`, `src/eval.cpp`. Runs any `--detector` (+ `--pad`) on JPEG images with WIDER FACE style labels and reports, per face height, the share of faces **fully hidden** (≥ 95 % of their pixels covered: the privacy question), mean coverage, IoU ≥ 0.5 recall, and how much is hidden outside faces. Check the data set's license before use. |
| Person detection (YOLO26n, AGPL) | Planned, optional | |
| Encoded video file output (H.264, …) | Planned | until then, pipe `--output file:-` into ffmpeg (see Run) |
| Raspberry Pi 5 (V3DV) results | **Not measured yet** | |
| Windows / macOS | Not supported | Linux-only (V4L2) |

### What "anonymize" means today

| `--detector` | What gets hidden | Use |
|---|---|---|
| `full` *(default for camera/file input)* | the whole frame | privacy-safe default, needs no model |
| `yunet[:gpu=N,fp16=0,score=0.6,resize=linear]` | faces found by YuNet (ncnn) | face anonymization; misses are possible, so combine with `--hold` (held boxes widen with the face's speed and `--hold-grow`) and `--pad` |
| `A+B` (e.g. `yunet+static:0,0,200,720`) | the union of what each part hides | faces plus fixed privacy zones (a window, a screen, a door); if any part fails on a frame, the whole frame is hidden |
| `static:x,y,w,h;...` | fixed rectangles | e.g. a door or a desk in a fixed camera view |
| `pattern` *(default for `--input test`)* | the test pattern's own moving subjects. This is an oracle for testing region anonymization, **not a detector**. | development and benchmarks |
| `none` | nothing | debugging only |

Pixelation with small blocks can sometimes be reversed by machine-learning models. `--mode fill` is the strongest mode, because nothing of the original survives inside a box. `--mode blur` looks like a blur but is built from the same block averages as pixelation (interpolated between block centres), so it keeps exactly as much of the original as `pixelate` with the same `--block`; it is not a Gaussian blur, which can be undone far more easily. On lavapipe, a whole 1280×720 frame costs 11.5 ms (pixelate), 13.9 ms (blur) and 4.6 ms (fill) of GPU time (CPU rasterizer; real GPUs are much faster). Every published result says which mode it was measured with.

## Measured results

Headless, synthetic test pattern, 1000 frames after 100 warm-up frames, block 16. These are GPU stage times from Vulkan timestamps. Raw CSVs, logs and device reports are in [`bench/results/`](bench/results); reproduce with `tools/bench.sh <name>`.

**Machine:** AMD Ryzen 5 7640HS laptop, Ubuntu 25.10, kernel 6.17, balanced power profile.

| Device | Resolution | What's hidden | Upload | YUYV→RGBA | Anonymize | **GPU total p50 / p95** |
|---|---|---|---:|---:|---:|---:|
| RTX 4060 **Laptop** (NVIDIA 580.196.11) | 1280×720 | whole frame, pixelate | 0.149 | 0.016 | 0.057 | **0.225 / 0.226 ms** |
| | 1920×1080 | whole frame, pixelate | 0.313 | 0.046 | 0.130 | **0.496 / 0.525 ms** |
| | 1920×1080 | 3 regions, pixelate | 0.318 | 0.054 | 0.031 | **0.406 / 0.435 ms** |
| | 1920×1080 | whole frame, fill | 0.337 | 0.051 | 0.046 | **0.437 / 0.464 ms** |
| Radeon 760M iGPU (RADV, Mesa 25.2.8) | 1280×720 | whole frame, pixelate | 0.046 | 0.147 | 0.321 | **0.539 / 0.577 ms** |
| | 1920×1080 | whole frame, pixelate | 0.110 | 0.351 | 0.676 | **1.151 / 1.245 ms** |
| | 1920×1080 | 3 regions, pixelate | 0.113 | 0.379 | 0.157 | **0.666 / 0.749 ms** |
| | 1920×1080 | whole frame, fill | 0.114 | 0.389 | 0.301 | **0.836 / 0.949 ms** |

Stage columns are p50 in ms. How to read these:
- They cover **GPU processing only**, not capture or display. Headless FPS in these runs (about 420 at 1080p) is capped by the CPU drawing the test pattern, so it is not a pipeline number.
- On the discrete GPU, upload over PCIe is now roughly 60–80% of GPU time. On the iGPU, upload is cheap (shared memory); whole-frame pixelation and the convert pass (which writes two images) dominate.
- Compared with the first version of this pipeline (the same benchmark at 1080p, whole frame, pixelate), GPU total p50 fell from 0.623 to 0.496 ms on the RTX 4060 Laptop and from 1.845 to 1.151 ms on the 760M (p95 from 2.63 to 1.25 ms). Three changes did it: a workgroup-per-block shared-memory reduction, the convert pass writing the output image directly (no full-frame copy), and dispatching only the boxes' bounding rectangle. Both kernels are kept: one invocation per block is faster up to 8 px blocks, the workgroup kernel from 12 px up (measured with `--anon-kernel`).
- **There is no detector in these numbers.** Detection is timed separately (`detect_ms` and its breakdown in the CSV).

**Live webcam (RTX 4060 Laptop, HP True Vision FHD, whole frame pixelated, 120 frames after 30 warm-up, headless, no frames stored):**

| Camera format | MJPEG decode (CPU) p50 / p95 | GPU total p50 | Capture→submit p50 / p95 |
|---|---:|---:|---:|
| YUYV 640×480 | – | 0.649 ms | 28.2 / 28.4 ms |
| MJPEG 1280×720 | 6.18 / 7.07 ms | 1.842 ms | 33.9 / 35.3 ms |
| MJPEG 1920×1080 | 10.24 / 11.70 ms | 5.203 ms | 37.4 / 39.9 ms |

- Capture→submit starts at the driver's buffer timestamp, which for this camera is the **start of exposure**. It therefore includes exposure, sensor readout and USB transfer, plus the MJPEG decode. It is not display latency.
- The camera delivered about 15 fps in that room (nominal 30; auto exposure lengthens frames in dim light).
- **GPU times in live runs are higher than in the table above because the GPU clocks down between frames at 15 fps.** The same synthetic 720p run paced to 15 fps (`--fps 15`) took 0.577 ms in the anonymize pass versus 0.057 ms unpaced. Live and benchmark numbers are not comparable; compare like with like.
- These are short checks, not protocol runs.

**Live face detection (YuNet, `--detector yunet`, MJPEG 1280×720, one person in front of the laptop camera, headless, 90–120 measured frames per run, no frames stored):**

| Detector runs on | Precision | Faces found | Preprocess p50 | Inference p50 | Detect total p50 | Capture→submit p50 |
|---|---|---|---:|---:|---:|---:|
| RTX 4060 Laptop (ncnn Vulkan) | fp16 | 1 in 120/120 frames | 2.72 ms | 9.97 ms | 12.65 ms | 44.4 ms |
| RTX 4060 Laptop (ncnn Vulkan) | fp32 | 1 in 90/90 | 1.98 ms | 10.57 ms | 12.75 ms | 44.6 ms |
| Radeon 760M (ncnn Vulkan) | fp16 | 1 in 90/90 | 2.41 ms | 6.27 ms | 8.74 ms | 41.8 ms |
| CPU (ncnn, Ryzen 5 7640HS) | – | 1 in 90/90 | 2.08 ms | 9.96 ms | 12.08 ms | 45.4 ms |

- On the synthetic test pattern (no faces) YuNet reported no box in 300 frames.
- **Inference is far slower than it should be.** On the RTX it is no faster than the CPU. At 15 fps the GPU clocks down between frames (an unpaced test-pattern run measured 3.3 ms for the whole detect step), and every frame uploads a 640×640 fp32 input from the CPU. Moving preprocessing to the GPU and sharing the device are the next steps; until then these numbers describe this first version only.
- With faces only, the anonymize pass is cheaper: 0.125 ms p50 instead of 0.577 ms for the whole frame (same run conditions).

The Raspberry Pi 5 and the ncnn comparisons from the v2 plan are **not measured yet**.

## Build

Tested on Ubuntu 25.10 (kernel 6.17) with NVIDIA 580.196.11, Mesa 25.2.8 (RADV and llvmpipe) and Vulkan loader 1.4.321.

```bash
# Ubuntu / Debian
sudo apt-get install build-essential cmake libvulkan-dev glslc libglfw3-dev libturbojpeg0-dev  # libturbojpeg: optional, for MJPEG cameras
git clone https://github.com/WlayerX/ObscuraRT.git && cd ObscuraRT
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure     # GPU vs CPU reference self-test
```

Shaders are compiled to SPIR-V by CMake and embedded in the binary. There are no runtime shader files, so it runs from any directory. No OpenCV and no GLM.

## Run

```bash
./build/obscura_rt                                        # test pattern in a window, subjects pixelated
./build/obscura_rt --unsafe-debug --side-by-side --outline  # raw | anonymized, with boxes drawn (debug only)
./build/obscura_rt --input v4l2:/dev/video0 --res 640x480 # webcam, whole frame hidden (no model needed)
./build/obscura_rt --input v4l2:/dev/video0 --res 1280x720 --detector yunet --hold 3 --pad 16 --outline  # faces only (ncnn)
./build/obscura_rt --input v4l2:/dev/video0 --res 640x480 --detector static:200,100,240,280 --mode fill
./build/obscura_rt --input v4l2:/dev/video0 --res 1280x720 # 720p webcam (MJPEG if the camera has no YUYV 720p)
./build/obscura_rt --list-formats /dev/video0             # what the camera can deliver, and which formats are supported
./build/obscura_rt --headless --frames 1100 --warmup 100 --csv run.csv
python3 tools/summarize.py run.csv
```

Sending the anonymized video on (only anonymized frames ever leave the GPU):

```bash
# a virtual camera that other programs (browser, OBS, video calls) can open
sudo modprobe v4l2loopback video_nr=10 card_label="ObscuraRT" exclusive_caps=1
./build/obscura_rt --input v4l2:/dev/video0 --res 1280x720 --detector yunet --hold 3 --pad 16 \
                   --headless --frames 0 --output v4l2:/dev/video10

# an H.264 file via ffmpeg (logs go to stderr when the frames use stdout)
./build/obscura_rt --input v4l2:/dev/video0 --res 1280x720 --headless --frames 0 --output file:- |
  ffmpeg -f rawvideo -pix_fmt yuyv422 -s 1280x720 -r 30 -i - -c:v libx264 -pix_fmt yuv420p out.mp4
```

Running unattended (a camera anonymized into a virtual camera, restarted by systemd):
`cmake --install` / `cpack -G DEB` (see BUILD.md) install it as a service. `packaging/obscura-rt.conf.in` holds the options (`key value` lines, the option names without `--`; options on
the command line after `--config` win) and `packaging/obscura-rt.service.in` is a hardened unit that can only
reach video and GPU devices and has no network. `--event-log PATH` appends one JSON object per line: `start`
(version, device, input, detector and anonymization settings), `status` every `--event-interval` seconds
(frames, fps, mean boxes, frames without any box, detector errors), `detector_error`, `input_lost` /
`input_reconnected` / `input_gave_up`, and `stop` with the reason. It never contains image content or box
positions.

```bash
./build/obscura_rt --config build/packaging/obscura-rt.conf --input v4l2:/dev/video2   # command line overrides the file
```

Window keys: **M** pixelate → fill → blur, **+/-** block size (not below 8 px), **B** box outlines, **Q/Esc** quit; with `--unsafe-debug` also **Space** anonymization on/off and **S** side-by-side. `--help` lists every option.

> `--side-by-side`, `--dump-raw`, `--record` and the Space/S keys show or store unanonymized frames, so they need `--unsafe-debug`. Use them only for local debugging, and only with people who agreed to be filmed.

## How it works

```mermaid
flowchart LR
    CAM["USB webcam / raw file / test pattern"] --> CAP["capture<br/>(V4L2 mmap, YUYV)"]
    subgraph CPU
        CAP --> STG["memcpy → staging buffer<br/>(host-visible)"]
        DET["Detector<br/>(full / static / pattern,<br/>or YuNet on ncnn)"]
        SINK["output sink<br/>(file / pipe / v4l2loopback)"]
    end
    subgraph GPU["GPU · one VkDevice · one queue"]
        BUF["YUYV buffer<br/>(device-local)"]
        CONV["compute: YUYV → RGBA"]
        ANO["compute: pixelate / fill<br/>inside boxes"]
        OUT["blit → swapchain<br/>vkQueuePresentKHR"]
        ENC["compute: anonymized RGBA → YUYV<br/>(only with --output)"]
        BUF --> CONV --> ANO --> OUT
        ANO --> ENC
    end
    STG -->|"vkCmdCopyBuffer"| BUF
    DET -->|"box list (SSBO)"| ANO
    ENC -->|"host-visible buffer"| SINK
```

- **Two frames in flight.** Every per-frame resource (staging, images, descriptor sets, command buffers, timestamp queries) is duplicated per slot, so frame N+1 is prepared while frame N runs on the GPU.
- **Processing and output are separate batches** in one `vkQueueSubmit`. Waiting for a swapchain image therefore never shows up as "upload" time.
- **The anonymize pass touches only blocks that intersect a box.** The convert pass writes the frame to both the raw and the output image. Anonymize then dispatches only over the boxes' bounding rectangle, and each image-aligned block is averaged (one workgroup, shared-memory reduction) or filled. The cost follows the hidden area, and blocks don't "swim" as a box moves.
- **Pixels stay on the GPU** after upload. Nothing is read back unless you ask for `--dump`, or for `--output`, which reads back only the anonymized frame.

More detail: [ARCHITECTURE.md](ARCHITECTURE.md). Measurement definitions: [docs/MEASUREMENT.md](docs/MEASUREMENT.md).

### What is and isn't Vulkan

| Stage | Runs on | API |
|---|---|---|
| Capture | CPU | V4L2 |
| Staging copy | CPU | `memcpy` into a mapped Vulkan buffer |
| Upload | GPU (copy engine path) | `vkCmdCopyBuffer` |
| YUYV → RGBA | GPU | Vulkan compute (ObscuraRT shader) |
| Detection | CPU (rule-based), or YuNet on ncnn (GPU or CPU; preprocessing on the CPU) | ncnn Vulkan backend on its own `VkDevice` |
| Output encode (`--output`) | GPU, then CPU `write()` | Vulkan compute (ObscuraRT shader) into a host-visible buffer |
| Anonymize inside boxes | GPU | Vulkan compute (ObscuraRT shader) |
| Display | GPU | `vkCmdBlitImage` + swapchain (GLFW window) |

"Vulkan compute pipeline, no CUDA dependency" is accurate. "Pure Vulkan" is not: capture is V4L2 on the CPU, and inference uses ncnn.

### Why Vulkan compute

- **Vendor-neutral.** The same SPIR-V runs on an NVIDIA dGPU, an AMD iGPU and Mesa's CPU driver (all three pass the self-test). The Raspberry Pi 5's V3DV driver is the next target.
- **ncnn** has a mature Vulkan backend and is the export format Ultralytics recommends for the Raspberry Pi.
- **Explicit control** over memory, barriers and queues, which "keep the frame on the GPU" requires.
- **Costs, stated plainly:** much more code than an OpenCV or CUDA sample, fewer ready-made CV kernels, and driver behaviour that has to be measured on each device rather than assumed.

## Roadmap

| Milestone | Target | Done when | State |
|---|---|---|---|
| M0 · Honest docs | 30 Nov 2026 | README, ROADMAP, BUILD and QUICKSTART agree with the code | ✅ |
| M1 · Dispatch works | early Dec 2026 | staging → GPU, barriers, `vkCmdDispatch`, output in a window, GPU timestamps in a CSV | ✅ |
| M2 · Real input | mid Dec 2026 | V4L2 mmap streaming, YUYV → RGB on the GPU, file replay for benchmarks | ✅ (YUYV, and MJPEG via CPU decode) |
| M3 · Detection on the shared device | mid–late Dec 2026 | ncnn Vulkan backend behind `Detector` on the same `VkDevice` (YOLO26n person first, YuNet face if conversion works) | ⏳ next |
| M4 · Region anonymization from detections | late Dec 2026 | boxes from the model drive the existing region pass; person mode, face mode if a model is ready | GPU side ✅, model ⏳ |
| M5 · First measured demo | 31 Dec 2026 | results for the RTX 4060 and the Pi 5 with raw logs; demo clip; release v0.2.0 | ⏳ |
| Later | 2027 | permissive default detector, temporal smoothing, GPU MJPEG decode, video file output, Vulkan Video encode | |

Dates are targets, not promises. Details: [ROADMAP.md](ROADMAP.md).

### Detector backends

The pipeline talks to a small `Detector` interface (`include/detector.h`). Each model is a separate backend on ncnn (Vulkan or CPU). Models keep their own licenses, so the choice of backend matters:

| Backend | Detects | Model license | Role |
|---|---|---|---|
| Ultralytics YOLO26n (`format=ncnn`) | person (COCO); faces only with a face-trained checkpoint | AGPL-3.0 or Ultralytics Enterprise | optional backend for the AGPL build |
| YuNet (OpenCV Zoo, `2023mar`) | faces | MIT (model folder); training code BSD-3-Clause | **integrated** as `--detector yunet`; candidate permissive default |

YuNet converts to ncnn without loss (outputs match onnxruntime within 1e-4 in fp32). Still open: an accuracy check on a labelled face set, and whether the WIDER FACE training data affects commercial use of the weights. The main technical risk was ncnn creating the `VkDevice` while ObscuraRT builds its own pipelines on it (`ncnn::VulkanDevice::vkdevice()`, `acquire_queue()`). That now works headless; the window path does not yet (see the M3 notes in [ROADMAP.md](ROADMAP.md)).

## Good first issues

1. **Decode MJPEG off the capture thread.** Today the 1080p decode (about 10 ms) runs inline before the frame is submitted. A decode thread, or Vulkan-side Huffman/IDCT later, would take it off the critical path; measure capture→submit before and after.
2. **On-screen HUD.** Stage times are currently shown only in the window title. Add a small bitmap-font overlay drawn by a compute pass.
3. **Present timing.** If `VK_KHR_present_id` / `VK_KHR_present_wait` are available, add a "present completed" column.
4. **Measure `--direct-upload on` on an iGPU** (Radeon 760M, Pi 5) with `tools/bench.sh`, and make it the default where it wins.
5. **Blur mode.** A separable box or Gaussian blur inside boxes, with a note on how reversible it is compared with fill.

Issues and discussion are welcome now. **Pull requests can be merged only after the contributor agreement described under License exists.** See [CONTRIBUTING.md](CONTRIBUTING.md).

## Independence

ObscuraRT is a personal project developed under Pyrena Software, my independent, unincorporated software studio. This repository contains no code, data or models from the İMÜ SİHA (Teknofest) team or any other team I belong to.

## License

**In one line:** the core is AGPL-3.0, a commercial license is planned, and bundled models keep their own licenses.

ObscuraRT is licensed under the GNU Affero General Public License v3.0 (see [LICENSE](LICENSE)). If you run a modified version as a network service, the AGPL requires you to offer its complete source to the users of that service.

**Commercial license (planned).** A separate commercial license is planned for organizations that cannot accept AGPL-3.0 terms. Two limits apply:
- It can only cover code whose copyright I hold, or that contributors have licensed to me for relicensing. No external pull request will be merged until a contributor license agreement (CLA) is in place.
- It does not cover third-party components. Ultralytics states that YOLO models, including trained and fine-tuned ones, fall under AGPL-3.0 unless an Ultralytics Enterprise License is obtained, so the YOLO26n backend stays AGPL-only. The commercial path therefore depends on a permissively licensed detector, and YuNet (MIT) is being evaluated for this. ncnn is BSD-3-Clause.

This section is general information, not legal advice. For licensing questions, open an issue.

Copyright © 2025–2026 Semih Taha Aksoy (WlayerX). Original copyright notices must be preserved, as the license requires.
