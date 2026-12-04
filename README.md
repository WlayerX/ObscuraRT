# ObscuraRT

**An open-source Vulkan compute pipeline for on-device video anonymization. No CUDA dependency.**

[![ci](https://github.com/WlayerX/ObscuraRT/actions/workflows/ci.yml/badge.svg)](https://github.com/WlayerX/ObscuraRT/actions/workflows/ci.yml)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](LICENSE)
![Platform: Linux](https://img.shields.io/badge/platform-Linux-informational)

ObscuraRT takes a camera feed, hides the sensitive regions of each frame on the GPU, and only then shows the frame, so raw pixels never have to leave the device. The motivation is privacy by design for camera systems that fall under KVKK/GDPR. ObscuraRT does not make a system compliant. Compliance is a legal assessment, not a software feature.

> **Status (December 2026):** the GPU pipeline runs end to end. V4L2 webcam (YUYV or MJPEG), raw-file or test-pattern input is uploaded, converted from YUYV to RGBA, and pixelated or filled inside rectangles on Vulkan compute. The result is shown in a window, and per-stage GPU timings go to a CSV. **There is no ML detector yet**, so it hides the whole frame, fixed rectangles, or the test pattern's own subject rectangles. Person/face detection on ncnn's Vulkan backend is the next milestone. The status table below is the source of truth; if any other file disagrees, the table wins.

## Status

Checked against the code on this branch on 4 Dec 2026.

| Area | State | Where / notes |
|---|---|---|
| Vulkan instance, device selection (prefers discrete, `--device N`), one graphics+compute(+present) queue | **Working** | `src/vulkan_context.cpp` |
| Upload: host staging buffer → device-local buffer | **Working** | `src/frame_pipeline.cpp` |
| YUYV → RGBA (BT.601 limited range) on the GPU | **Working, tested** | `shaders/yuyv_to_rgba.comp`; matches the CPU reference within ±1 per channel |
| Region anonymization: pixelate (block average) / solid fill inside boxes | **Working, tested** | `shaders/anonymize.comp` (one workgroup per block) and `anonymize_serial.comp` (≤ 8 px blocks), picked by block size; only the boxes' bounding rectangle is dispatched. Pixels outside boxes are bit-identical to the input. |
| Box hold (`--hold N`): keep a box N frames after the detector loses it | **Working, unit-tested** | `BoxHold` in `src/detector.cpp`; becomes useful once a model can miss frames |
| Per-stage GPU timestamps → CSV, run summary (mean / p50 / p95 / p99) | **Working** | `vkCmdWriteTimestamp`; see [docs/MEASUREMENT.md](docs/MEASUREMENT.md) |
| Window: GLFW + swapchain, blit, side-by-side debug view, box outlines | **Working** | `src/presenter.cpp` |
| V4L2 webcam input (mmap streaming, driver timestamps) | **Working: YUYV, and MJPEG decoded on the CPU** | `src/frame_source.cpp`, `src/mjpeg.cpp`. MJPEG is decoded with libjpeg-turbo to YUYV, so the GPU path is the same; the decode is timed as its own column. Picked automatically when the camera has no YUYV mode at the requested size (`--pixfmt` overrides). Needs `libturbojpeg0-dev` at build time; without it the build still works, YUYV only. |
| Raw YUYV file replay / recording (`--input file:`, `--record`), replay pacing (`--fps`) | **Working** | for benchmarks that must not depend on the camera |
| GPU self-test vs CPU reference (runs on lavapipe in CI) | **Working** | `tests/selftest.cpp`, `.github/workflows/ci.yml` |
| Person / face detection (pluggable `Detector`, ncnn Vulkan backend) | **Planned (M3)** | The `Detector` interface exists (`include/detector.h`). **ncnn is not in the repo yet.** |
| Video file output | Planned | |
| Raspberry Pi 5 (V3DV) results | **Not measured yet** | |
| Windows / macOS | Not supported | Linux-only (V4L2) |

### What "anonymize" means today

| `--detector` | What gets hidden | Use |
|---|---|---|
| `full` *(default for camera/file input)* | the whole frame | privacy-safe default while there is no model |
| `static:x,y,w,h;...` | fixed rectangles | e.g. a door or a desk in a fixed camera view |
| `pattern` *(default for `--input test`)* | the test pattern's own moving subjects. This is an oracle for testing region anonymization, **not a detector**. | development and benchmarks |
| `none` | nothing | debugging only |

Pixelation with small blocks can sometimes be reversed by machine-learning models. `--mode fill` is the strongest mode, because nothing of the original survives inside a box. Every published result says which mode it was measured with.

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
- **There is no detector in these numbers.** ML inference will be added as its own column, timed separately.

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
./build/obscura_rt --side-by-side --outline               # raw | anonymized, with boxes drawn
./build/obscura_rt --input v4l2:/dev/video0 --res 640x480 # webcam, whole frame hidden (no model yet)
./build/obscura_rt --input v4l2:/dev/video0 --res 640x480 --detector static:200,100,240,280 --mode fill
./build/obscura_rt --input v4l2:/dev/video0 --res 1280x720 # 720p webcam (MJPEG if the camera has no YUYV 720p)
./build/obscura_rt --list-formats /dev/video0             # what the camera can deliver, and which formats are supported
./build/obscura_rt --headless --frames 1100 --warmup 100 --csv run.csv
python3 tools/summarize.py run.csv
```

Window keys: **Space** anonymization on/off, **M** pixelate/fill, **+/-** block size, **B** box outlines, **S** side-by-side, **Q/Esc** quit. `--help` lists every option.

> The side-by-side view and `--dump-raw` show unanonymized frames. Use them only for local debugging, and only with people who agreed to be filmed.

## How it works

```mermaid
flowchart LR
    CAM["USB webcam / raw file / test pattern"] --> CAP["capture<br/>(V4L2 mmap, YUYV)"]
    subgraph CPU
        CAP --> STG["memcpy → staging buffer<br/>(host-visible)"]
        DET["Detector<br/>(full / static / pattern;<br/>ncnn planned)"]
    end
    subgraph GPU["GPU · one VkDevice · one queue"]
        BUF["YUYV buffer<br/>(device-local)"]
        CONV["compute: YUYV → RGBA"]
        ANO["compute: pixelate / fill<br/>inside boxes"]
        OUT["blit → swapchain<br/>vkQueuePresentKHR"]
        BUF --> CONV --> ANO --> OUT
    end
    STG -->|"vkCmdCopyBuffer"| BUF
    DET -->|"box list (SSBO)"| ANO
```

- **Two frames in flight.** Every per-frame resource (staging, images, descriptor sets, command buffers, timestamp queries) is duplicated per slot, so frame N+1 is prepared while frame N runs on the GPU.
- **Processing and output are separate batches** in one `vkQueueSubmit`. Waiting for a swapchain image therefore never shows up as "upload" time.
- **The anonymize pass touches only blocks that intersect a box.** The convert pass writes the frame to both the raw and the output image. Anonymize then dispatches only over the boxes' bounding rectangle, and each image-aligned block is averaged (one workgroup, shared-memory reduction) or filled. The cost follows the hidden area, and blocks don't "swim" as a box moves.
- **Pixels stay on the GPU** after upload. Nothing is read back unless you ask for `--dump`.

More detail: [ARCHITECTURE.md](ARCHITECTURE.md). Measurement definitions: [docs/MEASUREMENT.md](docs/MEASUREMENT.md).

### What is and isn't Vulkan

| Stage | Runs on | API |
|---|---|---|
| Capture | CPU | V4L2 |
| Staging copy | CPU | `memcpy` into a mapped Vulkan buffer |
| Upload | GPU (copy engine path) | `vkCmdCopyBuffer` |
| YUYV → RGBA | GPU | Vulkan compute (ObscuraRT shader) |
| Detection | CPU today (trivial); GPU planned | ncnn Vulkan backend (planned, not in the repo) |
| Anonymize inside boxes | GPU | Vulkan compute (ObscuraRT shader) |
| Display | GPU | `vkCmdBlitImage` + swapchain (GLFW window) |

"Vulkan compute pipeline, no CUDA dependency" is accurate. "Pure Vulkan" is not: capture is V4L2 on the CPU, and inference will use ncnn.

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

### Detector backends (planned)

The pipeline talks to a small `Detector` interface (`include/detector.h`). Each model will be a separate backend running on ncnn's Vulkan backend. Models keep their own licenses, so the choice of backend matters:

| Backend | Detects | Model license | Role |
|---|---|---|---|
| Ultralytics YOLO26n (`format=ncnn`) | person (COCO); faces only with a face-trained checkpoint | AGPL-3.0 or Ultralytics Enterprise | optional backend for the AGPL build |
| YuNet (OpenCV Zoo) | faces | MIT (model folder); training code BSD-3-Clause | candidate permissive default (under evaluation) |

Open items for YuNet: convert it from ONNX to ncnn and check its accuracy after conversion. Separately, check whether the WIDER FACE training data affects commercial use of the weights. The main technical risk is ncnn creating the `VkDevice` while ObscuraRT builds its own pipelines on it (`ncnn::VulkanDevice::vkdevice()`, `acquire_queue()`), so that will be validated first.

## Good first issues

1. **Decode MJPEG off the capture thread.** Today the 1080p decode (about 10 ms) runs inline before the frame is submitted. A decode thread, or Vulkan-side Huffman/IDCT later, would take it off the critical path; measure capture→submit before and after.
2. **On-screen HUD.** Stage times are currently shown only in the window title. Add a small bitmap-font overlay drawn by a compute pass.
3. **Present timing.** If `VK_KHR_present_id` / `VK_KHR_present_wait` are available, add a "present completed" column.
4. **Skip the staging copy on iGPUs.** On shared-memory devices the convert pass could read the host-visible staging buffer directly; measure whether that beats the copy.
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
