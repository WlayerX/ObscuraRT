# Architecture

> Privacy at the edge: frame pixels are hidden on the GPU before anything is shown or stored.

## Files

| File | Responsibility |
|---|---|
| `include/vulkan_context.h`, `src/vulkan_context.cpp` | instance, optional validation, device choice (discrete > integrated > CPU, or `--device N`), one queue with graphics + compute (+ present), buffer/image/shader helpers, `monotonicNs()` |
| `include/frame_pipeline.h`, `src/frame_pipeline.cpp` | per-frame GPU work: upload → YUYV→RGBA → anonymize [→ encode for `--output`], two frames in flight, timestamp queries, optional readback |
| `shaders/yuyv_to_rgba.comp` | one invocation per pixel pair, BT.601 limited range; writes both the raw and the output image, so the output starts as a copy of the frame without a separate copy pass |
| `shaders/anonymize.comp` | one 16×16 workgroup per image-aligned block that intersects a box: shared-memory block average or solid fill, optional outlines |
| `shaders/anonymize_blur.comp` | `--mode blur`, second pass: bilinear interpolation of the block averages that `anonymize.comp` stored in a per-slot grid buffer (first pass), so blur carries the same information as pixelation |
| `shaders/anonymize_serial.comp` | same result, one invocation per block; used for blocks ≤ 8 px where it is faster |
| `shaders/rgba_to_yuyv.comp` | `--output` only: the **anonymized** image → packed YUYV (BT.601 limited range) in a host-visible buffer; the raw image is never bound to it |
| `include/frame_sink.h`, `src/frame_sink.cpp` | output sinks: raw YUYV file, stdout (`file:-`), V4L2 output device (v4l2loopback) via `VIDIOC_S_FMT` + `write()` |
| `include/frame_source.h`, `src/frame_source.cpp` | `TestPatternSource` (synthetic, with ground-truth boxes), `FileSource` (raw YUYV in memory), `V4l2Source` (mmap streaming, driver timestamps; YUYV, or MJPEG decoded to YUYV); wrappers `ReconnectingSource` (reopen a lost camera) and `ThreadedSource` (capture on its own thread, small frame pool, drop-oldest for cameras) |
| `include/ncnn_device.h`, `src/ncnn_device.cpp` | the only file that includes ncnn (its `simplevk` types clash with `<vulkan/vulkan.h>`): opens ncnn's GPU, takes one compute queue, hands back opaque handles that `VulkanContext(ExternalDevice)` wraps without owning |
| `src/yunet_detector.cpp` | `--detector yunet`: YuNet on ncnn. YUYV → letterboxed 640×640 BGR on the CPU (`yunetPreprocess`, bilinear), one ncnn command buffer for all outputs, then `yunetDecode`. Per-call timings go to `det_*_ms`. Includes ncnn, so no Vulkan headers |
| `include/yunet_decode.h`, `src/yunet_decode.cpp` | YuNet input preprocessing (letterbox, bilinear or nearest) and anchor decode + greedy NMS + mapping to frame pixels, without ncnn, so it is unit-tested in every build |
| `include/pixel_convert.h`, `src/pixel_convert.cpp` | NV12, YU12 and padded YUYV camera frames → compact YUYV (CPU) |
| `include/mjpeg.h`, `src/mjpeg.cpp` | `MjpegDecoder`: libjpeg-turbo decode to planes, packed to YUYV (4:4:4 / 4:2:2 / 4:2:0 / 4:4:0 / 4:1:1 / grey); a stub when built without libturbojpeg |
| `include/detector.h`, `src/detector.cpp` | `Detector` interface (+ `validate()` at start) + `full`, `none`, `static`, `pattern` (oracle); `BoxHold` (temporal hold, IoU matching); `detectOrHideAll` (a detector error hides the whole frame); `padAndClip` |
| `include/presenter.h`, `src/presenter.cpp` | GLFW window, swapchain, `vkCmdBlitImage` to the swapchain (letterboxed, optional side by side), keys |
| `src/main.cpp` | CLI (option checks, `--unsafe-debug` gate), frame loop, streamed CSV, fixed-memory summary (`Reservoir` in `include/stats.h`) |
| `include/event_log.h`, `src/event_log.cpp` | `--event-log` (thread-safe JSON Lines, no pixels or box positions) and `--config` file parsing |
| `packaging/` | hardened systemd unit and example config for unattended camera → v4l2loopback use |
| `include/eval.h`, `src/eval.cpp`, `src/eval_main.cpp` | `obscura_eval`: WIDER ground-truth parser, exact union coverage, per-size statistics; runs the same detector + padding as `obscura_rt` on still images |
| `src/reference.cpp`, `tests/selftest.cpp` | CPU reference + GPU self-test |

## One frame

```
CPU                                         GPU (one queue)
---                                         ---------------
source.next()            ── capture_ns
pipe.acquireSlot(s)      ── wait for slot s's fence; collect its GPU timestamps
memcpy → staging[s]
detectOrHideAll() → boxes → BoxHold → padAndClip → boxes SSBO[s]
pipe.record(s)  ───────────────────────────► batch 1: [ts0] copy staging→yuyv [ts1]
                                                       convert → rgba + out   [ts2]
                                                       anonymize (bbox only)  [ts3]
                                                       [encode out → YUYV, with --output]
presenter.acquire(s)     ── vkAcquireNextImageKHR
presenter.recordBlit()   ───────────────────────────► batch 2 (waits acquire semaphore):
pipe.finish(s)                                         blit raw/out → swapchain, [readback] [ts4]
pipe.submit(s)           ── one vkQueueSubmit, 2 batches, fence[s], signals render semaphore
presenter.present()      ── vkQueuePresentKHR
[with --output] pipe.acquireSlot(s) ── wait for this frame, write its YUYV to the sink
```

### Synchronization choices

- **Images live in `VK_IMAGE_LAYOUT_GENERAL`** for their whole life. Storage writes, copies and blits are all legal there, so per-frame barriers are plain memory barriers. On the GPUs tested, nothing here needs the bandwidth of optimal transfer layouts.
- **Per-slot resources.** Staging, YUYV buffer, both images, box SSBO, descriptor sets, both command buffers and the 5 timestamp queries are duplicated for each of the 2 slots. A slot is reused only after its fence signals, so the only hazards are inside one command buffer and are covered by explicit barriers.
- **Two batches per submit.** The swapchain-acquire wait applies only to the output batch, so it can never be counted as upload time.
- **The swapchain image is only ever a transfer destination.** `UNDEFINED → TRANSFER_DST → PRESENT_SRC`, with a clear first (letterbox bars), so no graphics pipeline or render pass is needed.

### Anonymize pass

`out` already holds the frame (the convert pass wrote it). Only the blocks covering the boxes' bounding rectangle are dispatched (`origin_x/origin_y` push constants). For each block:
1. skip it if no box intersects it (a workgroup-uniform test);
2. for pixelate, average the whole block: 256 invocations each sum a strided share, then a shared-memory tree reduction;
3. write the average or the fill colour to every block pixel that lies inside any box.

For blocks ≤ 8 px, `anonymize_serial.comp` does the same with one invocation per block, because a 16×16 workgroup would leave most lanes idle. The crossover was measured with `--anon-kernel serial|group` on both GPUs.

Because the grid is aligned to the image rather than the box, a moving box reveals or hides whole blocks of a stable mosaic instead of a "swimming" one. Pixels outside every box keep the copied input, and the self-test checks that bit for bit.



## Detector integration (M3)

Today (`--detector yunet`):

```
YUYV frame (CPU) ──► letterbox 640×640 BGR (CPU) ──► ncnn::Extractor (its own VkDevice, or CPU)
                                                          │ 12 small output tensors
                                       yunetDecode + NMS ◄┘ (CPU)
                                                          │
                                       boxes SSBO ──► anonymize.comp
```

Target: the preprocessing becomes a compute pass on ObscuraRT's RGBA image, on the `VkDevice` that ncnn creates, so the model input never goes through the CPU. Running ObscuraRT's pipelines on ncnn's device is validated headless (`obscura_selftest --ncnn-device N`); the window path is blocked by ncnn's compute-only queue and missing surface extensions (see ROADMAP.md).

## Failure behaviour

ObscuraRT fails closed where it can:
- a detector that throws on a frame → that whole frame is hidden (`--on-detector-error full`, default) or the run stops (`exit`);
- configuration that would hide nothing (a `static:` box outside the frame, `pattern` without the test pattern) → error before the first frame;
- options that show or store raw frames or weaken anonymization → refused without `--unsafe-debug`;
- a camera that stops delivering frames for 3 s is reopened for up to `--reconnect` seconds, then the run ends (systemd restarts it); an output reader that goes away ends the run; nothing raw is shown in between;
- every way out of the run writes a `stop` event with its reason to `--event-log`, so a log reader can tell a planned stop from a failure.

A detector that runs but **misses** a face is not detectable from inside the pipeline; `--hold`, `--pad` and `--mode fill` reduce the damage, and an accuracy check on labelled data is still open (ROADMAP M3).

## Non-goals

- Compliance claims: ObscuraRT is a tool. KVKK/GDPR compliance is a legal assessment.
- Non-Linux capture backends.
