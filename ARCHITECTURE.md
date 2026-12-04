# Architecture

> Privacy at the edge: frame pixels are hidden on the GPU before anything is shown or stored.

## Files

| File | Responsibility |
|---|---|
| `include/vulkan_context.h`, `src/vulkan_context.cpp` | instance, optional validation, device choice (discrete > integrated > CPU, or `--device N`), one queue with graphics + compute (+ present), buffer/image/shader helpers, `monotonicNs()` |
| `include/frame_pipeline.h`, `src/frame_pipeline.cpp` | per-frame GPU work: upload → YUYV→RGBA → anonymize, two frames in flight, timestamp queries, optional readback |
| `shaders/yuyv_to_rgba.comp` | one invocation per pixel pair, BT.601 limited range; writes both the raw and the output image, so the output starts as a copy of the frame without a separate copy pass |
| `shaders/anonymize.comp` | one 16×16 workgroup per image-aligned block that intersects a box: shared-memory block average or solid fill, optional outlines |
| `shaders/anonymize_serial.comp` | same result, one invocation per block; used for blocks ≤ 8 px where it is faster |
| `include/frame_source.h`, `src/frame_source.cpp` | `TestPatternSource` (synthetic, with ground-truth boxes), `FileSource` (raw YUYV in memory), `V4l2Source` (mmap streaming, driver timestamps; YUYV, or MJPEG decoded to YUYV) |
| `include/ncnn_device.h`, `src/ncnn_device.cpp` | the only file that includes ncnn (its `simplevk` types clash with `<vulkan/vulkan.h>`): opens ncnn's GPU, takes one compute queue, hands back opaque handles that `VulkanContext(ExternalDevice)` wraps without owning |
| `src/yunet_detector.cpp` | `--detector yunet`: YuNet on ncnn. YUYV → letterboxed 640×640 BGR on the CPU, one ncnn command buffer for all outputs, anchor decode + NMS, boxes mapped back to frame pixels. Per-call timings go to `det_*_ms`. Includes ncnn, so no Vulkan headers |
| `include/mjpeg.h`, `src/mjpeg.cpp` | `MjpegDecoder`: libjpeg-turbo decode to planes, packed to YUYV (4:4:4 / 4:2:2 / 4:2:0 / 4:4:0 / 4:1:1 / grey); a stub when built without libturbojpeg |
| `include/detector.h`, `src/detector.cpp` | `Detector` interface + `full`, `none`, `static`, `pattern` (oracle); `BoxHold` (temporal hold, IoU matching); `padAndClip` |
| `include/presenter.h`, `src/presenter.cpp` | GLFW window, swapchain, `vkCmdBlitImage` to the swapchain (letterboxed, optional side by side), keys |
| `src/main.cpp` | CLI, frame loop, CSV + summary |
| `src/reference.cpp`, `tests/selftest.cpp` | CPU reference + GPU self-test |

## One frame

```
CPU                                         GPU (one queue)
---                                         ---------------
source.next()            ── capture_ns
pipe.acquireSlot(s)      ── wait for slot s's fence; collect its GPU timestamps
memcpy → staging[s]
detector.detect() → boxes → BoxHold → padAndClip → boxes SSBO[s]
pipe.record(s)  ───────────────────────────► batch 1: [ts0] copy staging→yuyv [ts1]
                                                       convert → rgba + out   [ts2]
                                                       anonymize (bbox only)  [ts3]
presenter.acquire(s)     ── vkAcquireNextImageKHR
presenter.recordBlit()   ───────────────────────────► batch 2 (waits acquire semaphore):
pipe.finish(s)                                         blit raw/out → swapchain, [readback] [ts4]
pipe.submit(s)           ── one vkQueueSubmit, 2 batches, fence[s], signals render semaphore
presenter.present()      ── vkQueuePresentKHR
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



## Detector integration (M3, planned)

```
rgba image ──► preprocess compute (resize/letterbox → model input) ──► ncnn::Extractor (Vulkan)
                                                                          │ small output tensor
                                                     CPU box decode ◄─────┘
                                                          │
                                                     boxes SSBO ──► anonymize.comp (exists)
```

The open question is whether ObscuraRT can build its pipelines on the `VkDevice` that ncnn creates. That is validated first, with a fallback documented in ROADMAP.md.

## Non-goals

- Compliance claims: ObscuraRT is a tool. KVKK/GDPR compliance is a legal assessment.
- Non-Linux capture backends.
