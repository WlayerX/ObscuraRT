# Measurement method

**Rule: no performance number is published without the raw log of the run it came from, in `bench/results/`.**

## CSV columns (`--csv`)

The file starts with `#` metadata lines: version, git revision, UTC date, device, driver, kernel, input, detector, mode and warm-up count. After that comes one row per frame.

| Column | Clock | Meaning |
|---|---|---|
| `capture_ns` | CPU, CLOCK_MONOTONIC | V4L2: the driver's buffer timestamp (the source, start of exposure or end of frame, is printed in the input line). File/test input: the time the frame was handed out. |
| `decode_ms` | CPU | MJPEG → YUYV decode (libjpeg-turbo, `TJFLAG_FASTDCT`) plus packing; empty for YUYV, file and test input. It happens after `capture_ns`, so it is included in the capture→submit latency. |
| `wait_slot_ms` | CPU | time blocked until the previous GPU work of this frame slot finished |
| `staging_copy_ms` | CPU | `memcpy` of the frame into the host-visible staging buffer |
| `detect_ms` | CPU | detector time, total (trivial for `full`/`static`/`pattern`) |
| `det_pre_ms`, `det_infer_ms`, `det_post_ms` | CPU | ML detector breakdown: frame → model input (CPU), ncnn inference including upload/download when on the GPU, output decode + NMS. Empty for rule-based detectors. ncnn's GPU work is not in the `gpu_*` columns: it runs in ncnn's own command buffers. |
| `record_submit_ms` | CPU | command recording, `vkAcquireNextImageKHR` (with a window) and `vkQueueSubmit`. With FIFO present this includes waiting for vsync. |
| `capture_to_submit_ms` | CPU | `capture_ns` → `vkQueueSubmit` returned. With the capture thread (default for cameras) this includes the time a frame waited in its queue (at most 2 frames). |
| `capture_to_present_submit_ms` | CPU | `capture_ns` → `vkQueuePresentKHR` returned. This means **queued for presentation, not shown on screen.** It is not called "end-to-end" and is empty in headless runs. |
| `gpu_upload_ms` | GPU timestamps | staging → device-local buffer copy |
| `gpu_convert_ms` | GPU | YUYV → RGBA compute pass (writes both the raw and the output image) |
| `gpu_anonymize_ms` | GPU | anonymize compute pass (only the boxes' bounding rectangle) |
| `gpu_output_ms` | GPU | `--output` encode (anonymized RGBA → YUYV), blit to the swapchain and/or readback copy. With a window this batch waits on the swapchain-acquire semaphore, so it can include that wait. |
| `gpu_total_ms` | GPU | first → last timestamp of the frame |
| `boxes` | | boxes after padding and clipping |
| `presented` | | 1 if the frame was presented |
| `det_error` | | 1 if the detector failed on this frame and the whole frame was hidden |
| `sink_ms` | CPU | `--output` only: waiting for this frame's GPU work after submit, plus writing it to the sink. Not included in `capture_to_submit_ms`. |

GPU stage times come from `vkCmdWriteTimestamp` × `timestampPeriod`, masked to `timestampValidBits`. If the queue reports no timestamp support, the GPU columns stay empty. **GPU ticks and CPU clock readings are never put on one time axis**: there are no calibrated timestamps yet (`VK_KHR_calibrated_timestamps`). GPU stages are durations, and stages of consecutive frames can overlap.

## Summary statistics

Warm-up frames are excluded. Percentiles use the nearest rank. `obscura_rt` prints mean/p50/p95/p99 at exit, and `tools/summarize.py` computes the same from the CSV. Rows are written to the CSV as soon as each frame's GPU timings are known, so memory does not grow with the run. Up to 131 072 measured frames the exit summary is exact; beyond that it is computed from a fixed-size uniform random sample (fixed seed) and says so, while `n` still counts every frame. Use the CSV and `tools/summarize.py` for exact numbers on long runs. FPS is submitted frames ÷ wall time between the first and last measured submit.

## Protocol (v2)

- 100 warm-up frames, then 1000 measured frames (`tools/bench.sh`).
- `tools/device_report.sh` saves kernel, CPU, power profile, GPU clocks and power state (`nvidia-smi`), `vulkaninfo --summary`, and on a Pi `vcgencmd get_throttled` / temperature, next to every result.
- **GPU clock state changes GPU stage times.** A paced run (a camera at 15 fps, or `--fps 15`) lets the GPU clock down between frames: on the RTX 4060 Laptop the same 720p anonymize pass took 0.577 ms at 15 fps and 0.057 ms unpaced. Benchmark tables are unpaced; live-camera numbers are reported separately and are not compared with them.
- To compare devices, use the same input: the synthetic pattern (as in the published results), or a recorded raw YUYV clip replayed with `--input file:`. That keeps camera limits out of pipeline cost. Live-camera runs are reported separately.
- Each result says which anonymization mode it used (pixelate block size or fill) and what was hidden (whole frame or regions).
- Test clips are recorded only with consenting participants, and are not published if they show identifiable people.

## Known limits of the current numbers

- No detector is in the loop yet. Region runs use the test pattern's own rectangles.
- The headless synthetic runs are capped by the CPU drawing the pattern, so their FPS is not a pipeline number.
- Laptop results depend on the power profile and thermal state, which is why they are recorded in `device.txt`.
