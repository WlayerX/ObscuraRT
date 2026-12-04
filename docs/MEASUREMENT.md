# Measurement method

**Rule: no performance number is published without the raw log of the run it came from, in `bench/results/`.**

## CSV columns (`--csv`)

The file starts with `#` metadata lines: version, git revision, UTC date, device, driver, kernel, input, detector, mode and warm-up count. After that comes one row per frame.

| Column | Clock | Meaning |
|---|---|---|
| `capture_ns` | CPU, CLOCK_MONOTONIC | V4L2: the driver's buffer timestamp (the source, start of exposure or end of frame, is printed in the input line). File/test input: the time the frame was handed out. |
| `wait_slot_ms` | CPU | time blocked until the previous GPU work of this frame slot finished |
| `staging_copy_ms` | CPU | `memcpy` of the frame into the host-visible staging buffer |
| `detect_ms` | CPU | detector time (trivial today; ncnn inference will be timed here) |
| `record_submit_ms` | CPU | command recording, `vkAcquireNextImageKHR` (with a window) and `vkQueueSubmit`. With FIFO present this includes waiting for vsync. |
| `capture_to_submit_ms` | CPU | `capture_ns` → `vkQueueSubmit` returned |
| `capture_to_present_submit_ms` | CPU | `capture_ns` → `vkQueuePresentKHR` returned. This means **queued for presentation, not shown on screen.** It is not called "end-to-end" and is empty in headless runs. |
| `gpu_upload_ms` | GPU timestamps | staging → device-local buffer copy |
| `gpu_convert_ms` | GPU | YUYV → RGBA compute pass (writes both the raw and the output image) |
| `gpu_anonymize_ms` | GPU | anonymize compute pass (only the boxes' bounding rectangle) |
| `gpu_output_ms` | GPU | blit to the swapchain and/or readback copy. With a window this batch waits on the swapchain-acquire semaphore, so it can include that wait. |
| `gpu_total_ms` | GPU | first → last timestamp of the frame |
| `boxes` | | boxes after padding and clipping |
| `presented` | | 1 if the frame was presented |

GPU stage times come from `vkCmdWriteTimestamp` × `timestampPeriod`, masked to `timestampValidBits`. If the queue reports no timestamp support, the GPU columns stay empty. **GPU ticks and CPU clock readings are never put on one time axis**: there are no calibrated timestamps yet (`VK_KHR_calibrated_timestamps`). GPU stages are durations, and stages of consecutive frames can overlap.

## Summary statistics

Warm-up frames are excluded. Percentiles use the nearest rank. `obscura_rt` prints mean/p50/p95/p99 at exit, and `tools/summarize.py` computes the same from the CSV. FPS is submitted frames ÷ wall time between the first and last measured submit.

## Protocol (v2)

- 100 warm-up frames, then 1000 measured frames (`tools/bench.sh`).
- `tools/device_report.sh` saves kernel, CPU, power profile, GPU clocks and power state (`nvidia-smi`), `vulkaninfo --summary`, and on a Pi `vcgencmd get_throttled` / temperature, next to every result.
- To compare devices, use the same input: the synthetic pattern (as in the published results), or a recorded raw YUYV clip replayed with `--input file:`. That keeps camera limits out of pipeline cost. Live-camera runs are reported separately.
- Each result says which anonymization mode it used (pixelate block size or fill) and what was hidden (whole frame or regions).
- Test clips are recorded only with consenting participants, and are not published if they show identifiable people.

## Known limits of the current numbers

- No detector is in the loop yet. Region runs use the test pattern's own rectangles.
- The headless synthetic runs are capped by the CPU drawing the pattern, so their FPS is not a pipeline number.
- Laptop results depend on the power profile and thermal state, which is why they are recorded in `device.txt`.
