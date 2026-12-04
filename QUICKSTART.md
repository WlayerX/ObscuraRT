# Quick start

```bash
sudo apt-get install build-essential cmake libvulkan-dev glslc libglfw3-dev
cmake -S . -B build && cmake --build build -j"$(nproc)"
ctest --test-dir build                     # GPU self-test
./build/obscura_rt --side-by-side --outline
```

You should see a moving test pattern: raw on the left, and on the right the same frame with three subjects pixelated and their boxes outlined.

## Common runs

| Goal | Command |
|---|---|
| Which GPUs do I have? | `./build/obscura_rt --list-devices` |
| What can my webcam deliver? | `./build/obscura_rt --list-formats /dev/video0` |
| Webcam, everything hidden | `./build/obscura_rt --input v4l2:/dev/video0 --res 640x480` |
| Webcam at 720p (MJPEG if needed) | `./build/obscura_rt --input v4l2:/dev/video0 --res 1280x720` |
| Webcam, faces only (after the ncnn + YuNet setup) | `./build/obscura_rt --input v4l2:/dev/video0 --res 1280x720 --detector yunet --hold 3 --pad 16` |
| Webcam, one fixed region filled | `./build/obscura_rt --input v4l2:/dev/video0 --res 640x480 --detector static:100,50,200,300 --mode fill` |
| Record a raw clip for benchmarks | `./build/obscura_rt --input v4l2:/dev/video0 --res 640x480 --frames 300 --record clip.yuyv --headless` |
| Replay it at camera speed | `./build/obscura_rt --input file:clip.yuyv --res 640x480 --fps 30` |
| Benchmark, CSV | `./build/obscura_rt --headless --frames 1100 --warmup 100 --csv run.csv && python3 tools/summarize.py run.csv` |
| Full benchmark set for one device | `tools/bench.sh my-gpu-name [--device N]` |
| Save a frame | `./build/obscura_rt --headless --frames 30 --dump out.ppm` |

## Window keys

| Key | |
|---|---|
| Space | anonymization on/off |
| M | pixelate ↔ fill |
| + / - | block size |
| B | box outlines |
| S | side-by-side raw / anonymized |
| Q / Esc | quit |

With a camera, the default `--detector full` hides the whole frame. Face-only anonymization needs ncnn and the YuNet model (`tools/build_ncnn.sh`, `tools/get_yunet.sh`, re-run CMake), then `--detector yunet`. A detector can miss a face, so use `--hold` and `--pad` with it. Only film people who agreed to it, and don't publish raw frames.
