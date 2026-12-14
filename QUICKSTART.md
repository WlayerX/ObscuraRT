# Quick start

```bash
sudo apt-get install build-essential cmake libvulkan-dev glslc libglfw3-dev
cmake -S . -B build && cmake --build build -j"$(nproc)"
ctest --test-dir build                     # GPU self-test
./build/obscura_rt --outline
```

You should see a moving test pattern with three subjects pixelated and their boxes outlined. To compare with the raw frame side by side (local debugging only): `./build/obscura_rt --unsafe-debug --side-by-side --outline`.

## Common runs

| Goal | Command |
|---|---|
| Which GPUs do I have? | `./build/obscura_rt --list-devices` |
| What can my webcam deliver? | `./build/obscura_rt --list-formats /dev/video0` |
| Webcam, everything hidden | `./build/obscura_rt --input v4l2:/dev/video0 --res 640x480` |
| Webcam at 720p (MJPEG if needed) | `./build/obscura_rt --input v4l2:/dev/video0 --res 1280x720` |
| Webcam, faces only (after the ncnn + YuNet setup) | `./build/obscura_rt --input v4l2:/dev/video0 --res 1280x720 --detector yunet --hold 3 --pad 16` |
| Webcam, one fixed region filled | `./build/obscura_rt --input v4l2:/dev/video0 --res 640x480 --detector static:100,50,200,300 --mode fill` |
| Record a raw clip for benchmarks (stores raw frames) | `./build/obscura_rt --input v4l2:/dev/video0 --res 640x480 --frames 300 --record clip.yuyv --headless --unsafe-debug` |
| Anonymized virtual camera (v4l2loopback) | `sudo modprobe v4l2loopback video_nr=10 exclusive_caps=1`, then `./build/obscura_rt --input v4l2:/dev/video0 --res 1280x720 --headless --frames 0 --output v4l2:/dev/video10` |
| Anonymized video file via ffmpeg | `./build/obscura_rt --input v4l2:/dev/video0 --res 1280x720 --headless --frames 0 --output file:- \| ffmpeg -f rawvideo -pix_fmt yuyv422 -s 1280x720 -r 30 -i - -c:v libx264 -pix_fmt yuv420p out.mp4` |
| Replay it at camera speed | `./build/obscura_rt --input file:clip.yuyv --res 640x480 --fps 30` |
| Benchmark, CSV | `./build/obscura_rt --headless --frames 1100 --warmup 100 --csv run.csv && python3 tools/summarize.py run.csv` |
| Full benchmark set for one device | `tools/bench.sh my-gpu-name [--device N]` |
| How many faces does YuNet hide? (WIDER FACE val, after the ncnn + YuNet setup) | `./build/obscura_eval --gt wider_face_split/wider_face_val_bbx_gt.txt --images WIDER_val/images --detector yunet:gpu=cpu --pad 16` |
| Save a frame | `./build/obscura_rt --headless --frames 30 --dump out.ppm` |

## Window keys

| Key | |
|---|---|
| M | pixelate ↔ fill |
| + / - | block size (not below 8 px) |
| B | box outlines |
| Q / Esc | quit |
| Space | anonymization on/off (only with `--unsafe-debug`) |
| S | side-by-side raw / anonymized (only with `--unsafe-debug`) |

With a camera, the default `--detector full` hides the whole frame. Face-only anonymization needs ncnn and the YuNet model (`tools/build_ncnn.sh`, `tools/get_yunet.sh`, re-run CMake), then `--detector yunet`. A detector can miss a face, so use `--hold` and `--pad` with it, and prefer `--mode fill`. If the detector fails on a frame, that whole frame is hidden. Only film people who agreed to it, and don't publish raw frames.
