# Building ObscuraRT

Linux only. Capture uses V4L2, and CMake stops on other systems.

## Dependencies

| Package (Ubuntu/Debian) | Why |
|---|---|
| `build-essential`, `cmake` (≥ 3.20) | C++20 compiler and build |
| `libvulkan-dev` | Vulkan headers and loader |
| `glslc` | GLSL → SPIR-V at build time (shaders are embedded in the binary) |
| `libglfw3-dev` (≥ 3.3) | window + Vulkan surface |
| a Vulkan driver | NVIDIA proprietary, Mesa RADV/ANV, or `mesa-vulkan-drivers` (lavapipe, CPU) |

Optional: `vulkan-tools` (`vulkaninfo`, used by `tools/device_report.sh`), `vulkan-validationlayers` (for `--validation`), `glslang-tools` (CI shader check).

```bash
sudo apt-get install build-essential cmake libvulkan-dev glslc libglfw3-dev
sudo apt-get install libturbojpeg0-dev   # optional: MJPEG cameras (720p/1080p on most webcams)
```

### Optional: ncnn (for ML detectors, M3)

ncnn is not packaged with the right options on most distributions, so it is built from source into `third_party/` (git-ignored, about 145 MB download, about 3 minutes on 12 cores):

```bash
tools/build_ncnn.sh                      # pinned release 20261020, Vulkan on
cmake -S . -B build                      # prints "ncnn: enabled (..., Vulkan)"
cmake --build build -j"$(nproc)"
./build/obscura_selftest --ncnn-device 0 # every GPU check, on ncnn's own VkDevice
```

For face detection, fetch and convert the YuNet model (OpenCV Zoo, MIT; downloads 227 KB plus the 28 MB pnnx converter), then use `--detector yunet`:

```bash
tools/get_yunet.sh                       # models/yunet/yunet.ncnn.{param,bin}, git-ignored
```

`--ncnn-device N` uses ncnn's GPU numbering, which can differ from `--device`: ncnn skips CPU devices such as llvmpipe. Without ncnn the build is unchanged; there is simply no detector backend yet.

OpenCV and GLM were dependencies of earlier versions and are no longer needed.

## Build and test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
```

`obscura_selftest` runs the GPU pipeline on random frames and compares the results with a CPU reference. It checks YUYV→RGBA within ±1 per channel, the anonymize output, that fill covers every box pixel, and that pixels outside boxes are unchanged. Use `--device N` to pick a GPU, and `--validation` for validation layers. With ncnn built in, `--ncnn-device N` runs the same checks on ncnn's `VkDevice` and one of its compute queues, then runs a small network through ncnn on that device and compares it with ncnn on the CPU (validation layers there: `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`, since ncnn creates the instance).

Tested on Ubuntu 25.10 with:
- NVIDIA GeForce RTX 4060 Laptop GPU, driver 580.196.11
- AMD Radeon 760M (RADV, Mesa 25.2.8)
- llvmpipe (Mesa 25.2.8), the same driver family CI uses (lavapipe)

## CMake options

| Option | Default | |
|---|---|---|
| `OBSCURA_BUILD_TESTS` | `ON` | build `obscura_selftest` and register it with CTest |
| `OBSCURA_WITH_NCNN` | `ON` | use ncnn if found (`third_party/ncnn-install` or `ncnn_DIR`); off = never |
| `CMAKE_BUILD_TYPE` | `Release` | |

## Troubleshooting

- **`glfwInit failed`**: there is no display. Use `--headless`.
- **`no suitable Vulkan device`**: run `vulkaninfo --summary`, then try `--device N` (see `--list-devices`).
- **The camera cannot deliver the requested size**: it probably offers that size only as MJPEG, and the build has no libturbojpeg. CMake prints `MJPEG input: enabled` or `disabled`; install `libturbojpeg0-dev` and re-run cmake. `obscura_rt --list-formats /dev/video0` shows every format and whether it is supported.
- **`--validation` prints "not installed"**: install `vulkan-validationlayers`.
