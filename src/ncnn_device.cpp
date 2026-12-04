// ObscuraRT - sharing ncnn's Vulkan device.
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only
//
// The only translation unit that includes ncnn (see include/ncnn_device.h).

#include "ncnn_device.h"

#include <stdexcept>

#ifdef OBSCURA_HAVE_NCNN
#include <gpu.h>  // ncnn (its include dir is .../include/ncnn)
#include <net.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <vector>
#endif

namespace obscura {

#ifdef OBSCURA_HAVE_NCNN

bool ncnnSupported() { return true; }

int ncnnGpuCount() {
    if (ncnn::create_gpu_instance() != 0) return 0;
    return ncnn::get_gpu_count();
}

NcnnDevice ncnnOpenDevice(int gpu_index) {
    if (ncnn::create_gpu_instance() != 0) throw std::runtime_error("ncnn::create_gpu_instance failed");
    const int n = ncnn::get_gpu_count();
    if (gpu_index < 0 || gpu_index >= n)
        throw std::runtime_error("ncnn GPU index " + std::to_string(gpu_index) + " out of range (ncnn sees " +
                                 std::to_string(n) + ")");
    ncnn::VulkanDevice* vd = ncnn::get_gpu_device(gpu_index);
    if (!vd) throw std::runtime_error("ncnn::get_gpu_device failed");

    NcnnDevice d;
    d.gpu_index = gpu_index;
    d.name = vd->info.device_name();
    d.instance = ncnn::get_gpu_instance();
    d.physical_device = vd->info.physical_device();
    d.device = vd->vkdevice();
    d.queue_family = vd->info.compute_queue_family_index();
    d.queue_count = vd->info.compute_queue_count();
    if (d.queue_count < 2)
        throw std::runtime_error("ncnn's compute family has a single queue; taking it would starve ncnn");
    VkQueue q = vd->acquire_queue(d.queue_family);
    if (!q) throw std::runtime_error("ncnn acquire_queue failed");
    d.queue = q;
    return d;
}

void ncnnCloseDevice(NcnnDevice& d) {
    if (d.queue) {
        ncnn::VulkanDevice* vd = ncnn::get_gpu_device(d.gpu_index);
        if (vd) vd->reclaim_queue(d.queue_family, static_cast<VkQueue>(d.queue));
        d.queue = nullptr;
    }
    ncnn::destroy_gpu_instance();
}

double ncnnSelfCheck(int gpu_index, int runs, double* gpu_ms) {
    // 16x16x8 input -> 3x3 conv (8 -> 16 channels, pad 1, bias) -> ReLU.
    static const char* kParam =
        "7767517\n"
        "3 3\n"
        "Input        data 0 1 data 0=16 1=16 2=8\n"
        "Convolution  conv 1 1 data c 0=16 1=3 4=1 5=1 6=1152\n"
        "ReLU         relu 1 1 c out\n";
    // Model blob: weight tag 0 (raw fp32) + 1152 weights, then 16 bias values (no tag).
    std::vector<float> blob(1 + 1152 + 16);
    uint32_t tag = 0;
    std::memcpy(&blob[0], &tag, 4);
    for (int i = 0; i < 1152; ++i) blob[1 + i] = std::sin(0.37f * float(i)) * 0.25f;
    for (int i = 0; i < 16; ++i) blob[1 + 1152 + i] = 0.05f * float(i % 5) - 0.1f;

    ncnn::Mat in(16, 16, 8);
    for (int c = 0; c < 8; ++c) {
        float* p = in.channel(c);
        for (int i = 0; i < 256; ++i) p[i] = std::cos(0.11f * float(i + 31 * c));
    }

    auto run = [&](bool gpu, ncnn::Mat& out, double* ms) -> bool {
        ncnn::Net net;
        net.opt.use_vulkan_compute = gpu;
        // fp32 throughout so the GPU/CPU comparison is tight; real models will use fp16.
        net.opt.use_fp16_packed = net.opt.use_fp16_storage = net.opt.use_fp16_arithmetic = false;
        if (gpu) net.set_vulkan_device(gpu_index);
        if (net.load_param_mem(kParam) != 0) return false;
        if (net.load_model(reinterpret_cast<const unsigned char*>(blob.data())) == 0) return false;
        const int n = gpu ? runs : 1;
        double total = 0;
        for (int i = 0; i < n; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            ncnn::Extractor ex = net.create_extractor();
            ex.input("data", in);
            if (ex.extract("out", out) != 0) return false;
            if (i > 0 || n == 1)  // first GPU run includes pipeline creation
                total += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        if (ms) *ms = total / double(n > 1 ? n - 1 : 1);
        return true;
    };

    ncnn::Mat out_gpu, out_cpu;
    if (!run(true, out_gpu, gpu_ms) || !run(false, out_cpu, nullptr)) return -1.0;
    if (out_gpu.w != out_cpu.w || out_gpu.h != out_cpu.h || out_gpu.c != out_cpu.c) return -1.0;
    double diff = 0;
    for (int c = 0; c < out_cpu.c; ++c) {
        const float* a = out_gpu.channel(c);
        const float* b = out_cpu.channel(c);
        for (int i = 0; i < out_cpu.w * out_cpu.h; ++i) diff = std::max(diff, double(std::fabs(a[i] - b[i])));
    }
    return diff;
}

#else  // no ncnn

bool ncnnSupported() { return false; }
int ncnnGpuCount() { return 0; }
NcnnDevice ncnnOpenDevice(int) { throw std::runtime_error("built without ncnn"); }
void ncnnCloseDevice(NcnnDevice&) {}
double ncnnSelfCheck(int, int, double*) { return -1.0; }

#endif

}  // namespace obscura
