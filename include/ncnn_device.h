// ObscuraRT - sharing ncnn's Vulkan device.
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

// No Vulkan headers here on purpose: ncnn is built with its own loader (simplevk),
// whose type definitions clash with <vulkan/vulkan.h>. Only src/ncnn_device.cpp
// includes ncnn; everything else sees opaque handles.

#include <cstdint>
#include <string>

namespace obscura {

/// True when the build found ncnn with Vulkan (OBSCURA_HAVE_NCNN).
bool ncnnSupported();

/// ncnn's device, opened with ncnn::create_gpu_instance(). ncnn owns the VkInstance and
/// VkDevice; ObscuraRT takes one queue of ncnn's compute family via acquire_queue() and
/// wraps the handles in a non-owning VulkanContext (see ExternalDevice).
struct NcnnDevice {
    int gpu_index = -1;               // ncnn's index (ncnn skips CPU devices like llvmpipe)
    std::string name;
    void* instance = nullptr;         // VkInstance
    void* physical_device = nullptr;  // VkPhysicalDevice
    void* device = nullptr;           // VkDevice
    void* queue = nullptr;            // VkQueue taken from ncnn's pool
    uint32_t queue_family = UINT32_MAX;
    uint32_t queue_count = 0;         // queues ncnn created in that family
};

int ncnnGpuCount();
NcnnDevice ncnnOpenDevice(int gpu_index);  // throws on failure
void ncnnCloseDevice(NcnnDevice& d);       // returns the queue; destroys ncnn's GPU instance

/// Runs a small fixed network (3x3 convolution + ReLU, fp32) through ncnn on the GPU and
/// on the CPU and compares them. Returns the max abs difference, or a negative value on
/// error. `gpu_ms` receives the mean GPU extract time over `runs` runs.
double ncnnSelfCheck(int gpu_index, int runs, double* gpu_ms);

}  // namespace obscura
