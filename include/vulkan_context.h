// ObscuraRT - on-device video anonymization with Vulkan compute
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace obscura {

const char* vkResultName(VkResult r);

#define VK_CHECK(expr)                                                              \
    do {                                                                            \
        VkResult vk_check_result_ = (expr);                                         \
        if (vk_check_result_ != VK_SUCCESS)                                         \
            throw std::runtime_error(std::string(#expr " -> ") +                    \
                                     ::obscura::vkResultName(vk_check_result_));    \
    } while (0)

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;  // non-null for host-visible buffers
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    uint32_t width = 0;
    uint32_t height = 0;
    VkFormat format = VK_FORMAT_UNDEFINED;
};

struct ContextOptions {
    int device_index = -1;                     // -1: prefer a discrete GPU
    bool validation = false;                   // enable VK_LAYER_KHRONOS_validation
    std::vector<const char*> instance_extensions;  // e.g. from glfwGetRequiredInstanceExtensions
    bool need_swapchain = false;
    // Optional: returns true if queue family `family` of `device` can present.
    bool (*present_support)(VkInstance, VkPhysicalDevice, uint32_t family) = nullptr;
};

struct DeviceInfo {
    std::string name;
    std::string driver;
    std::string type;
    uint32_t api_version = 0;
    uint32_t vendor_id = 0;
    float timestamp_period_ns = 0.0f;  // ns per timestamp tick
    uint32_t timestamp_valid_bits = 0;  // 0 => no timestamps on our queue
    VkQueueFlags queue_flags = 0;       // of the queue family we submit to
};

/// Handles of a device created by someone else (e.g. ncnn). The context does not
/// destroy the device or instance; it only creates its own command pool on `queue_family`.
struct ExternalDevice {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;  // must not be used by anyone else while the context lives
    uint32_t queue_family = UINT32_MAX;
};

/// Vulkan instance, physical/logical device and one queue that supports
/// graphics + compute (+ present when a window is used). Owns a command pool.
/// Can also wrap an external device (headless only: its queue may lack graphics).
class VulkanContext {
public:
    explicit VulkanContext(const ContextOptions& opts);
    explicit VulkanContext(const ExternalDevice& ext);
    ~VulkanContext();
    VulkanContext(const VulkanContext&) = delete;
    VulkanContext& operator=(const VulkanContext&) = delete;

    static void listDevices();
    /// Validation-layer messages of error severity seen so far (all contexts in the process).
    static uint32_t validationErrorCount();

    VkInstance instance() const { return instance_; }
    VkPhysicalDevice physicalDevice() const { return physical_device_; }
    VkDevice device() const { return device_; }
    VkQueue queue() const { return queue_; }
    uint32_t queueFamily() const { return queue_family_; }
    VkCommandPool commandPool() const { return command_pool_; }
    const DeviceInfo& info() const { return info_; }
    bool ownsDevice() const { return owns_device_; }

    Buffer createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, bool host_visible,
                        bool prefer_cached = false, bool prefer_device_local = false) const;
    /// True if some memory type is device-local, host-visible and host-coherent at once
    /// (unified memory: iGPUs, the Pi, CPU drivers, and dGPUs with resizable BAR).
    bool hasHostVisibleDeviceLocal() const;
    void destroyBuffer(Buffer& b) const;

    Image createImage(uint32_t w, uint32_t h, VkFormat format, VkImageUsageFlags usage) const;
    void destroyImage(Image& img) const;

    VkShaderModule createShaderModule(const uint32_t* code, size_t size_bytes) const;

    /// Records with `fn`, submits, waits. For one-off setup work only.
    template <class F>
    void immediate(F&& fn) const {
        VkCommandBuffer cmd = beginOneShot();
        fn(cmd);
        endOneShot(cmd);
    }

private:
    VkInstance instance_ = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT messenger_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t queue_family_ = UINT32_MAX;
    VkCommandPool command_pool_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props_{};
    DeviceInfo info_;
    bool owns_device_ = true;

    void finishSetup();  // device info, memory properties, command pool

    uint32_t findMemoryType(uint32_t type_bits, VkMemoryPropertyFlags required,
                            VkMemoryPropertyFlags preferred) const;
    VkCommandBuffer beginOneShot() const;
    void endOneShot(VkCommandBuffer cmd) const;
};

/// CLOCK_MONOTONIC in nanoseconds (same clock V4L2 uses for buffer timestamps).
uint64_t monotonicNs();

}  // namespace obscura
