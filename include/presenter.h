// ObscuraRT - on-device video anonymization with Vulkan compute
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

#include "vulkan_context.h"

#include <cstdint>
#include <string>
#include <vector>

struct GLFWwindow;

namespace obscura {

/// Keys the main loop cares about, collected between polls.
struct InputEvents {
    bool quit = false;
    bool toggle_anon = false;     // Space
    bool toggle_outline = false;  // B
    bool toggle_sbs = false;      // S
    bool next_mode = false;       // M
    int block_delta = 0;          // + / -
};

/// GLFW window + swapchain. Frames are shown with vkCmdBlitImage (no graphics
/// pipeline needed): either the anonymized output alone, or raw | anonymized side
/// by side. Window-system setup must happen before the Vulkan instance exists.
class Presenter {
public:
    /// Creates the window. Call before constructing VulkanContext.
    Presenter(uint32_t width, uint32_t height, const std::string& title);
    ~Presenter();
    Presenter(const Presenter&) = delete;
    Presenter& operator=(const Presenter&) = delete;

    static std::vector<const char*> requiredInstanceExtensions();
    static bool presentSupport(VkInstance, VkPhysicalDevice, uint32_t family);

    void attach(const VulkanContext* ctx, VkPresentModeKHR preferred);

    /// Acquires the next swapchain image for frame slot `slot`. Returns false if the
    /// window is minimized; the frame should then be skipped.
    bool acquire(uint32_t slot);
    VkSemaphore acquireSemaphore(uint32_t slot) const { return acquire_sems_[slot]; }
    VkSemaphore renderSemaphore() const { return render_sems_[image_index_]; }

    void recordBlit(VkCommandBuffer cmd, const Image& raw, const Image& out, bool side_by_side);
    /// vkQueuePresentKHR for the acquired image. Returns when the call returns
    /// (the image is queued for presentation, not necessarily on screen).
    void present();

    InputEvents poll();
    void setTitle(const std::string& title);
    const char* presentModeName() const;

private:
    GLFWwindow* window_ = nullptr;
    const VulkanContext* ctx_ = nullptr;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkFormat format_ = VK_FORMAT_UNDEFINED;
    VkExtent2D extent_{};
    VkPresentModeKHR preferred_mode_ = VK_PRESENT_MODE_FIFO_KHR;
    VkPresentModeKHR mode_ = VK_PRESENT_MODE_FIFO_KHR;
    std::vector<VkImage> images_;
    std::vector<VkSemaphore> acquire_sems_;  // per frame slot
    std::vector<VkSemaphore> render_sems_;   // per swapchain image
    uint32_t image_index_ = 0;
    bool needs_recreate_ = false;
    InputEvents events_;

    void createSwapchain();
    void destroySwapchain();
    static void keyCallback(GLFWwindow* w, int key, int scancode, int action, int mods);
};

}  // namespace obscura
