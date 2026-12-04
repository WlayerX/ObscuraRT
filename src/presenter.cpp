// ObscuraRT - on-device video anonymization with Vulkan compute
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only

#include "presenter.h"
#include "frame_pipeline.h"

#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>

#include <algorithm>
#include <iostream>

namespace obscura {

Presenter::Presenter(uint32_t width, uint32_t height, const std::string& title) {
    if (!glfwInit()) throw std::runtime_error("glfwInit failed (no display? use --headless)");
    if (!glfwVulkanSupported()) throw std::runtime_error("GLFW: Vulkan loader not found");
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    // Start at most 1280 px wide; the image is scaled to fit and the window is resizable.
    double scale = std::min(1.0, 1280.0 / double(width));
    window_ = glfwCreateWindow(int(width * scale), int(height * scale), title.c_str(), nullptr, nullptr);
    if (!window_) throw std::runtime_error("glfwCreateWindow failed");
    glfwSetWindowUserPointer(window_, this);
    glfwSetKeyCallback(window_, &Presenter::keyCallback);
}

Presenter::~Presenter() {
    if (ctx_) {
        vkDeviceWaitIdle(ctx_->device());
        destroySwapchain();
        for (auto s : acquire_sems_) vkDestroySemaphore(ctx_->device(), s, nullptr);
        if (surface_) vkDestroySurfaceKHR(ctx_->instance(), surface_, nullptr);
    }
    if (window_) glfwDestroyWindow(window_);
    glfwTerminate();
}

std::vector<const char*> Presenter::requiredInstanceExtensions() {
    uint32_t n = 0;
    const char** exts = glfwGetRequiredInstanceExtensions(&n);
    if (!exts) throw std::runtime_error("GLFW: no Vulkan surface extensions available");
    return std::vector<const char*>(exts, exts + n);
}

bool Presenter::presentSupport(VkInstance inst, VkPhysicalDevice pd, uint32_t family) {
    return glfwGetPhysicalDevicePresentationSupport(inst, pd, family) == GLFW_TRUE;
}

void Presenter::attach(const VulkanContext* ctx, VkPresentModeKHR preferred) {
    ctx_ = ctx;
    preferred_mode_ = preferred;
    VK_CHECK(glfwCreateWindowSurface(ctx_->instance(), window_, nullptr, &surface_));
    VkBool32 supported = VK_FALSE;
    vkGetPhysicalDeviceSurfaceSupportKHR(ctx_->physicalDevice(), ctx_->queueFamily(), surface_, &supported);
    if (!supported) throw std::runtime_error("selected queue cannot present to this window");
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    acquire_sems_.resize(FramePipeline::kFramesInFlight);
    for (auto& s : acquire_sems_) VK_CHECK(vkCreateSemaphore(ctx_->device(), &sci, nullptr, &s));
    createSwapchain();
}

void Presenter::createSwapchain() {
    VkPhysicalDevice pd = ctx_->physicalDevice();
    VkSurfaceCapabilitiesKHR caps;
    VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pd, surface_, &caps));
    if (!(caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT))
        throw std::runtime_error("swapchain images cannot be blit targets on this platform");

    uint32_t n = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(pd, surface_, &n, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(n);
    vkGetPhysicalDeviceSurfaceFormatsKHR(pd, surface_, &n, formats.data());
    // UNORM on purpose: the frame is already display-encoded, an sRGB target would re-encode it.
    VkSurfaceFormatKHR fmt = formats[0];
    for (auto f : formats)
        if ((f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM) &&
            f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            fmt = f;
            break;
        }
    format_ = fmt.format;

    vkGetPhysicalDeviceSurfacePresentModesKHR(pd, surface_, &n, nullptr);
    std::vector<VkPresentModeKHR> modes(n);
    vkGetPhysicalDeviceSurfacePresentModesKHR(pd, surface_, &n, modes.data());
    mode_ = std::find(modes.begin(), modes.end(), preferred_mode_) != modes.end() ? preferred_mode_
                                                                               : VK_PRESENT_MODE_FIFO_KHR;

    if (caps.currentExtent.width != UINT32_MAX) {
        extent_ = caps.currentExtent;
    } else {
        int w, h;
        glfwGetFramebufferSize(window_, &w, &h);
        extent_.width = std::clamp(uint32_t(w), caps.minImageExtent.width, caps.maxImageExtent.width);
        extent_.height = std::clamp(uint32_t(h), caps.minImageExtent.height, caps.maxImageExtent.height);
    }

    uint32_t count = caps.minImageCount + 1;
    if (caps.maxImageCount) count = std::min(count, caps.maxImageCount);

    VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    ci.surface = surface_;
    ci.minImageCount = count;
    ci.imageFormat = fmt.format;
    ci.imageColorSpace = fmt.colorSpace;
    ci.imageExtent = extent_;
    ci.imageArrayLayers = 1;
    ci.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.preTransform = caps.currentTransform;
    ci.compositeAlpha = (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR)
                            ? VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR
                            : VkCompositeAlphaFlagBitsKHR(caps.supportedCompositeAlpha & -caps.supportedCompositeAlpha);
    ci.presentMode = mode_;
    ci.clipped = VK_TRUE;
    VK_CHECK(vkCreateSwapchainKHR(ctx_->device(), &ci, nullptr, &swapchain_));

    vkGetSwapchainImagesKHR(ctx_->device(), swapchain_, &n, nullptr);
    images_.resize(n);
    vkGetSwapchainImagesKHR(ctx_->device(), swapchain_, &n, images_.data());
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    render_sems_.resize(n);
    for (auto& s : render_sems_) VK_CHECK(vkCreateSemaphore(ctx_->device(), &sci, nullptr, &s));
    needs_recreate_ = false;
}

void Presenter::destroySwapchain() {
    for (auto s : render_sems_) vkDestroySemaphore(ctx_->device(), s, nullptr);
    render_sems_.clear();
    if (swapchain_) vkDestroySwapchainKHR(ctx_->device(), swapchain_, nullptr);
    swapchain_ = VK_NULL_HANDLE;
    images_.clear();
}

bool Presenter::acquire(uint32_t slot) {
    int w = 0, h = 0;
    glfwGetFramebufferSize(window_, &w, &h);
    if (w == 0 || h == 0) return false;  // minimized

    for (int attempt = 0; attempt < 2; ++attempt) {
        if (needs_recreate_) {
            vkDeviceWaitIdle(ctx_->device());
            destroySwapchain();
            createSwapchain();
        }
        VkResult r = vkAcquireNextImageKHR(ctx_->device(), swapchain_, UINT64_MAX, acquire_sems_[slot],
                                           VK_NULL_HANDLE, &image_index_);
        if (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) {
            if (r == VK_SUBOPTIMAL_KHR) needs_recreate_ = true;  // after this frame
            return true;
        }
        if (r != VK_ERROR_OUT_OF_DATE_KHR) VK_CHECK(r);
        needs_recreate_ = true;
    }
    return false;
}

void Presenter::recordBlit(VkCommandBuffer cmd, const Image& raw, const Image& out, bool side_by_side) {
    VkImage dst = images_[image_index_];
    VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = dst;
    b.subresourceRange = range;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &b);

    VkClearColorValue black{};
    vkCmdClearColorImage(cmd, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &range);
    b.oldLayout = b.newLayout;
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &b);

    // Letterbox the content (one or two frames wide) into the window.
    const double cw = double(out.width) * (side_by_side ? 2 : 1), ch = double(out.height);
    const double s = std::min(extent_.width / cw, extent_.height / ch);
    const int32_t dw = int32_t(cw * s), dh = int32_t(ch * s);
    const int32_t ox = (int32_t(extent_.width) - dw) / 2, oy = (int32_t(extent_.height) - dh) / 2;

    auto blit = [&](const Image& src, int32_t x0, int32_t x1) {
        VkImageBlit r{};
        r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.dstSubresource = r.srcSubresource;
        r.srcOffsets[1] = {int32_t(src.width), int32_t(src.height), 1};
        r.dstOffsets[0] = {x0, oy, 0};
        r.dstOffsets[1] = {x1, oy + dh, 1};
        vkCmdBlitImage(cmd, src.image, VK_IMAGE_LAYOUT_GENERAL, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r,
                       VK_FILTER_LINEAR);
    };
    if (side_by_side) {
        blit(raw, ox, ox + dw / 2);
        blit(out, ox + dw / 2, ox + dw);
    } else {
        blit(out, ox, ox + dw);
    }

    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = 0;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &b);
}

void Presenter::present() {
    VkSemaphore wait = render_sems_[image_index_];
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &wait;
    pi.swapchainCount = 1;
    pi.pSwapchains = &swapchain_;
    pi.pImageIndices = &image_index_;
    VkResult r = vkQueuePresentKHR(ctx_->queue(), &pi);
    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) needs_recreate_ = true;
    else VK_CHECK(r);
}

InputEvents Presenter::poll() {
    glfwPollEvents();
    InputEvents e = events_;
    events_ = InputEvents{};
    if (glfwWindowShouldClose(window_)) e.quit = true;
    return e;
}

void Presenter::setTitle(const std::string& title) { glfwSetWindowTitle(window_, title.c_str()); }

const char* Presenter::presentModeName() const {
    switch (mode_) {
        case VK_PRESENT_MODE_IMMEDIATE_KHR: return "immediate";
        case VK_PRESENT_MODE_MAILBOX_KHR: return "mailbox";
        case VK_PRESENT_MODE_FIFO_KHR: return "fifo";
        case VK_PRESENT_MODE_FIFO_RELAXED_KHR: return "fifo-relaxed";
        default: return "other";
    }
}

void Presenter::keyCallback(GLFWwindow* w, int key, int, int action, int) {
    if (action != GLFW_PRESS && action != GLFW_REPEAT) return;
    auto* self = static_cast<Presenter*>(glfwGetWindowUserPointer(w));
    InputEvents& e = self->events_;
    switch (key) {
        case GLFW_KEY_ESCAPE:
        case GLFW_KEY_Q: e.quit = true; break;
        case GLFW_KEY_SPACE: e.toggle_anon = true; break;
        case GLFW_KEY_B: e.toggle_outline = true; break;
        case GLFW_KEY_S: e.toggle_sbs = true; break;
        case GLFW_KEY_M: e.next_mode = true; break;
        case GLFW_KEY_EQUAL:
        case GLFW_KEY_KP_ADD: e.block_delta += 4; break;
        case GLFW_KEY_MINUS:
        case GLFW_KEY_KP_SUBTRACT: e.block_delta -= 4; break;
        default: break;
    }
}

}  // namespace obscura
