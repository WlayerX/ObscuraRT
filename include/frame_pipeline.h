// ObscuraRT - on-device video anonymization with Vulkan compute
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

#include "detector.h"
#include "vulkan_context.h"

#include <array>
#include <cstdint>
#include <vector>

namespace obscura {

/// Blur: block averages, bilinearly interpolated (same information as Pixelate with
/// the same block size; blocks below kMinBlurBlock are raised to it).
enum class AnonMode : uint32_t { Pixelate = 0, Fill = 1, Blur = 2 };
/// Which anonymize shader to run. Auto picks by block size; the others exist for benchmarking.
enum class AnonKernel : uint32_t { Auto = 0, Serial = 1, Group = 2 };

struct AnonParams {
    bool enabled = true;         // false: output = input (debug only)
    AnonMode mode = AnonMode::Pixelate;
    uint32_t block = 16;         // pixelation block size in pixels
    std::array<float, 3> fill{0.0f, 0.0f, 0.0f};
    bool outline = false;        // draw box borders (debug view)
    AnonKernel kernel = AnonKernel::Auto;
};

/// GPU stage durations for one frame, from vkCmdWriteTimestamp.
/// These are durations, not points on a shared CPU/GPU time axis.
struct GpuTimings {
    bool valid = false;
    double upload_ms = 0;     // staging buffer -> device-local buffer copy (about 0 with direct upload)
    double convert_ms = 0;    // YUYV -> RGBA compute (writes raw and output image)
    double anonymize_ms = 0;  // anonymize compute (only blocks touching a box)
    double output_ms = 0;     // output encode (--output), blit to swapchain and/or readback
                              // copy; with a window this includes waiting for the swapchain
                              // image to be free
    double total_ms = 0;      // first to last timestamp
};

/// Per-frame GPU work: upload YUYV -> convert to RGBA -> anonymize inside boxes
/// [-> encode the anonymized image back to YUYV for an output sink].
/// Resources are duplicated per frame in flight so consecutive frames never
/// share an image. Frame pixels stay on the GPU unless readback or the output
/// encode is requested; the encode reads the anonymized image only.
class FramePipeline {
public:
    static constexpr uint32_t kFramesInFlight = 2;
    static constexpr uint32_t kMaxBoxes = 256;
    static constexpr uint32_t kTimestamps = 5;
    /// Blocks up to this size use anonymize_serial.comp (one invocation per block);
    /// larger ones use anonymize.comp (one workgroup per block). Chosen by measurement,
    /// see bench/results.
    static constexpr uint32_t kSerialMaxBlock = 8;
    static constexpr uint32_t kMinBlurBlock = 4;  // bounds the size of the block-average grid

    /// `readback`: copy raw and anonymized RGBA to host memory (debug dumps).
    /// `encode_output`: convert the anonymized image to YUYV in host memory every frame
    /// (for --output); only the anonymized image is ever encoded.
    /// `direct_upload`: the convert pass reads the frame straight from the host-visible
    /// staging buffer (placed in device-local memory if possible) and the upload copy is
    /// skipped. Meant for unified-memory devices (iGPU, Pi, CPU drivers).
    FramePipeline(const VulkanContext& ctx, uint32_t width, uint32_t height, bool readback,
                  bool encode_output = false, bool direct_upload = false);
    ~FramePipeline();
    FramePipeline(const FramePipeline&) = delete;
    FramePipeline& operator=(const FramePipeline&) = delete;

    struct Completed {
        bool has_frame = false;
        uint64_t frame_id = 0;
        GpuTimings timings;
    };

    /// Waits until slot `slot` is free; reports the frame that last used it.
    Completed acquireSlot(uint32_t slot);

    uint8_t* staging(uint32_t slot) { return static_cast<uint8_t*>(slots_[slot].staging.mapped); }
    size_t frameBytes() const { return size_t(width_) * height_ * 2; }

    /// Records upload/convert/anonymize into the slot's processing command buffer, then
    /// begins and returns its output command buffer (record a blit into it, or nothing).
    VkCommandBuffer record(uint32_t slot, uint64_t frame_id, const std::vector<Box>& boxes,
                           const AnonParams& params);
    /// Records the readback copy (if enabled) + final timestamp and ends the output buffer.
    void finish(uint32_t slot);
    /// Submits processing, then output (which waits on `wait` and signals `signal`).
    void submit(uint32_t slot, VkSemaphore wait = VK_NULL_HANDLE, VkSemaphore signal = VK_NULL_HANDLE);

    const Image& rawImage(uint32_t slot) const { return slots_[slot].rgba; }
    const Image& outImage(uint32_t slot) const { return slots_[slot].out; }
    /// RGBA8 pixels of the slot's last output (valid after acquireSlot() of that slot
    /// or waitIdle(); only when constructed with readback = true).
    const uint8_t* readback(uint32_t slot) const { return static_cast<const uint8_t*>(slots_[slot].readback.mapped); }
    const uint8_t* readbackRaw(uint32_t slot) const { return static_cast<const uint8_t*>(slots_[slot].readback_raw.mapped); }
    /// YUYV of the slot's last anonymized output (frameBytes() bytes; valid after
    /// acquireSlot() of that slot; only when constructed with encode_output = true).
    const uint8_t* encodedOutput(uint32_t slot) const { return static_cast<const uint8_t*>(slots_[slot].encoded.mapped); }
    bool encodesOutput() const { return encode_enabled_; }
    bool directUpload() const { return direct_upload_; }

    void waitIdle();
    bool timestampsSupported() const { return timestamps_; }
    uint32_t width() const { return width_; }
    uint32_t height() const { return height_; }

private:
    struct Slot {
        Buffer staging;       // host-visible YUYV (read by the convert pass directly with direct upload)
        Buffer yuyv;          // device-local YUYV (not used with direct upload)
        Buffer boxes;         // host-visible ivec4[kMaxBoxes]
        Buffer blur_grid;     // device-local vec4 per block (blur mode)
        Image rgba;           // converted frame (raw)
        Image out;            // anonymized frame
        Buffer readback;      // optional host copy of `out`
        Buffer readback_raw;  // optional host copy of `rgba`
        Buffer encoded;       // optional host-visible YUYV of `out` (output sink)
        VkDescriptorSet convert_set = VK_NULL_HANDLE;
        VkDescriptorSet anon_set = VK_NULL_HANDLE;
        VkDescriptorSet encode_set = VK_NULL_HANDLE;
        VkCommandBuffer cmd = VK_NULL_HANDLE;      // processing
        VkCommandBuffer out_cmd = VK_NULL_HANDLE;  // output: blit / readback
        VkFence fence = VK_NULL_HANDLE;
        bool in_flight = false;
        uint64_t frame_id = 0;
    };

    const VulkanContext& ctx_;
    uint32_t width_, height_;
    bool readback_enabled_;
    bool encode_enabled_;
    bool direct_upload_;
    bool timestamps_ = false;
    std::array<Slot, kFramesInFlight> slots_{};

    VkDescriptorSetLayout convert_dsl_ = VK_NULL_HANDLE, anon_dsl_ = VK_NULL_HANDLE, encode_dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout convert_layout_ = VK_NULL_HANDLE, anon_layout_ = VK_NULL_HANDLE, encode_layout_ = VK_NULL_HANDLE;
    VkPipeline convert_pipe_ = VK_NULL_HANDLE, anon_pipe_ = VK_NULL_HANDLE, anon_serial_pipe_ = VK_NULL_HANDLE,
               anon_blur_pipe_ = VK_NULL_HANDLE,
               encode_pipe_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkQueryPool queries_ = VK_NULL_HANDLE;

    void createPipelines();
    void createSlot(uint32_t i);
    GpuTimings readTimings(uint32_t slot);
};

}  // namespace obscura
