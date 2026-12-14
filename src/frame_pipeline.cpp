// ObscuraRT - on-device video anonymization with Vulkan compute
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only

#include "frame_pipeline.h"

#include <algorithm>
#include <cstring>
#include <iterator>

namespace obscura {

namespace {

// SPIR-V compiled by CMake (glslc -mfmt=num) and embedded in the binary.
const uint32_t kConvertSpv[] = {
#include "yuyv_to_rgba.comp.spv.inc"
};
const uint32_t kAnonymizeSpv[] = {
#include "anonymize.comp.spv.inc"
};
const uint32_t kAnonymizeSerialSpv[] = {
#include "anonymize_serial.comp.spv.inc"
};
const uint32_t kAnonymizeBlurSpv[] = {
#include "anonymize_blur.comp.spv.inc"
};
const uint32_t kEncodeSpv[] = {
#include "rgba_to_yuyv.comp.spv.inc"
};

struct ConvertPC {
    uint32_t width, height;
};

struct AnonPC {
    uint32_t width, height, box_count, mode, block, flags, origin_x, origin_y;
    float fill[4];
};
static_assert(sizeof(AnonPC) == 48, "push constant layout must match anonymize.comp");

constexpr VkImageUsageFlags kImageUsage =
    VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

void memoryBarrier(VkCommandBuffer cmd, VkPipelineStageFlags src_stage, VkAccessFlags src_access,
                   VkPipelineStageFlags dst_stage, VkAccessFlags dst_access) {
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    b.srcAccessMask = src_access;
    b.dstAccessMask = dst_access;
    vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 1, &b, 0, nullptr, 0, nullptr);
}

uint32_t divUp(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

}  // namespace

FramePipeline::FramePipeline(const VulkanContext& ctx, uint32_t width, uint32_t height, bool readback,
                             bool encode_output, bool direct_upload)
    : ctx_(ctx),
      width_(width),
      height_(height),
      readback_enabled_(readback),
      encode_enabled_(encode_output),
      direct_upload_(direct_upload) {
    if (width_ == 0 || height_ == 0 || (width_ & 1u))
        throw std::runtime_error("frame width must be even and non-zero (YUYV packs pixel pairs)");

    timestamps_ = ctx_.info().timestamp_valid_bits > 0 && ctx_.info().timestamp_period_ns > 0.0f;
    if (timestamps_) {
        VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qci.queryCount = kTimestamps * kFramesInFlight;
        VK_CHECK(vkCreateQueryPool(ctx_.device(), &qci, nullptr, &queries_));
    }

    createPipelines();
    for (uint32_t i = 0; i < kFramesInFlight; ++i) createSlot(i);

    // Both images live in GENERAL for their whole life: storage writes, copies and blits
    // are all legal there, which keeps the per-frame barriers simple.
    ctx_.immediate([&](VkCommandBuffer cmd) {
        std::vector<VkImageMemoryBarrier> bs;
        for (auto& s : slots_)
            for (const Image* img : {&s.rgba, &s.out}) {
                VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.image = img->image;
                b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                b.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                bs.push_back(b);
            }
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0,
                             nullptr, 0, nullptr, uint32_t(bs.size()), bs.data());
    });
}

FramePipeline::~FramePipeline() {
    VkDevice dev = ctx_.device();
    vkDeviceWaitIdle(dev);
    for (auto& s : slots_) {
        ctx_.destroyBuffer(s.staging);
        ctx_.destroyBuffer(s.yuyv);
        ctx_.destroyBuffer(s.boxes);
        ctx_.destroyBuffer(s.blur_grid);
        ctx_.destroyBuffer(s.readback);
        ctx_.destroyBuffer(s.readback_raw);
        ctx_.destroyBuffer(s.encoded);
        ctx_.destroyImage(s.rgba);
        ctx_.destroyImage(s.out);
        if (s.fence) vkDestroyFence(dev, s.fence, nullptr);
        if (s.cmd) vkFreeCommandBuffers(dev, ctx_.commandPool(), 1, &s.cmd);
        if (s.out_cmd) vkFreeCommandBuffers(dev, ctx_.commandPool(), 1, &s.out_cmd);
    }
    if (queries_) vkDestroyQueryPool(dev, queries_, nullptr);
    vkDestroyDescriptorPool(dev, pool_, nullptr);
    vkDestroyPipeline(dev, convert_pipe_, nullptr);
    vkDestroyPipeline(dev, anon_pipe_, nullptr);
    vkDestroyPipeline(dev, anon_serial_pipe_, nullptr);
    vkDestroyPipeline(dev, anon_blur_pipe_, nullptr);
    vkDestroyPipeline(dev, encode_pipe_, nullptr);
    vkDestroyPipelineLayout(dev, convert_layout_, nullptr);
    vkDestroyPipelineLayout(dev, anon_layout_, nullptr);
    vkDestroyPipelineLayout(dev, encode_layout_, nullptr);
    vkDestroyDescriptorSetLayout(dev, convert_dsl_, nullptr);
    vkDestroyDescriptorSetLayout(dev, anon_dsl_, nullptr);
    vkDestroyDescriptorSetLayout(dev, encode_dsl_, nullptr);
}

void FramePipeline::createPipelines() {
    VkDevice dev = ctx_.device();

    auto makeDsl = [&](std::initializer_list<VkDescriptorType> types) {
        std::vector<VkDescriptorSetLayoutBinding> bindings;
        uint32_t i = 0;
        for (auto t : types) {
            VkDescriptorSetLayoutBinding b{};
            b.binding = i++;
            b.descriptorType = t;
            b.descriptorCount = 1;
            b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            bindings.push_back(b);
        }
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        ci.bindingCount = uint32_t(bindings.size());
        ci.pBindings = bindings.data();
        VkDescriptorSetLayout dsl;
        VK_CHECK(vkCreateDescriptorSetLayout(dev, &ci, nullptr, &dsl));
        return dsl;
    };
    convert_dsl_ = makeDsl(
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE});
    anon_dsl_ = makeDsl(
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER});
    encode_dsl_ = makeDsl({VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER});

    auto makeLayout = [&](VkDescriptorSetLayout dsl, uint32_t pc_size) {
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size};
        VkPipelineLayoutCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        ci.setLayoutCount = 1;
        ci.pSetLayouts = &dsl;
        ci.pushConstantRangeCount = 1;
        ci.pPushConstantRanges = &range;
        VkPipelineLayout layout;
        VK_CHECK(vkCreatePipelineLayout(dev, &ci, nullptr, &layout));
        return layout;
    };
    convert_layout_ = makeLayout(convert_dsl_, sizeof(ConvertPC));
    anon_layout_ = makeLayout(anon_dsl_, sizeof(AnonPC));
    encode_layout_ = makeLayout(encode_dsl_, sizeof(ConvertPC));

    auto makePipeline = [&](const uint32_t* spv, size_t bytes, VkPipelineLayout layout) {
        VkShaderModule mod = ctx_.createShaderModule(spv, bytes);
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = mod;
        ci.stage.pName = "main";
        ci.layout = layout;
        VkPipeline p;
        VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &p));
        vkDestroyShaderModule(dev, mod, nullptr);
        return p;
    };
    convert_pipe_ = makePipeline(kConvertSpv, sizeof(kConvertSpv), convert_layout_);
    anon_pipe_ = makePipeline(kAnonymizeSpv, sizeof(kAnonymizeSpv), anon_layout_);
    anon_serial_pipe_ = makePipeline(kAnonymizeSerialSpv, sizeof(kAnonymizeSerialSpv), anon_layout_);
    anon_blur_pipe_ = makePipeline(kAnonymizeBlurSpv, sizeof(kAnonymizeBlurSpv), anon_layout_);
    if (encode_enabled_) encode_pipe_ = makePipeline(kEncodeSpv, sizeof(kEncodeSpv), encode_layout_);

    VkDescriptorPoolSize sizes[] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4 * kFramesInFlight},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 5 * kFramesInFlight},
    };
    VkDescriptorPoolCreateInfo pci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pci.maxSets = 3 * kFramesInFlight;
    pci.poolSizeCount = 2;
    pci.pPoolSizes = sizes;
    VK_CHECK(vkCreateDescriptorPool(dev, &pci, nullptr, &pool_));
}

void FramePipeline::createSlot(uint32_t i) {
    VkDevice dev = ctx_.device();
    Slot& s = slots_[i];
    const VkDeviceSize yuyv_bytes = VkDeviceSize(width_) * height_ * 2;

    if (direct_upload_) {
        s.staging = ctx_.createBuffer(yuyv_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, false, true);
    } else {
        s.staging = ctx_.createBuffer(yuyv_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
        s.yuyv = ctx_.createBuffer(yuyv_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                   false);
    }
    s.boxes = ctx_.createBuffer(sizeof(int32_t) * 4 * kMaxBoxes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
    s.blur_grid = ctx_.createBuffer(VkDeviceSize(divUp(width_, kMinBlurBlock)) * divUp(height_, kMinBlurBlock) * 16,
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    s.rgba = ctx_.createImage(width_, height_, VK_FORMAT_R8G8B8A8_UNORM, kImageUsage);
    s.out = ctx_.createImage(width_, height_, VK_FORMAT_R8G8B8A8_UNORM, kImageUsage);
    if (readback_enabled_) {
        const VkDeviceSize rgba_bytes = VkDeviceSize(width_) * height_ * 4;
        s.readback = ctx_.createBuffer(rgba_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, true);
        s.readback_raw = ctx_.createBuffer(rgba_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, true);
    }
    if (encode_enabled_)  // written by the encode shader, read by the CPU: host-visible, cached if possible
        s.encoded = ctx_.createBuffer(yuyv_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, true);

    VkDescriptorSetLayout layouts[] = {convert_dsl_, anon_dsl_};
    VkDescriptorSet sets[2];
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = pool_;
    ai.descriptorSetCount = 2;
    ai.pSetLayouts = layouts;
    VK_CHECK(vkAllocateDescriptorSets(dev, &ai, sets));
    s.convert_set = sets[0];
    s.anon_set = sets[1];

    VkDescriptorBufferInfo yuyv_info{direct_upload_ ? s.staging.buffer : s.yuyv.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo box_info{s.boxes.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo grid_info{s.blur_grid.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorImageInfo rgba_info{VK_NULL_HANDLE, s.rgba.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo out_info{VK_NULL_HANDLE, s.out.view, VK_IMAGE_LAYOUT_GENERAL};

    auto write = [](VkDescriptorSet set, uint32_t binding, VkDescriptorType type,
                    const VkDescriptorBufferInfo* bi, const VkDescriptorImageInfo* ii) {
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = set;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = type;
        w.pBufferInfo = bi;
        w.pImageInfo = ii;
        return w;
    };
    VkWriteDescriptorSet writes[] = {
        write(s.convert_set, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &yuyv_info, nullptr),
        write(s.convert_set, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, nullptr, &rgba_info),
        write(s.convert_set, 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, nullptr, &out_info),
        write(s.anon_set, 0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, nullptr, &rgba_info),
        write(s.anon_set, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, nullptr, &out_info),
        write(s.anon_set, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &box_info, nullptr),
        write(s.anon_set, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &grid_info, nullptr),
    };
    vkUpdateDescriptorSets(dev, uint32_t(std::size(writes)), writes, 0, nullptr);

    if (encode_enabled_) {
        VkDescriptorSetAllocateInfo eai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        eai.descriptorPool = pool_;
        eai.descriptorSetCount = 1;
        eai.pSetLayouts = &encode_dsl_;
        VK_CHECK(vkAllocateDescriptorSets(dev, &eai, &s.encode_set));
        VkDescriptorBufferInfo enc_info{s.encoded.buffer, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet ew[] = {
            write(s.encode_set, 0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, nullptr, &out_info),  // anonymized image only
            write(s.encode_set, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &enc_info, nullptr),
        };
        vkUpdateDescriptorSets(dev, uint32_t(std::size(ew)), ew, 0, nullptr);
    }

    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = ctx_.commandPool();
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 2;
    VkCommandBuffer cmds[2];
    VK_CHECK(vkAllocateCommandBuffers(dev, &cai, cmds));
    s.cmd = cmds[0];
    s.out_cmd = cmds[1];

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    VK_CHECK(vkCreateFence(dev, &fci, nullptr, &s.fence));
}

FramePipeline::Completed FramePipeline::acquireSlot(uint32_t slot) {
    Slot& s = slots_[slot];
    VK_CHECK(vkWaitForFences(ctx_.device(), 1, &s.fence, VK_TRUE, UINT64_MAX));
    Completed c;
    if (s.in_flight) {
        c.has_frame = true;
        c.frame_id = s.frame_id;
        c.timings = readTimings(slot);
        s.in_flight = false;
    }
    return c;
}

GpuTimings FramePipeline::readTimings(uint32_t slot) {
    GpuTimings t;
    if (!timestamps_) return t;
    uint64_t ts[kTimestamps];
    VkResult r = vkGetQueryPoolResults(ctx_.device(), queries_, slot * kTimestamps, kTimestamps, sizeof(ts), ts,
                                       sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
    if (r != VK_SUCCESS) return t;
    const uint32_t bits = ctx_.info().timestamp_valid_bits;
    const uint64_t mask = bits >= 64 ? ~0ull : ((1ull << bits) - 1);
    const double ms_per_tick = double(ctx_.info().timestamp_period_ns) * 1e-6;
    auto d = [&](int a, int b) { return double((ts[b] - ts[a]) & mask) * ms_per_tick; };
    t.valid = true;
    t.upload_ms = d(0, 1);
    t.convert_ms = d(1, 2);
    t.anonymize_ms = d(2, 3);
    t.output_ms = d(3, 4);
    t.total_ms = d(0, 4);
    return t;
}

VkCommandBuffer FramePipeline::record(uint32_t slot, uint64_t frame_id, const std::vector<Box>& boxes,
                                      const AnonParams& params) {
    Slot& s = slots_[slot];
    s.frame_id = frame_id;

    const uint32_t box_count = std::min<uint32_t>(uint32_t(boxes.size()), kMaxBoxes);
    auto* gpu_boxes = static_cast<int32_t*>(s.boxes.mapped);
    for (uint32_t i = 0; i < box_count; ++i) {
        gpu_boxes[i * 4 + 0] = boxes[i].x0;
        gpu_boxes[i * 4 + 1] = boxes[i].y0;
        gpu_boxes[i * 4 + 2] = boxes[i].x1;
        gpu_boxes[i * 4 + 3] = boxes[i].y1;
    }

    VkCommandBuffer cmd = s.cmd;
    VK_CHECK(vkResetCommandBuffer(cmd, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));

    const uint32_t q0 = slot * kTimestamps;
    if (timestamps_) {
        vkCmdResetQueryPool(cmd, queries_, q0, kTimestamps);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queries_, q0 + 0);
    }

    if (direct_upload_) {
        // 1. No upload: the convert pass reads the host-written staging buffer itself.
        if (timestamps_) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queries_, q0 + 1);
        memoryBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                      VK_ACCESS_SHADER_READ_BIT);
    } else {
        // 1. Upload: host-visible staging -> device-local buffer.
        memoryBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                      VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferCopy region{0, 0, s.staging.size};
        vkCmdCopyBuffer(cmd, s.staging.buffer, s.yuyv.buffer, 1, &region);
        if (timestamps_) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, queries_, q0 + 1);
        memoryBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    }

    // 2. YUYV -> RGBA.
    ConvertPC cpc{width_, height_};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, convert_pipe_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, convert_layout_, 0, 1, &s.convert_set, 0, nullptr);
    vkCmdPushConstants(cmd, convert_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof cpc, &cpc);
    vkCmdDispatch(cmd, divUp(width_ / 2, 16), divUp(height_, 16), 1);
    if (timestamps_) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, queries_, q0 + 2);

    // 3. The convert pass wrote the frame to both `rgba` and `out`, so `out` already holds
    //    the input; anonymize only overwrites the blocks that touch a box.
    const bool run_anon = (params.enabled && box_count > 0) || params.outline;
    if (run_anon) {
        memoryBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        const bool blur = params.mode == AnonMode::Blur;
        const uint32_t block = std::clamp<uint32_t>(params.block, blur ? kMinBlurBlock : 1, 256);
        AnonPC apc{};
        apc.width = width_;
        apc.height = height_;
        apc.box_count = box_count;
        apc.mode = uint32_t(params.mode);
        apc.block = block;
        apc.flags = (params.outline ? 1u : 0u) | (params.enabled ? 0u : 2u);  // see anonymize.comp
        apc.fill[0] = params.fill[0];
        apc.fill[1] = params.fill[1];
        apc.fill[2] = params.fill[2];
        apc.fill[3] = 1.0f;
        const bool serial = !blur && (params.kernel == AnonKernel::Serial ||
                                      (params.kernel == AnonKernel::Auto && block <= kSerialMaxBlock));
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, serial ? anon_serial_pipe_ : anon_pipe_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, anon_layout_, 0, 1, &s.anon_set, 0, nullptr);
        // Dispatch only the blocks covering the boxes' bounding rectangle.
        int32_t x0 = int32_t(width_), y0 = int32_t(height_), x1 = 0, y1 = 0;
        for (uint32_t i = 0; i < box_count; ++i) {
            x0 = std::min(x0, boxes[i].x0);
            y0 = std::min(y0, boxes[i].y0);
            x1 = std::max(x1, boxes[i].x1);
            y1 = std::max(y1, boxes[i].y1);
        }
        const int32_t px0 = std::max(x0, 0), py0 = std::max(y0, 0);
        const int32_t px1 = std::clamp<int32_t>(x1, 0, int32_t(width_)), py1 = std::clamp<int32_t>(y1, 0, int32_t(height_));
        uint32_t bx0 = uint32_t(px0) / block, by0 = uint32_t(py0) / block;
        uint32_t bx1 = divUp(uint32_t(px1), block), by1 = divUp(uint32_t(py1), block);
        if (blur && bx1 > bx0 && by1 > by0) {  // the neighbouring blocks feed the interpolation
            bx0 = bx0 > 0 ? bx0 - 1 : 0;
            by0 = by0 > 0 ? by0 - 1 : 0;
            bx1 = std::min(bx1 + 1, divUp(width_, block));
            by1 = std::min(by1 + 1, divUp(height_, block));
        }
        if (bx1 > bx0 && by1 > by0) {
            apc.origin_x = bx0;
            apc.origin_y = by0;
            vkCmdPushConstants(cmd, anon_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof apc, &apc);
            if (serial)  // one invocation per block, 8x8 per workgroup
                vkCmdDispatch(cmd, divUp(bx1 - bx0, 8), divUp(by1 - by0, 8), 1);
            else  // one 16x16 workgroup per block, shared-memory reduction
                vkCmdDispatch(cmd, bx1 - bx0, by1 - by0, 1);
            if (blur) {  // second pass: interpolate the block averages inside the boxes
                memoryBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
                apc.origin_x = uint32_t(px0);
                apc.origin_y = uint32_t(py0);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, anon_blur_pipe_);
                vkCmdPushConstants(cmd, anon_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof apc, &apc);
                vkCmdDispatch(cmd, divUp(uint32_t(px1 - px0), 16), divUp(uint32_t(py1 - py0), 16), 1);
            }
        }
    }
    if (timestamps_) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, queries_, q0 + 3);

    // 4. Optional: anonymized image -> YUYV in host memory for the output sink. It runs in
    //    the processing batch, so it never waits for the swapchain; timed as "output".
    if (encode_enabled_) {
        memoryBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, encode_pipe_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, encode_layout_, 0, 1, &s.encode_set, 0,
                                nullptr);
        vkCmdPushConstants(cmd, encode_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof cpc, &cpc);
        vkCmdDispatch(cmd, divUp(width_ / 2, 16), divUp(height_, 16), 1);
        memoryBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                      VK_ACCESS_HOST_READ_BIT);
    }

    // Make `out` (and `rgba`) readable by whatever is recorded next (blit / readback).
    memoryBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                  VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    VK_CHECK(vkEndCommandBuffer(cmd));

    // Second command buffer: output (blit to swapchain and/or readback). It is a separate
    // batch so that waiting for the swapchain image never delays the processing stages.
    VK_CHECK(vkResetCommandBuffer(s.out_cmd, 0));
    VK_CHECK(vkBeginCommandBuffer(s.out_cmd, &bi));
    return s.out_cmd;
}

void FramePipeline::finish(uint32_t slot) {
    Slot& s = slots_[slot];
    VkCommandBuffer cmd = s.out_cmd;
    if (readback_enabled_) {
        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bic.imageExtent = {width_, height_, 1};
        vkCmdCopyImageToBuffer(cmd, s.out.image, VK_IMAGE_LAYOUT_GENERAL, s.readback.buffer, 1, &bic);
        vkCmdCopyImageToBuffer(cmd, s.rgba.image, VK_IMAGE_LAYOUT_GENERAL, s.readback_raw.buffer, 1, &bic);
        memoryBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                      VK_ACCESS_HOST_READ_BIT);
    }
    if (timestamps_)
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries_, slot * kTimestamps + 4);
    VK_CHECK(vkEndCommandBuffer(cmd));
}

void FramePipeline::submit(uint32_t slot, VkSemaphore wait, VkSemaphore signal) {
    Slot& s = slots_[slot];
    VK_CHECK(vkResetFences(ctx_.device(), 1, &s.fence));
    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo si[2]{};
    si[0].sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si[0].commandBufferCount = 1;
    si[0].pCommandBuffers = &s.cmd;
    si[1].sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si[1].waitSemaphoreCount = wait ? 1 : 0;
    si[1].pWaitSemaphores = &wait;
    si[1].pWaitDstStageMask = &wait_stage;
    si[1].commandBufferCount = 1;
    si[1].pCommandBuffers = &s.out_cmd;
    si[1].signalSemaphoreCount = signal ? 1 : 0;
    si[1].pSignalSemaphores = &signal;
    VK_CHECK(vkQueueSubmit(ctx_.queue(), 2, si, s.fence));
    s.in_flight = true;
}

void FramePipeline::waitIdle() { vkQueueWaitIdle(ctx_.queue()); }

}  // namespace obscura
