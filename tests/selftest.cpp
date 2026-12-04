// ObscuraRT - GPU vs CPU reference self-test (runs headless; works on lavapipe in CI).
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only

#include "detector.h"
#include "frame_pipeline.h"
#include "frame_source.h"
#include "mjpeg.h"
#include "ncnn_device.h"
#include "reference.h"
#include "vulkan_context.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace obscura;

namespace {

int g_failures = 0;

struct Diff {
    int max = 0;
    size_t count = 0;  // pixels differing by more than the tolerance
};

Diff compare(const uint8_t* gpu, const std::vector<uint8_t>& cpu, uint32_t w, uint32_t h, int tol) {
    Diff d;
    for (size_t i = 0; i < size_t(w) * h; ++i) {
        int m = 0;
        for (int c = 0; c < 4; ++c) m = std::max(m, std::abs(int(gpu[i * 4 + c]) - int(cpu[i * 4 + c])));
        d.max = std::max(d.max, m);
        if (m > tol) ++d.count;
    }
    return d;
}

void check(const char* name, bool ok, const std::string& detail = "") {
    std::printf("  [%s] %s%s%s\n", ok ? "PASS" : "FAIL", name, detail.empty() ? "" : " - ", detail.c_str());
    if (!ok) ++g_failures;
}

/// Runs one frame through the GPU pipeline and returns {raw, out} read back.
std::pair<std::vector<uint8_t>, std::vector<uint8_t>> runGpu(const VulkanContext& ctx, const std::vector<uint8_t>& yuyv,
                                                              uint32_t w, uint32_t h, const std::vector<Box>& boxes,
                                                              const AnonParams& p) {
    FramePipeline pipe(ctx, w, h, true);
    pipe.acquireSlot(0);
    std::memcpy(pipe.staging(0), yuyv.data(), yuyv.size());
    pipe.record(0, 0, boxes, p);
    pipe.finish(0);
    pipe.submit(0);
    pipe.waitIdle();
    pipe.acquireSlot(0);
    const size_t n = size_t(w) * h * 4;
    return {std::vector<uint8_t>(pipe.readbackRaw(0), pipe.readbackRaw(0) + n),
            std::vector<uint8_t>(pipe.readback(0), pipe.readback(0) + n)};
}

void testCase(const VulkanContext& ctx, const char* name, uint32_t w, uint32_t h, std::vector<Box> boxes,
              AnonParams p, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> yuyv(size_t(w) * h * 2);
    for (auto& b : yuyv) b = uint8_t(rng());
    padAndClip(boxes, 0, w, h);

    auto [raw, out] = runGpu(ctx, yuyv, w, h, boxes, p);
    std::vector<uint8_t> ref_raw, ref_out;
    cpuYuyvToRgba(yuyv.data(), w, h, ref_raw);
    // Anonymize the GPU's own converted frame so the two checks are independent.
    cpuAnonymize(raw, w, h, boxes, p, ref_out);

    Diff dr = compare(raw.data(), ref_raw, w, h, 1);
    Diff da = compare(out.data(), ref_out, w, h, 1);
    std::string n = name;
    check((n + ": yuyv->rgba").c_str(), dr.count == 0,
          "max diff " + std::to_string(dr.max) + ", pixels > 1: " + std::to_string(dr.count));
    check((n + ": anonymize").c_str(), da.count == 0,
          "max diff " + std::to_string(da.max) + ", pixels > 1: " + std::to_string(da.count));

    // Privacy invariant for fill mode: nothing of the original survives inside a box.
    if (p.enabled && p.mode == AnonMode::Fill) {
        size_t leaks = 0;
        for (const Box& b : boxes)
            for (int y = b.y0; y < b.y1; ++y)
                for (int x = b.x0; x < b.x1; ++x)
                    for (int c = 0; c < 3; ++c)
                        if (std::abs(out[(size_t(y) * w + x) * 4 + c] - int(p.fill[c] * 255.0f + 0.5f)) > 1) ++leaks;
        check((n + ": fill covers every box pixel").c_str(), leaks == 0, std::to_string(leaks) + " leaks");
    }
    // Outside all boxes the frame must be untouched.
    size_t touched = 0;
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            bool inside = false;
            for (const Box& b : boxes)
                inside |= int(x) >= b.x0 && int(x) < b.x1 && int(y) >= b.y0 && int(y) < b.y1;
            if (!inside && std::memcmp(&out[(size_t(y) * w + x) * 4], &raw[(size_t(y) * w + x) * 4], 4) != 0)
                ++touched;
        }
    check((n + ": pixels outside boxes unchanged").c_str(), touched == 0, std::to_string(touched) + " changed");
}

/// Outline-only debug view: border pixels turn green, everything else is untouched.
void testOutline(const VulkanContext& ctx, const char* name, const AnonParams& p) {
    const uint32_t w = 120, h = 80;
    const Box b{20, 10, 70, 50};
    std::mt19937 rng(9);
    std::vector<uint8_t> yuyv(size_t(w) * h * 2);
    for (auto& v : yuyv) v = uint8_t(rng());
    auto [raw, out] = runGpu(ctx, yuyv, w, h, {b}, p);
    size_t bad = 0;
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            const int X = int(x), Y = int(y);
            const bool inside = X >= b.x0 && X < b.x1 && Y >= b.y0 && Y < b.y1;
            const bool border = inside && (X < b.x0 + 2 || X >= b.x1 - 2 || Y < b.y0 + 2 || Y >= b.y1 - 2);
            const uint8_t* o = &out[(size_t(y) * w + x) * 4];
            if (border) bad += !(o[0] < 40 && o[1] > 240 && o[2] < 70);
            else bad += std::memcmp(o, &raw[(size_t(y) * w + x) * 4], 4) != 0;
        }
    check(name, bad == 0, std::to_string(bad) + " wrong pixels");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        ContextOptions opts;
        int ncnn_gpu = -1;  // --ncnn-device N: run everything on ncnn's VkDevice
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) opts.device_index = std::atoi(argv[++i]);
            if (std::strcmp(argv[i], "--ncnn-device") == 0 && i + 1 < argc) ncnn_gpu = std::atoi(argv[++i]);
            if (std::strcmp(argv[i], "--validation") == 0) opts.validation = true;
        }
        NcnnDevice nd;
        std::unique_ptr<VulkanContext> ctx_owner;
        if (ncnn_gpu >= 0) {
            nd = ncnnOpenDevice(ncnn_gpu);
            ExternalDevice ext;
            ext.instance = static_cast<VkInstance>(nd.instance);
            ext.physical_device = static_cast<VkPhysicalDevice>(nd.physical_device);
            ext.device = static_cast<VkDevice>(nd.device);
            ext.queue = static_cast<VkQueue>(nd.queue);
            ext.queue_family = nd.queue_family;
            ctx_owner = std::make_unique<VulkanContext>(ext);
        } else {
            ctx_owner = std::make_unique<VulkanContext>(opts);
        }
        VulkanContext& ctx = *ctx_owner;
        std::printf("ObscuraRT self-test on %s (%s, driver %s)\n", ctx.info().name.c_str(), ctx.info().type.c_str(),
                    ctx.info().driver.c_str());
        if (ncnn_gpu >= 0) {
            const VkQueueFlags f = ctx.info().queue_flags;
            std::printf("  on ncnn's VkDevice: queue family %u (%s%s%s), %u queues, ObscuraRT took one\n",
                        nd.queue_family, (f & VK_QUEUE_GRAPHICS_BIT) ? "graphics+" : "no graphics, ",
                        (f & VK_QUEUE_COMPUTE_BIT) ? "compute" : "no compute",
                        (f & VK_QUEUE_TRANSFER_BIT) ? "+transfer" : "", nd.queue_count);
        }

        // Every case runs on both anonymize kernels; they must give the same result.
        for (AnonKernel kernel : {AnonKernel::Serial, AnonKernel::Group}) {
            const std::string k = kernel == AnonKernel::Serial ? "[serial] " : "[group] ";
            AnonParams off;
            off.enabled = false;
            AnonParams pix;
            pix.block = 8;
            AnonParams pix_big;
            pix_big.block = 32;
            AnonParams pix_odd;  // larger than one 16x16 workgroup, not a multiple of 16
            pix_odd.block = 37;
            AnonParams fill;
            fill.mode = AnonMode::Fill;
            fill.fill = {0.2f, 0.4f, 0.6f};
            AnonParams outline_only;  // anonymization off, outlines on
            outline_only.enabled = false;
            outline_only.outline = true;
            for (AnonParams* p : {&off, &pix, &pix_big, &pix_odd, &fill, &outline_only}) p->kernel = kernel;

            testCase(ctx, (k + "passthrough 64x48").c_str(), 64, 48, {{0, 0, 64, 48}}, off, 1);
            testCase(ctx, (k + "full-frame pixelate 8px 256x144").c_str(), 256, 144, {{0, 0, 256, 144}}, pix, 2);
            testCase(ctx, (k + "boxes pixelate 8px, unaligned edges").c_str(), 200, 120,
                     {{13, 7, 77, 59}, {150, 90, 260, 200}}, pix, 3);
            testCase(ctx, (k + "overlapping boxes pixelate 32px, odd height").c_str(), 322, 181,
                     {{10, 10, 120, 100}, {60, 40, 200, 170}}, pix_big, 4);
            testCase(ctx, (k + "pixelate 37px blocks").c_str(), 300, 170, {{5, 9, 290, 160}}, pix_odd, 7);
            testCase(ctx, (k + "fill, boxes partly outside the frame").c_str(), 160, 90,
                     {{-20, -10, 40, 30}, {100, 50, 400, 400}}, fill, 5);
            testCase(ctx, (k + "no boxes").c_str(), 96, 64, {}, pix, 6);
            testOutline(ctx, (k + "outline only").c_str(), outline_only);
        }

        // BoxHold: a box survives exactly `hold` missed frames, and a re-detection resets it.
        {
            BoxHold hold(2);
            const Box a{10, 10, 50, 50};
            std::vector<Box> f;
            f = {a};
            hold.apply(f);
            bool ok = f.size() == 1;
            f = {};
            hold.apply(f);
            ok &= f.size() == 1;  // missed 1
            f = {};
            hold.apply(f);
            ok &= f.size() == 1;  // missed 2
            f = {};
            hold.apply(f);
            ok &= f.empty();  // dropped after 2 misses
            check("box hold keeps a lost box for exactly N frames", ok);

            BoxHold h2(1);
            f = {a};
            h2.apply(f);
            f = {Box{12, 12, 52, 52}};  // moved a little: matches, no duplicate
            h2.apply(f);
            ok = f.size() == 1;
            f = {Box{200, 200, 240, 240}};  // a different object: the old one is held one frame
            h2.apply(f);
            ok &= f.size() == 2;
            check("box hold matches moved boxes by IoU and holds unmatched ones", ok);
            check("iou of identical / disjoint boxes", iou(a, a) == 1.0f && iou(a, Box{60, 60, 70, 70}) == 0.0f);
        }

        // Test-pattern subjects stay inside their reported boxes (the oracle is honest).
        {
            TestPatternSource src(320, 180);
            FrameRef fr;
            bool ok = true;
            for (int i = 0; i < 50 && ok; ++i) {
                src.next(fr);
                for (const Box& b : *src.groundTruth())
                    ok &= b.x0 >= 0 && b.y0 >= 0 && b.x1 <= 320 && b.y1 <= 180 && (b.x0 % 2) == 0 && (b.x1 % 2) == 0;
            }
            check("test pattern subjects stay inside the frame on pixel-pair bounds", ok);
        }

        // MJPEG: encode a test-pattern frame as a 4:2:2 JPEG, decode it back to YUYV.
        // Lossy, so the check is a mean absolute error bound plus a corrupt-input check.
        if (mjpegSupported()) {
            const uint32_t w = 320, h = 180;
            TestPatternSource src(w, h);
            FrameRef fr;
            for (int i = 0; i < 7; ++i) src.next(fr);
            MjpegDecoder codec;
            std::vector<uint8_t> jpeg, back(size_t(w) * h * 2);
            bool ok = codec.encodeYuyv(fr.data, w, h, 95, jpeg) && codec.decode(jpeg.data(), jpeg.size(), w, h, back.data());
            double err = 0;
            for (size_t i = 0; ok && i < back.size(); ++i) err += std::abs(int(back[i]) - int(fr.data[i]));
            err /= double(back.size());
            check("mjpeg round trip (q95, 4:2:2) mean abs error < 3", ok && err < 3.0,
                  ok ? std::to_string(err) : codec.error());
            std::vector<uint8_t> broken(jpeg.begin(), jpeg.begin() + 16);
            check("mjpeg rejects a truncated header", !codec.decode(broken.data(), broken.size(), w, h, back.data()));
            check("mjpeg rejects a size mismatch", !codec.decode(jpeg.data(), jpeg.size(), w * 2, h, back.data()));
        } else {
            std::printf("skip  mjpeg round trip (built without libturbojpeg)\n");
        }

        // ncnn on the same device: run a network while ObscuraRT's pipelines and memory
        // are alive on it, then check that ObscuraRT still works afterwards.
        if (ncnn_gpu >= 0) {
            double ms = 0;
            const double diff = ncnnSelfCheck(ncnn_gpu, 50, &ms);
            check("ncnn conv3x3+relu on the shared device matches ncnn on the CPU (max abs diff < 1e-3)",
                  diff >= 0 && diff < 1e-3, diff < 0 ? "ncnn error" : "diff " + std::to_string(diff));
            AnonParams pix;
            pix.block = 8;
            testCase(ctx, "after ncnn: boxes pixelate 8px", 200, 120, {{13, 7, 77, 59}}, pix, 8);
        } else if (ncnnSupported()) {
            std::printf("note  ncnn is built in; run with --ncnn-device N to test the shared device\n");
        }

        std::printf("%s (%d failure%s)\n", g_failures ? "FAILED" : "OK", g_failures, g_failures == 1 ? "" : "s");
        ctx_owner.reset();  // before ncnn destroys the device
        if (ncnn_gpu >= 0) ncnnCloseDevice(nd);
        return g_failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
