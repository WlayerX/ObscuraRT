// ObscuraRT - GPU vs CPU reference self-test (runs headless; works on lavapipe in CI).
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only

#include "detector.h"
#include "eval.h"
#include "event_log.h"
#include "frame_pipeline.h"
#include "frame_source.h"
#include "mjpeg.h"
#include "ncnn_device.h"
#include "pixel_convert.h"
#include "reference.h"
#include "stats.h"
#include "vulkan_context.h"
#include "yunet_decode.h"

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <sstream>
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
                                                              const AnonParams& p, bool direct = false) {
    FramePipeline pipe(ctx, w, h, true, false, direct);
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
              AnonParams p, uint32_t seed, bool direct = false) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> yuyv(size_t(w) * h * 2);
    for (auto& b : yuyv) b = uint8_t(rng());
    padAndClip(boxes, 0, w, h);

    auto [raw, out] = runGpu(ctx, yuyv, w, h, boxes, p, direct);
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

/// Output encode: the YUYV handed to --output sinks is the anonymized image (never the
/// raw one), converted with the same formula as cpuRgbaToYuyv().
void testEncode(const VulkanContext& ctx, const char* name, uint32_t w, uint32_t h, std::vector<Box> boxes,
                const AnonParams& p, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> yuyv(size_t(w) * h * 2);
    for (auto& b : yuyv) b = uint8_t(rng());
    padAndClip(boxes, 0, w, h);
    FramePipeline pipe(ctx, w, h, true, true);
    pipe.acquireSlot(0);
    std::memcpy(pipe.staging(0), yuyv.data(), yuyv.size());
    pipe.record(0, 0, boxes, p);
    pipe.finish(0);
    pipe.submit(0);
    pipe.waitIdle();
    pipe.acquireSlot(0);
    std::vector<uint8_t> ref;
    cpuRgbaToYuyv(pipe.readback(0), w, h, ref);
    const uint8_t* enc = pipe.encodedOutput(0);
    int max = 0;
    size_t bad = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const int d = std::abs(int(enc[i]) - int(ref[i]));
        max = std::max(max, d);
        bad += d > 1;
    }
    check((std::string(name) + ": encode matches the CPU reference").c_str(), bad == 0,
          "max diff " + std::to_string(max) + ", bytes > 1: " + std::to_string(bad));
    if (p.enabled && p.mode == AnonMode::Fill) {
        // Every pixel pair fully inside a box must encode to the fill colour, not the input.
        std::vector<uint8_t> fill_rgba(8);
        for (int k = 0; k < 2; ++k) {
            for (int c = 0; c < 3; ++c) fill_rgba[k * 4 + c] = uint8_t(std::lround(p.fill[c] * 255.0f));
            fill_rgba[k * 4 + 3] = 255;
        }
        std::vector<uint8_t> fill_yuyv;
        cpuRgbaToYuyv(fill_rgba.data(), 2, 1, fill_yuyv);
        size_t leaks = 0;
        for (const Box& b : boxes)
            for (int y = b.y0; y < b.y1; ++y)
                for (int x = (b.x0 + 1) & ~1; x + 1 < b.x1; x += 2)
                    for (int c = 0; c < 4; ++c)
                        leaks += std::abs(int(enc[(size_t(y) * w + x) * 2 + c]) - int(fill_yuyv[c])) > 1;
        check((std::string(name) + ": encoded boxes hold only the fill colour").c_str(), leaks == 0,
              std::to_string(leaks) + " leaks");
    }
}

/// YuNet decode + NMS on hand-made output tensors (no ncnn needed).
void testYunetDecode() {
    const int in = 64;  // small square input: strides 8/16/32 give 8x8, 4x4, 2x2 anchors
    const int strides[3] = {8, 16, 32};
    std::vector<float> cls[3], obj[3], bbox[3];
    for (int s = 0; s < 3; ++s) {
        const size_t n = size_t(in / strides[s]) * size_t(in / strides[s]);
        cls[s].assign(n, 0.f);
        obj[s].assign(n, 0.f);
        bbox[s].assign(n * 4, 0.f);
    }
    // A confident face at stride 8, cell (row 2, col 3), centre offset (0.5, 0.5), size 2x3 cells.
    auto put = [&](int s, int r, int c, float score, float dx, float dy, float lw, float lh) {
        const int cols = in / strides[s];
        const size_t i = size_t(r) * cols + c;
        cls[s][i] = score;
        obj[s][i] = score;
        bbox[s][i * 4 + 0] = dx;
        bbox[s][i * 4 + 1] = dy;
        bbox[s][i * 4 + 2] = lw;
        bbox[s][i * 4 + 3] = lh;
    };
    put(0, 2, 3, 0.9f, 0.5f, 0.5f, std::log(2.f), std::log(3.f));
    // The same face, slightly weaker, at stride 16 (overlaps: NMS must drop it).
    put(1, 1, 1, 0.8f, 0.75f, 0.25f, std::log(1.f), std::log(1.5f));
    // A second face far away, and one below the score threshold.
    put(0, 6, 6, 0.7f, 0.5f, 0.5f, 0.f, 0.f);
    put(0, 0, 7, 0.5f, 0.5f, 0.5f, 0.f, 0.f);  // sqrt(0.5*0.5)=0.5 < 0.6

    YunetLevel levels[3];
    for (int s = 0; s < 3; ++s) levels[s] = {strides[s], cls[s].data(), obj[s].data(), bbox[s].data(), cls[s].size()};
    YunetDecodeParams p;
    p.input = in;
    p.scale = 0.5f;  // the frame is twice the model input
    p.frame_width = 128;
    p.frame_height = 100;
    p.score = 0.6f;
    p.nms = 0.3f;
    std::vector<Box> out;
    yunetDecode(levels, 3, p, out);
    // Face 1 in model pixels: centre (28, 20), 16 x 24 -> [20, 8, 36, 32] -> frame x2.
    bool ok = out.size() == 2 && out[0].x0 == 40 && out[0].y0 == 16 && out[0].x1 == 72 && out[0].y1 == 64 &&
              std::abs(out[0].score - 0.9f) < 1e-5f;
    // Face 2: centre (52, 52), 8 x 8 -> [48, 48, 56, 56] -> [96, 96, 112, 112] clipped to height 100.
    ok = ok && out[1].x0 == 96 && out[1].y0 == 96 && out[1].x1 == 112 && out[1].y1 == 100;
    check("yunet decode: boxes, scores, NMS, threshold, scale and clipping", ok,
          std::to_string(out.size()) + " boxes");

    put(0, 6, 6, 0.7f, 0.5f, 0.5f, 1e9f, 0.f);  // overflowing size must not produce garbage
    put(1, 1, 1, 0.f, 0.f, 0.f, 0.f, 0.f);
    yunetDecode(levels, 3, p, out);
    ok = out.size() == 1 && out[0].x0 == 40;
    check("yunet decode skips non-finite boxes", ok, std::to_string(out.size()) + " boxes");

    YunetLevel bad = levels[0];
    bad.count = 7;
    bool threw = false;
    try {
        yunetDecode(&bad, 1, p, out);
    } catch (const std::exception&) {
        threw = true;
    }
    check("yunet decode rejects a wrongly sized output", threw);
}

/// YuNet input: letterbox geometry, 1:1 sampling, anti-aliasing of the bilinear downscale.
void testYunetPreprocess() {
    const int in = 64;
    std::vector<float> B(size_t(in) * in), G(B.size()), R(B.size()), B2(B.size()), G2(B.size()), R2(B.size());
    auto frame = [](uint32_t w, uint32_t h, auto yAt) {
        std::vector<uint8_t> f(size_t(w) * h * 2);
        for (uint32_t y = 0; y < h; ++y)
            for (uint32_t x = 0; x < w; ++x) {
                f[(size_t(y) * w + x) * 2] = yAt(x, y);
                f[(size_t(y) * w + x) * 2 + 1] = 128;  // grey: U and V neutral
            }
        return f;
    };
    // 128x72 -> 64x36 in a 64x64 input: rows 36.. stay 0. 1-px stripes (Y 16 / 235):
    // nearest picks one phase (aliasing: all black or all white), bilinear averages them.
    auto stripes = frame(128, 72, [](uint32_t x, uint32_t) { return uint8_t(x & 1 ? 235 : 16); });
    const float sc = yunetPreprocess(stripes.data(), 128, 72, in, YunetResize::Linear, B.data(), G.data(), R.data());
    yunetPreprocess(stripes.data(), 128, 72, in, YunetResize::Nearest, B2.data(), G2.data(), R2.data());
    float lin_min = 1e9f, lin_max = -1e9f, near_min = 1e9f, near_max = -1e9f, below = 0;
    for (int y = 0; y < in; ++y)
        for (int x = 0; x < in; ++x) {
            const size_t i = size_t(y) * in + x;
            if (y >= 36) {
                below = std::max({below, B[i], G[i], R[i]});
                continue;
            }
            lin_min = std::min(lin_min, G[i]);
            lin_max = std::max(lin_max, G[i]);
            near_min = std::min(near_min, G2[i]);
            near_max = std::max(near_max, G2[i]);
        }
    bool ok = std::abs(sc - 0.5f) < 1e-6f && below == 0.f && lin_max - lin_min < 1.f &&
              std::abs(lin_min - 127.5f) < 2.f && (near_max < 5.f || near_min > 250.f);
    // 64x64 -> 64x64: both modes sample every pixel exactly once and agree.
    auto ramp = frame(64, 64, [](uint32_t x, uint32_t y) { return uint8_t(16 + (x * 3 + y) % 220); });
    yunetPreprocess(ramp.data(), 64, 64, in, YunetResize::Linear, B.data(), G.data(), R.data());
    yunetPreprocess(ramp.data(), 64, 64, in, YunetResize::Nearest, B2.data(), G2.data(), R2.data());
    float maxd = 0;
    for (size_t i = 0; i < B.size(); ++i) maxd = std::max({maxd, std::abs(B[i] - B2[i]), std::abs(R[i] - R2[i])});
    ok = ok && maxd < 1e-3f;
    // 32x16 -> 64x32 (upscale): a horizontal luma ramp stays monotonic, edges clamped.
    auto hramp = frame(32, 16, [](uint32_t x, uint32_t) { return uint8_t(20 + x * 6); });
    yunetPreprocess(hramp.data(), 32, 16, in, YunetResize::Linear, B.data(), G.data(), R.data());
    for (int x = 1; x < in; ++x) ok = ok && G[size_t(5) * in + x] >= G[size_t(5) * in + x - 1] - 1e-4f;
    bool threw = false;
    try {
        yunetPreprocess(hramp.data(), 31, 16, in, YunetResize::Linear, B.data(), G.data(), R.data());
    } catch (const std::exception&) {
        threw = true;
    }
    check("yunet preprocess: letterbox, 1:1 exact, bilinear anti-aliases a 2:1 downscale", ok && threw,
          "linear " + std::to_string(lin_min) + ".." + std::to_string(lin_max) + ", nearest " +
              std::to_string(near_min) + ".." + std::to_string(near_max) + ", 1:1 diff " + std::to_string(maxd));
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

        // Output encode for --output sinks, both kernels' worth of anonymize cases.
        {
            AnonParams pix;
            AnonParams fill;
            fill.mode = AnonMode::Fill;
            fill.fill = {0.9f, 0.1f, 0.3f};
            AnonParams off;
            off.enabled = false;
            testEncode(ctx, "encode passthrough 96x64", 96, 64, {}, off, 11);
            testEncode(ctx, "encode pixelate 16px 320x180", 320, 180, {{20, 10, 200, 150}}, pix, 12);
            testEncode(ctx, "encode fill, odd box edges", 162, 90, {{7, 3, 61, 47}, {100, 40, 170, 120}}, fill, 13);
        }

        testYunetDecode();

        testYunetPreprocess();

        // Direct upload (unified memory): same results without the staging copy.
        // Blur: block averages interpolated, GPU vs CPU reference, and the privacy property
        // that the result depends on the block averages only.
        {
            AnonParams blur;
            blur.mode = AnonMode::Blur;
            testCase(ctx, "blur 16px, boxes at the frame edges", 200, 120, {{0, 0, 70, 50}, {150, 90, 260, 200}}, blur, 31);
            blur.block = 37;
            testCase(ctx, "blur 37px blocks, odd height", 302, 171, {{5, 9, 290, 160}}, blur, 32);
            blur.block = 2;  // raised to kMinBlurBlock
            testCase(ctx, "blur with a 2px block (raised to 4)", 96, 64, {{10, 10, 50, 40}}, blur, 33);
            blur.block = 16;
            blur.outline = true;
            blur.enabled = false;
            testOutline(ctx, "blur mode, outline only (two-pass path)", blur);

            // Reverse the order of the pixel pairs inside every 16-px block row: the block
            // averages stay the same, every individual pixel moves. Blur must not notice.
            const uint32_t w = 128, h = 64, bs = 16;
            std::mt19937 rng(35);
            std::vector<uint8_t> a(size_t(w) * h * 2), b;
            for (auto& v : a) v = uint8_t(rng());
            b = a;
            for (uint32_t y = 0; y < h; ++y)
                for (uint32_t x0 = 0; x0 < w; x0 += bs)
                    for (uint32_t k = 0; k < bs / 2; ++k)
                        std::memcpy(&b[(size_t(y) * w + x0 + 2 * k) * 2], &a[(size_t(y) * w + x0 + bs - 2 - 2 * k) * 2], 4);
            AnonParams p;
            p.mode = AnonMode::Blur;
            p.block = bs;
            std::vector<Box> boxes = {{8, 8, 120, 56}};
            auto ra = runGpu(ctx, a, w, h, boxes, p, false), rb = runGpu(ctx, b, w, h, boxes, p, false);
            int maxd = 0, moved = 0;
            for (int y = 8; y < 56; ++y)
                for (int x = 8; x < 120; ++x)
                    for (int c = 0; c < 3; ++c) {
                        const size_t i = (size_t(y) * w + x) * 4 + c;
                        maxd = std::max(maxd, std::abs(int(ra.second[i]) - int(rb.second[i])));
                        moved += ra.first[i] != rb.first[i];
                    }
            check("blur depends only on block averages", maxd <= 1 && moved > 1000,
                  "max diff " + std::to_string(maxd) + ", raw pixels changed " + std::to_string(moved));
        }

        {
            AnonParams pix;
            AnonParams fill;
            fill.mode = AnonMode::Fill;
            testCase(ctx, "[direct upload] boxes pixelate 16px", 200, 120, {{13, 7, 77, 59}, {150, 90, 260, 200}}, pix, 21,
                     true);
            testCase(ctx, "[direct upload] fill", 160, 90, {{-20, -10, 40, 30}}, fill, 22, true);
            if (!ctx.hasHostVisibleDeviceLocal())
                std::printf("note  no device-local host-visible memory: direct upload ran from system memory\n");
        }

        // Static boxes entirely outside the frame are a configuration error, not "hide nothing".
        {
            bool threw = false;
            try {
                makeDetector("static:5000,5000,10,10")->validate(640, 480, false);
            } catch (const std::exception&) {
                threw = true;
            }
            bool ok = threw;
            try {
                makeDetector("static:600,400,100,100")->validate(640, 480, false);  // partly inside: fine
            } catch (const std::exception&) {
                ok = false;
            }
            check("static boxes outside the frame are rejected at start", ok);
        }

        // Text parsers on random input: they may reject it, but only with an exception.
        {
            std::mt19937 trng(43);
            const std::string alphabet = "0123456789,;:+-.= \t\n#\"abcxyzstaticfullyunetpattern/";
            int other = 0;
            for (int it = 0; it < 2000; ++it) {
                std::string t;
                for (int k = 0, n = int(trng() % 40); k < n; ++k) t += alphabet[trng() % alphabet.size()];
                try {
                    auto d = makeDetector(t);
                    d->validate(64, 48, false);
                } catch (const std::runtime_error&) {
                } catch (...) { ++other; }
                try {
                    std::istringstream in(t);
                    parseWiderGt(in);
                } catch (const std::runtime_error&) {
                } catch (...) { ++other; }
            }
            check("detector specs and WIDER labels: random input only raises runtime_error", other == 0,
                  std::to_string(other) + " other exceptions");
        }

        // Combined detectors: union of the parts, each part validated, "none" refused.
        {
            auto d = makeDetector("static:1,2,3,4+static:10,10,5,5;20,20,5,5");
            std::vector<Box> out;
            FrameInfo f{0, 64, 48, nullptr, nullptr};
            d->detect(f, out);
            bool ok = d->name() == "static(1)+static(2)" && out.size() == 3 && out[0].x1 == 4 && out[2].x0 == 20;
            auto throws = [](const std::function<void()>& fn) {
                try { fn(); } catch (const std::exception&) { return true; }
                return false;
            };
            ok = ok && throws([] { makeDetector("full+none"); }) && throws([] { makeDetector("full++static:1,1,1,1"); }) &&
                 throws([] { makeDetector("static:1,1,1,1+"); }) &&
                 throws([] { makeDetector("full+static:900,900,5,5")->validate(64, 48, false); }) &&
                 throws([] { makeDetector("static:1,1,1,1+pattern")->validate(64, 48, false); });
            check("combined detectors: union, validation, 'none' refused", ok);
        }

        // A failing detector hides the whole frame (fail closed) and leaves the hold alone.
        {
            struct Flaky : Detector {
                int calls = 0;
                std::string name() const override { return "flaky"; }
                void detect(const FrameInfo&, std::vector<Box>& out) override {
                    if (++calls == 2) throw std::runtime_error("boom");
                    out = {Box{10, 10, 20, 20}};
                }
            } flaky;
            BoxHold hold(0);
            FrameInfo f{0, 64, 48, nullptr, nullptr};
            std::vector<Box> out;
            std::string err;
            bool ok = detectOrHideAll(flaky, f, hold, out, err) && out.size() == 1 && out[0].x1 == 20;
            ok = ok && !detectOrHideAll(flaky, f, hold, out, err) && err == "boom" && out.size() == 1 &&
                 out[0].x0 == 0 && out[0].y0 == 0 && out[0].x1 == 64 && out[0].y1 == 48;
            ok = ok && detectOrHideAll(flaky, f, hold, out, err) && out.size() == 1 && out[0].x1 == 20;
            check("detector error hides the whole frame, then recovers", ok);
        }

        // ReconnectingSource: a source that dies is reopened (after failed attempts), frame
        // indices stay continuous, a size change is refused, and it gives up after max wait.
        {
            struct Fake : FrameSource {
                int left;
                std::vector<uint8_t> buf;
                Fake(uint32_t w, uint32_t h, int frames) : left(frames), buf(size_t(w) * h * 2, 7) {
                    width_ = w;
                    height_ = h;
                }
                bool next(FrameRef& f) override {
                    if (left-- <= 0) return false;
                    f.data = buf.data();
                    f.size = buf.size();
                    return true;
                }
                std::string describe() const override { return "fake"; }
                bool live() const override { return true; }
            };
            int opens = 0;
            ReconnectingSource rs(
                [&]() -> std::unique_ptr<FrameSource> {
                    ++opens;
                    if (opens == 2 || opens == 3) throw std::runtime_error("not back yet");
                    return std::make_unique<Fake>(64, 48, 3);
                },
                5);
            FrameRef f;
            uint64_t n = 0;
            bool ok = true;
            for (int i = 0; i < 6; ++i) ok &= rs.next(f) && f.index == n++;
            ok &= rs.reconnects() == 1 && opens == 4;
            check("reconnecting source reopens after failures with continuous frame indices", ok);

            int opens2 = 0;
            ReconnectingSource bad(
                [&]() -> std::unique_ptr<FrameSource> {
                    return std::make_unique<Fake>(++opens2 == 1 ? 64 : 32, 48, 1);
                },
                1);
            ok = bad.next(f) && !bad.next(f);  // reopened at another size for 1 s: give up
            check("reconnecting source refuses a different frame size and gives up", ok);
        }

        // ThreadedSource: without dropping, every frame arrives in order with its own pixels
        // and ground truth; with dropping and a slow consumer, the newest frames win.
        {
            auto ts = std::make_unique<ThreadedSource>(std::make_unique<TestPatternSource>(64, 48), false);
            TestPatternSource ref(64, 48);
            FrameRef a, b;
            bool ok = ts->hasGroundTruth();
            for (int i = 0; i < 40 && ok; ++i) {
                ok &= ts->next(a) && ref.next(b) && a.index == b.index &&
                      std::memcmp(a.data, b.data, a.size) == 0 && ts->groundTruth() &&
                      ts->groundTruth()->size() == ref.groundTruth()->size() &&
                      ts->groundTruth()->at(0).x0 == ref.groundTruth()->at(0).x0;
            }
            ts.reset();  // joins the producer while it is blocked on a full queue
            check("capture thread keeps every frame, in order, with its ground truth", ok);

            ThreadedSource drop(std::make_unique<TestPatternSource>(64, 48), true, 2);
            FrameRef f;
            uint64_t last = 0;
            ok = drop.next(f);
            for (int i = 0; i < 5 && ok; ++i) {
                usleep(20000);  // slow consumer
                ok &= drop.next(f) && f.index > last;
                last = f.index;
            }
            ok &= drop.dropped() > 0;
            check("capture thread drops the oldest frames for a slow consumer", ok,
                  std::to_string(drop.dropped()) + " dropped");
        }

        // Evaluation: WIDER ground-truth parsing, exact coverage of a face by a union of boxes,
        // and the per-size statistics.
        {
            std::istringstream gt(
                "0--Parade/a.jpg\n2\n10 10 20 20 0 0 0 0 0 0 \n50 50 4 4 0 0 0 1 0 0 \n"
                "0--Parade/b.jpg\n0\n0 0 0 0 0 0 0 0 0 0 \n"
                "1--Handshaking/c.jpg\r\n1\r\n5 6 100 200 2 0 0 0 1 0\r\n");
            const auto set = parseWiderGt(gt);
            bool ok = set.size() == 3 && set[0].faces.size() == 2 && set[0].faces[0].x1 == 30 &&
                      set[0].faces[1].cls == 1 && set[1].faces.empty() && set[2].path == "1--Handshaking/c.jpg" &&
                      set[2].faces[0].y1 == 206;
            check("WIDER ground truth: boxes, invalid flag, empty images, CRLF", ok);

            bool threw = false;
            std::istringstream broken("x.jpg\n3\n1 2 3 4\n");
            try {
                parseWiderGt(broken);
            } catch (const std::exception&) {
                threw = true;
            }
            check("WIDER ground truth: truncated file is an error", threw);

            const Box face{0, 0, 10, 10};
            ok = coverage(face, {}) == 0.0 && coverage(face, {Box{-5, -5, 20, 20}}) == 1.0 &&
                 coverage(face, {Box{0, 0, 5, 10}, Box{0, 0, 5, 10}}) == 0.5 &&     // duplicates count once
                 coverage(face, {Box{0, 0, 6, 10}, Box{4, 0, 10, 5}}) == 0.8 &&     // overlap counts once
                 std::abs(coverage(face, {Box{2, 2, 4, 4}}) - 0.04) < 1e-12;
            check("coverage is the exact union area inside the face", ok);

            EvalStats st;
            st.add(100, 100, {Box{0, 0, 10, 10}, Box{50, 50, 90, 90}, Box{0, 0, 5, 5, 1.0f, 1}},
                   {Box{0, 0, 10, 10}, Box{60, 60, 90, 90}});
            const auto t = st.total();
            ok = t.faces == 2 && t.hidden == 1 && t.detected == 2 && st.buckets[0].hidden == 1 &&
                 st.buckets[2].faces == 1 && std::abs(st.buckets[2].coverage_sum - 0.5625) < 1e-9 &&
                 st.hidden_area == 1000.0 && st.hidden_outside_faces == 0.0;
            check("evaluation statistics by face size, invalid faces skipped", ok);
        }

        // Config file -> arguments; JSON escaping of the event log.
        {
            char tmpl[] = "/tmp/obscura_cfg_XXXXXX";
            const int fd = mkstemp(tmpl);
            const std::string text = "# deployment\n  input v4l2:/dev/video0 \n--res=1280x720\nheadless\n"
                                     "detector \"static:1,2,3,4;5,6,7,8\"  # two boxes\n\nfill = 0,0,0\n";
            bool ok = fd >= 0 && write(fd, text.data(), text.size()) == ssize_t(text.size());
            if (fd >= 0) close(fd);
            const std::vector<std::string> want = {"--input", "v4l2:/dev/video0", "--res", "1280x720", "--headless",
                                                   "--detector", "static:1,2,3,4;5,6,7,8", "--fill", "0,0,0"};
            ok = ok && readConfigArgs(tmpl) == want;
            auto rejects = [&](const std::string& t) {
                FILE* f = std::fopen(tmpl, "w");
                std::fputs(t.c_str(), f);
                std::fclose(f);
                try { readConfigArgs(tmpl); } catch (const std::exception&) { return true; }
                return false;
            };
            ok = ok && rejects("config other.conf\n") && rejects("frames \"12\n") && rejects("Bad!key 1\n");
            std::remove(tmpl);
            check("config file parsing (comments, quotes, '=', rejects nesting)", ok);
            check("event log JSON escaping",
                  EventLog::str("a\"b\\c\n\x01") == "\"a\\\"b\\\\c\\n\\u0001\"" &&
                      EventLog::num(std::nan("")) == "null" && EventLog::num(uint64_t(7)) == "7");
        }

        // Reservoir: exact below capacity, bounded memory and a fair sample above it.
        {
            Reservoir small(1000);
            for (int i = 1; i <= 100; ++i) small.add(double(i));
            Summary s = small.summary();
            bool ok = s.n == 100 && s.p50 == 50.0 && s.p99 == 99.0 && !small.sampled();
            Reservoir big(1000);
            for (int i = 0; i < 200000; ++i) big.add(double(i % 1000));
            s = big.summary();
            ok = ok && big.sampled() && s.n == 200000 && std::abs(s.p50 - 500.0) < 60.0;
            check("reservoir statistics: exact when small, sampled and bounded when large", ok);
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

            // A box moving 8 px/frame to the right, then lost: the held box follows the
            // motion, still covers the last detected spot, and grows by 10 % per frame.
            BoxHold h3(3, 0.1f);
            for (int k = 0; k < 4; ++k) {
                f = {Box{100 + 8 * k, 50, 140 + 8 * k, 90}};
                h3.apply(f);
            }
            ok = f.size() == 1;  // last seen: x 124..164
            f = {};
            h3.apply(f);  // missed 1: predicted x 132..172, union 124..172, grown 2 px per side
            ok &= f.size() == 1 && f[0].x0 <= 122 && f[0].x1 >= 174 && f[0].y0 <= 48 && f[0].y1 >= 92;
            f = {};
            h3.apply(f);  // missed 2: x up to 180 + 4
            ok &= f.size() == 1 && f[0].x0 <= 120 && f[0].x1 >= 184;
            f = {Box{148, 50, 188, 90}};  // found again where predicted: matched, no duplicate
            h3.apply(f);
            ok &= f.size() == 1;
            check("box hold follows motion and grows while a box is lost", ok,
                  f.empty() ? "" : std::to_string(f[0].x0) + ".." + std::to_string(f[0].x1));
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

        // Camera layouts -> YUYV: padded YUYV rows, NV12 and YU12 (I420) with padding.
        {
            const uint32_t w = 6, h = 4, stride = 16;  // padded: 16 >= 12 (YUYV) and >= 6 (Y plane)
            std::mt19937 prng(44);
            std::vector<uint8_t> want(size_t(w) * h * 2);
            for (auto& v : want) v = uint8_t(prng() % 200 + 20);
            // Build each layout from `want`, using the chroma of even rows for 4:2:0.
            std::vector<uint8_t> yuyv_p(rawFrameBytes(RawLayout::Yuyv, w, h, stride), 0xEE);
            std::vector<uint8_t> nv12(rawFrameBytes(RawLayout::Nv12, w, h, stride), 0xEE);
            std::vector<uint8_t> yu12(rawFrameBytes(RawLayout::Yu12, w, h, stride), 0xEE);
            for (uint32_t y = 0; y < h; ++y)
                for (uint32_t x = 0; x < w; ++x) {
                    const uint8_t* px = &want[(size_t(y) * w + (x & ~1u)) * 2];
                    yuyv_p[size_t(y) * stride + x * 2] = want[(size_t(y) * w + x) * 2];
                    yuyv_p[size_t(y) * stride + x * 2 + 1] = want[(size_t(y) * w + x) * 2 + 1];
                    nv12[size_t(y) * stride + x] = yu12[size_t(y) * stride + x] = (x & 1) ? px[2] : px[0];
                    if ((y & 1) == 0 && (x & 1) == 0) {
                        const size_t c = x / 2, r = y / 2;
                        nv12[size_t(stride) * h + r * stride + 2 * c] = px[1];
                        nv12[size_t(stride) * h + r * stride + 2 * c + 1] = px[3];
                        yu12[size_t(stride) * h + r * (stride / 2) + c] = px[1];
                        yu12[size_t(stride) * h + size_t(stride / 2) * (h / 2) + r * (stride / 2) + c] = px[3];
                    }
                }
            std::vector<uint8_t> out(want.size());
            rawToYuyv(RawLayout::Yuyv, yuyv_p.data(), w, h, stride, out.data());
            bool ok = out == want;
            for (RawLayout l : {RawLayout::Nv12, RawLayout::Yu12}) {
                rawToYuyv(l, l == RawLayout::Nv12 ? nv12.data() : yu12.data(), w, h, stride, out.data());
                for (uint32_t y = 0; y < h; ++y)
                    for (uint32_t i = 0; i < w * 2; ++i) {
                        const bool is_chroma = i & 1;
                        const uint8_t expect = is_chroma ? want[(size_t(y & ~1u) * w) * 2 + i] : want[size_t(y) * w * 2 + i];
                        ok &= out[size_t(y) * w * 2 + i] == expect;
                    }
            }
            ok &= rawFrameBytes(RawLayout::Nv12, 640, 480, 640) == 640 * 480 * 3 / 2 &&
                  rawFrameBytes(RawLayout::Yu12, 640, 480, 640) == 640 * 480 * 3 / 2 &&
                  rawFrameBytes(RawLayout::Yuyv, 640, 480, 1280) == 640 * 480 * 2;
            check("camera layouts: padded YUYV, NV12, YU12 -> YUYV", ok);
        }

        // Hold on moving subjects with a detector that only reports every 4th frame:
        // how much of each subject is left uncovered in the frames in between.
        {
            auto worst = [](uint32_t hold_n, float grow) {
                TestPatternSource src(640, 360);
                BoxHold hold(hold_n, grow);
                FrameRef fr;
                double min_cov = 1.0;
                for (int i = 0; i < 400; ++i) {
                    src.next(fr);
                    std::vector<Box> boxes;
                    if (i % 4 == 0) boxes = *src.groundTruth();
                    hold.apply(boxes);
                    if (i < 8) continue;
                    for (const Box& gt : *src.groundTruth()) min_cov = std::min(min_cov, coverage(gt, boxes));
                }
                return min_cov;
            };
            const double still = worst(3, 0.0f), grown = worst(3, 0.1f);
            check("hold on moving subjects, 3 of 4 detections missing: >= 99 % covered with 10 % growth",
                  grown >= 0.99, "worst coverage " + std::to_string(still) + " (no growth), " + std::to_string(grown) +
                                     " (10 %/frame)");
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
            // Black (Y 16) and white (Y 235) survive the full-range JPEG round trip: decoded
            // MJPEG is rescaled to limited range, so blacks are not crushed nor whites clipped.
            {
                std::vector<uint8_t> bw(size_t(w) * h * 2), j2, out(bw.size());
                for (size_t i = 0; i < bw.size(); i += 4) {
                    const uint8_t yv = (i / (size_t(w) * 2)) < h / 2 ? 16 : 235;
                    bw[i] = bw[i + 2] = yv;
                    bw[i + 1] = bw[i + 3] = 128;
                }
                bool rok = codec.encodeYuyv(bw.data(), w, h, 95, j2) && codec.decode(j2.data(), j2.size(), w, h, out.data());
                const int top = out[0], bottom = out[size_t(h - 1) * w * 2];
                uint32_t pw = 0, ph = 0;
                rok = rok && std::abs(top - 16) <= 1 && std::abs(bottom - 235) <= 1;
                rok = rok && codec.probe(j2.data(), j2.size(), pw, ph) && pw == w && ph == h;
                std::vector<uint8_t> crop(size_t(w - 2) * (h - 1) * 2);
                rok = rok && codec.decodeCropped(j2.data(), j2.size(), w - 2, h - 1, crop.data()) &&
                      std::abs(int(crop[0]) - 16) <= 1;
                check("mjpeg full-range <-> limited-range mapping (black 16, white 235), probe, crop", rok,
                      "top " + std::to_string(top) + ", bottom " + std::to_string(bottom));
            }
            std::vector<uint8_t> broken(jpeg.begin(), jpeg.begin() + 16);
            check("mjpeg rejects a truncated header", !codec.decode(broken.data(), broken.size(), w, h, back.data()));
            check("mjpeg rejects a size mismatch", !codec.decode(jpeg.data(), jpeg.size(), w * 2, h, back.data()));
            // Damaged camera frames (bit flips, truncation, garbage): decode may succeed or fail,
            // but must never crash or read/write out of bounds (run under ASan in CI).
            {
                std::mt19937 frng(41);
                int decoded = 0, rejected = 0, stuck = 0;
                for (int it = 0; it < 400; ++it) {
                    std::vector<uint8_t> m = jpeg;
                    switch (it % 4) {
                    case 0:  // random bit flips
                        for (int k = 0; k < 1 + int(frng() % 16); ++k) m[frng() % m.size()] ^= uint8_t(1u << (frng() % 8));
                        break;
                    case 1:  // truncated
                        m.resize(1 + frng() % m.size());
                        break;
                    case 2:  // a run of garbage bytes
                    {
                        const size_t at = frng() % m.size(), n = std::min<size_t>(m.size() - at, 1 + frng() % 256);
                        for (size_t k = 0; k < n; ++k) m[at + k] = uint8_t(frng());
                        break;
                    }
                    default:  // header bytes damaged (dimensions, tables)
                        for (int k = 0; k < 4; ++k) m[2 + frng() % std::min<size_t>(m.size() - 2, 600)] = uint8_t(frng());
                    }
                    if (codec.decode(m.data(), m.size(), w, h, back.data())) ++decoded;
                    else ++rejected;
                    uint32_t pw, ph;
                    codec.probe(m.data(), m.size(), pw, ph);
                    // The next good frame must decode: one bad frame must not break the decoder.
                    if (!codec.decode(jpeg.data(), jpeg.size(), w, h, back.data())) ++stuck;
                }
                check("mjpeg survives 400 damaged frames, and good frames decode after each", stuck == 0,
                      std::to_string(decoded) + " decoded, " + std::to_string(rejected) + " rejected, " +
                          std::to_string(stuck) + " good frames failed after a bad one");
            }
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

        if (opts.validation || ncnn_gpu >= 0)
            check("no validation-layer errors", VulkanContext::validationErrorCount() == 0,
                  std::to_string(VulkanContext::validationErrorCount()) + " errors");
        std::printf("%s (%d failure%s)\n", g_failures ? "FAILED" : "OK", g_failures, g_failures == 1 ? "" : "s");
        ctx_owner.reset();  // before ncnn destroys the device
        if (ncnn_gpu >= 0) ncnnCloseDevice(nd);
        return g_failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
