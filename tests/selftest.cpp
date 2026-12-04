// ObscuraRT - GPU vs CPU reference self-test (runs headless; works on lavapipe in CI).
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only

#include "detector.h"
#include "frame_pipeline.h"
#include "frame_source.h"
#include "reference.h"
#include "vulkan_context.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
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

}  // namespace

int main(int argc, char** argv) {
    try {
        ContextOptions opts;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) opts.device_index = std::atoi(argv[++i]);
            if (std::strcmp(argv[i], "--validation") == 0) opts.validation = true;
        }
        VulkanContext ctx(opts);
        std::printf("ObscuraRT self-test on %s (%s, driver %s)\n", ctx.info().name.c_str(), ctx.info().type.c_str(),
                    ctx.info().driver.c_str());

        AnonParams off;
        off.enabled = false;
        AnonParams pix;
        pix.block = 8;
        AnonParams pix_big;
        pix_big.block = 32;
        AnonParams fill;
        fill.mode = AnonMode::Fill;
        fill.fill = {0.2f, 0.4f, 0.6f};

        testCase(ctx, "passthrough 64x48", 64, 48, {{0, 0, 64, 48}}, off, 1);
        testCase(ctx, "full-frame pixelate 8px 256x144", 256, 144, {{0, 0, 256, 144}}, pix, 2);
        testCase(ctx, "boxes pixelate 8px, unaligned edges", 200, 120, {{13, 7, 77, 59}, {150, 90, 260, 200}}, pix, 3);
        testCase(ctx, "overlapping boxes pixelate 32px, odd height", 322, 181, {{10, 10, 120, 100}, {60, 40, 200, 170}},
                 pix_big, 4);
        testCase(ctx, "fill, boxes partly outside the frame", 160, 90, {{-20, -10, 40, 30}, {100, 50, 400, 400}}, fill,
                 5);
        testCase(ctx, "no boxes", 96, 64, {}, pix, 6);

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

        std::printf("%s (%d failure%s)\n", g_failures ? "FAILED" : "OK", g_failures, g_failures == 1 ? "" : "s");
        return g_failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
