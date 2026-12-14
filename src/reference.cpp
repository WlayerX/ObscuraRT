// ObscuraRT - CPU reference implementations used by the self-test to check the GPU.
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only

#include "reference.h"

#include <algorithm>
#include <cmath>

namespace obscura {

static uint8_t toUnorm8(double v) {  // matches UNORM store: clamp to [0,1], round to nearest
    v = std::clamp(v, 0.0, 1.0);
    return uint8_t(std::lround(v * 255.0));
}

void cpuYuyvToRgba(const uint8_t* yuyv, uint32_t w, uint32_t h, std::vector<uint8_t>& rgba) {
    rgba.resize(size_t(w) * h * 4);
    for (size_t i = 0, n = size_t(w) * h / 2; i < n; ++i) {
        const uint8_t* q = yuyv + i * 4;
        const double u = q[1] - 128.0, v = q[3] - 128.0;
        for (int k = 0; k < 2; ++k) {
            const double c = 1.164383 * (q[k * 2] - 16.0);
            uint8_t* o = rgba.data() + (i * 2 + k) * 4;
            o[0] = toUnorm8((c + 1.596027 * v) / 255.0);
            o[1] = toUnorm8((c - 0.391762 * u - 0.812968 * v) / 255.0);
            o[2] = toUnorm8((c + 2.017232 * u) / 255.0);
            o[3] = 255;
        }
    }
}

void cpuAnonymize(const std::vector<uint8_t>& src, uint32_t w, uint32_t h, const std::vector<Box>& boxes,
                  const AnonParams& p, std::vector<uint8_t>& dst) {
    dst = src;
    if (!p.enabled) return;
    if (p.mode == AnonMode::Blur) {
        // Block averages on the image-aligned grid, bilinearly interpolated between block
        // centres (edges clamped). Matches anonymize.comp + anonymize_blur.comp.
        const int bs = int(std::clamp<uint32_t>(p.block, FramePipeline::kMinBlurBlock, 256));
        const int cw = (int(w) + bs - 1) / bs, ch = (int(h) + bs - 1) / bs;
        std::vector<double> grid(size_t(cw) * ch * 3, 0.0);
        for (int gy = 0; gy < ch; ++gy)
            for (int gx = 0; gx < cw; ++gx) {
                const int bx = gx * bs, by = gy * bs, ex = std::min(bx + bs, int(w)), ey = std::min(by + bs, int(h));
                double* g = &grid[(size_t(gy) * cw + gx) * 3];
                for (int y = by; y < ey; ++y)
                    for (int x = bx; x < ex; ++x)
                        for (int c = 0; c < 3; ++c) g[c] += src[(size_t(y) * w + x) * 4 + c] / 255.0;
                for (int c = 0; c < 3; ++c) g[c] /= double((ex - bx) * (ey - by));
            }
        for (const Box& b : boxes)
            for (int y = std::max(b.y0, 0); y < std::min(b.y1, int(h)); ++y)
                for (int x = std::max(b.x0, 0); x < std::min(b.x1, int(w)); ++x) {
                    const double fx = (x + 0.5) / bs - 0.5, fy = (y + 0.5) / bs - 0.5;
                    const int ix = int(std::floor(fx)), iy = int(std::floor(fy));
                    const double tx = fx - ix, ty = fy - iy;
                    const int ax = std::clamp(ix, 0, cw - 1), cx = std::clamp(ix + 1, 0, cw - 1);
                    const int ay = std::clamp(iy, 0, ch - 1), cy = std::clamp(iy + 1, 0, ch - 1);
                    auto at = [&](int gx, int gy, int c) { return grid[(size_t(gy) * cw + gx) * 3 + c]; };
                    uint8_t* o = dst.data() + (size_t(y) * w + x) * 4;
                    for (int c = 0; c < 3; ++c) {
                        const double top = at(ax, ay, c) + (at(cx, ay, c) - at(ax, ay, c)) * tx;
                        const double bot = at(ax, cy, c) + (at(cx, cy, c) - at(ax, cy, c)) * tx;
                        o[c] = toUnorm8(top + (bot - top) * ty);
                    }
                    o[3] = 255;
                }
        return;
    }
    const int bs = int(std::clamp<uint32_t>(p.block, 1, 256));
    for (int by = 0; by < int(h); by += bs)
        for (int bx = 0; bx < int(w); bx += bs) {
            const int ex = std::min(bx + bs, int(w)), ey = std::min(by + bs, int(h));
            double avg[3] = {0, 0, 0};
            if (p.mode == AnonMode::Pixelate) {
                for (int y = by; y < ey; ++y)
                    for (int x = bx; x < ex; ++x)
                        for (int c = 0; c < 3; ++c) avg[c] += src[(size_t(y) * w + x) * 4 + c] / 255.0;
                for (double& a : avg) a /= double((ex - bx) * (ey - by));
            } else {
                for (int c = 0; c < 3; ++c) avg[c] = p.fill[c];
            }
            for (const Box& b : boxes) {
                const int lx = std::max(bx, b.x0), ly = std::max(by, b.y0);
                const int hx = std::min(ex, b.x1), hy = std::min(ey, b.y1);
                for (int y = ly; y < hy; ++y)
                    for (int x = lx; x < hx; ++x) {
                        uint8_t* o = dst.data() + (size_t(y) * w + x) * 4;
                        for (int c = 0; c < 3; ++c) o[c] = toUnorm8(avg[c]);
                        o[3] = 255;
                    }
            }
        }
}

void cpuRgbaToYuyv(const uint8_t* rgba, uint32_t w, uint32_t h, std::vector<uint8_t>& yuyv) {
    yuyv.resize(size_t(w) * h * 2);
    auto byte = [](double v) { return uint8_t(std::clamp(std::floor(v + 0.5), 0.0, 255.0)); };
    auto luma = [](const uint8_t* c) { return 16.0 + (65.481 * c[0] + 128.553 * c[1] + 24.966 * c[2]) / 255.0; };
    for (size_t i = 0, n = size_t(w) * h / 2; i < n; ++i) {
        const uint8_t* a = rgba + i * 8;
        const uint8_t* b = a + 4;
        const double r = (a[0] + b[0]) / 510.0, g = (a[1] + b[1]) / 510.0, bl = (a[2] + b[2]) / 510.0;
        uint8_t* q = yuyv.data() + i * 4;
        q[0] = byte(luma(a));
        q[1] = byte(128.0 - 37.797 * r - 74.203 * g + 112.0 * bl);
        q[2] = byte(luma(b));
        q[3] = byte(128.0 + 112.0 * r - 93.786 * g - 18.214 * bl);
    }
}

}  // namespace obscura
