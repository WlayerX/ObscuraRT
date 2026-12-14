// ObscuraRT - YuNet output decoding (anchor-free boxes + NMS), independent of ncnn.
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only

#include "yunet_decode.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace obscura {

namespace {

struct Cand {
    float x0, y0, x1, y1, score;
};

float iouf(const Cand& a, const Cand& b) {
    const float ix = std::max(0.f, std::min(a.x1, b.x1) - std::max(a.x0, b.x0));
    const float iy = std::max(0.f, std::min(a.y1, b.y1) - std::max(a.y0, b.y0));
    const float inter = ix * iy;
    const float uni = (a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - inter;
    return uni > 0.f ? inter / uni : 0.f;
}

}  // namespace

void yunetDecode(const YunetLevel* levels, int level_count, const YunetDecodeParams& p, std::vector<Box>& out) {
    out.clear();
    std::vector<Cand> cand;
    for (int s = 0; s < level_count; ++s) {
        const YunetLevel& L = levels[s];
        if (L.stride <= 0 || p.input % L.stride != 0) throw std::runtime_error("yunet: bad stride");
        const int cols = p.input / L.stride, rows = cols;
        if (L.count != size_t(cols) * size_t(rows) || !L.cls || !L.obj || !L.bbox)
            throw std::runtime_error("yunet: unexpected output shape at stride " + std::to_string(L.stride));
        for (int i = 0; i < cols * rows; ++i) {
            const float score = std::sqrt(std::clamp(L.cls[i], 0.f, 1.f) * std::clamp(L.obj[i], 0.f, 1.f));
            if (!(score >= p.score)) continue;  // also drops NaN
            const int r = i / cols, c = i % cols;
            const float* b = L.bbox + size_t(i) * 4;
            const float cx = (float(c) + b[0]) * float(L.stride);
            const float cy = (float(r) + b[1]) * float(L.stride);
            const float w = std::exp(b[2]) * float(L.stride);
            const float h = std::exp(b[3]) * float(L.stride);
            if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(w) || !std::isfinite(h)) continue;
            cand.push_back({cx - 0.5f * w, cy - 0.5f * h, cx + 0.5f * w, cy + 0.5f * h, score});
        }
    }
    std::stable_sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });

    const float inv = 1.f / p.scale;
    const float fw = float(p.frame_width), fh = float(p.frame_height);
    std::vector<bool> dead(cand.size(), false);
    for (size_t i = 0; i < cand.size(); ++i) {
        if (dead[i]) continue;
        const Cand& a = cand[i];
        for (size_t j = i + 1; j < cand.size(); ++j)
            if (!dead[j] && iouf(a, cand[j]) > p.nms) dead[j] = true;
        // Round outwards, clip in float first so huge boxes cannot overflow int32.
        Box b;
        b.x0 = int32_t(std::clamp(std::floor(a.x0 * inv), 0.f, fw));
        b.y0 = int32_t(std::clamp(std::floor(a.y0 * inv), 0.f, fh));
        b.x1 = int32_t(std::clamp(std::ceil(a.x1 * inv), 0.f, fw));
        b.y1 = int32_t(std::clamp(std::ceil(a.y1 * inv), 0.f, fh));
        b.score = a.score;
        if (b.x1 > b.x0 && b.y1 > b.y0) out.push_back(b);
    }
}

namespace {
inline float clampByte(float v) { return v < 0.f ? 0.f : (v > 255.f ? 255.f : v); }
}  // namespace

float yunetPreprocess(const uint8_t* yuyv, uint32_t width, uint32_t height, int input, YunetResize mode, float* B,
                      float* G, float* R) {
    if (!yuyv || width < 2 || height < 1 || (width & 1u) || input <= 0)
        throw std::runtime_error("yunet preprocess: bad frame");
    const float scale = std::min(float(input) / float(width), float(input) / float(height));
    const int nw = std::min(input, int(std::lround(width * scale)));
    const int nh = std::min(input, int(std::lround(height * scale)));
    const size_t plane = size_t(input) * input;
    std::fill(B, B + plane, 0.f);
    std::fill(G, G + plane, 0.f);
    std::fill(R, R + plane, 0.f);
    const float inv = 1.f / scale;
    auto store = [&](size_t i, float Yv, float U, float V) {
        const float Y = 1.164f * (Yv - 16.f);
        U -= 128.f;
        V -= 128.f;
        R[i] = clampByte(Y + 1.596f * V);
        G[i] = clampByte(Y - 0.392f * U - 0.813f * V);
        B[i] = clampByte(Y + 2.017f * U);
    };
    auto lumaAt = [&](const uint8_t* row, uint32_t x) { return float(row[x * 2]); };  // Y0 U Y1 V: Y at 2x
    auto uAt = [&](const uint8_t* row, uint32_t x) { return float(row[(x & ~1u) * 2 + 1]); };
    auto vAt = [&](const uint8_t* row, uint32_t x) { return float(row[(x & ~1u) * 2 + 3]); };

    if (mode == YunetResize::Nearest) {
        for (int y = 0; y < nh; ++y) {
            const uint32_t sy = std::min(height - 1, uint32_t((float(y) + 0.5f) * inv));
            const uint8_t* row = yuyv + size_t(sy) * width * 2;
            for (int x = 0; x < nw; ++x) {
                const uint32_t sx = std::min(width - 1, uint32_t((float(x) + 0.5f) * inv));
                store(size_t(y) * input + x, lumaAt(row, sx), uAt(row, sx), vAt(row, sx));
            }
        }
        return scale;
    }

    // Bilinear taps, OpenCV convention: src = (dst + 0.5) / scale - 0.5, clamped at the edges.
    struct Tap {
        uint32_t i0, i1;
        float w1;
    };
    auto taps = [&](int n, uint32_t limit) {
        std::vector<Tap> t;
        t.resize(size_t(n));
        for (int d = 0; d < n; ++d) {
            const float s = (float(d) + 0.5f) * inv - 0.5f;
            const float fl = std::floor(s);
            int i0 = int(fl);
            float w1 = s - fl;
            if (i0 < 0) {
                i0 = 0;
                w1 = 0.f;
            }
            if (uint32_t(i0) >= limit - 1) {
                i0 = int(limit - 1);
                w1 = 0.f;
            }
            t[size_t(d)] = {uint32_t(i0), std::min(uint32_t(i0) + 1, limit - 1), w1};
        }
        return t;
    };
    const std::vector<Tap> tx = taps(nw, width), ty = taps(nh, height);
    for (int y = 0; y < nh; ++y) {
        const uint8_t* r0 = yuyv + size_t(ty[size_t(y)].i0) * width * 2;
        const uint8_t* r1 = yuyv + size_t(ty[size_t(y)].i1) * width * 2;
        const float wy = ty[size_t(y)].w1;
        for (int x = 0; x < nw; ++x) {
            const Tap& t = tx[size_t(x)];
            auto bil = [&](auto at) {
                const float top = at(r0, t.i0) + (at(r0, t.i1) - at(r0, t.i0)) * t.w1;
                const float bot = at(r1, t.i0) + (at(r1, t.i1) - at(r1, t.i0)) * t.w1;
                return top + (bot - top) * wy;
            };
            store(size_t(y) * input + x, bil(lumaAt), bil(uAt), bil(vAt));
        }
    }
    return scale;
}

}  // namespace obscura
