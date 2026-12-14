// ObscuraRT - YuNet output decoding (anchor-free boxes + NMS), independent of ncnn.
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only

#include "yunet_decode.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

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

}  // namespace obscura
