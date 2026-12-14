// ObscuraRT - camera pixel formats -> packed YUYV (CPU).
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only

#include "pixel_convert.h"

#include <cstring>

namespace obscura {

size_t rawFrameBytes(RawLayout layout, uint32_t width, uint32_t height, uint32_t stride) {
    switch (layout) {
        case RawLayout::Yuyv: return height ? size_t(stride) * (height - 1) + size_t(width) * 2 : 0;
        case RawLayout::Nv12: return size_t(stride) * height + size_t(stride) * (height / 2);
        case RawLayout::Yu12: return size_t(stride) * height + 2 * size_t(stride / 2) * (height / 2);
    }
    return 0;
}

void rawToYuyv(RawLayout layout, const uint8_t* src, uint32_t width, uint32_t height, uint32_t stride, uint8_t* yuyv) {
    const size_t out_row = size_t(width) * 2;
    if (layout == RawLayout::Yuyv) {
        for (uint32_t y = 0; y < height; ++y) std::memcpy(yuyv + y * out_row, src + size_t(y) * stride, out_row);
        return;
    }
    const uint8_t* Y = src;
    const uint8_t* chroma = src + size_t(stride) * height;
    const uint32_t cstride = layout == RawLayout::Nv12 ? stride : stride / 2;
    const uint8_t* V12 = chroma + size_t(cstride) * (height / 2);  // YU12: V plane after U
    for (uint32_t y = 0; y < height; ++y) {
        const uint8_t* yr = Y + size_t(y) * stride;
        const uint8_t* cr = chroma + size_t(y / 2) * cstride;
        const uint8_t* vr = V12 + size_t(y / 2) * cstride;
        uint8_t* o = yuyv + y * out_row;
        for (uint32_t x = 0; x < width; x += 2, o += 4) {
            const uint32_t c = x / 2;
            o[0] = yr[x];
            o[2] = yr[x + 1];
            if (layout == RawLayout::Nv12) {
                o[1] = cr[2 * c];
                o[3] = cr[2 * c + 1];
            } else {
                o[1] = cr[c];
                o[3] = vr[c];
            }
        }
    }
}

}  // namespace obscura
