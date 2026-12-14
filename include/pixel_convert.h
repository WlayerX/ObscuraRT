// ObscuraRT - camera pixel formats -> packed YUYV (CPU), independent of V4L2.
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

#include <cstddef>
#include <cstdint>

namespace obscura {

/// Raw (uncompressed) camera layouts handled on the CPU. All produce compact YUYV
/// (width * 2 bytes per row); the GPU pipeline only reads YUYV.
enum class RawLayout {
    Yuyv,  // packed 4:2:2, `stride` bytes per row (may be padded)
    Nv12,  // Y plane, then interleaved U/V plane at half height; both with `stride`
    Yu12,  // Y plane (`stride`), then U and V planes at half size (`stride / 2`), "I420"
};

/// Bytes a frame of this layout needs (what the driver must have filled).
size_t rawFrameBytes(RawLayout layout, uint32_t width, uint32_t height, uint32_t stride);

/// Converts one frame. Width must be even; for NV12/YU12 the height must be even too.
/// 4:2:0 chroma is repeated on the two rows it covers.
void rawToYuyv(RawLayout layout, const uint8_t* src, uint32_t width, uint32_t height, uint32_t stride, uint8_t* yuyv);

}  // namespace obscura
