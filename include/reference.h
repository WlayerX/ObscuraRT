// ObscuraRT - CPU reference implementations used by the self-test to check the GPU.
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

#include "detector.h"
#include "frame_pipeline.h"

#include <cstdint>
#include <vector>

namespace obscura {

/// YUYV -> RGBA8 with the same BT.601 limited-range formula as yuyv_to_rgba.comp.
void cpuYuyvToRgba(const uint8_t* yuyv, uint32_t w, uint32_t h, std::vector<uint8_t>& rgba);

/// Same semantics as anonymize.comp (image-aligned block grid, block average / fill).
void cpuAnonymize(const std::vector<uint8_t>& src, uint32_t w, uint32_t h, const std::vector<Box>& boxes,
                  const AnonParams& params, std::vector<uint8_t>& dst);

/// RGBA8 -> YUYV with the same BT.601 limited-range formula as rgba_to_yuyv.comp
/// (chroma of a pixel pair = average of the two pixels).
void cpuRgbaToYuyv(const uint8_t* rgba, uint32_t w, uint32_t h, std::vector<uint8_t>& yuyv);

}  // namespace obscura
