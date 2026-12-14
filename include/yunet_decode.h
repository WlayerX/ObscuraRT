// ObscuraRT - YuNet output decoding (anchor-free boxes + NMS), independent of ncnn.
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only
//
// Kept apart from src/yunet_detector.cpp so it builds and is unit-tested without ncnn.

#pragma once

#include "detector.h"

#include <cstdint>
#include <vector>

namespace obscura {

/// One YuNet output level (stride 8, 16 or 32). For a square `input` x `input` model
/// input there are (input / stride)^2 anchor points in row-major order:
///   cls[i], obj[i]       scores in [0, 1] (clamped)
///   bbox[i * 4 + 0..3]   cx, cy offset in cells; log(w), log(h) in cells
struct YunetLevel {
    int stride = 0;
    const float* cls = nullptr;
    const float* obj = nullptr;
    const float* bbox = nullptr;
    size_t count = 0;  // number of anchor points in cls / obj (bbox holds 4x as many floats)
};

struct YunetDecodeParams {
    int input = 640;           // model input size (square)
    float scale = 1.0f;        // model pixels per frame pixel (letterbox in the top-left corner)
    uint32_t frame_width = 0;  // boxes are clipped to the frame
    uint32_t frame_height = 0;
    float score = 0.6f;        // keep candidates with sqrt(cls * obj) >= score
    float nms = 0.3f;          // drop candidates overlapping a better one by IoU > nms
};

/// Decodes all levels, runs greedy NMS (highest score first) and maps boxes back to
/// frame pixels (rounded outwards, clipped, empty boxes dropped). Throws when a level's
/// size does not match `input / stride`.
void yunetDecode(const YunetLevel* levels, int level_count, const YunetDecodeParams& p, std::vector<Box>& out);

enum class YunetResize { Nearest, Linear };

/// YUYV (BT.601 limited range) frame -> planar B, G, R floats (0..255) of a square
/// `input` x `input` model input, letterboxed into the top-left corner, rest 0.
/// Linear: bilinear sampling with the same pixel-centre convention as OpenCV's
/// INTER_LINEAR (a 2:1 downscale averages 2x2 pixels, so fine detail does not alias);
/// Y, U and V are interpolated and then converted. Nearest: one source pixel per output
/// pixel. Returns the scale (model pixels per frame pixel).
float yunetPreprocess(const uint8_t* yuyv, uint32_t width, uint32_t height, int input, YunetResize mode, float* b,
                      float* g, float* r);

}  // namespace obscura
