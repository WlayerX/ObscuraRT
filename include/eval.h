// ObscuraRT - detector evaluation on labelled images (privacy-oriented metrics).
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

#include "detector.h"

#include <array>
#include <cstdint>
#include <istream>
#include <string>
#include <vector>

namespace obscura {

/// One labelled image: path relative to the image root and its face boxes.
struct LabelledImage {
    std::string path;
    std::vector<Box> faces;  // [x0, x1) x [y0, y1); cls = 1 for faces marked invalid
};

/// Parses the WIDER FACE ground-truth format (wider_face_*_bbx_gt.txt): a file name line,
/// a count line, then one "x y w h blur expression illumination invalid occlusion pose"
/// line per face (a count of 0 is followed by one dummy line). Faces with invalid = 1 or
/// an empty box are kept with cls = 1 so callers can skip them. Throws on malformed input.
std::vector<LabelledImage> parseWiderGt(std::istream& in);

/// Fraction of `face`'s pixels that lie inside at least one of `hidden` (0..1).
double coverage(const Box& face, const std::vector<Box>& hidden);

/// Size buckets by face height in pixels: <16, 16-32, 32-64, 64-128, >=128.
constexpr int kSizeBuckets = 5;
int sizeBucket(const Box& face);
const char* sizeBucketName(int bucket);

/// Accumulated metrics. A face is "hidden" when at least `full_coverage` of it is covered
/// (the privacy question), and "detected" when some box overlaps it with IoU >= 0.5
/// (the usual detection metric).
struct EvalStats {
    double full_coverage = 0.95;
    struct Bucket {
        uint64_t faces = 0, hidden = 0, detected = 0;
        double coverage_sum = 0;
    };
    std::array<Bucket, kSizeBuckets> buckets{};
    uint64_t images = 0, boxes = 0;
    double image_area = 0, hidden_area = 0, hidden_outside_faces = 0;  // pixels

    /// Adds one image: `faces` (cls = 1 entries are ignored) and the boxes the detector
    /// would hide, already padded and clipped to the image.
    void add(uint32_t width, uint32_t height, const std::vector<Box>& faces, const std::vector<Box>& hidden);
    Bucket total() const;
};

}  // namespace obscura
