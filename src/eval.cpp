// ObscuraRT - detector evaluation on labelled images (privacy-oriented metrics).
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only

#include "eval.h"

#include <algorithm>
#include <sstream>
#include <stdexcept>

namespace obscura {

std::vector<LabelledImage> parseWiderGt(std::istream& in) {
    std::vector<LabelledImage> out;
    std::string line;
    size_t line_no = 0;
    auto next = [&](const char* what) {
        while (std::getline(in, line)) {
            ++line_no;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (!line.empty()) return;
        }
        throw std::runtime_error(std::string("WIDER ground truth: unexpected end of file, expected ") + what);
    };
    for (;;) {
        // file name, or end of file
        bool have = false;
        while (std::getline(in, line)) {
            ++line_no;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (!line.empty()) {
                have = true;
                break;
            }
        }
        if (!have) break;
        LabelledImage img;
        img.path = line;
        next("a face count");
        long count = -1;
        {
            std::istringstream ss(line);
            if (!(ss >> count) || count < 0 || count > 100000)
                throw std::runtime_error("WIDER ground truth line " + std::to_string(line_no) + ": bad face count");
        }
        const long rows = count == 0 ? 1 : count;  // zero faces: one dummy row follows
        for (long i = 0; i < rows; ++i) {
            next("a face line");
            std::istringstream ss(line);
            long x, y, w, h;
            int attr[6] = {0, 0, 0, 0, 0, 0};
            if (!(ss >> x >> y >> w >> h))
                throw std::runtime_error("WIDER ground truth line " + std::to_string(line_no) + ": bad face box");
            for (int& a : attr) ss >> a;  // blur expression illumination invalid occlusion pose (optional)
            if (count == 0) continue;
            Box b{int32_t(x), int32_t(y), int32_t(x + w), int32_t(y + h), 1.0f, 0};
            if (attr[3] == 1 || w <= 0 || h <= 0) b.cls = 1;
            img.faces.push_back(b);
        }
        out.push_back(std::move(img));
    }
    return out;
}

double coverage(const Box& face, const std::vector<Box>& hidden) {
    const int64_t fw = int64_t(face.x1) - face.x0, fh = int64_t(face.y1) - face.y0;
    if (fw <= 0 || fh <= 0) return 0.0;
    // Exact union area inside the face: sweep the distinct x intervals, merge y intervals.
    std::vector<int32_t> xs{face.x0, face.x1};
    std::vector<Box> clipped;
    for (const Box& b : hidden) {
        Box c{std::max(b.x0, face.x0), std::max(b.y0, face.y0), std::min(b.x1, face.x1), std::min(b.y1, face.y1)};
        if (c.x0 >= c.x1 || c.y0 >= c.y1) continue;
        clipped.push_back(c);
        xs.push_back(c.x0);
        xs.push_back(c.x1);
    }
    std::sort(xs.begin(), xs.end());
    xs.erase(std::unique(xs.begin(), xs.end()), xs.end());
    int64_t covered = 0;
    std::vector<std::pair<int32_t, int32_t>> ys;
    for (size_t i = 0; i + 1 < xs.size(); ++i) {
        const int32_t a = xs[i], b = xs[i + 1];
        ys.clear();
        for (const Box& c : clipped)
            if (c.x0 <= a && c.x1 >= b) ys.push_back({c.y0, c.y1});
        std::sort(ys.begin(), ys.end());
        int64_t len = 0;
        int32_t cur0 = 0, cur1 = 0;
        bool open = false;
        for (auto [y0, y1] : ys) {
            if (!open || y0 > cur1) {
                if (open) len += cur1 - cur0;
                cur0 = y0;
                cur1 = y1;
                open = true;
            } else {
                cur1 = std::max(cur1, y1);
            }
        }
        if (open) len += cur1 - cur0;
        covered += len * (b - a);
    }
    return double(covered) / double(fw * fh);
}

int sizeBucket(const Box& face) {
    const int h = face.y1 - face.y0;
    return h < 16 ? 0 : h < 32 ? 1 : h < 64 ? 2 : h < 128 ? 3 : 4;
}

const char* sizeBucketName(int bucket) {
    static const char* names[kSizeBuckets] = {"< 16 px", "16-31 px", "32-63 px", "64-127 px", ">= 128 px"};
    return bucket >= 0 && bucket < kSizeBuckets ? names[bucket] : "?";
}

void EvalStats::add(uint32_t width, uint32_t height, const std::vector<Box>& faces, const std::vector<Box>& hidden) {
    ++images;
    boxes += hidden.size();
    const Box frame{0, 0, int32_t(width), int32_t(height)};
    image_area += double(width) * height;
    const double hidden_px = coverage(frame, hidden) * double(width) * height;
    hidden_area += hidden_px;

    std::vector<Box> valid;
    for (const Box& f : faces) {
        if (f.cls == 1) continue;
        const Box fc{std::max(f.x0, 0), std::max(f.y0, 0), std::min(f.x1, int32_t(width)), std::min(f.y1, int32_t(height))};
        if (fc.x0 >= fc.x1 || fc.y0 >= fc.y1) continue;
        valid.push_back(fc);
        Bucket& b = buckets[size_t(sizeBucket(fc))];
        ++b.faces;
        const double c = coverage(fc, hidden);
        b.coverage_sum += c;
        b.hidden += c >= full_coverage;
        bool det = false;
        for (const Box& h : hidden) det = det || iou(fc, h) >= 0.5f;
        b.detected += det;
    }
    // Hidden pixels that are not on any labelled face (over-hiding): |H \ F| = |H| - |H ∩ F|.
    std::vector<Box> both;  // H ∩ F as boxes (pairwise intersections cover it exactly)
    for (const Box& h : hidden)
        for (const Box& f : valid) {
            Box c{std::max(h.x0, f.x0), std::max(h.y0, f.y0), std::min(h.x1, f.x1), std::min(h.y1, f.y1)};
            if (c.x0 < c.x1 && c.y0 < c.y1) both.push_back(c);
        }
    const double both_px = coverage(frame, both) * double(width) * height;
    hidden_outside_faces += hidden_px - both_px;
}

EvalStats::Bucket EvalStats::total() const {
    Bucket t;
    for (const Bucket& b : buckets) {
        t.faces += b.faces;
        t.hidden += b.hidden;
        t.detected += b.detected;
        t.coverage_sum += b.coverage_sum;
    }
    return t;
}

}  // namespace obscura
