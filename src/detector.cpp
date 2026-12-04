// ObscuraRT - on-device video anonymization with Vulkan compute
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only

#include "detector.h"

#include <algorithm>
#include <sstream>
#include <stdexcept>

namespace obscura {

namespace {

class FullFrameDetector : public Detector {
public:
    std::string name() const override { return "full-frame"; }
    void detect(const FrameInfo& f, std::vector<Box>& out) override {
        out.assign(1, Box{0, 0, int32_t(f.width), int32_t(f.height)});
    }
};

class NoneDetector : public Detector {
public:
    std::string name() const override { return "none"; }
    void detect(const FrameInfo&, std::vector<Box>& out) override { out.clear(); }
};

class PatternOracle : public Detector {
public:
    std::string name() const override { return "pattern-oracle"; }
    void detect(const FrameInfo& f, std::vector<Box>& out) override {
        if (!f.ground_truth) throw std::runtime_error("--detector pattern needs --input test");
        out = *f.ground_truth;
    }
};

class StaticDetector : public Detector {
public:
    explicit StaticDetector(std::vector<Box> boxes) : boxes_(std::move(boxes)) {}
    std::string name() const override { return "static(" + std::to_string(boxes_.size()) + ")"; }
    void detect(const FrameInfo&, std::vector<Box>& out) override { out = boxes_; }

private:
    std::vector<Box> boxes_;
};

}  // namespace

std::unique_ptr<Detector> makeDetector(const std::string& spec) {
    if (spec == "full") return std::make_unique<FullFrameDetector>();
    if (spec == "none") return std::make_unique<NoneDetector>();
    if (spec == "pattern") return std::make_unique<PatternOracle>();
    if (spec.rfind("static:", 0) == 0) {
        std::vector<Box> boxes;
        std::stringstream all(spec.substr(7));
        std::string item;
        while (std::getline(all, item, ';')) {
            if (item.empty()) continue;
            int x, y, w, h;
            char c1, c2, c3;
            std::stringstream ss(item);
            if (!(ss >> x >> c1 >> y >> c2 >> w >> c3 >> h) || c1 != ',' || c2 != ',' || c3 != ',' || w <= 0 || h <= 0)
                throw std::runtime_error("bad box '" + item + "' (expected x,y,w,h)");
            boxes.push_back(Box{x, y, x + w, y + h});
        }
        if (boxes.empty()) throw std::runtime_error("static: needs at least one box");
        return std::make_unique<StaticDetector>(std::move(boxes));
    }
    throw std::runtime_error("unknown --detector '" + spec + "' (use full, none, pattern or static:x,y,w,h)");
}

void padAndClip(std::vector<Box>& boxes, int32_t pad, uint32_t width, uint32_t height) {
    for (auto& b : boxes) {
        b.x0 = std::clamp(b.x0 - pad, 0, int32_t(width));
        b.y0 = std::clamp(b.y0 - pad, 0, int32_t(height));
        b.x1 = std::clamp(b.x1 + pad, 0, int32_t(width));
        b.y1 = std::clamp(b.y1 + pad, 0, int32_t(height));
    }
    boxes.erase(std::remove_if(boxes.begin(), boxes.end(), [](const Box& b) { return b.x0 >= b.x1 || b.y0 >= b.y1; }),
                boxes.end());
}

}  // namespace obscura
