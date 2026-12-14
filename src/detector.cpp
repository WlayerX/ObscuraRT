// ObscuraRT - on-device video anonymization with Vulkan compute
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only

#include "detector.h"

#include <algorithm>
#include <cmath>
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
    bool hidesNothing() const override { return true; }
};

class PatternOracle : public Detector {
public:
    std::string name() const override { return "pattern-oracle"; }
    void detect(const FrameInfo& f, std::vector<Box>& out) override {
        if (!f.ground_truth) throw std::runtime_error("--detector pattern needs --input test");
        out = *f.ground_truth;
    }
    void validate(uint32_t, uint32_t, bool has_ground_truth) const override {
        if (!has_ground_truth) throw std::runtime_error("--detector pattern needs --input test");
    }
};

class StaticDetector : public Detector {
public:
    explicit StaticDetector(std::vector<Box> boxes) : boxes_(std::move(boxes)) {}
    std::string name() const override { return "static(" + std::to_string(boxes_.size()) + ")"; }
    void detect(const FrameInfo&, std::vector<Box>& out) override { out = boxes_; }
    void validate(uint32_t w, uint32_t h, bool) const override {
        for (const Box& b : boxes_)
            if (b.x0 >= int32_t(w) || b.y0 >= int32_t(h) || b.x1 <= 0 || b.y1 <= 0)
                throw std::runtime_error("static box " + std::to_string(b.x0) + "," + std::to_string(b.y0) + "," +
                                         std::to_string(b.x1 - b.x0) + "," + std::to_string(b.y1 - b.y0) +
                                         " lies outside the " + std::to_string(w) + "x" + std::to_string(h) +
                                         " frame and would hide nothing");
    }

private:
    std::vector<Box> boxes_;
};

/// "a+b": the union of what each part hides, e.g. faces plus fixed privacy zones.
/// A part that throws fails the whole frame (and so hides it), like a single detector.
class CombinedDetector : public Detector {
public:
    explicit CombinedDetector(std::vector<std::unique_ptr<Detector>> parts) : parts_(std::move(parts)) {}
    std::string name() const override {
        std::string n;
        for (const auto& p : parts_) n += (n.empty() ? "" : "+") + p->name();
        return n;
    }
    void detect(const FrameInfo& frame, std::vector<Box>& out) override {
        out.clear();
        timings_ = {};
        std::vector<Box> part;
        for (auto& p : parts_) {
            part.clear();
            p->detect(frame, part);
            out.insert(out.end(), part.begin(), part.end());
            const DetectTimings t = p->lastTimings();
            auto add = [](double& sum, double v) {
                if (v >= 0) sum = (sum < 0 ? 0 : sum) + v;
            };
            add(timings_.pre_ms, t.pre_ms);
            add(timings_.infer_ms, t.infer_ms);
            add(timings_.post_ms, t.post_ms);
        }
    }
    DetectTimings lastTimings() const override { return timings_; }
    void validate(uint32_t w, uint32_t h, bool gt) const override {
        for (const auto& p : parts_) p->validate(w, h, gt);
    }

private:
    std::vector<std::unique_ptr<Detector>> parts_;
    DetectTimings timings_;
};

}  // namespace

std::unique_ptr<Detector> makeDetector(const std::string& spec) {
    if (spec.find('+') != std::string::npos) {
        std::vector<std::unique_ptr<Detector>> parts;
        size_t start = 0;
        while (true) {
            const size_t end = spec.find('+', start);
            const std::string item = spec.substr(start, end == std::string::npos ? std::string::npos : end - start);
            if (item.empty()) throw std::runtime_error("--detector '" + spec + "': empty part");
            auto d = makeDetector(item);
            if (d->hidesNothing()) throw std::runtime_error("--detector '" + spec + "': 'none' cannot be combined");
            parts.push_back(std::move(d));
            if (end == std::string::npos) break;
            start = end + 1;
        }
        return std::make_unique<CombinedDetector>(std::move(parts));
    }
    if (spec == "full") return std::make_unique<FullFrameDetector>();
    if (spec == "none") return std::make_unique<NoneDetector>();
    if (spec == "pattern") return std::make_unique<PatternOracle>();
    if (spec == "yunet") return makeYunetDetector("");
    if (spec.rfind("yunet:", 0) == 0) return makeYunetDetector(spec.substr(6));
    if (spec.rfind("static:", 0) == 0) {
        std::vector<Box> boxes;
        std::stringstream all(spec.substr(7));
        std::string item;
        while (std::getline(all, item, ';')) {
            if (item.empty()) continue;
            int x, y, w, h;
            char c1, c2, c3;
            std::stringstream ss(item);
            if (!(ss >> x >> c1 >> y >> c2 >> w >> c3 >> h) || c1 != ',' || c2 != ',' || c3 != ',' || w <= 0 ||
                h <= 0 || !(ss >> std::ws).eof())
                throw std::runtime_error("bad box '" + item + "' (expected x,y,w,h)");
            boxes.push_back(Box{x, y, x + w, y + h});
        }
        if (boxes.empty()) throw std::runtime_error("static: needs at least one box");
        return std::make_unique<StaticDetector>(std::move(boxes));
    }
    throw std::runtime_error("unknown --detector '" + spec + "' (use full, none, pattern, static:x,y,w,h or yunet, or join several with +)");
}

float iou(const Box& a, const Box& b) {
    const int64_t ix = std::max(0, std::min(a.x1, b.x1) - std::max(a.x0, b.x0));
    const int64_t iy = std::max(0, std::min(a.y1, b.y1) - std::max(a.y0, b.y0));
    const int64_t inter = ix * iy;
    const int64_t area_a = int64_t(a.x1 - a.x0) * (a.y1 - a.y0);
    const int64_t area_b = int64_t(b.x1 - b.x0) * (b.y1 - b.y0);
    const int64_t uni = area_a + area_b - inter;
    return uni > 0 ? float(double(inter) / double(uni)) : 0.0f;
}

Box BoxHold::predicted(const Held& h) const {
    const float k = float(h.missed);
    const float w = float(h.seen.x1 - h.seen.x0), hh = float(h.seen.y1 - h.seen.y0);
    // The face can be anywhere it could reach at its last measured speed, in either
    // direction (people stop and turn): the last box widened by |v| * k on each side,
    // then grown.
    const float dx = h.vx * k + 0.5f * grow_ * k * w;
    const float dy = h.vy * k + 0.5f * grow_ * k * hh;
    Box b = h.seen;
    b.x0 = int32_t(std::floor(float(h.seen.x0) - dx));
    b.y0 = int32_t(std::floor(float(h.seen.y0) - dy));
    b.x1 = int32_t(std::ceil(float(h.seen.x1) + dx));
    b.y1 = int32_t(std::ceil(float(h.seen.y1) + dy));
    return b;
}

void BoxHold::apply(std::vector<Box>& boxes) {
    if (hold_ == 0) return;
    const size_t detected = boxes.size();
    // Each detection takes the unmatched held box it overlaps most (IoU >= min_iou),
    // compared with where that box is predicted to be now.
    std::vector<bool> matched(held_.size(), false);
    std::vector<Held> next;
    next.reserve(held_.size() + detected);
    for (size_t d = 0; d < detected; ++d) {
        const Box& b = boxes[d];
        int best = -1;
        float best_iou = min_iou_;
        for (size_t i = 0; i < held_.size(); ++i) {
            if (matched[i]) continue;
            Held now = held_[i];
            ++now.missed;  // where it would be in this frame
            const float o = std::max(iou(b, held_[i].seen), iou(b, predicted(now)));
            if (o >= best_iou) {
                best_iou = o;
                best = int(i);
            }
        }
        Held fresh{b, 0, 0.f, 0.f, false};
        if (best >= 0) {
            const Held& h = held_[size_t(best)];
            matched[size_t(best)] = true;
            const float steps = float(h.missed + 1);
            const float w = float(b.x1 - b.x0), hh = float(b.y1 - b.y0);
            const float mx = 0.5f * float((b.x0 + b.x1) - (h.seen.x0 + h.seen.x1)) / steps;
            const float my = 0.5f * float((b.y0 + b.y1) - (h.seen.y0 + h.seen.y1)) / steps;
            // Speed per axis. A bounce or a stop between two detections measures as slow,
            // so an earlier, faster speed only decays (by a quarter per detection).
            fresh.vx = std::min(h.moving ? std::max(std::abs(mx), 0.75f * h.vx) : std::abs(mx), w);
            fresh.vy = std::min(h.moving ? std::max(std::abs(my), 0.75f * h.vy) : std::abs(my), hh);
            fresh.moving = true;
        }
        next.push_back(fresh);
    }
    for (size_t i = 0; i < held_.size(); ++i)
        if (!matched[i] && held_[i].missed + 1 <= hold_) {
            Held h = held_[i];
            ++h.missed;
            boxes.push_back(predicted(h));  // still hidden although not detected this frame
            next.push_back(h);
        }
    held_ = std::move(next);
}

bool detectOrHideAll(Detector& detector, const FrameInfo& frame, BoxHold& hold, std::vector<Box>& out,
                     std::string& error) {
    try {
        detector.detect(frame, out);
        hold.apply(out);
        return true;
    } catch (const std::exception& e) {
        error = e.what();
    } catch (...) {
        error = "unknown error";
    }
    out.assign(1, Box{0, 0, int32_t(frame.width), int32_t(frame.height)});
    return false;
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
