// ObscuraRT - on-device video anonymization with Vulkan compute
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace obscura {

/// Axis-aligned pixel rectangle [x0, x1) x [y0, y1).
struct Box {
    int32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    float score = 1.0f;
    int32_t cls = 0;
};

struct FrameInfo {
    uint64_t index = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    const std::vector<Box>* ground_truth = nullptr;  // only synthetic sources provide this
};

/// Pluggable region source. A real ML backend (ncnn Vulkan: YuNet / YOLO26n)
/// will implement this same interface; it is not in the repo yet.
class Detector {
public:
    virtual ~Detector() = default;
    virtual std::string name() const = 0;
    virtual void detect(const FrameInfo& frame, std::vector<Box>& out) = 0;
};

/// Builds a detector from a CLI spec:
///   full                     the whole frame (privacy-safe default when no model is available)
///   none                     nothing is anonymized
///   pattern                  boxes reported by the synthetic test-pattern source (an oracle,
///                            used to exercise region anonymization; not a detector)
///   static:x,y,w,h[;x,y,w,h] fixed rectangles in pixels
std::unique_ptr<Detector> makeDetector(const std::string& spec);

/// Keeps a box alive for `hold` frames after the detector stops reporting it, so a
/// single missed detection does not uncover a face for one frame. A new box is matched
/// to a held one when their IoU is at least `min_iou`; the held box is then replaced.
/// Privacy-first trade-off: a held box may cover a spot the person has just left.
class BoxHold {
public:
    explicit BoxHold(uint32_t hold = 0, float min_iou = 0.3f) : hold_(hold), min_iou_(min_iou) {}
    void apply(std::vector<Box>& boxes);
    uint32_t hold() const { return hold_; }

private:
    struct Held {
        Box box;
        uint32_t missed = 0;
    };
    uint32_t hold_;
    float min_iou_;
    std::vector<Held> held_;
};

float iou(const Box& a, const Box& b);

/// Grows each box by `pad` pixels and clips it to the frame; drops empty boxes.
void padAndClip(std::vector<Box>& boxes, int32_t pad, uint32_t width, uint32_t height);

}  // namespace obscura
