// ObscuraRT - on-device video anonymization with Vulkan compute
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

#include "detector.h"
#include "mjpeg.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace obscura {

/// One captured frame in packed YUYV (4:2:2), `width * height * 2` bytes.
/// `data` stays valid until release() or the next next() call.
struct FrameRef {
    const uint8_t* data = nullptr;
    size_t size = 0;
    uint64_t capture_ns = 0;  // CLOCK_MONOTONIC; for V4L2 this is the driver's buffer timestamp
    uint64_t index = 0;
    double decode_ms = -1.0;  // CPU time to decode a compressed frame (MJPEG); -1 if not compressed
};

class FrameSource {
public:
    virtual ~FrameSource() = default;
    virtual bool next(FrameRef& out) = 0;  // false: end of stream / error
    virtual void release() {}              // hand the buffer back (V4L2)
    virtual std::string describe() const = 0;
    /// Boxes the source knows to be "sensitive" (synthetic sources only).
    virtual const std::vector<Box>* groundTruth() const { return nullptr; }
    /// True for cameras (they pace themselves); file and test sources run as fast as asked.
    virtual bool live() const { return false; }
    uint32_t width() const { return width_; }
    uint32_t height() const { return height_; }

protected:
    uint32_t width_ = 0, height_ = 0;
};

/// Synthetic YUYV pattern with moving rectangles ("subjects"). Their rectangles are
/// exposed as ground truth so region anonymization can be tested without a model.
class TestPatternSource : public FrameSource {
public:
    TestPatternSource(uint32_t w, uint32_t h, uint32_t subjects = 3);
    bool next(FrameRef& out) override;
    std::string describe() const override;
    const std::vector<Box>* groundTruth() const override { return &truth_; }

private:
    std::vector<uint8_t> buf_;
    std::vector<Box> truth_;
    uint32_t subjects_;
    uint64_t index_ = 0;
};

/// Raw YUYV file (frames back to back), loaded fully into memory so disk speed is not
/// part of the measurement. Loops when `loop` is set.
class FileSource : public FrameSource {
public:
    FileSource(const std::string& path, uint32_t w, uint32_t h, bool loop);
    bool next(FrameRef& out) override;
    std::string describe() const override;

private:
    std::string path_;
    std::vector<uint8_t> data_;
    size_t frames_ = 0;
    bool loop_;
    uint64_t index_ = 0;
};

/// Camera pixel format: auto picks YUYV when the camera offers the requested size
/// as YUYV, otherwise MJPEG if it offers the size as MJPEG (and the build has libturbojpeg).
enum class PixFmt { Auto, Yuyv, Mjpeg };

/// V4L2 capture with memory-mapped streaming buffers. YUYV frames are handed out in
/// place; MJPEG frames are decoded on the CPU (libjpeg-turbo) into a YUYV buffer.
class V4l2Source : public FrameSource {
public:
    V4l2Source(const std::string& device, uint32_t w, uint32_t h, uint32_t fps, PixFmt fmt = PixFmt::Auto);
    ~V4l2Source() override;
    bool next(FrameRef& out) override;
    void release() override;
    std::string describe() const override;
    bool live() const override { return true; }
    static void listFormats(const std::string& device);

private:
    struct MappedBuffer {
        void* ptr = nullptr;
        size_t length = 0;
    };
    std::string device_;
    std::string card_;
    int fd_ = -1;
    std::vector<MappedBuffer> buffers_;
    int dequeued_ = -1;
    uint32_t fps_num_ = 0, fps_den_ = 0;
    std::string ts_source_ = "not known until the first frame";  // start or end of exposure, as reported by the driver
    bool mjpeg_ = false;
    MjpegDecoder decoder_;
    std::vector<uint8_t> decoded_;  // YUYV frame decoded from MJPEG
    uint64_t corrupt_ = 0;          // MJPEG frames dropped because they did not decode
    uint64_t index_ = 0;
};

/// Parses "test", "file:PATH", "v4l2:/dev/videoN" (or a bare /dev/videoN).
std::unique_ptr<FrameSource> makeSource(const std::string& spec, uint32_t w, uint32_t h, uint32_t fps,
                                        bool loop, PixFmt pixfmt = PixFmt::Auto);

}  // namespace obscura
