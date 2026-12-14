// ObscuraRT - on-device video anonymization with Vulkan compute
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

#include "detector.h"
#include "mjpeg.h"
#include "pixel_convert.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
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
    /// True if groundTruth() will be available for every frame (known before the first one).
    virtual bool hasGroundTruth() const { return groundTruth() != nullptr; }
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
    /// Raw frames back to back, YUYV (default), NV12 or YU12 without row padding; other
    /// layouts are converted to YUYV once, when the file is loaded.
    FileSource(const std::string& path, uint32_t w, uint32_t h, bool loop, RawLayout layout = RawLayout::Yuyv);
    bool next(FrameRef& out) override;
    std::string describe() const override;

private:
    std::string path_;
    std::vector<uint8_t> data_;
    size_t frames_ = 0;
    RawLayout layout_ = RawLayout::Yuyv;
    bool loop_;
    uint64_t index_ = 0;
};

/// Camera pixel format: auto picks YUYV when the camera offers the requested size
/// as YUYV, otherwise MJPEG if it offers the size as MJPEG (and the build has libturbojpeg).
enum class PixFmt { Auto, Yuyv, Mjpeg, Nv12, Yu12 };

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
    bool convert_ = false;          // raw frames are repacked (NV12 / YU12, or padded YUYV rows)
    RawLayout layout_ = RawLayout::Yuyv;
    uint32_t stride_ = 0;           // bytesperline of the (first) plane
    size_t need_ = 0;               // bytes a raw frame must hold
    MjpegDecoder decoder_;
    std::vector<uint8_t> decoded_;  // compact YUYV frame decoded from MJPEG or repacked
    uint64_t corrupt_ = 0;          // MJPEG frames dropped because they did not decode
    uint64_t index_ = 0;
};

/// Reopens a live source when it stops delivering frames (USB camera unplugged, driver
/// reset): retries `factory` with backoff for up to `max_wait_s` seconds, then gives up.
/// The new source must have the same frame size. Nothing is shown or sent while the
/// camera is gone. Frame indices stay continuous.
class ReconnectingSource : public FrameSource {
public:
    using Factory = std::function<std::unique_ptr<FrameSource>()>;
    ReconnectingSource(Factory factory, uint32_t max_wait_s, const std::atomic<bool>* stop = nullptr);
    bool next(FrameRef& out) override;
    void release() override;
    std::string describe() const override;
    const std::vector<Box>* groundTruth() const override { return inner_ ? inner_->groundTruth() : nullptr; }
    bool hasGroundTruth() const override { return has_truth_; }
    bool live() const override { return true; }
    uint64_t reconnects() const { return reconnects_; }
    /// Called (on the capture thread, if any) with "input_lost", "input_reconnected" or
    /// "input_gave_up" and a detail text. Set it before the first next().
    void setEventHandler(std::function<void(const std::string&, const std::string&)> h) { on_event_ = std::move(h); }

private:
    std::function<void(const std::string&, const std::string&)> on_event_;
    Factory factory_;
    std::unique_ptr<FrameSource> inner_;
    uint32_t max_wait_s_;
    const std::atomic<bool>* stop_;
    bool has_truth_ = false;
    uint64_t reconnects_ = 0, index_ = 0;
    std::string last_describe_;
};

/// Runs another source on its own thread, so capture (and MJPEG decode) of the next
/// frame overlaps detection and GPU work of the current one. Frames are copied into a
/// small pool. With `drop_old` (cameras) a slow consumer gets the newest frames and the
/// oldest queued one is dropped; without it (files, test pattern) the producer waits,
/// so every frame is processed. capture_ns is kept, so queueing time stays visible in
/// capture -> submit.
class ThreadedSource : public FrameSource {
public:
    ThreadedSource(std::unique_ptr<FrameSource> inner, bool drop_old, size_t queue_depth = 2);
    ~ThreadedSource() override;
    bool next(FrameRef& out) override;
    std::string describe() const override;
    const std::vector<Box>* groundTruth() const override;
    bool hasGroundTruth() const override { return has_truth_; }
    bool live() const override { return live_; }
    uint64_t dropped() const;

private:
    struct Slot {
        std::vector<uint8_t> data;
        std::vector<Box> truth;
        FrameRef ref;
    };
    void producer();

    std::unique_ptr<FrameSource> inner_;
    bool drop_old_, live_, has_truth_;
    std::vector<Slot> slots_;
    std::vector<size_t> free_;
    std::vector<size_t> ready_;  // FIFO, oldest first
    int held_ = -1;              // slot the consumer is reading
    bool eof_ = false, stop_ = false;
    uint64_t dropped_ = 0;
    std::exception_ptr error_;
    std::string describe_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::thread thread_;
};

/// Parses "test", "file:PATH", "v4l2:/dev/videoN" (or a bare /dev/videoN).
std::unique_ptr<FrameSource> makeSource(const std::string& spec, uint32_t w, uint32_t h, uint32_t fps,
                                        bool loop, PixFmt pixfmt = PixFmt::Auto);

}  // namespace obscura
