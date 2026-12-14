// ObscuraRT - on-device video anonymization with Vulkan compute
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only

#include "frame_source.h"
#include "vulkan_context.h"  // monotonicNs

#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace obscura {

// ---------------------------------------------------------------- test pattern

TestPatternSource::TestPatternSource(uint32_t w, uint32_t h, uint32_t subjects) : subjects_(subjects) {
    width_ = w;
    height_ = h;
    buf_.resize(size_t(w) * h * 2);
}

std::string TestPatternSource::describe() const {
    std::ostringstream s;
    s << "test pattern " << width_ << "x" << height_ << " (" << subjects_ << " moving subjects)";
    return s.str();
}

bool TestPatternSource::next(FrameRef& out) {
    const uint64_t t = index_;
    const uint32_t w = width_, h = height_;

    // Subjects: rectangles that bounce around the frame.
    truth_.clear();
    // Even x and width: YUYV writes pixel pairs, so the subject never spills outside its box.
    const int32_t sw = int32_t(std::max<uint32_t>(32, w / 7)) & ~1, sh = int32_t(std::max<uint32_t>(40, h / 4));
    for (uint32_t i = 0; i < subjects_; ++i) {
        auto bounce = [](double pos, double range) {
            double m = std::fmod(pos, 2.0 * range);
            return m < range ? m : 2.0 * range - m;
        };
        double rx = std::max(1, int32_t(w) - sw), ry = std::max(1, int32_t(h) - sh);
        int32_t x = int32_t(bounce(37.0 * i + (3.0 + i) * t, rx)) & ~1;
        int32_t y = int32_t(bounce(53.0 * i + (2.0 + 0.5 * i) * t, ry));
        truth_.push_back(Box{x, y, x + sw, y + sh, 1.0f, 0});
    }

    // Background: scrolling diagonal gradient with soft colour.
    uint8_t* p = buf_.data();
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t u = uint8_t(96 + (y * 64) / h);
        const uint8_t v = uint8_t(160 - (y * 64) / h);
        for (uint32_t x = 0; x < w; x += 2) {
            uint8_t y0 = uint8_t(16 + ((x + y + t * 4) % 220));
            uint8_t y1 = uint8_t(16 + ((x + 1 + y + t * 4) % 220));
            p[0] = y0; p[1] = u; p[2] = y1; p[3] = v;
            p += 4;
        }
    }
    // Subjects: high-contrast checkerboard, so pixelation is easy to see and to test.
    for (uint32_t i = 0; i < truth_.size(); ++i) {
        const Box& b = truth_[i];
        const uint8_t u = uint8_t(60 + 50 * i), v = uint8_t(200 - 40 * i);
        for (int32_t y = b.y0; y < b.y1; ++y) {
            uint8_t* row = buf_.data() + (size_t(y) * w) * 2;
            for (int32_t x = b.x0 & ~1; x < b.x1; x += 2) {
                bool on = (((x / 6) + (y / 6)) & 1) != 0;
                uint8_t yy = on ? 225 : 30;
                uint8_t* q = row + size_t(x) * 2;
                q[0] = yy; q[1] = u; q[2] = yy; q[3] = v;
            }
        }
    }

    out.data = buf_.data();
    out.size = buf_.size();
    out.capture_ns = monotonicNs();
    out.index = index_++;
    return true;
}

// ---------------------------------------------------------------- raw file

FileSource::FileSource(const std::string& path, uint32_t w, uint32_t h, bool loop, RawLayout layout)
    : path_(path), layout_(layout), loop_(loop) {
    width_ = w;
    height_ = h;
    if (layout != RawLayout::Yuyv && (h & 1u)) throw std::runtime_error("4:2:0 input needs an even height");
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    const size_t bytes = size_t(f.tellg());
    const uint32_t stride = layout == RawLayout::Yuyv ? w * 2 : w;
    const size_t in_frame = rawFrameBytes(layout, w, h, stride), frame = size_t(w) * h * 2;
    const char* name = layout == RawLayout::Nv12 ? "NV12" : layout == RawLayout::Yu12 ? "YU12" : "YUYV";
    frames_ = bytes / in_frame;
    if (frames_ == 0)
        throw std::runtime_error(path + " is smaller than one " + std::to_string(w) + "x" + std::to_string(h) + " " +
                                 name + " frame (check --res and --pixfmt)");
    if (bytes % in_frame)
        std::cerr << "[input] warning: " << path << " size is not a multiple of the frame size; trailing bytes ignored\n";
    data_.resize(frames_ * frame);
    f.seekg(0);
    if (layout == RawLayout::Yuyv) {
        f.read(reinterpret_cast<char*>(data_.data()), std::streamsize(data_.size()));
    } else {
        std::vector<uint8_t> raw(in_frame);
        for (size_t i = 0; i < frames_; ++i) {
            f.read(reinterpret_cast<char*>(raw.data()), std::streamsize(raw.size()));
            rawToYuyv(layout, raw.data(), w, h, stride, data_.data() + i * frame);
        }
    }
    if (!f) throw std::runtime_error("reading " + path + " failed");
}

std::string FileSource::describe() const {
    std::ostringstream s;
    s << "raw " << (layout_ == RawLayout::Nv12 ? "NV12" : layout_ == RawLayout::Yu12 ? "YU12" : "YUYV") << " file "
      << path_ << " (" << frames_ << " frames, " << width_ << "x" << height_
      << (loop_ ? ", looping" : "") << ")";
    return s.str();
}

bool FileSource::next(FrameRef& out) {
    if (!loop_ && index_ >= frames_) return false;
    const size_t frame = size_t(width_) * height_ * 2;
    out.data = data_.data() + (index_ % frames_) * frame;
    out.size = frame;
    out.capture_ns = monotonicNs();  // replay: "capture" = when the frame is handed out
    out.index = index_++;
    return true;
}

// ---------------------------------------------------------------- V4L2

static int xioctl(int fd, unsigned long req, void* arg) {
    int r;
    do r = ioctl(fd, req, arg);
    while (r == -1 && errno == EINTR);
    return r;
}

static bool offersSize(int fd, uint32_t pixfmt, uint32_t w, uint32_t h) {
    v4l2_frmsizeenum fs{};
    fs.pixel_format = pixfmt;
    for (fs.index = 0; xioctl(fd, VIDIOC_ENUM_FRAMESIZES, &fs) == 0; ++fs.index) {
        if (fs.type == V4L2_FRMSIZE_TYPE_DISCRETE) {
            if (fs.discrete.width == w && fs.discrete.height == h) return true;
        } else {  // stepwise / continuous
            return w >= fs.stepwise.min_width && w <= fs.stepwise.max_width && h >= fs.stepwise.min_height &&
                   h <= fs.stepwise.max_height;
        }
    }
    return false;
}

V4l2Source::V4l2Source(const std::string& device, uint32_t w, uint32_t h, uint32_t fps, PixFmt want)
    : device_(device) {
    fd_ = open(device.c_str(), O_RDWR | O_NONBLOCK);
    if (fd_ < 0) throw std::runtime_error("cannot open " + device + ": " + std::strerror(errno));

    v4l2_capability cap{};
    if (xioctl(fd_, VIDIOC_QUERYCAP, &cap) < 0) throw std::runtime_error(device + ": VIDIOC_QUERYCAP failed");
    card_ = reinterpret_cast<const char*>(cap.card);
    const uint32_t caps = (cap.capabilities & V4L2_CAP_DEVICE_CAPS) ? cap.device_caps : cap.capabilities;
    if (!(caps & V4L2_CAP_VIDEO_CAPTURE)) throw std::runtime_error(device + " is not a video capture device");
    if (!(caps & V4L2_CAP_STREAMING)) throw std::runtime_error(device + " does not support streaming I/O");

    if (want == PixFmt::Mjpeg && !mjpegSupported())
        throw std::runtime_error("MJPEG requested but this build has no libturbojpeg (install libturbojpeg0-dev)");
    // Auto: YUYV (zero copy), else MJPEG, else the 4:2:0 formats (repacked on the CPU).
    if (want == PixFmt::Auto) {
        want = PixFmt::Yuyv;
        if (!offersSize(fd_, V4L2_PIX_FMT_YUYV, w, h)) {
            if (mjpegSupported() && offersSize(fd_, V4L2_PIX_FMT_MJPEG, w, h)) want = PixFmt::Mjpeg;
            else if (offersSize(fd_, V4L2_PIX_FMT_NV12, w, h)) want = PixFmt::Nv12;
            else if (offersSize(fd_, V4L2_PIX_FMT_YUV420, w, h)) want = PixFmt::Yu12;
        }
    }
    mjpeg_ = want == PixFmt::Mjpeg;
    layout_ = want == PixFmt::Nv12 ? RawLayout::Nv12 : want == PixFmt::Yu12 ? RawLayout::Yu12 : RawLayout::Yuyv;
    const uint32_t pixfmt = mjpeg_                       ? V4L2_PIX_FMT_MJPEG
                            : layout_ == RawLayout::Nv12 ? V4L2_PIX_FMT_NV12
                            : layout_ == RawLayout::Yu12 ? V4L2_PIX_FMT_YUV420
                                                         : V4L2_PIX_FMT_YUYV;
    const char* fmt_name = mjpeg_ ? "MJPEG" : layout_ == RawLayout::Nv12 ? "NV12" : layout_ == RawLayout::Yu12 ? "YU12" : "YUYV";

    v4l2_format fmt{};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width = w;
    fmt.fmt.pix.height = h;
    fmt.fmt.pix.pixelformat = pixfmt;
    fmt.fmt.pix.field = V4L2_FIELD_NONE;
    if (xioctl(fd_, VIDIOC_S_FMT, &fmt) < 0) throw std::runtime_error(device + ": VIDIOC_S_FMT failed");
    if (fmt.fmt.pix.pixelformat != pixfmt) throw std::runtime_error(device + " cannot deliver " + fmt_name);
    if (fmt.fmt.pix.width & 1u) throw std::runtime_error(device + ": odd frame width is not supported");
    if (layout_ != RawLayout::Yuyv && (fmt.fmt.pix.height & 1u))
        throw std::runtime_error(device + ": odd frame height is not supported for 4:2:0 formats");
    width_ = fmt.fmt.pix.width;
    height_ = fmt.fmt.pix.height;
    if (!mjpeg_) {
        const uint32_t min_stride = layout_ == RawLayout::Yuyv ? width_ * 2 : width_;
        stride_ = fmt.fmt.pix.bytesperline ? fmt.fmt.pix.bytesperline : min_stride;
        if (stride_ < min_stride) throw std::runtime_error(device + ": bytesperline smaller than a row");
        need_ = rawFrameBytes(layout_, width_, height_, stride_);
        // YUYV without row padding goes to the GPU straight from the camera buffer.
        convert_ = layout_ != RawLayout::Yuyv || stride_ != min_stride;
    }
    if (mjpeg_ || convert_) decoded_.resize(size_t(width_) * height_ * 2);
    if (width_ != w || height_ != h)
        std::cerr << "[input] camera chose " << width_ << "x" << height_ << " instead of " << w << "x" << h << "\n";

    if (fps > 0) {
        v4l2_streamparm parm{};
        parm.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        parm.parm.capture.timeperframe = {1, fps};
        xioctl(fd_, VIDIOC_S_PARM, &parm);  // best effort
    }
    v4l2_streamparm parm{};
    parm.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd_, VIDIOC_G_PARM, &parm) == 0) {
        fps_num_ = parm.parm.capture.timeperframe.denominator;
        fps_den_ = parm.parm.capture.timeperframe.numerator;
    }

    v4l2_requestbuffers req{};
    req.count = 4;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd_, VIDIOC_REQBUFS, &req) < 0 || req.count < 2)
        throw std::runtime_error(device + ": cannot allocate mmap buffers");

    buffers_.resize(req.count);
    for (uint32_t i = 0; i < req.count; ++i) {
        v4l2_buffer b{};
        b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        b.memory = V4L2_MEMORY_MMAP;
        b.index = i;
        if (xioctl(fd_, VIDIOC_QUERYBUF, &b) < 0) throw std::runtime_error("VIDIOC_QUERYBUF failed");
        buffers_[i].length = b.length;
        buffers_[i].ptr = mmap(nullptr, b.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, b.m.offset);
        if (buffers_[i].ptr == MAP_FAILED) throw std::runtime_error("mmap of V4L2 buffer failed");
        if (xioctl(fd_, VIDIOC_QBUF, &b) < 0) throw std::runtime_error("VIDIOC_QBUF failed");
    }
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd_, VIDIOC_STREAMON, &type) < 0) throw std::runtime_error(device + ": VIDIOC_STREAMON failed");
}

V4l2Source::~V4l2Source() {
    if (fd_ >= 0) {
        v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        xioctl(fd_, VIDIOC_STREAMOFF, &type);
    }
    for (auto& b : buffers_)
        if (b.ptr && b.ptr != MAP_FAILED) munmap(b.ptr, b.length);
    if (fd_ >= 0) close(fd_);
}

std::string V4l2Source::describe() const {
    std::ostringstream s;
    s << "V4L2 " << device_ << " (" << card_ << ") " << width_ << "x" << height_
      << (mjpeg_                       ? " MJPEG (decoded on CPU, libjpeg-turbo)"
          : layout_ == RawLayout::Nv12 ? " NV12 (repacked to YUYV on CPU)"
          : layout_ == RawLayout::Yu12 ? " YU12 (repacked to YUYV on CPU)"
          : convert_                   ? " YUYV (padded rows, repacked on CPU)"
                                       : " YUYV");
    if (fps_den_) s << " @ " << double(fps_num_) / fps_den_ << " fps";
    s << ", " << buffers_.size() << " mmap buffers, timestamp " << ts_source_;
    return s.str();
}

bool V4l2Source::next(FrameRef& out) {
    release();
    for (;;) {
        pollfd pfd{fd_, POLLIN, 0};
        int r = poll(&pfd, 1, 3000);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            std::cerr << "[input] " << device_ << ": no frame within 3 s\n";
            return false;
        }
        v4l2_buffer b{};
        b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        b.memory = V4L2_MEMORY_MMAP;
        if (xioctl(fd_, VIDIOC_DQBUF, &b) < 0) {
            if (errno == EAGAIN) continue;
            std::cerr << "[input] VIDIOC_DQBUF: " << std::strerror(errno) << "\n";
            return false;
        }
        const size_t need = mjpeg_ ? 2 : need_;
        if (b.flags & V4L2_BUF_FLAG_ERROR || b.bytesused < need) {
            xioctl(fd_, VIDIOC_QBUF, &b);  // drop corrupted/short frame
            continue;
        }
        // Read timestamp and flags now: VIDIOC_QBUF below (MJPEG path) rewrites `b`.
        const bool mono = (b.flags & V4L2_BUF_FLAG_TIMESTAMP_MASK) == V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC;
        const uint32_t ts_src = b.flags & V4L2_BUF_FLAG_TSTAMP_SRC_MASK;
        const uint64_t capture_ns = mono ? uint64_t(b.timestamp.tv_sec) * 1000000000ull +
                                               uint64_t(b.timestamp.tv_usec) * 1000ull
                                         : monotonicNs();
        double decode_ms = -1.0;
        if (mjpeg_) {
            const uint64_t t0 = monotonicNs();
            const bool ok = decoder_.decode(static_cast<const uint8_t*>(buffers_[b.index].ptr), b.bytesused, width_,
                                            height_, decoded_.data());
            decode_ms = double(monotonicNs() - t0) * 1e-6;
            xioctl(fd_, VIDIOC_QBUF, &b);  // decoded into our own buffer: hand the camera buffer back now
            if (!ok) {
                if (corrupt_++ < 3) std::cerr << "[input] dropped MJPEG frame: " << decoder_.error() << "\n";
                continue;
            }
        } else if (convert_) {
            const uint64_t t0 = monotonicNs();
            rawToYuyv(layout_, static_cast<const uint8_t*>(buffers_[b.index].ptr), width_, height_, stride_,
                      decoded_.data());
            decode_ms = double(monotonicNs() - t0) * 1e-6;
            xioctl(fd_, VIDIOC_QBUF, &b);
        } else {
            dequeued_ = int(b.index);
        }
        if (index_ == 0) {
            if (!mono) std::cerr << "[input] warning: driver timestamps are not CLOCK_MONOTONIC; using dequeue time\n";
            ts_source_ = !mono ? "dequeue time"
                         : ts_src == V4L2_BUF_FLAG_TSTAMP_SRC_SOE ? "start of exposure (driver)"
                                                                  : "end of frame (driver)";
        }
        out.capture_ns = capture_ns;
        out.data = (mjpeg_ || convert_) ? decoded_.data() : static_cast<const uint8_t*>(buffers_[b.index].ptr);
        out.size = size_t(width_) * height_ * 2;
        out.decode_ms = decode_ms;
        out.index = index_++;
        return true;
    }
}

void V4l2Source::release() {
    if (dequeued_ < 0) return;
    v4l2_buffer b{};
    b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    b.memory = V4L2_MEMORY_MMAP;
    b.index = uint32_t(dequeued_);
    xioctl(fd_, VIDIOC_QBUF, &b);
    dequeued_ = -1;
}

void V4l2Source::listFormats(const std::string& device) {
    int fd = open(device.c_str(), O_RDWR);
    if (fd < 0) throw std::runtime_error("cannot open " + device + ": " + std::strerror(errno));
    v4l2_fmtdesc fd_desc{};
    fd_desc.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    for (fd_desc.index = 0; xioctl(fd, VIDIOC_ENUM_FMT, &fd_desc) == 0; ++fd_desc.index) {
        const uint32_t f = fd_desc.pixelformat;
        std::printf("%c%c%c%c  %s%s\n", f & 0xff, (f >> 8) & 0xff, (f >> 16) & 0xff, (f >> 24) & 0xff,
                    reinterpret_cast<const char*>(fd_desc.description),
                    f == V4L2_PIX_FMT_YUYV                                   ? "  (supported)"
                    : f == V4L2_PIX_FMT_NV12 || f == V4L2_PIX_FMT_YUV420 ? "  (supported, repacked on the CPU)"
                    : f == V4L2_PIX_FMT_MJPEG ? (mjpegSupported() ? "  (supported, decoded on the CPU)"
                                                                  : "  (needs a build with libturbojpeg)")
                                              : "");
        v4l2_frmsizeenum fs{};
        fs.pixel_format = f;
        for (fs.index = 0; xioctl(fd, VIDIOC_ENUM_FRAMESIZES, &fs) == 0; ++fs.index) {
            if (fs.type != V4L2_FRMSIZE_TYPE_DISCRETE) {
                std::printf("    stepwise sizes\n");
                break;
            }
            std::printf("    %ux%u:", fs.discrete.width, fs.discrete.height);
            v4l2_frmivalenum fi{};
            fi.pixel_format = f;
            fi.width = fs.discrete.width;
            fi.height = fs.discrete.height;
            for (fi.index = 0; xioctl(fd, VIDIOC_ENUM_FRAMEINTERVALS, &fi) == 0; ++fi.index)
                if (fi.type == V4L2_FRMIVAL_TYPE_DISCRETE)
                    std::printf(" %.4g", double(fi.discrete.denominator) / fi.discrete.numerator);
            std::printf(" fps\n");
        }
    }
    close(fd);
}

// ---------------------------------------------------------------- reconnect

ReconnectingSource::ReconnectingSource(Factory factory, uint32_t max_wait_s, const std::atomic<bool>* stop)
    : factory_(std::move(factory)), max_wait_s_(max_wait_s), stop_(stop) {
    inner_ = factory_();  // the first open must succeed: a wrong device is a configuration error
    width_ = inner_->width();
    height_ = inner_->height();
    has_truth_ = inner_->hasGroundTruth();
    last_describe_ = inner_->describe();
}

void ReconnectingSource::release() {
    if (inner_) inner_->release();
}

std::string ReconnectingSource::describe() const {
    std::string s = inner_ ? inner_->describe() : last_describe_ + " (disconnected)";
    if (max_wait_s_) s += ", reconnect within " + std::to_string(max_wait_s_) + " s";
    if (reconnects_) s += ", reconnected " + std::to_string(reconnects_) + "x";
    return s;
}

bool ReconnectingSource::next(FrameRef& out) {
    auto stopping = [&] { return stop_ && stop_->load(); };
    for (;;) {
        if (inner_ && inner_->next(out)) {
            out.index = index_++;
            return true;
        }
        if (stopping() || max_wait_s_ == 0) return false;
        if (inner_) {
            last_describe_ = inner_->describe();
            inner_.reset();  // closes the device
            std::cerr << "[input] source lost; trying to reopen for up to " << max_wait_s_ << " s\n";
            if (on_event_) on_event_("input_lost", last_describe_);
        }
        const uint64_t deadline = monotonicNs() + uint64_t(max_wait_s_) * 1000000000ull;
        uint64_t backoff_ms = 250;
        std::string last_error;
        while (!inner_ && !stopping() && monotonicNs() < deadline) {
            try {
                auto s = factory_();
                if (s->width() != width_ || s->height() != height_)
                    throw std::runtime_error("reopened at " + std::to_string(s->width()) + "x" +
                                             std::to_string(s->height()) + ", expected " + std::to_string(width_) +
                                             "x" + std::to_string(height_));
                inner_ = std::move(s);
                ++reconnects_;
                std::cerr << "[input] reconnected (" << reconnects_ << ")\n";
                if (on_event_) on_event_("input_reconnected", inner_->describe());
            } catch (const std::exception& e) {
                last_error = e.what();
                for (uint64_t waited = 0; waited < backoff_ms && !stopping(); waited += 50) usleep(50000);
                backoff_ms = std::min<uint64_t>(backoff_ms * 2, 4000);
            }
        }
        if (!inner_) {
            if (!stopping()) {
                std::cerr << "[input] gave up after " << max_wait_s_ << " s"
                          << (last_error.empty() ? "" : ": " + last_error) << "\n";
                if (on_event_) on_event_("input_gave_up", last_error);
            }
            return false;
        }
    }
}

// ---------------------------------------------------------------- capture thread

ThreadedSource::ThreadedSource(std::unique_ptr<FrameSource> inner, bool drop_old, size_t queue_depth)
    : inner_(std::move(inner)), drop_old_(drop_old) {
    width_ = inner_->width();
    height_ = inner_->height();
    live_ = inner_->live();
    has_truth_ = inner_->hasGroundTruth();
    describe_ = inner_->describe();
    slots_.resize(std::max<size_t>(queue_depth, 1) + 1);  // + the one the consumer holds
    for (size_t i = 0; i < slots_.size(); ++i) {
        slots_[i].data.resize(size_t(width_) * height_ * 2);
        free_.push_back(i);
    }
    thread_ = std::thread([this] { producer(); });
}

ThreadedSource::~ThreadedSource() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
}

void ThreadedSource::producer() {
    try {
        for (;;) {
            size_t slot;
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait(lock, [&] { return stop_ || !free_.empty() || (drop_old_ && !ready_.empty()); });
                if (stop_) return;
                if (!free_.empty()) {
                    slot = free_.back();
                    free_.pop_back();
                } else {  // camera: overwrite the oldest queued frame, keep the newest
                    slot = ready_.front();
                    ready_.erase(ready_.begin());
                    ++dropped_;
                }
            }
            FrameRef f;
            const bool ok = inner_->next(f);  // blocks on the device; no lock held
            if (ok) {
                Slot& s = slots_[slot];
                std::memcpy(s.data.data(), f.data, s.data.size());
                if (const auto* t = inner_->groundTruth()) s.truth = *t;
                s.ref = f;
                s.ref.data = s.data.data();
                s.ref.size = s.data.size();
                inner_->release();
            }
            std::string d = inner_->describe();
            {
                std::lock_guard<std::mutex> lock(mu_);
                describe_ = std::move(d);
                if (!ok) {
                    free_.push_back(slot);
                    eof_ = true;
                } else {
                    ready_.push_back(slot);
                }
            }
            cv_.notify_all();
            if (!ok) return;
        }
    } catch (...) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            error_ = std::current_exception();
            eof_ = true;
        }
        cv_.notify_all();
    }
}

bool ThreadedSource::next(FrameRef& out) {
    std::unique_lock<std::mutex> lock(mu_);
    if (held_ >= 0) {
        free_.push_back(size_t(held_));
        held_ = -1;
        cv_.notify_all();
    }
    cv_.wait(lock, [&] { return !ready_.empty() || eof_; });
    if (ready_.empty()) {
        if (error_) std::rethrow_exception(error_);
        return false;
    }
    held_ = int(ready_.front());
    ready_.erase(ready_.begin());
    out = slots_[size_t(held_)].ref;
    return true;
}

const std::vector<Box>* ThreadedSource::groundTruth() const {
    std::lock_guard<std::mutex> lock(mu_);
    return has_truth_ && held_ >= 0 ? &slots_[size_t(held_)].truth : nullptr;
}

uint64_t ThreadedSource::dropped() const {
    std::lock_guard<std::mutex> lock(mu_);
    return dropped_;
}

std::string ThreadedSource::describe() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::string s = describe_ + " [capture thread";
    if (drop_old_) s += ", " + std::to_string(dropped_) + " dropped";
    return s + "]";
}

// ---------------------------------------------------------------- factory

std::unique_ptr<FrameSource> makeSource(const std::string& spec, uint32_t w, uint32_t h, uint32_t fps, bool loop,
                                        PixFmt pixfmt) {
    if (spec == "test") return std::make_unique<TestPatternSource>(w, h);
    if (spec.rfind("file:", 0) == 0) {
        if (pixfmt == PixFmt::Mjpeg) throw std::runtime_error("--pixfmt mjpeg is for cameras; files are raw frames");
        const RawLayout l = pixfmt == PixFmt::Nv12 ? RawLayout::Nv12 : pixfmt == PixFmt::Yu12 ? RawLayout::Yu12 : RawLayout::Yuyv;
        return std::make_unique<FileSource>(spec.substr(5), w, h, loop, l);
    }
    if (spec.rfind("v4l2:", 0) == 0) return std::make_unique<V4l2Source>(spec.substr(5), w, h, fps, pixfmt);
    if (spec.rfind("/dev/video", 0) == 0) return std::make_unique<V4l2Source>(spec, w, h, fps, pixfmt);
    throw std::runtime_error("unknown --input '" + spec + "' (use test, file:PATH or v4l2:/dev/videoN)");
}

}  // namespace obscura
