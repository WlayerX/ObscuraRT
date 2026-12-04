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

FileSource::FileSource(const std::string& path, uint32_t w, uint32_t h, bool loop) : path_(path), loop_(loop) {
    width_ = w;
    height_ = h;
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    const size_t bytes = size_t(f.tellg());
    const size_t frame = size_t(w) * h * 2;
    frames_ = bytes / frame;
    if (frames_ == 0) throw std::runtime_error(path + " is smaller than one " + std::to_string(w) + "x" +
                                               std::to_string(h) + " YUYV frame (check --res)");
    if (bytes % frame)
        std::cerr << "[input] warning: " << path << " size is not a multiple of the frame size; trailing bytes ignored\n";
    data_.resize(frames_ * frame);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(data_.data()), std::streamsize(data_.size()));
}

std::string FileSource::describe() const {
    std::ostringstream s;
    s << "raw YUYV file " << path_ << " (" << frames_ << " frames, " << width_ << "x" << height_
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
    if (want == PixFmt::Auto)
        want = (!offersSize(fd_, V4L2_PIX_FMT_YUYV, w, h) && mjpegSupported() && offersSize(fd_, V4L2_PIX_FMT_MJPEG, w, h))
                   ? PixFmt::Mjpeg
                   : PixFmt::Yuyv;
    mjpeg_ = want == PixFmt::Mjpeg;
    const uint32_t pixfmt = mjpeg_ ? V4L2_PIX_FMT_MJPEG : V4L2_PIX_FMT_YUYV;

    v4l2_format fmt{};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width = w;
    fmt.fmt.pix.height = h;
    fmt.fmt.pix.pixelformat = pixfmt;
    fmt.fmt.pix.field = V4L2_FIELD_NONE;
    if (xioctl(fd_, VIDIOC_S_FMT, &fmt) < 0) throw std::runtime_error(device + ": VIDIOC_S_FMT failed");
    if (fmt.fmt.pix.pixelformat != pixfmt)
        throw std::runtime_error(device + std::string(" cannot deliver ") + (mjpeg_ ? "MJPEG" : "YUYV"));
    if (!mjpeg_ && fmt.fmt.pix.bytesperline != fmt.fmt.pix.width * 2)
        throw std::runtime_error(device + ": padded rows (bytesperline != width*2) are not supported yet");
    if (fmt.fmt.pix.width & 1u) throw std::runtime_error(device + ": odd frame width is not supported");
    width_ = fmt.fmt.pix.width;
    height_ = fmt.fmt.pix.height;
    if (mjpeg_) decoded_.resize(size_t(width_) * height_ * 2);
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
      << (mjpeg_ ? " MJPEG (decoded on CPU, libjpeg-turbo)" : " YUYV");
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
        const size_t need = mjpeg_ ? 2 : size_t(width_) * height_ * 2;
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
        out.data = mjpeg_ ? decoded_.data() : static_cast<const uint8_t*>(buffers_[b.index].ptr);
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
                    f == V4L2_PIX_FMT_YUYV    ? "  (supported)"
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

// ---------------------------------------------------------------- factory

std::unique_ptr<FrameSource> makeSource(const std::string& spec, uint32_t w, uint32_t h, uint32_t fps, bool loop,
                                        PixFmt pixfmt) {
    if (spec == "test") return std::make_unique<TestPatternSource>(w, h);
    if (spec.rfind("file:", 0) == 0) return std::make_unique<FileSource>(spec.substr(5), w, h, loop);
    if (spec.rfind("v4l2:", 0) == 0) return std::make_unique<V4l2Source>(spec.substr(5), w, h, fps, pixfmt);
    if (spec.rfind("/dev/video", 0) == 0) return std::make_unique<V4l2Source>(spec, w, h, fps, pixfmt);
    throw std::runtime_error("unknown --input '" + spec + "' (use test, file:PATH or v4l2:/dev/videoN)");
}

}  // namespace obscura
