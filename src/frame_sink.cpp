// ObscuraRT - output sinks for anonymized frames (raw file / stdout / v4l2loopback).
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only

#include "frame_sink.h"

#include <fcntl.h>
#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <sstream>
#include <stdexcept>

namespace obscura {

namespace {

/// write() until all bytes are out. Returns false on EPIPE (reader closed the pipe).
bool writeAll(int fd, const uint8_t* p, size_t n, const std::string& what) {
    while (n > 0) {
        const ssize_t r = ::write(fd, p, n);
        if (r < 0) {
            if (errno == EINTR) continue;
            if (errno == EPIPE) return false;
            throw std::runtime_error(what + ": write failed: " + std::strerror(errno));
        }
        p += r;
        n -= size_t(r);
    }
    return true;
}

class FdSink : public FrameSink {
public:
    FdSink(int fd, bool owned, std::string what, bool is_stdout)
        : fd_(fd), owned_(owned), what_(std::move(what)), stdout_(is_stdout) {}
    ~FdSink() override {
        if (owned_ && fd_ >= 0) ::close(fd_);
    }
    bool write(const uint8_t* yuyv, size_t bytes) override { return writeAll(fd_, yuyv, bytes, what_); }
    std::string describe() const override { return what_; }
    bool usesStdout() const override { return stdout_; }

protected:
    int fd_;
    bool owned_;
    std::string what_;
    bool stdout_;
};

std::unique_ptr<FrameSink> makeFileSink(const std::string& path, uint32_t w, uint32_t h) {
    std::ostringstream what;
    what << "raw YUYV " << w << "x" << h << " (anonymized) to " << (path == "-" ? "stdout" : path);
    if (path == "-") return std::make_unique<FdSink>(STDOUT_FILENO, false, what.str(), true);
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) throw std::runtime_error("--output: cannot open " + path + ": " + std::strerror(errno));
    return std::make_unique<FdSink>(fd, true, what.str(), false);
}

/// v4l2loopback (or any V4L2 output device that accepts write()): set the format once,
/// then write whole frames. This is how ffmpeg's and OBS's virtual cameras feed it.
std::unique_ptr<FrameSink> makeV4l2Sink(const std::string& dev, uint32_t w, uint32_t h, uint32_t fps) {
    const int fd = ::open(dev.c_str(), O_RDWR | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("--output: cannot open " + dev + ": " + std::strerror(errno));
    auto fail = [&](const std::string& msg) {
        ::close(fd);
        throw std::runtime_error("--output " + dev + ": " + msg);
    };
    v4l2_capability cap{};
    if (ioctl(fd, VIDIOC_QUERYCAP, &cap) < 0) fail("VIDIOC_QUERYCAP failed (not a V4L2 device?)");
    const uint32_t caps = (cap.capabilities & V4L2_CAP_DEVICE_CAPS) ? cap.device_caps : cap.capabilities;
    if (!(caps & V4L2_CAP_VIDEO_OUTPUT))
        fail("not a video output device (load v4l2loopback, e.g. sudo modprobe v4l2loopback exclusive_caps=1)");
    if (!(caps & V4L2_CAP_READWRITE)) fail("device does not accept write()");

    v4l2_format fmt{};
    fmt.type = V4L2_BUF_TYPE_VIDEO_OUTPUT;
    fmt.fmt.pix.width = w;
    fmt.fmt.pix.height = h;
    fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_YUYV;
    fmt.fmt.pix.field = V4L2_FIELD_NONE;
    fmt.fmt.pix.bytesperline = w * 2;
    fmt.fmt.pix.sizeimage = w * h * 2;
    fmt.fmt.pix.colorspace = V4L2_COLORSPACE_SMPTE170M;  // BT.601, as encoded by rgba_to_yuyv.comp
    if (ioctl(fd, VIDIOC_S_FMT, &fmt) < 0) fail(std::string("VIDIOC_S_FMT failed: ") + std::strerror(errno));
    if (fmt.fmt.pix.pixelformat != V4L2_PIX_FMT_YUYV || fmt.fmt.pix.width != w || fmt.fmt.pix.height != h)
        fail("device did not accept YUYV " + std::to_string(w) + "x" + std::to_string(h) +
             " (is another program already feeding it?)");
    if (fps > 0) {
        v4l2_streamparm parm{};
        parm.type = V4L2_BUF_TYPE_VIDEO_OUTPUT;
        parm.parm.output.timeperframe = {1, fps};
        ioctl(fd, VIDIOC_S_PARM, &parm);  // best effort: only what readers are told
    }
    std::ostringstream what;
    what << "V4L2 output " << dev << " (" << reinterpret_cast<const char*>(cap.card) << ") YUYV " << w << "x" << h
         << " (anonymized)";
    return std::make_unique<FdSink>(fd, true, what.str(), false);
}

}  // namespace

std::unique_ptr<FrameSink> makeSink(const std::string& spec, uint32_t w, uint32_t h, uint32_t fps) {
    if (spec.rfind("file:", 0) == 0 && spec.size() > 5) return makeFileSink(spec.substr(5), w, h);
    if (spec.rfind("v4l2:", 0) == 0 && spec.size() > 5) return makeV4l2Sink(spec.substr(5), w, h, fps);
    throw std::runtime_error("unknown --output '" + spec + "' (use file:PATH, file:- or v4l2:/dev/videoN)");
}

}  // namespace obscura
