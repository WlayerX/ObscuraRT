// ObscuraRT - on-device video anonymization with Vulkan compute
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace obscura {

/// Where anonymized frames go besides the window. A sink only ever receives the
/// anonymized frame, encoded back to packed YUYV (4:2:2) on the GPU.
class FrameSink {
public:
    virtual ~FrameSink() = default;
    /// Writes one frame of `bytes` bytes. Returns false when the reader went away
    /// (closed pipe) and the run should stop; throws on other I/O errors.
    virtual bool write(const uint8_t* yuyv, size_t bytes) = 0;
    virtual std::string describe() const = 0;
    /// True when the sink writes to standard output, so logs must go to stderr.
    virtual bool usesStdout() const { return false; }
};

/// Parses an --output spec:
///   file:PATH            raw YUYV frames back to back (truncates PATH)
///   file:-               the same on standard output, e.g. piped into ffmpeg
///   v4l2:/dev/videoN     a v4l2loopback device, so other programs see a camera that
///                        only ever shows anonymized frames
std::unique_ptr<FrameSink> makeSink(const std::string& spec, uint32_t width, uint32_t height, uint32_t fps);

}  // namespace obscura
