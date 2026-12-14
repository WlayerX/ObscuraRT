// ObscuraRT - MJPEG frame decoding (libjpeg-turbo) into packed YUYV.
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace obscura {

/// True when the build found libturbojpeg (OBSCURA_HAVE_TURBOJPEG).
bool mjpegSupported();

/// Decodes one JPEG frame to Y/U/V planes on the CPU and packs them into YUYV 4:2:2,
/// so the GPU path is the same as for YUYV cameras. JPEG is full-range YCbCr; the
/// output is rescaled to BT.601 limited range, the convention of the whole pipeline. Handles 4:2:2, 4:2:0, 4:4:4,
/// 4:4:0, 4:1:1 and greyscale JPEGs; chroma is point-sampled where it has to be
/// reduced. The JPEG's own size must match the expected frame size.
class MjpegDecoder {
public:
    MjpegDecoder();
    ~MjpegDecoder();
    MjpegDecoder(const MjpegDecoder&) = delete;
    MjpegDecoder& operator=(const MjpegDecoder&) = delete;

    /// `yuyv` must hold width * height * 2 bytes. Returns false (and sets error())
    /// on a corrupt frame or a size mismatch.
    bool decode(const uint8_t* jpeg, size_t size, uint32_t width, uint32_t height, uint8_t* yuyv);
    /// Reads the image size from the JPEG header.
    bool probe(const uint8_t* jpeg, size_t size, uint32_t& width, uint32_t& height);
    /// Like decode(), but the JPEG may be larger: the top-left width x height is kept
    /// (width must be even). Used for still images of any size.
    bool decodeCropped(const uint8_t* jpeg, size_t size, uint32_t width, uint32_t height, uint8_t* yuyv);
    const std::string& error() const { return error_; }

    /// Encodes YUYV to a 4:2:2 JPEG (used by the self-test to round-trip a frame).
    bool encodeYuyv(const uint8_t* yuyv, uint32_t width, uint32_t height, int quality, std::vector<uint8_t>& jpeg);

private:
    bool decodeImpl(const uint8_t* jpeg, size_t size, uint32_t width, uint32_t height, uint8_t* yuyv,
                    bool allow_crop);
    void resetDecoder();
    void* dec_ = nullptr;
    void* enc_ = nullptr;
    std::vector<uint8_t> planes_[3];
    std::string error_;
};

}  // namespace obscura
