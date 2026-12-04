// ObscuraRT - MJPEG frame decoding (libjpeg-turbo) into packed YUYV.
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only

#include "mjpeg.h"

#ifdef OBSCURA_HAVE_TURBOJPEG
#include <turbojpeg.h>
#endif

namespace obscura {

#ifdef OBSCURA_HAVE_TURBOJPEG

bool mjpegSupported() { return true; }

MjpegDecoder::MjpegDecoder() : dec_(tjInitDecompress()), enc_(nullptr) {}

MjpegDecoder::~MjpegDecoder() {
    if (dec_) tjDestroy(static_cast<tjhandle>(dec_));
    if (enc_) tjDestroy(static_cast<tjhandle>(enc_));
}

bool MjpegDecoder::decode(const uint8_t* jpeg, size_t size, uint32_t width, uint32_t height, uint8_t* yuyv) {
    tjhandle h = static_cast<tjhandle>(dec_);
    if (!h) {
        error_ = "tjInitDecompress failed";
        return false;
    }
    int w = 0, hgt = 0, subsamp = 0, colorspace = 0;
    if (tjDecompressHeader3(h, jpeg, static_cast<unsigned long>(size), &w, &hgt, &subsamp, &colorspace) != 0) {
        error_ = tjGetErrorStr2(h);
        return false;
    }
    if (uint32_t(w) != width || uint32_t(hgt) != height) {
        error_ = "JPEG is " + std::to_string(w) + "x" + std::to_string(hgt) + ", expected " + std::to_string(width) +
                 "x" + std::to_string(height);
        return false;
    }

    const int ncomp = subsamp == TJSAMP_GRAY ? 1 : 3;
    unsigned char* dst[3] = {nullptr, nullptr, nullptr};
    int strides[3] = {0, 0, 0};
    for (int c = 0; c < ncomp; ++c) {
        strides[c] = tjPlaneWidth(c, w, subsamp);
        planes_[c].resize(size_t(strides[c]) * size_t(tjPlaneHeight(c, hgt, subsamp)));
        dst[c] = planes_[c].data();
    }
    // TJFLAG_FASTDCT: the decoded frame is about to be anonymized, not archived.
    if (tjDecompressToYUVPlanes(h, jpeg, static_cast<unsigned long>(size), dst, w, strides, hgt, TJFLAG_FASTDCT) != 0) {
        // Warnings (e.g. a truncated frame from the camera) still produce a usable image.
        if (tjGetErrorCode(h) == TJERR_FATAL) {
            error_ = tjGetErrorStr2(h);
            return false;
        }
    }

    // Chroma sample position for output pixel pair (2x, y) in each plane.
    int cx_shift = 0, cy_shift = 0;  // log2 of the plane's subsampling factor
    switch (subsamp) {
        case TJSAMP_444: cx_shift = 0; cy_shift = 0; break;
        case TJSAMP_422: cx_shift = 1; cy_shift = 0; break;
        case TJSAMP_420: cx_shift = 1; cy_shift = 1; break;
        case TJSAMP_440: cx_shift = 0; cy_shift = 1; break;
        case TJSAMP_411: cx_shift = 2; cy_shift = 0; break;
        default: break;
    }
    const uint8_t* Y = planes_[0].data();
    for (uint32_t y = 0; y < height; ++y) {
        const uint8_t* yrow = Y + size_t(y) * strides[0];
        uint8_t* out = yuyv + size_t(y) * width * 2;
        if (ncomp == 1) {
            for (uint32_t x = 0; x < width; x += 2) {
                out[0] = yrow[x]; out[1] = 128; out[2] = yrow[x + 1]; out[3] = 128;
                out += 4;
            }
            continue;
        }
        const uint8_t* urow = planes_[1].data() + size_t(y >> cy_shift) * strides[1];
        const uint8_t* vrow = planes_[2].data() + size_t(y >> cy_shift) * strides[2];
        for (uint32_t x = 0; x < width; x += 2) {
            const uint32_t cx = x >> cx_shift;
            out[0] = yrow[x]; out[1] = urow[cx]; out[2] = yrow[x + 1]; out[3] = vrow[cx];
            out += 4;
        }
    }
    return true;
}

bool MjpegDecoder::encodeYuyv(const uint8_t* yuyv, uint32_t width, uint32_t height, int quality,
                              std::vector<uint8_t>& jpeg) {
    if (!enc_) enc_ = tjInitCompress();
    tjhandle h = static_cast<tjhandle>(enc_);
    std::vector<uint8_t> Y(size_t(width) * height), U(size_t(width / 2) * height), V(U.size());
    for (size_t i = 0, n = size_t(width) * height / 2; i < n; ++i) {
        Y[i * 2] = yuyv[i * 4];
        U[i] = yuyv[i * 4 + 1];
        Y[i * 2 + 1] = yuyv[i * 4 + 2];
        V[i] = yuyv[i * 4 + 3];
    }
    const unsigned char* src[3] = {Y.data(), U.data(), V.data()};
    int strides[3] = {int(width), int(width / 2), int(width / 2)};
    unsigned char* buf = nullptr;
    unsigned long size = 0;
    if (tjCompressFromYUVPlanes(h, src, int(width), strides, int(height), TJSAMP_422, &buf, &size, quality, 0) != 0) {
        error_ = tjGetErrorStr2(h);
        return false;
    }
    jpeg.assign(buf, buf + size);
    tjFree(buf);
    return true;
}

#else  // no libturbojpeg

bool mjpegSupported() { return false; }
MjpegDecoder::MjpegDecoder() = default;
MjpegDecoder::~MjpegDecoder() = default;
bool MjpegDecoder::decode(const uint8_t*, size_t, uint32_t, uint32_t, uint8_t*) {
    error_ = "built without libturbojpeg (install libturbojpeg0-dev and re-run cmake)";
    return false;
}
bool MjpegDecoder::encodeYuyv(const uint8_t*, uint32_t, uint32_t, int, std::vector<uint8_t>&) {
    error_ = "built without libturbojpeg";
    return false;
}

#endif

}  // namespace obscura
