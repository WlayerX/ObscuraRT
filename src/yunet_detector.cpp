// ObscuraRT - YuNet face detector on ncnn (Vulkan or CPU).
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only
//
// Model: OpenCV Zoo face_detection_yunet_2023mar (MIT), converted with pnnx by
// tools/get_yunet.sh. Input in0: 1x3x640x640 BGR 0..255. Outputs out0..out11:
// cls_8/16/32, obj_8/16/32, bbox_8/16/32, kps_8/16/32 (one row per anchor point).
//
// Includes ncnn, so no <vulkan/vulkan.h> here (see include/ncnn_device.h).

#include "detector.h"
#include "yunet_decode.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <sstream>
#include <stdexcept>

#ifdef OBSCURA_HAVE_NCNN
#include <gpu.h>
#include <net.h>
#endif

namespace obscura {

#ifdef OBSCURA_HAVE_NCNN

namespace {

constexpr int kIn = 640;  // the ONNX model has a fixed 640x640 input
constexpr int kStrides[3] = {8, 16, 32};

double msSince(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

inline float clamp255(float v) { return v < 0.f ? 0.f : (v > 255.f ? 255.f : v); }

class YunetDetector : public Detector {
public:
    YunetDetector(const std::string& model_dir, int gpu, bool fp16, float score, float nms)
        : gpu_(gpu), fp16_(fp16), score_(score), nms_(nms) {
        net_.opt.use_vulkan_compute = gpu_ >= 0;
        net_.opt.use_fp16_packed = net_.opt.use_fp16_storage = net_.opt.use_fp16_arithmetic = fp16_;
        if (gpu_ >= 0) {
            if (ncnn::create_gpu_instance() != 0 || gpu_ >= ncnn::get_gpu_count())
                throw std::runtime_error("yunet: ncnn GPU " + std::to_string(gpu_) + " not available");
            net_.set_vulkan_device(gpu_);
            vkdev_ = net_.vulkan_device();
            blob_alloc_ = vkdev_->acquire_blob_allocator();
            staging_alloc_ = vkdev_->acquire_staging_allocator();
            device_name_ = vkdev_->info.device_name();
        }
        const std::string param = model_dir + "/yunet.ncnn.param", bin = model_dir + "/yunet.ncnn.bin";
        if (net_.load_param(param.c_str()) != 0 || net_.load_model(bin.c_str()) != 0)
            throw std::runtime_error("yunet: cannot load " + param + " / .bin (run tools/get_yunet.sh)");
        in_.create(kIn, kIn, 3);
        outs_.resize(12);
    }

    ~YunetDetector() override {
        net_.clear();
        if (vkdev_) {
            vkdev_->reclaim_blob_allocator(blob_alloc_);
            vkdev_->reclaim_staging_allocator(staging_alloc_);
        }
    }

    std::string name() const override {
        std::ostringstream s;
        s << "yunet face (ncnn " << (gpu_ >= 0 ? "Vulkan, " + device_name_ : std::string("CPU")) << ", "
          << (fp16_ ? "fp16" : "fp32") << ", score >= " << score_ << ", 640x640 letterbox)";
        return s.str();
    }

    DetectTimings lastTimings() const override { return t_; }

    void detect(const FrameInfo& f, std::vector<Box>& out) override {
        out.clear();
        if (!f.yuyv) throw std::runtime_error("yunet: frame pixels not provided");
        auto t0 = std::chrono::steady_clock::now();
        preprocess(f);
        t_.pre_ms = msSince(t0);

        t0 = std::chrono::steady_clock::now();
        infer();
        t_.infer_ms = msSince(t0);

        t0 = std::chrono::steady_clock::now();
        decode(f, out);
        t_.post_ms = msSince(t0);
    }

private:
    // YUYV (BT.601 limited range, as in the GPU shader) -> BGR planes, letterboxed into the
    // top-left of 640x640, rest black. Nearest-neighbour sampling: only the 640-wide output is
    // computed, never a full-resolution BGR frame.
    void preprocess(const FrameInfo& f) {
        scale_ = std::min(float(kIn) / float(f.width), float(kIn) / float(f.height));
        const int nw = std::min(kIn, int(std::lround(f.width * scale_)));
        const int nh = std::min(kIn, int(std::lround(f.height * scale_)));
        float* B = in_.channel(0);
        float* G = in_.channel(1);
        float* R = in_.channel(2);
        in_.fill(0.f);
        const float inv = 1.f / scale_;
        for (int y = 0; y < nh; ++y) {
            const uint32_t sy = std::min(f.height - 1, uint32_t((float(y) + 0.5f) * inv));
            const uint8_t* row = f.yuyv + size_t(sy) * f.width * 2;
            float* b = B + size_t(y) * kIn;
            float* g = G + size_t(y) * kIn;
            float* r = R + size_t(y) * kIn;
            for (int x = 0; x < nw; ++x) {
                const uint32_t sx = std::min(f.width - 1, uint32_t((float(x) + 0.5f) * inv));
                const uint8_t* px = row + (sx & ~1u) * 2;  // Y0 U Y1 V
                const float Y = 1.164f * (float(px[(sx & 1u) ? 2 : 0]) - 16.f);
                const float U = float(px[1]) - 128.f, V = float(px[3]) - 128.f;
                r[x] = clamp255(Y + 1.596f * V);
                g[x] = clamp255(Y - 0.392f * U - 0.813f * V);
                b[x] = clamp255(Y + 2.017f * U);
            }
        }
    }

    void infer() {
        ncnn::Extractor ex = net_.create_extractor();
        ex.input("in0", in_);
        static const char* kOut[12] = {"out0", "out1", "out2", "out3", "out4", "out5",
                                       "out6", "out7", "out8", "out9", "out10", "out11"};
        if (!vkdev_) {
            for (int k = 0; k < 12; ++k)
                if (ex.extract(kOut[k], outs_[k]) != 0) throw std::runtime_error("yunet: extract failed");
            return;
        }
        // One command buffer and one submit for all 12 outputs (ncnn's Mat extract() would
        // submit and wait once per output).
        ex.set_blob_vkallocator(blob_alloc_);
        ex.set_workspace_vkallocator(blob_alloc_);
        ex.set_staging_vkallocator(staging_alloc_);
        ncnn::Option opt = net_.opt;
        opt.blob_vkallocator = blob_alloc_;
        opt.workspace_vkallocator = blob_alloc_;
        opt.staging_vkallocator = staging_alloc_;
        ncnn::VkCompute cmd(vkdev_);
        ncnn::VkMat gpu_out[12];
        for (int k = 0; k < 12; ++k)
            if (ex.extract(kOut[k], gpu_out[k], cmd) != 0) throw std::runtime_error("yunet: extract failed");
        for (int k = 0; k < 12; ++k) cmd.record_download(gpu_out[k], outs_[k], opt);
        if (cmd.submit_and_wait() != 0) throw std::runtime_error("yunet: GPU submit failed");
        for (ncnn::Mat& m : outs_) {
            if (m.elempack != 1) {
                ncnn::Mat u;
                ncnn::convert_packing(m, u, 1, opt);
                m = u;
            }
            if (m.elembits() == 16) {
                ncnn::Mat u;
                ncnn::cast_float16_to_float32(m, u, opt);
                m = u;
            }
        }
    }

    void decode(const FrameInfo& f, std::vector<Box>& out) {
        YunetLevel levels[3];
        for (int s = 0; s < 3; ++s) {
            const ncnn::Mat &cls = outs_[s], &obj = outs_[3 + s], &bbox = outs_[6 + s];
            const size_t n = size_t(kIn / kStrides[s]) * size_t(kIn / kStrides[s]);
            if (cls.total() != n || obj.total() != n || bbox.total() != n * 4)
                throw std::runtime_error("yunet: unexpected output shape");
            levels[s] = {kStrides[s], cls, obj, bbox, n};
        }
        YunetDecodeParams p;
        p.input = kIn;
        p.scale = scale_;
        p.frame_width = f.width;
        p.frame_height = f.height;
        p.score = score_;
        p.nms = nms_;
        yunetDecode(levels, 3, p, out);
    }

    ncnn::Net net_;
    const ncnn::VulkanDevice* vkdev_ = nullptr;
    ncnn::VkAllocator* blob_alloc_ = nullptr;
    ncnn::VkAllocator* staging_alloc_ = nullptr;
    std::string device_name_;
    int gpu_;
    bool fp16_;
    float score_, nms_;
    float scale_ = 1.f;
    ncnn::Mat in_;
    std::vector<ncnn::Mat> outs_;
    DetectTimings t_;
};

}  // namespace

std::unique_ptr<Detector> makeYunetDetector(const std::string& options) {
    std::string model = "models/yunet";
    int gpu = -2;  // -2: ncnn's default GPU; -1: CPU
    bool fp16 = true;
    float score = 0.6f, nms = 0.3f;
    std::stringstream all(options);
    std::string kv;
    while (std::getline(all, kv, ',')) {
        if (kv.empty()) continue;
        const size_t eq = kv.find('=');
        const std::string k = kv.substr(0, eq), v = eq == std::string::npos ? "" : kv.substr(eq + 1);
        if (k == "model") model = v;
        else if (k == "gpu") gpu = v == "cpu" ? -1 : std::stoi(v);
        else if (k == "fp16") fp16 = v != "0";
        else if (k == "score") score = std::stof(v);
        else if (k == "nms") nms = std::stof(v);
        else throw std::runtime_error("yunet: unknown option '" + k + "' (model=, gpu=N|cpu, fp16=0|1, score=, nms=)");
    }
    if (gpu == -2) gpu = ncnn::create_gpu_instance() == 0 && ncnn::get_gpu_count() > 0 ? ncnn::get_default_gpu_index() : -1;
    return std::make_unique<YunetDetector>(model, gpu, fp16, score, nms);
}

#else

std::unique_ptr<Detector> makeYunetDetector(const std::string&) {
    throw std::runtime_error("--detector yunet needs ncnn (tools/build_ncnn.sh, then re-run cmake)");
}

#endif

}  // namespace obscura
