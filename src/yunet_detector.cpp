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


class YunetDetector : public Detector {
public:
    YunetDetector(const std::string& model_dir, int gpu, bool fp16, float score, float nms, YunetResize resize)
        : gpu_(gpu), fp16_(fp16), score_(score), nms_(nms), resize_(resize) {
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
          << (fp16_ ? "fp16" : "fp32") << ", score >= " << score_ << ", 640x640 letterbox, " << (resize_ == YunetResize::Linear ? "bilinear" : "nearest") << ")";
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
    // YUYV -> letterboxed 640x640 BGR planes (yunetPreprocess, unit-tested without ncnn).
    void preprocess(const FrameInfo& f) {
        scale_ = yunetPreprocess(f.yuyv, f.width, f.height, kIn, resize_, in_.channel(0), in_.channel(1),
                                 in_.channel(2));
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
    YunetResize resize_;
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
    YunetResize resize = YunetResize::Linear;
    auto number = [](const std::string& k, const std::string& v, double lo, double hi) {
        double d = 0;
        size_t used = 0;
        try {
            d = std::stod(v, &used);
        } catch (const std::exception&) {
            used = 0;
        }
        if (used == 0 || used != v.size() || !(d >= lo && d <= hi))
            throw std::runtime_error("yunet: " + k + "=" + v + " is not a number in [" + std::to_string(lo) + ", " +
                                     std::to_string(hi) + "]");
        return d;
    };
    std::stringstream all(options);
    std::string kv;
    while (std::getline(all, kv, ',')) {
        if (kv.empty()) continue;
        const size_t eq = kv.find('=');
        const std::string k = kv.substr(0, eq), v = eq == std::string::npos ? "" : kv.substr(eq + 1);
        if (k == "model") model = v;
        else if (k == "gpu") gpu = v == "cpu" ? -1 : int(number(k, v, 0, 64));
        else if (k == "fp16") fp16 = v != "0";
        else if (k == "score") score = float(number(k, v, 0.0, 1.0));
        else if (k == "nms") nms = float(number(k, v, 0.0, 1.0));
        else if (k == "resize" && (v == "linear" || v == "nearest"))
            resize = v == "linear" ? YunetResize::Linear : YunetResize::Nearest;
        else throw std::runtime_error("yunet: unknown option '" + kv +
                                      "' (model=, gpu=N|cpu, fp16=0|1, score=, nms=, resize=linear|nearest)");
    }
    if (gpu == -2) gpu = ncnn::create_gpu_instance() == 0 && ncnn::get_gpu_count() > 0 ? ncnn::get_default_gpu_index() : -1;
    return std::make_unique<YunetDetector>(model, gpu, fp16, score, nms, resize);
}

#else

std::unique_ptr<Detector> makeYunetDetector(const std::string&) {
    throw std::runtime_error("--detector yunet needs ncnn (tools/build_ncnn.sh, then re-run cmake)");
}

#endif

}  // namespace obscura
