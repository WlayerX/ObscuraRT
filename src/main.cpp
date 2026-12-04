// ObscuraRT - on-device video anonymization with Vulkan compute
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only
//
// Pipeline per frame:
//   capture (V4L2 mmap / file replay / test pattern, CPU)
//   -> memcpy into a host-visible staging buffer (CPU)
//   -> upload to device-local memory, YUYV->RGBA, anonymize inside boxes (GPU, Vulkan compute)
//   -> blit to swapchain + vkQueuePresentKHR (or headless)
// Every frame produces one CSV row; see docs/MEASUREMENT.md for what each column means.

#include "detector.h"
#include "frame_pipeline.h"
#include "frame_source.h"
#include "presenter.h"
#include "stats.h"
#include "vulkan_context.h"

#include <time.h>

#include <atomic>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#ifndef OBSCURA_VERSION
#define OBSCURA_VERSION "0.2.0-dev"
#endif
#ifndef OBSCURA_GIT_REV
#define OBSCURA_GIT_REV "unknown"
#endif

using namespace obscura;

namespace {

std::atomic<bool> g_stop{false};
void onSignal(int) { g_stop = true; }

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

struct Options {
    std::string input = "test";
    PixFmt pixfmt = PixFmt::Auto;
    uint32_t width = 1280, height = 720;
    uint32_t fps = 0;
    uint64_t frames = 0;  // 0 = until closed (window) / 600 (headless)
    uint64_t warmup = 100;
    bool headless = false;
    bool loop = true;
    std::string detector;  // default depends on input
    int32_t pad = 0;
    uint32_t hold = 0;
    AnonParams anon;
    bool side_by_side = false;
    std::string csv;
    std::string dump, dump_raw;
    std::string record;
    int device = -1;
    bool validation = false;
    VkPresentModeKHR present_mode = VK_PRESENT_MODE_FIFO_KHR;
    bool quiet = false;
};

void usage() {
    std::puts(
        "ObscuraRT " OBSCURA_VERSION " - on-device video anonymization with Vulkan compute\n"
        "\n"
        "usage: obscura_rt [options]\n"
        "\n"
        "input\n"
        "  --input SPEC        test | file:PATH (raw YUYV) | v4l2:/dev/videoN     [test]\n"
        "  --res WxH           capture / frame size (width must be even)          [1280x720]\n"
        "  --fps N             camera: ask for N fps; file/test: replay at N fps\n"
        "  --pixfmt F          camera format: auto | yuyv | mjpeg                  [auto]\n"
        "                      auto: YUYV if the camera offers the size, else MJPEG\n"
        "  --no-loop           stop at the end of a file instead of looping\n"
        "  --record PATH       append every input frame (raw YUYV) to PATH\n"
        "  --list-formats DEV  print the camera's pixel formats, sizes and frame rates\n"
        "\n"
        "what to hide\n"
        "  --detector SPEC     full | none | pattern | static:x,y,w,h[;x,y,w,h...] | yunet[:opts]\n"
        "                      [pattern for --input test, otherwise full]\n"
        "                      'full' hides the whole frame, 'pattern' uses the test pattern's\n"
        "                      own subject rectangles, 'yunet' detects faces (ncnn; options\n"
        "                      model=DIR, gpu=N|cpu, fp16=0|1, score=0.6, nms=0.3)\n"
        "  --pad N             grow every box by N pixels                          [0]\n"
        "  --hold N            keep a box N frames after the detector loses it     [0]\n"
        "  --mode M            pixelate | fill                                     [pixelate]\n"
        "  --block N           pixelation block size in pixels                     [16]\n"
        "  --fill R,G,B        fill colour, 0-255                                  [0,0,0]\n"
        "  --outline           draw box borders (debug view)\n"
        "  --anon-kernel K     auto | serial | group (benchmarking; auto picks by block size)\n"
        "\n"
        "output\n"
        "  --headless          no window\n"
        "  --side-by-side      show raw | anonymized (local debugging only)\n"
        "  --present-mode M    fifo | mailbox | immediate                          [fifo]\n"
        "  --frames N          stop after N frames (0 = until the window closes)\n"
        "  --warmup N          frames excluded from the summary                    [100]\n"
        "  --csv PATH          per-frame timings (see docs/MEASUREMENT.md)\n"
        "  --dump PATH.ppm     save the last anonymized frame\n"
        "  --dump-raw PATH.ppm save the last frame before anonymization\n"
        "\n"
        "device\n"
        "  --list-devices      print Vulkan devices and exit\n"
        "  --device N          use device N from --list-devices                    [prefer discrete]\n"
        "  --validation        enable VK_LAYER_KHRONOS_validation\n"
        "  --quiet             no per-second log lines\n"
        "\n"
        "window keys: Space anonymize on/off, M mode, +/- block size, B outlines,\n"
        "             S side-by-side, Q/Esc quit");
}

bool parseRes(const std::string& s, uint32_t& w, uint32_t& h) {
    return std::sscanf(s.c_str(), "%ux%u", &w, &h) == 2 && w > 0 && h > 0;
}

std::optional<Options> parse(int argc, char** argv) {
    Options o;
    bool frames_set = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { usage(); std::exit(0); }
        else if (a == "--list-devices") { VulkanContext::listDevices(); std::exit(0); }
        else if (a == "--list-formats") { V4l2Source::listFormats(val()); std::exit(0); }
        else if (a == "--input") o.input = val();
        else if (a == "--res") { if (!parseRes(val(), o.width, o.height)) throw std::runtime_error("bad --res"); }
        else if (a == "--fps") o.fps = uint32_t(std::stoul(val()));
        else if (a == "--no-loop") o.loop = false;
        else if (a == "--pixfmt") {
            std::string f = val();
            if (f == "auto") o.pixfmt = PixFmt::Auto;
            else if (f == "yuyv") o.pixfmt = PixFmt::Yuyv;
            else if (f == "mjpeg") o.pixfmt = PixFmt::Mjpeg;
            else throw std::runtime_error("bad --pixfmt (auto | yuyv | mjpeg)");
        }
        else if (a == "--record") o.record = val();
        else if (a == "--detector") o.detector = val();
        else if (a == "--pad") o.pad = std::stoi(val());
        else if (a == "--hold") o.hold = uint32_t(std::stoul(val()));
        else if (a == "--mode") {
            std::string m = val();
            if (m == "pixelate") o.anon.mode = AnonMode::Pixelate;
            else if (m == "fill") o.anon.mode = AnonMode::Fill;
            else throw std::runtime_error("bad --mode (pixelate | fill)");
        }
        else if (a == "--block") o.anon.block = uint32_t(std::stoul(val()));
        else if (a == "--fill") {
            int r, g, b;
            if (std::sscanf(val().c_str(), "%d,%d,%d", &r, &g, &b) != 3) throw std::runtime_error("bad --fill");
            o.anon.fill = {r / 255.0f, g / 255.0f, b / 255.0f};
        }
        else if (a == "--outline") o.anon.outline = true;
        else if (a == "--anon-kernel") {
            std::string k = val();
            if (k == "auto") o.anon.kernel = AnonKernel::Auto;
            else if (k == "serial") o.anon.kernel = AnonKernel::Serial;
            else if (k == "group") o.anon.kernel = AnonKernel::Group;
            else throw std::runtime_error("bad --anon-kernel (auto | serial | group)");
        }
        else if (a == "--headless") o.headless = true;
        else if (a == "--side-by-side") o.side_by_side = true;
        else if (a == "--present-mode") {
            std::string m = val();
            if (m == "fifo") o.present_mode = VK_PRESENT_MODE_FIFO_KHR;
            else if (m == "mailbox") o.present_mode = VK_PRESENT_MODE_MAILBOX_KHR;
            else if (m == "immediate") o.present_mode = VK_PRESENT_MODE_IMMEDIATE_KHR;
            else throw std::runtime_error("bad --present-mode");
        }
        else if (a == "--frames") { o.frames = std::stoull(val()); frames_set = true; }
        else if (a == "--warmup") o.warmup = std::stoull(val());
        else if (a == "--csv") o.csv = val();
        else if (a == "--dump") o.dump = val();
        else if (a == "--dump-raw") o.dump_raw = val();
        else if (a == "--device") o.device = std::stoi(val());
        else if (a == "--validation") o.validation = true;
        else if (a == "--quiet") o.quiet = true;
        else throw std::runtime_error("unknown option " + a + " (see --help)");
    }
    if (o.width & 1u) throw std::runtime_error("--res width must be even");
    if (o.detector.empty()) o.detector = o.input == "test" ? "pattern" : "full";
    if (o.headless && !frames_set) o.frames = 600;
    if (o.anon.block == 0) o.anon.block = 1;
    return o;
}

void writePpm(const std::string& path, const uint8_t* rgba, uint32_t w, uint32_t h) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    f << "P6\n" << w << " " << h << "\n255\n";
    std::vector<uint8_t> row(size_t(w) * 3);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x)
            for (int c = 0; c < 3; ++c) row[x * 3 + c] = rgba[(size_t(y) * w + x) * 4 + c];
        f.write(reinterpret_cast<const char*>(row.data()), std::streamsize(row.size()));
    }
}

std::string utcNow() {
    std::time_t t = std::time(nullptr);
    char buf[32];
    std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&t));
    return buf;
}

std::string kernelRelease() {
    std::ifstream f("/proc/sys/kernel/osrelease");
    std::string s;
    std::getline(f, s);
    return s;
}

const char* modeName(AnonMode m) { return m == AnonMode::Fill ? "fill" : "pixelate"; }

struct Row {
    uint64_t frame = 0;
    uint64_t capture_ns = 0;
    double wait_slot_ms = kNaN;       // CPU blocked until the frame slot's previous GPU work finished
    double staging_copy_ms = kNaN;    // memcpy of the captured frame into the staging buffer
    double decode_ms = kNaN;          // MJPEG decode on the CPU (empty for uncompressed input)
    double detect_ms = kNaN;          // detector, total (CPU wall clock)
    double det_pre_ms = kNaN, det_infer_ms = kNaN, det_post_ms = kNaN;  // ML detector breakdown
    double record_submit_ms = kNaN;   // command recording + vkQueueSubmit
    double capture_to_submit_ms = kNaN;
    double capture_to_present_submit_ms = kNaN;  // capture timestamp -> vkQueuePresentKHR returned
    uint32_t boxes = 0;
    bool presented = false;
    uint64_t present_ns = 0, submit_ns = 0;
    GpuTimings gpu;
};

std::string f3(double v) {
    if (std::isnan(v)) return "";
    std::ostringstream s;
    s << std::fixed << std::setprecision(4) << v;
    return s.str();
}

int run(const Options& o) {
    std::signal(SIGINT, onSignal);
    std::signal(SIGTERM, onSignal);

    auto source = makeSource(o.input, o.width, o.height, o.fps, o.loop, o.pixfmt);
    const uint32_t W = source->width(), H = source->height();
    if (W & 1u) throw std::runtime_error("source width must be even");
    auto detector = makeDetector(o.detector);
    BoxHold hold(o.hold);
    const uint64_t pace_ns = (o.fps > 0 && !source->live()) ? 1000000000ull / o.fps : 0;
    uint64_t pace_start = 0;

    std::unique_ptr<Presenter> presenter;
    ContextOptions copts;
    copts.device_index = o.device;
    copts.validation = o.validation;
    if (!o.headless) {
        presenter = std::make_unique<Presenter>(o.side_by_side ? W * 2 : W, H, "ObscuraRT");
        copts.instance_extensions = Presenter::requiredInstanceExtensions();
        copts.need_swapchain = true;
        copts.present_support = &Presenter::presentSupport;
    }
    VulkanContext ctx(copts);
    // The window's surface/swapchain must go before the device and instance.
    struct PresenterGuard {
        std::unique_ptr<Presenter>& p;
        ~PresenterGuard() { p.reset(); }
    } presenter_guard{presenter};
    if (presenter) presenter->attach(&ctx, o.present_mode);

    const bool readback = !o.dump.empty() || !o.dump_raw.empty();
    FramePipeline pipe(ctx, W, H, readback);

    const auto& di = ctx.info();
    std::cout << "ObscuraRT " << OBSCURA_VERSION << " (" << OBSCURA_GIT_REV << ")\n"
              << "  device   : " << di.name << " (" << di.type << ", driver " << di.driver << ", Vulkan "
              << VK_API_VERSION_MAJOR(di.api_version) << "." << VK_API_VERSION_MINOR(di.api_version) << "."
              << VK_API_VERSION_PATCH(di.api_version) << ")\n"
              << "  input    : " << source->describe() << "\n"
              << "  detector : " << detector->name() << (o.pad ? " (pad " + std::to_string(o.pad) + " px)" : "")
              << (o.hold ? " (hold " + std::to_string(o.hold) + " frames)" : "")
              << (pace_ns ? " (paced to " + std::to_string(o.fps) + " fps)" : "")
              << "\n"
              << "  anonymize: " << modeName(o.anon.mode) << ", block " << o.anon.block << "\n"
              << "  output   : " << (presenter ? std::string("window, present mode ") + presenter->presentModeName()
                                               : std::string("headless"))
              << "\n"
              << "  GPU timestamps: "
              << (pipe.timestampsSupported() ? "yes (" + f3(di.timestamp_period_ns) + " ns/tick)" : "not supported")
              << "\n";

    std::ofstream recording;
    if (!o.record.empty()) {
        recording.open(o.record, std::ios::binary | std::ios::app);
        if (!recording) throw std::runtime_error("cannot open --record file");
        std::cout << "  recording raw YUYV to " << o.record << "\n";
    }

    AnonParams anon = o.anon;
    bool sbs = o.side_by_side;
    std::vector<Row> rows;
    rows.reserve(o.frames ? size_t(o.frames) : 4096);
    std::vector<Box> boxes;

    auto collect = [&](const FramePipeline::Completed& c) {
        if (c.has_frame && c.frame_id < rows.size()) rows[c.frame_id].gpu = c.timings;
    };

    uint64_t last_log_ns = monotonicNs(), last_log_frame = 0;
    uint64_t frame = 0;
    for (; !g_stop && (o.frames == 0 || frame < o.frames); ++frame) {
        if (presenter) {
            InputEvents ev = presenter->poll();
            if (ev.quit) break;
            if (ev.toggle_anon) anon.enabled = !anon.enabled;
            if (ev.toggle_outline) anon.outline = !anon.outline;
            if (ev.toggle_sbs) sbs = !sbs;
            if (ev.next_mode) anon.mode = anon.mode == AnonMode::Pixelate ? AnonMode::Fill : AnonMode::Pixelate;
            if (ev.block_delta) anon.block = uint32_t(std::clamp<int>(int(anon.block) + ev.block_delta, 4, 128));
        }

        FrameRef fr;
        if (pace_ns) {  // replay a file / pattern at a camera-like rate
            if (frame == 0) pace_start = monotonicNs();
            const uint64_t due = pace_start + frame * pace_ns;
            timespec ts{time_t(due / 1000000000ull), long(due % 1000000000ull)};
            while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {}
        }
        if (!source->next(fr)) break;

        Row row;
        row.frame = frame;
        row.capture_ns = fr.capture_ns;
        if (fr.decode_ms >= 0) row.decode_ms = fr.decode_ms;

        const uint32_t slot = uint32_t(frame % FramePipeline::kFramesInFlight);
        uint64_t t0 = monotonicNs();
        collect(pipe.acquireSlot(slot));
        uint64_t t1 = monotonicNs();
        std::memcpy(pipe.staging(slot), fr.data, pipe.frameBytes());
        uint64_t t2 = monotonicNs();
        if (recording) recording.write(reinterpret_cast<const char*>(fr.data), std::streamsize(fr.size));

        // The detector reads the frame on the CPU, so the camera buffer goes back after it.
        FrameInfo info{fr.index, W, H, source->groundTruth(), fr.data};
        detector->detect(info, boxes);
        source->release();
        hold.apply(boxes);
        padAndClip(boxes, o.pad, W, H);
        uint64_t t3 = monotonicNs();
        const DetectTimings dt = detector->lastTimings();
        if (dt.pre_ms >= 0) row.det_pre_ms = dt.pre_ms;
        if (dt.infer_ms >= 0) row.det_infer_ms = dt.infer_ms;
        if (dt.post_ms >= 0) row.det_post_ms = dt.post_ms;

        VkCommandBuffer out_cmd = pipe.record(slot, frame, boxes, anon);
        bool show = presenter && presenter->acquire(slot);
        if (show) presenter->recordBlit(out_cmd, pipe.rawImage(slot), pipe.outImage(slot), sbs);
        pipe.finish(slot);
        if (show) pipe.submit(slot, presenter->acquireSemaphore(slot), presenter->renderSemaphore());
        else pipe.submit(slot);
        uint64_t t4 = monotonicNs();
        if (show) presenter->present();
        uint64_t t5 = monotonicNs();

        auto ms = [](uint64_t a, uint64_t b) { return double(int64_t(b - a)) * 1e-6; };
        row.wait_slot_ms = ms(t0, t1);
        row.staging_copy_ms = ms(t1, t2);
        row.detect_ms = ms(t2, t3);
        row.record_submit_ms = ms(t3, t4);
        row.capture_to_submit_ms = ms(fr.capture_ns, t4);
        if (show) row.capture_to_present_submit_ms = ms(fr.capture_ns, t5);
        row.boxes = uint32_t(boxes.size());
        row.presented = show;
        row.submit_ns = t4;
        row.present_ns = t5;
        rows.push_back(row);

        // Once a second: console line (headless) or window title.
        if (t5 - last_log_ns >= 1000000000ull) {
            double secs = double(t5 - last_log_ns) * 1e-9;
            double fps = double(frame + 1 - last_log_frame) / secs;
            double gpu = kNaN;
            for (size_t i = rows.size(); i-- > 0 && i >= last_log_frame;)
                if (rows[i].gpu.valid) { gpu = rows[i].gpu.total_ms; break; }
            std::ostringstream s;
            s << std::fixed << std::setprecision(1) << fps << " fps | GPU " << std::setprecision(2)
              << (std::isnan(gpu) ? 0.0 : gpu) << " ms | " << boxes.size() << " boxes | "
              << (anon.enabled ? modeName(anon.mode) : "OFF") << " " << anon.block << "px";
            if (presenter) presenter->setTitle("ObscuraRT | " + s.str());
            if (!o.quiet) std::cout << "[" << frame + 1 << "] " << s.str() << "\n";
            last_log_ns = t5;
            last_log_frame = frame + 1;
        }
    }

    pipe.waitIdle();
    for (uint32_t s = 0; s < FramePipeline::kFramesInFlight; ++s) collect(pipe.acquireSlot(s));

    if (readback && !rows.empty()) {
        const uint32_t last_slot = uint32_t((rows.size() - 1) % FramePipeline::kFramesInFlight);
        if (!o.dump.empty()) writePpm(o.dump, pipe.readback(last_slot), W, H);
        if (!o.dump_raw.empty()) writePpm(o.dump_raw, pipe.readbackRaw(last_slot), W, H);
    }

    // ---- summary over the measured window (after warm-up)
    const size_t first = std::min<size_t>(o.warmup, rows.size());
    const size_t measured = rows.size() - first;
    std::cout << "\nframes: " << rows.size() << " total, " << measured << " measured (warm-up " << first << ")\n";
    if (measured >= 2) {
        auto col = [&](auto get) {
            std::vector<double> v;
            for (size_t i = first; i < rows.size(); ++i) v.push_back(get(rows[i]));
            return summarize(v);
        };
        auto line = [](const char* name, const Summary& s) {
            if (s.n == 0) return;
            std::printf("  %-34s %8.3f %8.3f %8.3f %8.3f   (n=%zu)\n", name, s.mean, s.p50, s.p95, s.p99, s.n);
        };
        std::printf("  %-34s %8s %8s %8s %8s\n", "[ms]", "mean", "p50", "p95", "p99");
        line("gpu upload", col([](const Row& r) { return r.gpu.valid ? r.gpu.upload_ms : kNaN; }));
        line("gpu yuyv->rgba (raw + out)", col([](const Row& r) { return r.gpu.valid ? r.gpu.convert_ms : kNaN; }));
        line("gpu anonymize", col([](const Row& r) { return r.gpu.valid ? r.gpu.anonymize_ms : kNaN; }));
        line("gpu output (blit/readback)", col([](const Row& r) { return r.gpu.valid ? r.gpu.output_ms : kNaN; }));
        line("gpu total", col([](const Row& r) { return r.gpu.valid ? r.gpu.total_ms : kNaN; }));
        line("cpu mjpeg decode", col([](const Row& r) { return r.decode_ms; }));
        line("cpu staging memcpy", col([](const Row& r) { return r.staging_copy_ms; }));
        line("cpu detect (total)", col([](const Row& r) { return r.detect_ms; }));
        line("  detect: preprocess", col([](const Row& r) { return r.det_pre_ms; }));
        line("  detect: inference", col([](const Row& r) { return r.det_infer_ms; }));
        line("  detect: decode + nms", col([](const Row& r) { return r.det_post_ms; }));
        line("cpu record + submit", col([](const Row& r) { return r.record_submit_ms; }));
        line("capture -> submit", col([](const Row& r) { return r.capture_to_submit_ms; }));
        line("capture -> present submit", col([](const Row& r) { return r.capture_to_present_submit_ms; }));
        const uint64_t a = rows[first].submit_ns, b = rows.back().submit_ns;
        if (b > a) std::printf("  fps (submitted frames / wall time): %.1f\n", double(rows.size() - 1 - first) / (double(b - a) * 1e-9));
        // The timestamp source is only known once frames arrived; repeat the input line.
        if (source->live()) std::printf("  input: %s\n", source->describe().c_str());
    }

    if (!o.csv.empty()) {
        std::ofstream f(o.csv);
        if (!f) throw std::runtime_error("cannot write " + o.csv);
        f << "# obscura_rt " << OBSCURA_VERSION << " (" << OBSCURA_GIT_REV << ")\n"
          << "# date_utc: " << utcNow() << "\n"
          << "# device: " << di.name << " | type " << di.type << " | driver " << di.driver << " | vulkan "
          << VK_API_VERSION_MAJOR(di.api_version) << "." << VK_API_VERSION_MINOR(di.api_version) << "."
          << VK_API_VERSION_PATCH(di.api_version) << "\n"
          << "# kernel: " << kernelRelease() << "\n"
          << "# input: " << source->describe() << "\n"
          << "# detector: " << detector->name() << " | pad " << o.pad << " | hold " << o.hold << "\n"
          << "# pacing_fps: " << (pace_ns ? std::to_string(o.fps) : std::string("none")) << "\n"
          << "# anonymize: " << modeName(o.anon.mode) << " | block " << o.anon.block << "\n"
          << "# output: " << (presenter ? std::string("window ") + presenter->presentModeName() : "headless")
          << (readback ? " + readback" : "") << "\n"
          << "# warmup_frames: " << o.warmup << "\n"
          << "# gpu_timestamps: " << (pipe.timestampsSupported() ? "yes" : "no") << "\n"
          << "frame,capture_ns,decode_ms,wait_slot_ms,staging_copy_ms,detect_ms,det_pre_ms,det_infer_ms,det_post_ms,record_submit_ms,capture_to_submit_ms,"
             "capture_to_present_submit_ms,gpu_upload_ms,gpu_convert_ms,gpu_anonymize_ms,gpu_output_ms,"
             "gpu_total_ms,boxes,presented\n";
        for (const Row& r : rows) {
            auto g = [&](double v) { return r.gpu.valid ? f3(v) : std::string(); };
            f << r.frame << ',' << r.capture_ns << ',' << f3(r.decode_ms) << ',' << f3(r.wait_slot_ms) << ',' << f3(r.staging_copy_ms) << ','
              << f3(r.detect_ms) << ',' << f3(r.det_pre_ms) << ',' << f3(r.det_infer_ms) << ','
              << f3(r.det_post_ms) << ',' << f3(r.record_submit_ms) << ',' << f3(r.capture_to_submit_ms) << ','
              << f3(r.capture_to_present_submit_ms) << ',' << g(r.gpu.upload_ms) << ',' << g(r.gpu.convert_ms)
              << ',' << g(r.gpu.anonymize_ms) << ',' << g(r.gpu.output_ms) << ',' << g(r.gpu.total_ms) << ','
              << r.boxes << ',' << (r.presented ? 1 : 0) << '\n';
        }
        std::cout << "wrote " << o.csv << "\n";
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        auto opts = parse(argc, argv);
        return run(*opts);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
