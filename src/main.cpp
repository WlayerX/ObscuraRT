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
#include "event_log.h"
#include "frame_pipeline.h"
#include "frame_sink.h"
#include "frame_source.h"
#include "presenter.h"
#include "stats.h"
#include "vulkan_context.h"

#include <time.h>

#include <atomic>
#include <cerrno>
#include <charconv>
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
#include <algorithm>
#include <array>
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

/// Smallest pixelation block allowed without --unsafe-debug. Pixelation with small blocks
/// keeps a lot of the face and can be partly reversed; a 1 px block is the input itself.
constexpr uint32_t kMinSafeBlock = 8;

enum class OnDetectorError { Full, Exit };
enum class Toggle { Auto, On, Off };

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
    uint32_t hold_grow_pct = 10;
    AnonParams anon;
    bool side_by_side = false;
    std::string csv;
    std::string dump, dump_raw;
    std::string record;
    int device = -1;
    bool validation = false;
    VkPresentModeKHR present_mode = VK_PRESENT_MODE_FIFO_KHR;
    bool quiet = false;
    std::string output;      // --output sink spec
    bool unsafe_debug = false;
    OnDetectorError on_detector_error = OnDetectorError::Full;
    uint32_t reconnect_s = 10;   // cameras: reopen for up to N s after frames stop (0 = off)
    Toggle capture_thread = Toggle::Auto;
    bool direct_upload = false;
    std::string event_log;
    uint32_t event_interval_s = 60;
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
        "  --pixfmt F          camera format: auto | yuyv | mjpeg | nv12 | yu12    [auto]\n"
        "                      (file input: yuyv, nv12 or yu12 raw frames)\n"
        "                      auto: YUYV if the camera offers the size, else MJPEG\n"
        "  --no-loop           stop at the end of a file instead of looping\n"
        "  --reconnect S       camera: when frames stop, reopen it for up to S s (0 = stop)  [10]\n"
        "  --capture-thread T  auto | on | off: capture (and MJPEG decode) on its own thread,\n"
        "                      overlapping detection and GPU work; auto = cameras only  [auto]\n"
        "  --record PATH       append every input frame to PATH (raw, NOT anonymized;\n"
        "                      needs --unsafe-debug)\n"
        "  --list-formats DEV  print the camera's pixel formats, sizes and frame rates\n"
        "\n"
        "what to hide\n"
        "  --detector SPEC     full | none | pattern | static:x,y,w,h[;x,y,w,h...] | yunet[:opts]\n"
        "                      or several joined with +, hiding the union (yunet+static:...)\n"
        "                      [pattern for --input test, otherwise full]\n"
        "                      'full' hides the whole frame, 'pattern' uses the test pattern's\n"
        "                      own subject rectangles, 'yunet' detects faces (ncnn; options\n"
        "                      model=DIR, gpu=N|cpu, fp16=0|1, score=0.6, nms=0.3);\n"
        "                      'none' hides nothing and needs --unsafe-debug\n"
        "  --on-detector-error A  full | exit: what to do when the detector fails on a\n"
        "                      frame; 'full' hides that whole frame                [full]\n"
        "  --pad N             grow every box by N pixels (N >= 0)                 [0]\n"
        "  --hold N            keep a box N frames after the detector loses it     [0]\n"
        "                      (it follows the box's last motion meanwhile)\n"
        "  --hold-grow P       a held box grows by P % of its size per missed frame [10]\n"
        "  --mode M            pixelate | blur | fill                              [pixelate]\n"
        "                      blur = block averages smoothed (as private as pixelate)\n"
        "  --block N           pixelation block size in pixels, 8-256              [16]\n"
        "  --fill R,G,B        fill colour, 0-255 each                             [0,0,0]\n"
        "  --outline           draw box borders (debug view)\n"
        "  --anon-kernel K     auto | serial | group (benchmarking; auto picks by block size)\n"
        "\n"
        "output\n"
        "  --output SPEC       also send every anonymized frame (YUYV) to a sink:\n"
        "                      file:PATH | file:- (stdout, e.g. into ffmpeg) |\n"
        "                      v4l2:/dev/videoN (v4l2loopback virtual camera)\n"
        "  --headless          no window\n"
        "  --side-by-side      show raw | anonymized (needs --unsafe-debug)\n"
        "  --present-mode M    fifo | mailbox | immediate                          [fifo]\n"
        "  --frames N          stop after N frames (0 = until the window closes)\n"
        "  --warmup N          frames excluded from the summary                    [100]\n"
        "  --csv PATH          per-frame timings (see docs/MEASUREMENT.md)\n"
        "  --dump PATH.ppm     save the last anonymized frame\n"
        "  --dump-raw PATH.ppm save the last frame before anonymization (needs --unsafe-debug)\n"
        "\n"
        "device\n"
        "  --list-devices      print Vulkan devices and exit\n"
        "  --device N          use device N from --list-devices                    [prefer discrete]\n"
        "  --validation        enable VK_LAYER_KHRONOS_validation\n"
        "  --direct-upload T   on | off: the GPU reads the frame straight from host-visible\n"
        "                      memory and the upload copy is skipped; meant for integrated\n"
        "                      GPUs (not yet measured there, so off by default)    [off]\n"
        "  --quiet             no per-second log lines\n"
        "\n"
        "operation\n"
        "  --config PATH       read options from PATH (\"key value\" lines, # comments);\n"
        "                      options on the command line come after and win\n"
        "  --event-log PATH    append JSON Lines events to PATH: start (settings), status\n"
        "                      every --event-interval s, detector errors, camera lost /\n"
        "                      reconnected, stop. No pixels and no box positions.\n"
        "  --event-interval S  seconds between status events (0 = none)          [60]\n"
        "\n"
        "debugging\n"
        "  --unsafe-debug      allow what shows or stores unanonymized frames or weakens\n"
        "                      anonymization: --side-by-side, --dump-raw, --record,\n"
        "                      --detector none, --block below 8, and the Space and S\n"
        "                      window keys. Only with people who agreed to be filmed.\n"
        "\n"
        "window keys: M mode, +/- block size, B outlines, Q/Esc quit;\n"
        "             with --unsafe-debug also Space anonymize on/off, S side-by-side");
}

bool parseRes(const std::string& s, uint32_t& w, uint32_t& h) {
    char tail = 0;
    return std::sscanf(s.c_str(), "%ux%u%c", &w, &h, &tail) == 2 && w > 0 && h > 0 && w <= 16384 && h <= 16384;
}

/// Whole-string unsigned integer in [lo, hi]; the error names the option.
uint64_t parseUint(const std::string& opt, const std::string& v, uint64_t lo, uint64_t hi) {
    uint64_t x = 0;
    const char* end = v.data() + v.size();
    const auto r = std::from_chars(v.data(), end, x);
    if (v.empty() || r.ec != std::errc() || r.ptr != end || x < lo || x > hi)
        throw std::runtime_error(opt + ": expected a whole number " +
                                 (hi == UINT64_MAX ? "(0 or more)"
                                                   : "from " + std::to_string(lo) + " to " + std::to_string(hi)) +
                                 ", got '" + v + "'");
    return x;
}

std::optional<Options> parse(int argc, char** argv) {
    // --config files are expanded in place; anything after them on the command line wins.
    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--config") {
            if (i + 1 >= argc) throw std::runtime_error("--config needs a value");
            for (auto& a : readConfigArgs(argv[++i])) args.push_back(std::move(a));
        } else {
            args.push_back(argv[i]);
        }
    }
    Options o;
    bool frames_set = false;
    const size_t argn = args.size();
    for (size_t i = 0; i < argn; ++i) {
        std::string a = args[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argn) throw std::runtime_error(a + " needs a value");
            return args[++i];
        };
        if (a == "-h" || a == "--help") { usage(); std::exit(0); }
        else if (a == "--list-devices") { VulkanContext::listDevices(); std::exit(0); }
        else if (a == "--list-formats") { V4l2Source::listFormats(val()); std::exit(0); }
        else if (a == "--input") o.input = val();
        else if (a == "--res") {
            if (!parseRes(val(), o.width, o.height)) throw std::runtime_error("--res: expected WxH, e.g. 1280x720");
        }
        else if (a == "--fps") o.fps = uint32_t(parseUint(a, val(), 0, 1000));
        else if (a == "--no-loop") o.loop = false;
        else if (a == "--reconnect") o.reconnect_s = uint32_t(parseUint(a, val(), 0, 86400));
        else if (a == "--direct-upload") {
            std::string m = val();
            if (m == "on") o.direct_upload = true;
            else if (m == "off") o.direct_upload = false;
            else throw std::runtime_error("bad --direct-upload (on | off)");
        }
        else if (a == "--capture-thread") {
            std::string m = val();
            if (m == "auto") o.capture_thread = Toggle::Auto;
            else if (m == "on") o.capture_thread = Toggle::On;
            else if (m == "off") o.capture_thread = Toggle::Off;
            else throw std::runtime_error("bad --capture-thread (auto | on | off)");
        }
        else if (a == "--pixfmt") {
            std::string f = val();
            if (f == "auto") o.pixfmt = PixFmt::Auto;
            else if (f == "yuyv") o.pixfmt = PixFmt::Yuyv;
            else if (f == "mjpeg") o.pixfmt = PixFmt::Mjpeg;
            else if (f == "nv12") o.pixfmt = PixFmt::Nv12;
            else if (f == "yu12" || f == "i420") o.pixfmt = PixFmt::Yu12;
            else throw std::runtime_error("bad --pixfmt (auto | yuyv | mjpeg | nv12 | yu12)");
        }
        else if (a == "--record") o.record = val();
        else if (a == "--detector") o.detector = val();
        else if (a == "--pad") o.pad = int32_t(parseUint(a, val(), 0, 4096));
        else if (a == "--hold") o.hold = uint32_t(parseUint(a, val(), 0, 1000));
        else if (a == "--hold-grow") o.hold_grow_pct = uint32_t(parseUint(a, val(), 0, 100));
        else if (a == "--on-detector-error") {
            std::string m = val();
            if (m == "full") o.on_detector_error = OnDetectorError::Full;
            else if (m == "exit") o.on_detector_error = OnDetectorError::Exit;
            else throw std::runtime_error("bad --on-detector-error (full | exit)");
        }
        else if (a == "--mode") {
            std::string m = val();
            if (m == "pixelate") o.anon.mode = AnonMode::Pixelate;
            else if (m == "fill") o.anon.mode = AnonMode::Fill;
            else if (m == "blur") o.anon.mode = AnonMode::Blur;
            else throw std::runtime_error("bad --mode (pixelate | blur | fill)");
        }
        else if (a == "--block") o.anon.block = uint32_t(parseUint(a, val(), 1, 256));
        else if (a == "--fill") {
            int r, g, b;
            char tail = 0;
            const std::string v = val();
            if (std::sscanf(v.c_str(), "%d,%d,%d%c", &r, &g, &b, &tail) != 3 || r < 0 || r > 255 || g < 0 ||
                g > 255 || b < 0 || b > 255)
                throw std::runtime_error("--fill: expected R,G,B with each from 0 to 255, got '" + v + "'");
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
        else if (a == "--frames") { o.frames = parseUint(a, val(), 0, UINT64_MAX); frames_set = true; }
        else if (a == "--warmup") o.warmup = parseUint(a, val(), 0, UINT64_MAX);
        else if (a == "--csv") o.csv = val();
        else if (a == "--dump") o.dump = val();
        else if (a == "--dump-raw") o.dump_raw = val();
        else if (a == "--device") o.device = int(parseUint(a, val(), 0, 64));
        else if (a == "--validation") o.validation = true;
        else if (a == "--quiet") o.quiet = true;
        else if (a == "--output") o.output = val();
        else if (a == "--unsafe-debug") o.unsafe_debug = true;
        else if (a == "--event-log") o.event_log = val();
        else if (a == "--event-interval") o.event_interval_s = uint32_t(parseUint(a, val(), 0, 86400));
        else throw std::runtime_error("unknown option " + a + " (see --help)");
    }
    if (o.width & 1u) throw std::runtime_error("--res width must be even");
    if (o.detector.empty()) o.detector = o.input == "test" ? "pattern" : "full";
    if (o.headless && !frames_set) o.frames = 600;

    // Everything that shows or stores raw frames, or weakens anonymization, is opt-in.
    if (!o.unsafe_debug) {
        auto refuse = [](const std::string& what) {
            throw std::runtime_error(what + " shows or stores unanonymized frames or weakens anonymization; "
                                            "add --unsafe-debug if that is intended (local debugging only)");
        };
        if (o.side_by_side) refuse("--side-by-side");
        if (!o.dump_raw.empty()) refuse("--dump-raw");
        if (!o.record.empty()) refuse("--record");
        if (o.detector == "none") refuse("--detector none");
        if (o.anon.mode != AnonMode::Fill && o.anon.block < kMinSafeBlock)
            refuse("--block " + std::to_string(o.anon.block) + " (below " + std::to_string(kMinSafeBlock) + " px)");
    }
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

const char* modeName(AnonMode m) { return m == AnonMode::Fill ? "fill" : m == AnonMode::Blur ? "blur" : "pixelate"; }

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
    double sink_ms = kNaN;            // --output: wait for this frame's GPU work + write to the sink
    uint32_t boxes = 0;
    bool presented = false;
    bool det_error = false;           // the detector failed; the whole frame was hidden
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
    std::signal(SIGPIPE, SIG_IGN);  // a closed --output pipe ends the run cleanly (EPIPE)

    // Event log first, so a failed start is recorded too. The stop event is written on
    // every way out of run(), errors included.
    std::unique_ptr<EventLog> events = o.event_log.empty() ? std::make_unique<EventLog>()
                                                           : std::make_unique<EventLog>(o.event_log);
    std::string stop_reason = "error";
    uint64_t total_frames = 0, det_errors = 0;
    struct StopEvent {
        EventLog& ev;
        const std::string& reason;
        const uint64_t &frames, &errors;
        ~StopEvent() {
            ev.write("stop", {{"reason", EventLog::str(reason)}, {"frames", EventLog::num(frames)},
                              {"detector_error_frames", EventLog::num(errors)}});
        }
    } stop_event{*events, stop_reason, total_frames, det_errors};
    try {

    std::unique_ptr<FrameSource> source = makeSource(o.input, o.width, o.height, o.fps, o.loop, o.pixfmt);
    if (source->live() && o.reconnect_s > 0) {
        source.reset();  // ReconnectingSource opens it again (and again after a drop)
        auto rs = std::make_unique<ReconnectingSource>(
            [=] { return makeSource(o.input, o.width, o.height, o.fps, o.loop, o.pixfmt); }, o.reconnect_s, &g_stop);
        EventLog* ev = events.get();
        rs->setEventHandler([ev](const std::string& e, const std::string& d) { ev->write(e, {{"detail", EventLog::str(d)}}); });
        source = std::move(rs);
    }
    const bool live = source->live();
    if (o.capture_thread == Toggle::On || (o.capture_thread == Toggle::Auto && live))
        source = std::make_unique<ThreadedSource>(std::move(source), /*drop_old=*/live);
    const uint32_t W = source->width(), H = source->height();
    if (W & 1u) throw std::runtime_error("source width must be even");
    auto detector = makeDetector(o.detector);
    detector->validate(W, H, source->hasGroundTruth());
    BoxHold hold(o.hold, float(o.hold_grow_pct) / 100.0f);
    const uint64_t pace_ns = (o.fps > 0 && !source->live()) ? 1000000000ull / o.fps : 0;
    uint64_t pace_start = 0;

    std::unique_ptr<FrameSink> sink;
    if (!o.output.empty()) sink = makeSink(o.output, W, H, o.fps);
    // With --output file:- the frames own stdout, so every log line goes to stderr.
    std::ostream& log = sink && sink->usesStdout() ? std::cerr : std::cout;
    std::FILE* logf = sink && sink->usesStdout() ? stderr : stdout;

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
    const auto& di = ctx.info();
    const bool direct = o.direct_upload;
    if (direct && !ctx.hasHostVisibleDeviceLocal())
        std::cerr << "[upload] note: no device-local host-visible memory; the GPU will read system memory\n";
    FramePipeline pipe(ctx, W, H, readback, sink != nullptr, direct);

    const std::string window_title = o.unsafe_debug ? "ObscuraRT [UNSAFE DEBUG]" : "ObscuraRT";
    log << "ObscuraRT " << OBSCURA_VERSION << " (" << OBSCURA_GIT_REV << ")\n"
        << "  device   : " << di.name << " (" << di.type << ", driver " << di.driver << ", Vulkan "
        << VK_API_VERSION_MAJOR(di.api_version) << "." << VK_API_VERSION_MINOR(di.api_version) << "."
        << VK_API_VERSION_PATCH(di.api_version) << ")\n"
        << "  input    : " << source->describe() << "\n"
        << "  detector : " << detector->name() << (o.pad ? " (pad " + std::to_string(o.pad) + " px)" : "")
        << (o.hold ? " (hold " + std::to_string(o.hold) + " frames, grow " + std::to_string(o.hold_grow_pct) + " %)" : "")
        << (pace_ns ? " (paced to " + std::to_string(o.fps) + " fps)" : "")
        << (o.on_detector_error == OnDetectorError::Full ? "" : " (exit on detector error)") << "\n"
        << "  upload   : " << (direct ? "direct (GPU reads host-visible memory, no copy)" : "staging copy") << "\n"
        << "  anonymize: " << modeName(o.anon.mode) << ", block " << o.anon.block << "\n"
        << "  output   : " << (presenter ? std::string("window, present mode ") + presenter->presentModeName()
                                         : std::string("headless"))
        << (sink ? " + " + sink->describe() : std::string()) << "\n"
        << "  GPU timestamps: "
        << (pipe.timestampsSupported() ? "yes (" + f3(di.timestamp_period_ns) + " ns/tick)" : "not supported")
        << "\n";
    if (o.unsafe_debug)
        log << "  WARNING  : --unsafe-debug is on: raw frames can be shown or stored. Local debugging only,\n"
               "             and only with people who agreed to be filmed.\n";
    if (detector->hidesNothing()) log << "  WARNING  : --detector none hides nothing\n";

    std::ofstream recording;
    if (!o.record.empty()) {
        recording.open(o.record, std::ios::binary | std::ios::app);
        if (!recording) throw std::runtime_error("cannot open --record file");
        log << "  recording raw (NOT anonymized) YUYV to " << o.record << "\n";
    }

    // Per-frame rows are streamed to the CSV as soon as their GPU timings are known, and
    // summarized in fixed memory, so a run can last for days without growing.
    std::ofstream csv;
    if (!o.csv.empty()) {
        csv.open(o.csv);
        if (!csv) throw std::runtime_error("cannot write " + o.csv);
        csv << "# obscura_rt " << OBSCURA_VERSION << " (" << OBSCURA_GIT_REV << ")\n"
            << "# date_utc: " << utcNow() << "\n"
            << "# device: " << di.name << " | type " << di.type << " | driver " << di.driver << " | vulkan "
            << VK_API_VERSION_MAJOR(di.api_version) << "." << VK_API_VERSION_MINOR(di.api_version) << "."
            << VK_API_VERSION_PATCH(di.api_version) << "\n"
            << "# kernel: " << kernelRelease() << "\n"
            << "# input: " << source->describe() << "\n"
            << "# detector: " << detector->name() << " | pad " << o.pad << " | hold " << o.hold << " | hold_grow " << o.hold_grow_pct
            << " | on_error " << (o.on_detector_error == OnDetectorError::Full ? "full" : "exit") << "\n"
            << "# pacing_fps: " << (pace_ns ? std::to_string(o.fps) : std::string("none")) << "\n"
            << "# anonymize: " << modeName(o.anon.mode) << " | block " << o.anon.block << "\n"
            << "# upload: " << (direct ? "direct" : "copy") << "\n"
            << "# output: " << (presenter ? std::string("window ") + presenter->presentModeName() : "headless")
            << (readback ? " + readback" : "") << (sink ? " + sink" : "") << "\n"
            << "# warmup_frames: " << o.warmup << "\n"
            << "# gpu_timestamps: " << (pipe.timestampsSupported() ? "yes" : "no") << "\n"
            << "frame,capture_ns,decode_ms,wait_slot_ms,staging_copy_ms,detect_ms,det_pre_ms,det_infer_ms,det_post_ms,"
               "record_submit_ms,capture_to_submit_ms,capture_to_present_submit_ms,gpu_upload_ms,gpu_convert_ms,"
               "gpu_anonymize_ms,gpu_output_ms,gpu_total_ms,boxes,presented,det_error,sink_ms\n";
    }

    struct Column {
        const char* name;
        double (*get)(const Row&);
        Reservoir values;
    };
    std::vector<Column> cols;
    cols.push_back({"gpu upload", [](const Row& r) { return r.gpu.valid ? r.gpu.upload_ms : kNaN; }, {}});
    cols.push_back({"gpu yuyv->rgba (raw + out)", [](const Row& r) { return r.gpu.valid ? r.gpu.convert_ms : kNaN; }, {}});
    cols.push_back({"gpu anonymize", [](const Row& r) { return r.gpu.valid ? r.gpu.anonymize_ms : kNaN; }, {}});
    cols.push_back({"gpu output (encode/blit/readback)", [](const Row& r) { return r.gpu.valid ? r.gpu.output_ms : kNaN; }, {}});
    cols.push_back({"gpu total", [](const Row& r) { return r.gpu.valid ? r.gpu.total_ms : kNaN; }, {}});
    cols.push_back({"cpu mjpeg decode", [](const Row& r) { return r.decode_ms; }, {}});
    cols.push_back({"cpu staging memcpy", [](const Row& r) { return r.staging_copy_ms; }, {}});
    cols.push_back({"cpu detect (total)", [](const Row& r) { return r.detect_ms; }, {}});
    cols.push_back({"  detect: preprocess", [](const Row& r) { return r.det_pre_ms; }, {}});
    cols.push_back({"  detect: inference", [](const Row& r) { return r.det_infer_ms; }, {}});
    cols.push_back({"  detect: decode + nms", [](const Row& r) { return r.det_post_ms; }, {}});
    cols.push_back({"cpu record + submit", [](const Row& r) { return r.record_submit_ms; }, {}});
    cols.push_back({"output sink (wait + write)", [](const Row& r) { return r.sink_ms; }, {}});
    cols.push_back({"capture -> submit", [](const Row& r) { return r.capture_to_submit_ms; }, {}});
    cols.push_back({"capture -> present submit", [](const Row& r) { return r.capture_to_present_submit_ms; }, {}});

    uint64_t measured = 0, first_submit_ns = 0, last_submit_ns = 0;
    double last_gpu_total = kNaN;
    auto finalize = [&](const Row& r) {
        ++total_frames;
        if (r.gpu.valid) last_gpu_total = r.gpu.total_ms;
        if (csv) {
            auto g = [&](double v) { return r.gpu.valid ? f3(v) : std::string(); };
            csv << r.frame << ',' << r.capture_ns << ',' << f3(r.decode_ms) << ',' << f3(r.wait_slot_ms) << ','
                << f3(r.staging_copy_ms) << ',' << f3(r.detect_ms) << ',' << f3(r.det_pre_ms) << ','
                << f3(r.det_infer_ms) << ',' << f3(r.det_post_ms) << ',' << f3(r.record_submit_ms) << ','
                << f3(r.capture_to_submit_ms) << ',' << f3(r.capture_to_present_submit_ms) << ','
                << g(r.gpu.upload_ms) << ',' << g(r.gpu.convert_ms) << ',' << g(r.gpu.anonymize_ms) << ','
                << g(r.gpu.output_ms) << ',' << g(r.gpu.total_ms) << ',' << r.boxes << ',' << (r.presented ? 1 : 0)
                << ',' << (r.det_error ? 1 : 0) << ',' << f3(r.sink_ms) << '\n';
        }
        if (r.frame < o.warmup) return;
        if (measured++ == 0) first_submit_ns = r.submit_ns;
        last_submit_ns = r.submit_ns;
        for (Column& c : cols) c.values.add(c.get(r));
    };

    // Rows wait here until their slot's GPU work is done (at most kFramesInFlight).
    std::array<std::optional<Row>, FramePipeline::kFramesInFlight> pending;
    auto collect = [&](const FramePipeline::Completed& c) {
        if (!c.has_frame) return;
        auto& p = pending[c.frame_id % FramePipeline::kFramesInFlight];
        if (!p || p->frame != c.frame_id) return;
        p->gpu = c.timings;
        finalize(*p);
        p.reset();
    };

    AnonParams anon = o.anon;
    bool sbs = o.side_by_side;
    std::vector<Box> boxes;
    const uint32_t min_block = o.unsafe_debug ? 4 : kMinSafeBlock;
    bool warned_keys = false;
    bool sink_closed = false;
    int64_t last_slot = -1;

    events->write("start",
                  {{"version", EventLog::str(std::string(OBSCURA_VERSION) + " (" + OBSCURA_GIT_REV + ")")},
                   {"device", EventLog::str(di.name)},
                   {"input", EventLog::str(source->describe())},
                   {"detector", EventLog::str(detector->name())},
                   {"on_detector_error", EventLog::str(o.on_detector_error == OnDetectorError::Full ? "full" : "exit")},
                   {"mode", EventLog::str(modeName(o.anon.mode))},
                   {"block", EventLog::num(uint64_t(o.anon.block))},
                   {"pad", EventLog::num(uint64_t(o.pad))},
                   {"hold", EventLog::num(uint64_t(o.hold))},
                   {"hold_grow_pct", EventLog::num(uint64_t(o.hold_grow_pct))},
                   {"window", EventLog::boolean(presenter != nullptr)},
                   {"output", sink ? EventLog::str(sink->describe()) : "null"},
                   {"stores_raw_frames", EventLog::boolean(!o.record.empty() || !o.dump_raw.empty())},
                   {"unsafe_debug", EventLog::boolean(o.unsafe_debug)}});
    const uint64_t status_ns = uint64_t(o.event_interval_s) * 1000000000ull;
    uint64_t status_t0 = monotonicNs(), status_frames = 0, status_boxes = 0, status_empty = 0, status_errors = 0;

    uint64_t last_log_ns = monotonicNs(), last_log_frame = 0;
    uint64_t frame = 0;
    stop_reason = "frame limit";
    for (; (o.frames == 0 || frame < o.frames); ++frame) {
        if (g_stop) { stop_reason = "signal"; break; }
        if (sink_closed) { stop_reason = "output closed"; break; }
        if (presenter) {
            InputEvents ev = presenter->poll();
            if (ev.quit) { stop_reason = "window closed"; break; }
            if ((ev.toggle_anon || ev.toggle_sbs) && !o.unsafe_debug) {
                if (!warned_keys)
                    log << "[keys] Space and S show unanonymized frames; start with --unsafe-debug to use them\n";
                warned_keys = true;
                ev.toggle_anon = ev.toggle_sbs = false;
            }
            if (ev.toggle_anon) anon.enabled = !anon.enabled;
            if (ev.toggle_outline) anon.outline = !anon.outline;
            if (ev.toggle_sbs) sbs = !sbs;
            if (ev.next_mode) anon.mode = AnonMode((uint32_t(anon.mode) + 1) % 3);  // pixelate -> fill -> blur
            if (ev.block_delta) anon.block = uint32_t(std::clamp<int>(int(anon.block) + ev.block_delta, int(min_block), 128));
            // M can switch a small fill-mode block back to pixelate or blur: keep the safe minimum.
            if (!o.unsafe_debug && anon.mode != AnonMode::Fill && anon.block < kMinSafeBlock) anon.block = kMinSafeBlock;
        }

        FrameRef fr;
        if (pace_ns) {  // replay a file / pattern at a camera-like rate
            if (frame == 0) pace_start = monotonicNs();
            const uint64_t due = pace_start + frame * pace_ns;
            timespec ts{time_t(due / 1000000000ull), long(due % 1000000000ull)};
            while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {}
        }
        if (!source->next(fr)) {
            stop_reason = g_stop ? "signal" : source->live() ? "input lost" : "input ended";
            break;
        }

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
        // If it fails, the whole frame is hidden (fail closed) unless --on-detector-error exit.
        FrameInfo info{fr.index, W, H, source->groundTruth(), fr.data};
        std::string det_error;
        if (!detectOrHideAll(*detector, info, hold, boxes, det_error)) {
            if (o.on_detector_error == OnDetectorError::Exit) throw std::runtime_error("detector: " + det_error);
            row.det_error = true;
            ++det_errors;
            if (det_errors <= 3 || det_errors % 100 == 0) {
                std::cerr << "[detector] frame " << frame << ": " << det_error << "; hiding the whole frame ("
                          << det_errors << " failed frame" << (det_errors == 1 ? "" : "s") << " so far)\n";
                events->write("detector_error", {{"frame", EventLog::num(frame)},
                                                 {"message", EventLog::str(det_error)},
                                                 {"count", EventLog::num(det_errors)}});
            }
        }
        source->release();
        padAndClip(boxes, o.pad, W, H);
        uint64_t t3 = monotonicNs();
        if (!row.det_error) {
            const DetectTimings dt = detector->lastTimings();
            if (dt.pre_ms >= 0) row.det_pre_ms = dt.pre_ms;
            if (dt.infer_ms >= 0) row.det_infer_ms = dt.infer_ms;
            if (dt.post_ms >= 0) row.det_post_ms = dt.post_ms;
        }

        VkCommandBuffer out_cmd = pipe.record(slot, frame, boxes, anon);
        bool show = presenter && presenter->acquire(slot);
        if (show) presenter->recordBlit(out_cmd, pipe.rawImage(slot), pipe.outImage(slot), sbs);
        pipe.finish(slot);
        if (show) pipe.submit(slot, presenter->acquireSemaphore(slot), presenter->renderSemaphore());
        else pipe.submit(slot);
        last_slot = slot;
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
        pending[slot] = row;

        // Output sink: wait for this frame (the GPU part is about a millisecond) and hand its
        // anonymized YUYV over at once, so the sink adds no frames of latency.
        if (sink) {
            const uint64_t s0 = monotonicNs();
            FramePipeline::Completed c = pipe.acquireSlot(slot);
            if (!sink->write(pipe.encodedOutput(slot), pipe.frameBytes())) {
                log << "[output] reader closed " << sink->describe() << "; stopping\n";
                sink_closed = true;
            }
            pending[slot]->sink_ms = ms(s0, monotonicNs());
            collect(c);
        }

        // Once a second: console line (headless) or window title.
        if (t5 - last_log_ns >= 1000000000ull) {
            double secs = double(t5 - last_log_ns) * 1e-9;
            double fps = double(frame + 1 - last_log_frame) / secs;
            std::ostringstream st;
            st << std::fixed << std::setprecision(1) << fps << " fps | GPU " << std::setprecision(2)
               << (std::isnan(last_gpu_total) ? 0.0 : last_gpu_total) << " ms | " << boxes.size() << " boxes | "
               << (anon.enabled ? modeName(anon.mode) : "OFF") << " " << anon.block << "px";
            if (det_errors) st << " | " << det_errors << " detector errors";
            if (presenter) presenter->setTitle(window_title + " | " + st.str());
            if (!o.quiet) log << "[" << frame + 1 << "] " << st.str() << "\n";
            last_log_ns = t5;
            last_log_frame = frame + 1;
        }

        // Event log status: what was hidden, not where. Frames without any box are worth
        // watching: with a working detector and people in view they should be rare.
        ++status_frames;
        status_boxes += boxes.size();
        status_empty += boxes.empty() ? 1 : 0;
        status_errors += det_error.empty() ? 0 : 1;
        if (status_ns && events->enabled() && t5 - status_t0 >= status_ns) {
            const double secs = double(t5 - status_t0) * 1e-9;
            events->write("status", {{"frames_total", EventLog::num(frame + 1)},
                                     {"frames", EventLog::num(status_frames)},
                                     {"fps", EventLog::num(double(status_frames) / secs)},
                                     {"mean_boxes", EventLog::num(double(status_boxes) / double(status_frames))},
                                     {"frames_without_boxes", EventLog::num(status_empty)},
                                     {"detector_error_frames", EventLog::num(status_errors)},
                                     {"gpu_ms", EventLog::num(last_gpu_total)}});
            status_t0 = t5;
            status_frames = status_boxes = status_empty = status_errors = 0;
        }
    }

    // Finish the frames still in flight, oldest first, so the CSV stays in frame order.
    pipe.waitIdle();
    std::vector<uint32_t> order;
    for (uint32_t s = 0; s < FramePipeline::kFramesInFlight; ++s)
        if (pending[s]) order.push_back(s);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return pending[a]->frame < pending[b]->frame; });
    for (uint32_t s : order) collect(pipe.acquireSlot(s));
    for (uint32_t s = 0; s < FramePipeline::kFramesInFlight; ++s) pipe.acquireSlot(s);

    if (readback && last_slot >= 0) {
        if (!o.dump.empty()) writePpm(o.dump, pipe.readback(uint32_t(last_slot)), W, H);
        if (!o.dump_raw.empty()) writePpm(o.dump_raw, pipe.readbackRaw(uint32_t(last_slot)), W, H);
    }

    // ---- summary over the measured window (after warm-up)
    log << "\nframes: " << total_frames << " total, " << measured << " measured (warm-up "
        << std::min<uint64_t>(o.warmup, total_frames) << ")";
    if (det_errors) log << ", detector failed on " << det_errors << " (whole frame hidden)";
    log << "\n";
    log.flush();
    if (measured >= 2) {
        std::fprintf(logf, "  %-34s %8s %8s %8s %8s\n", "[ms]", "mean", "p50", "p95", "p99");
        bool sampled = false;
        for (const Column& c : cols) {
            const Summary su = c.values.summary();
            if (su.n == 0) continue;
            sampled |= c.values.sampled();
            std::fprintf(logf, "  %-34s %8.3f %8.3f %8.3f %8.3f   (n=%zu)\n", c.name, su.mean, su.p50, su.p95, su.p99,
                         su.n);
        }
        if (sampled) std::fprintf(logf, "  (long run: statistics from a fixed-size random sample of the frames)\n");
        if (last_submit_ns > first_submit_ns)
            std::fprintf(logf, "  fps (submitted frames / wall time): %.1f\n",
                         double(measured - 1) / (double(last_submit_ns - first_submit_ns) * 1e-9));
        // The timestamp source is only known once frames arrived; repeat the input line.
        if (source->live()) std::fprintf(logf, "  input: %s\n", source->describe().c_str());
    }
    std::fflush(logf);

    if (csv) {
        csv.flush();
        if (!csv) throw std::runtime_error("writing " + o.csv + " failed");
        log << "wrote " << o.csv << "\n";
    }
    return 0;

    } catch (const std::exception& e) {
        stop_reason = std::string("error: ") + e.what();
        throw;
    }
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
