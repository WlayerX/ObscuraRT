// ObscuraRT - obscura_eval: how well does a detector hide the faces of a labelled set?
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only
//
//   obscura_eval --gt wider_face_val_bbx_gt.txt --images WIDER_val/images --detector yunet --pad 16
//
// Runs the same Detector, padding and clipping as obscura_rt on still JPEG images and
// reports, per face size: how many faces end up fully hidden (the privacy question),
// mean coverage, and the usual IoU >= 0.5 detection recall; plus how much of the image
// is hidden outside labelled faces. No pixels are written anywhere.

#include "detector.h"
#include "eval.h"
#include "mjpeg.h"
#include "stats.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

using namespace obscura;

namespace {

void usage() {
    std::puts(
        "obscura_eval - measure how well a detector hides labelled faces\n"
        "\n"
        "usage: obscura_eval --gt FILE --images DIR [options]\n"
        "  --gt FILE          WIDER FACE style ground truth (wider_face_val_bbx_gt.txt)\n"
        "  --images DIR       image root; each file name in --gt is relative to it (JPEG)\n"
        "  --detector SPEC    as for obscura_rt: full | static:... | yunet[:opts]   [yunet]\n"
        "  --pad N            grow every box by N pixels, as obscura_rt --pad        [0]\n"
        "  --full-coverage F  a face counts as hidden when this share is covered   [0.95]\n"
        "  --limit N          only the first N images\n"
        "  --csv PATH         one row per labelled face (image, box, size bucket, coverage, iou)\n"
        "\n"
        "Faces marked invalid in the ground truth are skipped. Odd image widths lose their\n"
        "last column (YUYV packs pixel pairs).");
}

uint64_t toU64(const std::string& opt, const std::string& v) {
    char* end = nullptr;
    const unsigned long long x = std::strtoull(v.c_str(), &end, 10);
    if (v.empty() || *end || v[0] == '-') throw std::runtime_error(opt + ": expected a whole number, got '" + v + "'");
    return x;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string gt, images, spec = "yunet", csv_path;
        int32_t pad = 0;
        uint64_t limit = 0;
        double full = 0.95;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto val = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
                return argv[++i];
            };
            if (a == "-h" || a == "--help") { usage(); return 0; }
            else if (a == "--gt") gt = val();
            else if (a == "--images") images = val();
            else if (a == "--detector") spec = val();
            else if (a == "--pad") pad = int32_t(toU64(a, val()));
            else if (a == "--limit") limit = toU64(a, val());
            else if (a == "--full-coverage") {
                full = std::stod(val());
                if (!(full > 0.0 && full <= 1.0)) throw std::runtime_error("--full-coverage must be in (0, 1]");
            }
            else if (a == "--csv") csv_path = val();
            else throw std::runtime_error("unknown option " + a + " (see --help)");
        }
        if (gt.empty() || images.empty()) {
            usage();
            return 2;
        }
        if (!mjpegSupported()) throw std::runtime_error("obscura_eval needs a build with libturbojpeg");

        std::ifstream gt_in(gt);
        if (!gt_in) throw std::runtime_error("cannot open " + gt);
        const std::vector<LabelledImage> set = parseWiderGt(gt_in);
        auto detector = makeDetector(spec);
        if (detector->hidesNothing()) std::fprintf(stderr, "note: --detector %s hides nothing\n", spec.c_str());

        std::ofstream csv;
        if (!csv_path.empty()) {
            csv.open(csv_path);
            if (!csv) throw std::runtime_error("cannot write " + csv_path);
            csv << "image,x,y,w,h,bucket,coverage,best_iou\n";
        }

        EvalStats stats;
        stats.full_coverage = full;
        Reservoir detect_ms;
        MjpegDecoder dec;
        BoxHold no_hold(0);
        std::vector<uint8_t> file, yuyv;
        std::vector<Box> boxes;
        uint64_t skipped = 0, n = 0;
        for (const LabelledImage& img : set) {
            if (limit && n >= limit) break;
            ++n;
            const std::string path = images + "/" + img.path;
            std::ifstream f(path, std::ios::binary);
            if (!f) {
                if (skipped++ < 5) std::fprintf(stderr, "skip %s: cannot open\n", path.c_str());
                continue;
            }
            file.assign(std::istreambuf_iterator<char>(f), {});
            uint32_t w = 0, h = 0;
            if (!dec.probe(file.data(), file.size(), w, h) || w < 2 || h < 1) {
                if (skipped++ < 5) std::fprintf(stderr, "skip %s: %s\n", path.c_str(), dec.error().c_str());
                continue;
            }
            w &= ~1u;
            yuyv.resize(size_t(w) * h * 2);
            if (!dec.decodeCropped(file.data(), file.size(), w, h, yuyv.data())) {
                if (skipped++ < 5) std::fprintf(stderr, "skip %s: %s\n", path.c_str(), dec.error().c_str());
                continue;
            }
            FrameInfo info{n - 1, w, h, nullptr, yuyv.data()};
            const auto t0 = std::chrono::steady_clock::now();
            std::string err;
            if (!detectOrHideAll(*detector, info, no_hold, boxes, err))
                std::fprintf(stderr, "%s: detector error (%s), whole image hidden\n", img.path.c_str(), err.c_str());
            detect_ms.add(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            padAndClip(boxes, pad, w, h);
            stats.add(w, h, img.faces, boxes);
            if (csv)
                for (const Box& face : img.faces) {
                    if (face.cls == 1) continue;
                    float best = 0;
                    for (const Box& b : boxes) best = std::max(best, iou(face, b));
                    csv << img.path << ',' << face.x0 << ',' << face.y0 << ',' << face.x1 - face.x0 << ','
                        << face.y1 - face.y0 << ',' << sizeBucketName(sizeBucket(face)) << ','
                        << coverage(face, boxes) << ',' << best << '\n';
                }
            if (n % 200 == 0) std::fprintf(stderr, "  %llu images\n", (unsigned long long)n);
        }

        std::printf("detector : %s (pad %d px)\n", detector->name().c_str(), pad);
        std::printf("images   : %llu evaluated, %llu skipped\n", (unsigned long long)stats.images,
                    (unsigned long long)skipped);
        std::printf("\n| face height | faces | fully hidden (>= %.0f%%) | mean coverage | detected (IoU >= 0.5) |\n",
                    full * 100.0);
        std::printf("|---|---:|---:|---:|---:|\n");
        auto row = [](const char* name, const EvalStats::Bucket& b) {
            if (b.faces == 0) {
                std::printf("| %s | 0 | – | – | – |\n", name);
                return;
            }
            const double nf = double(b.faces);
            std::printf("| %s | %llu | %.1f%% | %.1f%% | %.1f%% |\n", name, (unsigned long long)b.faces,
                        100.0 * b.hidden / nf, 100.0 * b.coverage_sum / nf, 100.0 * b.detected / nf);
        };
        for (int i = 0; i < kSizeBuckets; ++i) row(sizeBucketName(i), stats.buckets[size_t(i)]);
        row("**all**", stats.total());
        if (stats.image_area > 0)
            std::printf("\nhidden area: %.1f%% of all image pixels, %.1f%% outside labelled faces; %.2f boxes per image\n",
                        100.0 * stats.hidden_area / stats.image_area,
                        100.0 * stats.hidden_outside_faces / stats.image_area,
                        double(stats.boxes) / double(std::max<uint64_t>(stats.images, 1)));
        const Summary d = detect_ms.summary();
        if (d.n) std::printf("detect: p50 %.2f ms, p95 %.2f ms (CPU wall clock, image sizes vary)\n", d.p50, d.p95);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
