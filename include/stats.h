// ObscuraRT - on-device video anonymization with Vulkan compute
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace obscura {

struct Summary {
    size_t n = 0;
    double mean = 0, p50 = 0, p95 = 0, p99 = 0, max = 0;
};

/// Nearest-rank percentiles over the samples (NaNs are ignored).
inline Summary summarize(std::vector<double> v) {
    v.erase(std::remove_if(v.begin(), v.end(), [](double x) { return std::isnan(x); }), v.end());
    Summary s;
    s.n = v.size();
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    double sum = 0;
    for (double x : v) sum += x;
    s.mean = sum / double(v.size());
    auto pct = [&](double p) {
        size_t rank = size_t(std::ceil(p / 100.0 * double(v.size())));
        return v[std::min(v.size() - 1, rank == 0 ? 0 : rank - 1)];
    };
    s.p50 = pct(50);
    s.p95 = pct(95);
    s.p99 = pct(99);
    s.max = v.back();
    return s;
}

/// Fixed-memory sample of a stream of values (reservoir sampling, algorithm R), so a run
/// that lasts days does not grow without bound. Up to `capacity` values the summary is
/// exact; past that it is computed from a uniform random sample of all values, with a
/// fixed seed so runs are repeatable. NaNs are ignored. `seen()` counts every value.
class Reservoir {
public:
    Reservoir() = default;
    explicit Reservoir(size_t capacity) : capacity_(capacity) {}
    void add(double v) {
        if (std::isnan(v)) return;
        ++seen_;
        if (sample_.size() < capacity_) {
            sample_.push_back(v);
            return;
        }
        const uint64_t j = std::uniform_int_distribution<uint64_t>(0, seen_ - 1)(rng_);
        if (j < capacity_) sample_[size_t(j)] = v;
    }
    uint64_t seen() const { return seen_; }
    bool sampled() const { return seen_ > capacity_; }
    Summary summary() const {
        Summary s = summarize(sample_);
        s.n = size_t(seen_);
        return s;
    }

private:
    size_t capacity_ = 131072;
    uint64_t seen_ = 0;
    std::vector<double> sample_;
    std::mt19937_64 rng_{0x0b5c'0a17ull};
};

}  // namespace obscura
