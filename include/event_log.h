// ObscuraRT - append-only JSON Lines event log (no pixels, no box coordinates).
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace obscura {

/// One JSON object per line, appended and flushed per event, so a deployment can show
/// when anonymization ran, with which settings, and when something went wrong (camera
/// lost, detector failing), without storing any image content. Thread-safe.
/// A default-constructed log is disabled and ignores every event.
class EventLog {
public:
    using Fields = std::vector<std::pair<std::string, std::string>>;  // value: raw JSON

    EventLog() = default;
    explicit EventLog(const std::string& path);  // throws if the file cannot be opened
    ~EventLog();
    EventLog(const EventLog&) = delete;
    EventLog& operator=(const EventLog&) = delete;

    bool enabled() const { return f_ != nullptr; }
    /// Writes {"time": "...Z", "event": event, ...fields}.
    void write(const std::string& event, const Fields& fields = {});

    static std::string str(const std::string& s);  // JSON string literal
    static std::string num(double v);              // JSON number (null for NaN / inf)
    static std::string num(uint64_t v) { return std::to_string(v); }
    static std::string boolean(bool b) { return b ? "true" : "false"; }

private:
    std::FILE* f_ = nullptr;
    std::mutex mu_;
};

/// Reads a config file of "key value" or "key = value" lines ('#' starts a comment) and
/// returns them as command-line arguments ("--key", "value"); a key alone is a flag.
/// Values may be quoted with double quotes. Throws with the line number on errors.
std::vector<std::string> readConfigArgs(const std::string& path);

}  // namespace obscura
