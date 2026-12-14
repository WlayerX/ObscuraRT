// ObscuraRT - append-only JSON Lines event log and config file reader.
// Copyright (C) 2025-2026 Semih Taha Aksoy (WlayerX)
// SPDX-License-Identifier: AGPL-3.0-only

#include "event_log.h"

#include <sys/time.h>

#include <cerrno>
#include <cmath>
#include <cstring>
#include <ctime>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace obscura {

EventLog::EventLog(const std::string& path) {
    f_ = std::fopen(path.c_str(), "ae");
    if (!f_) throw std::runtime_error("cannot open event log " + path + ": " + std::strerror(errno));
}

EventLog::~EventLog() {
    if (f_) std::fclose(f_);
}

std::string EventLog::str(const std::string& s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", c);
                    o += buf;
                } else {
                    o += char(c);
                }
        }
    }
    return o + "\"";
}

std::string EventLog::num(double v) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream s;
    s.precision(6);
    s << v;
    return s.str();
}

void EventLog::write(const std::string& event, const Fields& fields) {
    if (!f_) return;
    timeval tv{};
    gettimeofday(&tv, nullptr);
    std::tm tm{};
    gmtime_r(&tv.tv_sec, &tm);
    char ts[96];
    std::snprintf(ts, sizeof ts, "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
                  tm.tm_hour, tm.tm_min, tm.tm_sec, int(tv.tv_usec / 1000));
    std::string line = "{\"time\":\"" + std::string(ts) + "\",\"event\":" + str(event);
    for (const auto& [k, v] : fields) line += "," + str(k) + ":" + v;
    line += "}\n";
    std::lock_guard<std::mutex> lock(mu_);
    std::fwrite(line.data(), 1, line.size(), f_);
    std::fflush(f_);
}

std::vector<std::string> readConfigArgs(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open config " + path);
    std::vector<std::string> args;
    std::string line;
    for (int no = 1; std::getline(in, line); ++no) {
        auto fail = [&](const std::string& why) {
            throw std::runtime_error(path + ":" + std::to_string(no) + ": " + why);
        };
        // strip comments outside quotes
        bool q = false;
        for (size_t i = 0; i < line.size(); ++i) {
            if (line[i] == '"') q = !q;
            else if (line[i] == '#' && !q) {
                line.resize(i);
                break;
            }
        }
        if (q) fail("unterminated quote");
        auto trim = [](std::string s) {
            const size_t a = s.find_first_not_of(" \t\r"), b = s.find_last_not_of(" \t\r");
            return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
        };
        line = trim(line);
        if (line.empty()) continue;
        size_t split = line.find_first_of(" \t=");
        std::string key = line.substr(0, split), value;
        if (split != std::string::npos) {
            value = trim(line.substr(split));
            if (!value.empty() && value[0] == '=') value = trim(value.substr(1));
        }
        if (key.rfind("--", 0) == 0) key = key.substr(2);
        if (key.empty() || key.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-") != std::string::npos)
            fail("bad key '" + key + "'");
        if (key == "config") fail("config files cannot include other config files");
        if (value.size() >= 2 && value.front() == '"' && value.back() == '"') value = value.substr(1, value.size() - 2);
        args.push_back("--" + key);
        if (!value.empty()) args.push_back(value);
    }
    return args;
}

}  // namespace obscura
