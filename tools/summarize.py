#!/usr/bin/env python3
"""Summarize obscura_rt --csv files into a Markdown table.

    python3 tools/summarize.py bench/results/<device>/*.csv

Warm-up frames (from the "# warmup_frames:" header) are excluded. Percentiles are
nearest-rank, the same as the in-program summary. Standard library only.
"""

import csv
import math
import sys
from pathlib import Path

COLUMNS = [
    ("decode_ms", "MJPEG decode (CPU)"),
    ("detect_ms", "detect (CPU)"),
    ("gpu_upload_ms", "upload"),
    ("gpu_convert_ms", "yuyv→rgba"),
    ("gpu_anonymize_ms", "anonymize"),
    ("gpu_output_ms", "output"),
    ("gpu_total_ms", "GPU total"),
    ("capture_to_submit_ms", "capture→submit"),
    ("capture_to_present_submit_ms", "capture→present submit"),
]


def pct(sorted_vals, p):
    if not sorted_vals:
        return math.nan
    rank = math.ceil(p / 100 * len(sorted_vals))
    return sorted_vals[min(len(sorted_vals) - 1, max(rank, 1) - 1)]


def load(path):
    meta, lines = {}, []
    with open(path, newline="") as f:
        for line in f:
            if line.startswith("#"):
                key, _, value = line[1:].strip().partition(":")
                if value:
                    meta[key.strip()] = value.strip()
            else:
                lines.append(line)
    rows = list(csv.DictReader(lines))
    warm = int(meta.get("warmup_frames", "0"))
    return meta, rows[warm:]


def fmt(v):
    return "–" if math.isnan(v) else f"{v:.3f}"


def main(paths):
    if not paths:
        print(__doc__)
        return 2
    print("| run | frames | " + " | ".join(f"{name} p50 / p95 (ms)" for _, name in COLUMNS) + " | fps |")
    print("|---|---:|" + "---:|" * len(COLUMNS) + "---:|")
    for p in paths:
        meta, rows = load(p)
        cells = []
        for col, _ in COLUMNS:
            vals = sorted(float(r[col]) for r in rows if r.get(col))
            cells.append(f"{fmt(pct(vals, 50))} / {fmt(pct(vals, 95))}" if vals else "–")
        # fps over the measured window, from submit times (capture_ns + capture_to_submit_ms)
        fps = math.nan
        t = [int(r["capture_ns"]) + float(r["capture_to_submit_ms"]) * 1e6 for r in rows if r.get("capture_to_submit_ms")]
        if len(t) > 1 and t[-1] > t[0]:
            fps = (len(t) - 1) / ((t[-1] - t[0]) * 1e-9)
        name = Path(p).parent.name + "/" + Path(p).stem
        fps_cell = "–" if math.isnan(fps) else f"{fps:.0f}"
        print(f"| {name} | {len(rows)} | " + " | ".join(cells) + f" | {fps_cell} |")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
