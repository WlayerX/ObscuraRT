#!/usr/bin/env bash
# Reproducible headless benchmark on the synthetic test pattern.
#   tools/bench.sh <device-name> [--device N]
# Writes bench/results/<device-name>/{device.txt,vulkaninfo.txt,*.csv,summary.md}.
# The pattern source is generated on the CPU each frame; GPU timings do not depend on it.
set -euo pipefail

name="${1:?usage: $0 DEVICE_NAME [extra obscura_rt args...]}"
shift
root="$(cd "$(dirname "$0")/.." && pwd)"
bin="$root/build/obscura_rt"
out="$root/bench/results/$name"
[ -x "$bin" ] || { echo "build first: cmake -S . -B build && cmake --build build -j"; exit 1; }

"$root/tools/device_report.sh" "$out"

for res in 1280x720 1920x1080; do
  for mode in pixelate blur fill; do
    tag="${res}-${mode}-full"
    "$bin" --headless --quiet --input test --res "$res" --detector full --mode "$mode" \
           --frames 1100 --warmup 100 --csv "$out/$tag.csv" "$@" > "$out/$tag.log"
    tag="${res}-${mode}-regions"
    "$bin" --headless --quiet --input test --res "$res" --detector pattern --mode "$mode" \
           --frames 1100 --warmup 100 --csv "$out/$tag.csv" "$@" > "$out/$tag.log"
  done
  # The --output encode pass (anonymized RGBA -> YUYV) and the sink write.
  tag="${res}-pixelate-regions-output"
  "$bin" --headless --quiet --input test --res "$res" --detector pattern --mode pixelate \
         --frames 1100 --warmup 100 --output file:/dev/null --csv "$out/$tag.csv" "$@" > "$out/$tag.log"
done

python3 "$root/tools/summarize.py" "$out"/*.csv | tee "$out/summary.md"
