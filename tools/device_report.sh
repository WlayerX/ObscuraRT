#!/usr/bin/env bash
# Saves the context every benchmark result needs next to it:
#   tools/device_report.sh bench/results/<device-name>
# Writes device.txt (kernel, CPU, GPU, driver, power/thermal state) and vulkaninfo.txt.
set -euo pipefail

out="${1:?usage: $0 OUTPUT_DIR}"
mkdir -p "$out"

{
  echo "# ObscuraRT device report"
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "kernel: $(uname -srmo)"
  if [ -r /etc/os-release ]; then . /etc/os-release; echo "os: ${PRETTY_NAME:-unknown}"; fi
  echo "cpu: $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | sed 's/^ //' || echo unknown)"
  echo "cpu_cores: $(nproc)"
  echo "mem_total: $(grep MemTotal /proc/meminfo | awk '{print $2 " kB"}')"
  if command -v powerprofilesctl >/dev/null 2>&1; then echo "power_profile: $(powerprofilesctl get 2>/dev/null || echo unknown)"; fi
  if [ -r /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ]; then
    echo "cpu_governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo
    echo "## nvidia-smi"
    nvidia-smi --query-gpu=name,driver_version,pstate,power.draw,power.limit,temperature.gpu,clocks.gr,clocks.mem,memory.used,memory.total --format=csv 2>/dev/null || true
  fi
  if command -v vcgencmd >/dev/null 2>&1; then
    echo
    echo "## Raspberry Pi"
    vcgencmd get_throttled || true
    vcgencmd measure_temp || true
    vcgencmd measure_clock arm || true
  fi
} > "$out/device.txt"

if command -v vulkaninfo >/dev/null 2>&1; then
  vulkaninfo --summary > "$out/vulkaninfo.txt" 2>/dev/null || true
fi

echo "wrote $out/device.txt${out:+ and $out/vulkaninfo.txt}"
