# Contributing

Issues, bug reports, benchmark results from your hardware, and design discussion are all welcome.

## Pull requests

**External pull requests cannot be merged yet.** ObscuraRT is AGPL-3.0, and a commercial license is planned (see the README). That can only work if contributors license their changes for relicensing, so a contributor license agreement (CLA) has to exist first. Until it does, please open an issue to discuss a change. If you've already written it, link a branch, and it will be credited.

## Benchmark results from your device

These are very welcome, as an issue:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build
tools/bench.sh <short-device-name> [--device N]
```

Attach `bench/results/<name>/` (CSVs, logs, `device.txt`, `vulkaninfo.txt`). Please don't edit numbers by hand; the summary is generated from the CSVs.

## Code

- C++20, Vulkan 1.2, Linux.
- `ctest` must pass. The self-test compares GPU output with `src/reference.cpp`, so if you change a shader, change the reference too.
- Run with `--validation` before you send a change. It should print no validation messages.
- Don't publish raw frames of people who did not agree to it, not even in issues.
