#!/usr/bin/env bash
# Build ncnn (BSD-3-Clause) with Vulkan into third_party/ncnn-install, where CMake finds it.
#
#   tools/build_ncnn.sh            # pinned release
#   NCNN_TAG=20261020 tools/build_ncnn.sh
#
# Downloads about 145 MB (ncnn + its glslang submodule, shallow). Nothing is committed:
# third_party/ is git-ignored.
set -euo pipefail

TAG="${NCNN_TAG:-20261020}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/third_party/ncnn"
BUILD="$ROOT/third_party/ncnn-build"
PREFIX="$ROOT/third_party/ncnn-install"

if [ ! -d "$SRC/.git" ]; then
  git clone --depth 1 --branch "$TAG" https://github.com/Tencent/ncnn.git "$SRC"
fi
git -C "$SRC" submodule update --init --depth 1 glslang

cmake -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DNCNN_VULKAN=ON -DNCNN_BUILD_TOOLS=OFF -DNCNN_BUILD_EXAMPLES=OFF -DNCNN_BUILD_TESTS=OFF \
  -DNCNN_BUILD_BENCHMARK=ON -DNCNN_PYTHON=OFF
cmake --build "$BUILD" -j"$(nproc)"
cmake --install "$BUILD"

echo
echo "ncnn $TAG installed to $PREFIX"
echo "Re-run CMake for ObscuraRT; it should print: ncnn: enabled (..., Vulkan)"
echo "Then: ./build/obscura_selftest --ncnn-device 0"
