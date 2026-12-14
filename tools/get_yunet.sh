#!/usr/bin/env bash
# Download YuNet (OpenCV Zoo, MIT) and convert it to ncnn with pnnx, into models/yunet/.
#
#   tools/get_yunet.sh
#
# Downloads: the ONNX model (227 KB) and its LICENSE from OpenCV Zoo, and the pnnx
# release binary (28 MB zip) if third_party/pnnx-dl has none. models/ and third_party/
# are git-ignored; the model is not committed.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/models/yunet"
PNNX_TAG="${PNNX_TAG:-20261020}"
PNNX_DIR="$ROOT/third_party/pnnx-dl/pnnx-$PNNX_TAG-linux"
ZOO="https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet"
RAW="https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/face_detection_yunet"
ONNX_SHA256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
# pnnx-20261020-linux.zip as published on 14 Dec 2026. Override both for another tag.
PNNX_SHA256="${PNNX_SHA256:-6cfff631178e02e62542e72bf14e0045dfce62095bbc1f633176e9c0778ab8a6}"

mkdir -p "$OUT"
if [ ! -f "$OUT/face_detection_yunet_2023mar.onnx" ]; then
  curl -fsSL -o "$OUT/face_detection_yunet_2023mar.onnx" "$ZOO/face_detection_yunet_2023mar.onnx"
  curl -fsSL -o "$OUT/LICENSE" "$RAW/LICENSE"
fi
echo "$ONNX_SHA256  $OUT/face_detection_yunet_2023mar.onnx" | sha256sum -c -

if [ ! -x "$PNNX_DIR/pnnx" ]; then
  mkdir -p "$ROOT/third_party/pnnx-dl"
  curl -fsSL -o "$ROOT/third_party/pnnx-dl/pnnx-$PNNX_TAG-linux.zip" \
    "https://github.com/pnnx/pnnx/releases/download/$PNNX_TAG/pnnx-$PNNX_TAG-linux.zip"
  # Verify before running anything from the archive.
  echo "$PNNX_SHA256  $ROOT/third_party/pnnx-dl/pnnx-$PNNX_TAG-linux.zip" | sha256sum -c - \
    || { rm -f "$ROOT/third_party/pnnx-dl/pnnx-$PNNX_TAG-linux.zip"; exit 1; }
  python3 -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" \
    "$ROOT/third_party/pnnx-dl/pnnx-$PNNX_TAG-linux.zip" "$ROOT/third_party/pnnx-dl"
  chmod +x "$PNNX_DIR/pnnx"
fi

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
cp "$OUT/face_detection_yunet_2023mar.onnx" "$WORK/yunet.onnx"
# fp16=0: keep fp32 weights. With pnnx's default fp16 weights the converted model drifts
# from the ONNX reference (score diff ~0.006); fp16 arithmetic is chosen at runtime instead.
(cd "$WORK" && "$PNNX_DIR/pnnx" yunet.onnx inputshape=[1,3,640,640] fp16=0 >/dev/null)
cp "$WORK/yunet.ncnn.param" "$WORK/yunet.ncnn.bin" "$OUT/"
echo "YuNet ncnn model written to $OUT (input in0: 1x3x640x640 BGR 0..255; outputs out0..out11 ="
echo "cls_8/16/32, obj_8/16/32, bbox_8/16/32, kps_8/16/32)"
