#!/bin/bash
# Builds the NPU's program for our 4-bit weights: build.sh OUT [SET]
#
# SET is the step set, 1 to 4 (1 if left out). Set 1's image keeps the name
# levels.xclbin, the others are levels-setN.xclbin, each with its own
# manifest. Needs AMD's open tool chain for the array: mlir-aie (aiecc.py
# on PATH) and the core compiler (PEANO_INSTALL_DIR), in the versions the
# program was tested with; another version can build without an error and
# compute wrong numbers. Nothing here touches an NPU. The instruction
# streams are not built: the engine writes them itself
# (src/npu/level_stream.cpp).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
[ $# -ge 1 ] && [ $# -le 2 ] || { sed -n '2,11p' "$0"; exit 2; }
steps=${2:-1}
case $steps in
  1|2|3|4) ;;
  *) echo "build.sh: the step set is 1, 2, 3 or 4" >&2; exit 2 ;;
esac
: "${PEANO_INSTALL_DIR:?the folder of the core compiler}"
mkdir -p "$1"
out=$(cd "$1" && pwd)
include=$(cd "$(dirname "$(command -v aie-opt)")/.." && pwd)/include
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
for core in e o; do
  "$PEANO_INSTALL_DIR/bin/clang++" -O2 -std=c++20 \
    --target=aie2p-none-unknown-elf -Wno-parentheses -Wno-attributes \
    -Wno-macro-redefined -Wno-empty-body -DNDEBUG -DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16 \
    -DSUPERROC_STEP_SET=$steps \
    -I "$include" -c "$here/kernel/dequant_mm_$core.cc" -o "dequant_mm_$core.o"
done
if [ "$steps" -eq 1 ]; then
  image=levels.xclbin
  manifest=levels.manifest.json
  contents=levels.contents.sha256
else
  image=levels-set$steps.xclbin
  manifest=levels-set$steps.manifest.json
  contents=levels-set$steps.contents.sha256
fi
PYTHONDONTWRITEBYTECODE=1 python3 "$here/iron/dequant_mm_aie.py" > levels.mlir
aiecc.py --aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge \
  --alloc-scheme=basic-sequential --aie-generate-xclbin \
  --xclbin-name=$image levels.mlir > log 2>&1 || { tail -30 log; exit 1; }
# The engine writes a run's numbers to fixed addresses of the cores.
python3 "$here/check_rtp.py" "$work"
cp $image "$out/"
sum=$(sha256sum $image | cut -d' ' -f1)
echo "{\"xclbin\": {\"file\": \"$image\", \"sha256\": \"$sum\"}}" \
  > "$out/$manifest"
if command -v xclbinutil > /dev/null; then
  # The array's contents; the file around them differs from build to build.
  xclbinutil -q -i $image --dump-section AIE_PARTITION:JSON:part.json \
    --force > /dev/null
  sha256sum ./*.pdi | cut -d' ' -f1 | tee "$out/$contents"
fi
[ -z "${KEEP:-}" ] || { mkdir -p "$out/work"; cp levels.mlir "$out/work/"; find . -name core_0_2.elf -exec cp {} "$out/work/" \; ; }
