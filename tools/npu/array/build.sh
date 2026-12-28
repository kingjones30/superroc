#!/bin/bash
# Builds the NPU's programs: one image and one instruction stream per shape.
#
#   build.sh OUT [K...]     K = widths of the models' hidden state (default 5120)
#
# Needs a Python environment (active, or named by VENV) with the packages
# mlir_aie 1.4.3 and llvm-aie. Nothing here touches an NPU: every step names its
# target, and the directory of the devices may be hidden.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
[ $# -ge 1 ] || { sed -n '2,8p' "$0"; exit 2; }
mkdir -p "$1"
out=$(cd "$1" && pwd)
shift
widths=("$@")
[ ${#widths[@]} -gt 0 ] || widths=(5120)
# shellcheck disable=SC1091
[ -z "${VENV:-}" ] || source "$VENV/bin/activate"
PEANO_INSTALL_DIR=${PEANO_INSTALL_DIR:-$(python3 - <<'PY'
import os, site
for d in site.getsitepackages():
    if os.path.isdir(os.path.join(d, "llvm-aie")):
        print(os.path.join(d, "llvm-aie"))
PY
)}
export PEANO_INSTALL_DIR
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export IRON_CACHE_DIR=$work/cache

# What the image loads into the array: the programs of the cores and the
# settings of locks and transfers.
contents() { cat "$1"/image.prj/cdo_main/*.bin | sha256sum | cut -d' ' -f1; }

first=
for k in "${widths[@]}"; do
  for ((m = 1024; m <= 4096; m += 512)); do
    d=$work/$m-$k
    mkdir "$d"
    (cd "$d" && python3 "$here/gemm_array.py" --dev npu2 -M "$m" -K "$k" \
      --xclbin-path "$d/image.xclbin" --insts-path "$d/insts" > "$d/log" 2>&1) ||
      { tail -30 "$d/log"; echo "failed: $m rows, width $k"; exit 1; }
    if [ -z "$first" ]; then
      first=$(contents "$d")
      cp "$d/image.xclbin" "$work/gemm.xclbin"
    elif [ "$(contents "$d")" != "$first" ]; then
      echo "the image for $m rows and width $k is not the same as the first one"
      exit 1
    fi
    mv "$d/insts" "$work/gemm-${m}x$k.insts"
    rm -rf "$d"
    echo "$m rows, width $k"
  done
done

python3 - "$work" "$here" > "$work/programs.manifest.json" <<'PY'
import hashlib, importlib.metadata, json, pathlib, re, sys
work, here = map(pathlib.Path, sys.argv[1:])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
files = []
for p in work.glob("gemm-*.insts"):
    m, k = map(int, re.fullmatch(r"gemm-(\d+)x(\d+)\.insts", p.name).groups())
    files.append({"M": m, "K": k, "file": p.name, "sha256": sha(p)})
json.dump({
    "xclbin": {"file": "gemm.xclbin", "sha256": sha(work / "gemm.xclbin")},
    "built_from": {n: sha(here / n) for n in ("gemm_array.py", "gemm_kernel.cc")},
    "built_with": {n: importlib.metadata.version(n) for n in ("mlir_aie", "llvm-aie")},
    "files": sorted(files, key=lambda f: (f["K"], f["M"])),
}, sys.stdout, indent=1)
PY
cp "$work"/gemm.xclbin "$work"/gemm-*.insts "$work"/programs.manifest.json "$out"/
echo "programs in $out: $(ls "$out" | wc -l) files"
