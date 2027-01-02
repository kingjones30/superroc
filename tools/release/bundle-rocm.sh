#!/bin/bash
# bundle-rocm.sh OUT_DIR [ROCM_PATH [PROGRAM]]
# Make the standalone runtime in an empty directory. Pass the installed program
# to check that the small hipBLAS library covers all its hipBLAS calls.
set -euo pipefail
export LC_ALL=C
out=${1:?output directory}
rocm=${2:-${ROCM_PATH:-/opt/rocm}}
program=${3:-}
here=$(cd "$(dirname "$0")" && pwd)

fail() { echo "bundle-rocm: $*" >&2; exit 1; }
mkdir -p "$out"
[[ -z $(ls -A "$out") ]] || fail "expected an empty directory: $out"

libs=(libamdhip64.so.7 librocblas.so.5 libhipblaslt.so.1 librocroller.so.1
      libroctx64.so.4 libamd_comgr.so.3 librocprofiler-register.so.0 libhsa-runtime64.so.1)
for lib in "${libs[@]}"; do
  cp -L "$rocm/lib/$lib" "$out/$lib"
done

"${CXX:-g++}" -O2 -std=c++20 -fPIC -shared -Wl,-soname,libhipblas.so.3 -Wl,-z,defs \
  -I"$rocm/include" -D__HIP_PLATFORM_AMD__ "$here/hipblas_small.cpp" \
  -L"$rocm/lib" -lrocblas -lamdhip64 -o "$out/libhipblas.so.3"

for lib in "${libs[@]}" libhipblas.so.3; do
  needed=$(readelf -d "$out/$lib" | sed -n 's/.*(NEEDED).*\[\([^]]*\)\].*/\1/p')
  for dep in $needed; do
    case "$dep" in
      libc.so.6|libm.so.6|libstdc++.so.6|libgcc_s.so.1|libdl.so.2|libpthread.so.0|librt.so.1|\
      libelf.so.1|libdrm.so.2|libdrm_amdgpu.so.1|libnuma.so.1|libz.so.1|libzstd.so.1|ld-linux-x86-64.so.2) ;;
      *) [[ $dep != */* && -f $out/$dep ]] || fail "$lib needs missing library $dep" ;;
    esac
  done
done

if [[ -n $program ]]; then
  # hipblasLt calls belong to the separate hipBLASLt library.
  imports=$(nm -D --undefined-only "$program" | awk '{sub(/@.*/, "", $NF); print $NF}' | sort -u)
  exports=$(nm -D --defined-only "$out/libhipblas.so.3" | awk '{print $NF}' | sort -u)
  for symbol in $imports; do
    case "$symbol" in
      hipblasLt*) continue ;;
      hipblas*) grep -Fxq "$symbol" <<< "$exports" || fail "libhipblas.so.3 lacks $symbol" ;;
    esac
  done
fi

for dir in rocblas/library hipblaslt/library; do
  mkdir -p "$out/$dir"
  for file in "$rocm/lib/$dir"/*; do
    name=${file##*/}
    if [[ $name =~ gfx[0-9][0-9a-f]* && ${BASH_REMATCH[0]} != gfx1151 ]]; then
      continue
    fi
    cp -L "$file" "$out/$dir/"
  done
done

mkdir -p "$out/licenses"
copy_license() {
  local soname=$1 project file
  shift
  for project in "$@"; do
    for file in "$rocm/share/doc/$project"/LICENSE{,.md,.txt}; do
      if [[ -s $file ]]; then
        cp -L "$file" "$out/licenses/$soname.${file##*/}"
        return
      fi
    done
  done
  fail "missing license for $soname"
}
copy_license libamdhip64.so.7 hip
copy_license libhipblaslt.so.1 hipblaslt
copy_license libroctx64.so.4 roctracer
copy_license librocprofiler-register.so.0 rocprofiler-register
copy_license librocblas.so.5 rocblas
copy_license libhipblas.so.3 hipblas
copy_license libamd_comgr.so.3 comgr amd_comgr
copy_license libhsa-runtime64.so.1 hsa-runtime64 hsa-rocr rocr-runtime

# ROCm 7.2 omits the rocRoller license. Keep the upstream text here so the
# release build works offline.
# https://raw.githubusercontent.com/ROCm/rocm-libraries/develop/shared/rocroller/LICENSE.md
cat > "$out/licenses/librocroller.so.1.LICENSE.md" <<'LICENSE'
MIT License

Copyright (C) Advanced Micro Devices, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
LICENSE
