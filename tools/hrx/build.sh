#!/usr/bin/env bash
# Builds AMD's HRX runtime with its HIP library, for `superroc --runtime hrx`.
#
#   tools/hrx/build.sh [PREFIX]
#
# PREFIX defaults to lib/hrx beside bin/ of an installed Super Roc, or to
# build/hrx in a source tree. The source is the pinned commit of
# https://github.com/ROCm/hrx-system (Apache-2.0). Needs git, CMake 3.28,
# Ninja, Python 3.12 with venv, and the clang of ROCm 7.2. Takes about three
# minutes on 16 cores and 2 GB of disk. No root.
set -euo pipefail

commit=ca2bea57ff07ab64cc8ec3b6ce21e08dd39e349b
here=$(cd "$(dirname "$0")/../.." && pwd)
prefix=${1:-$here/build/hrx}
llvm=${ROCM_PATH:-/opt/rocm}/llvm/bin
work=${HRX_WORK:-$here/build/hrx-source}
jobs=${JOBS:-$(nproc)}

for tool in git cmake ninja python3 "$llvm/clang++"; do
  command -v "$tool" > /dev/null || { echo "missing: $tool" >&2; exit 1; }
done

mkdir -p "$work" "$prefix"
cd "$work"
if [ ! -d src/.git ]; then
  git init -q src
  git -C src remote add origin https://github.com/ROCm/hrx-system.git
fi
git -C src fetch -q --depth 1 origin "$commit"
git -C src checkout -q --force FETCH_HEAD
[ "$(git -C src rev-parse HEAD)" = "$commit" ]
# Our three changes: a program may write its kernels' constants, as in HIP; the
# worker that waits for the GPU sleeps instead of keeping a core busy; launches
# go to the GPU in recordings instead of one by one.
git -C src apply "$here/tools/hrx/constants.patch" \
  "$here/tools/hrx/completion.patch" "$here/tools/hrx/launches.patch"

# HRX's own checks run Python tools; they stay in a folder of their own.
[ -x venv/bin/python3 ] || python3 -m venv venv
export PATH=$work/venv/bin:$PATH
cd src
python3 dev.py cmake setup
python3 dev.py --cmake-build-dir "$work/build" cmake configure \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$llvm/clang" -DCMAKE_CXX_COMPILER="$llvm/clang++" \
  -DLIBHRX_BUILD=ON -DLIBHRX_BUILD_CTS=OFF -DLIBHRX_BUILD_PASSTHROUGH=OFF \
  -DLOOM_BUILD=OFF -DBUILD_SHARED_LIBS=OFF -DCMAKE_INSTALL_LIBDIR=lib \
  -DIREE_HAL_DRIVER_AMD_XDNA=OFF -DIREE_HAL_DRIVER_VULKAN=OFF
python3 dev.py --cmake-build-dir "$work/build" cmake build \
  hrx hrx-info libhrx_src_binding_hip_amdhip64 --parallel "$jobs"
rm -rf "$work/install"
cmake --install "$work/build" --prefix "$work/install" \
  --component HrxPublicDist > /dev/null
cp -a "$work"/install/lib/libamdhip64.so* "$prefix/"
cp LICENSE "$prefix/LICENSE-HRX"
echo "$commit + constants.patch + completion.patch + launches.patch" > "$prefix/COMMIT"
cp "$here"/tools/hrx/*.patch "$prefix/"
echo "HRX is in $prefix"
echo "Use it: SUPERROC_HRX_LIBRARY=$prefix/libamdhip64.so.7 superroc serve --runtime hrx ..."
