#!/bin/bash
# build-linux.sh SOURCE_DIR BUILD_DIR STAGE_DIR [VERSION]
# Builds the Linux x86_64 gfx1151 binary the way release packages are built and
# installs it under STAGE_DIR/usr/local (DESTDIR install, prefix /usr/local).
# VERSION (X.Y.Z) sets the release identity; without it the binary reports
# `Super Roc development (<revision>)`, as nightly builds do. The build uses the
# `release` preset; file names in diagnostics and debug information are mapped
# to `superroc/...`, so the binary carries no paths of the build machine. The
# installed binary looks for its own ICU/libjpeg libraries in ../lib relative to
# the binary, then for AMD libraries in ../lib/rocm/lib and /opt/rocm/lib,
# in that order.
# ROCM_PATH (default /opt/rocm) selects ROCm; JOBS sets the build parallelism;
# CCACHE=1 compiles through ccache.
set -euo pipefail
src=$(cd "${1:?source dir}" && pwd)
build=${2:?build dir}
stage=${3:?stage dir}
version=${4:-}
mkdir -p "$build" "$stage"
build=$(cd "$build" && pwd)
stage=$(cd "$stage" && pwd)
case "$build/" in "$src"/*) echo "build dir must be outside the source dir" >&2; exit 1 ;; esac

rocm=${ROCM_PATH:-/opt/rocm}
[ -x "$rocm/lib/llvm/bin/clang++" ] || { echo "no ROCm HIP compiler at $rocm/lib/llvm/bin/clang++ (set ROCM_PATH)" >&2; exit 1; }
export ROCM_PATH=$rocm

map="-ffile-prefix-map=$src=superroc -ffile-prefix-map=$build=superroc/build"
args=(-S "$src" -B "$build" --preset release -DSUPERROC_RELOCATABLE=ON -DCMAKE_INSTALL_PREFIX=/usr/local
  "-DCMAKE_HIP_COMPILER=$rocm/lib/llvm/bin/clang++" "-DCMAKE_PREFIX_PATH=$rocm"
  # Look for the standalone archive's AMD libraries before the system copy.
  # The usual archive has no lib/rocm directory, so the loader skips it.
  '-DCMAKE_INSTALL_RPATH=$ORIGIN/../lib:$ORIGIN/../lib/rocm/lib:/opt/rocm/lib'
  # Old-style DT_RPATH, not the default DT_RUNPATH: the run path is only searched
  # for the direct dependencies of the binary, and the ICU data library is a
  # dependency of libicuuc, not of the binary. DT_RPATH is searched for the whole
  # dependency tree, which is what makes the package's lib/ work as a unit.
  '-DCMAKE_EXE_LINKER_FLAGS=-Wl,--disable-new-dtags'
  "-DCMAKE_C_FLAGS=$map" "-DCMAKE_CXX_FLAGS=$map" "-DCMAKE_HIP_FLAGS=$map")
[ -n "$version" ] && args+=("-DSUPERROC_RELEASE_VERSION=$version")
[ "${CCACHE:-0}" = 1 ] && args+=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
  -DCMAKE_HIP_COMPILER_LAUNCHER=ccache)
cmake "${args[@]}"
cmake --build "$build" -j "${JOBS:-$(nproc)}"
rm -rf "${stage:?}/usr"
DESTDIR="$stage" cmake --install "$build"

bin="$stage/usr/local/bin/superroc"
if strings -n 8 "$bin" | grep -qF -e "$src" -e "$build"; then
  echo "the binary still names the build machine's source or build directory:" >&2
  strings -n 8 "$bin" | grep -F -e "$src" -e "$build" | sort | uniq -c | sort -rn | head -5 >&2
  exit 1
fi
"$bin" --version
