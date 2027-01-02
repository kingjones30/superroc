#!/usr/bin/env bash
# Build just the requested architectures. No GPU, model files or network needed.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
cd "$root"
base=${BUILD_ROOT:-"$root/build/amd"}
dest=${BUNDLE_DIR:-"$base/bundle"}
rocm=${ROCM_PATH:-/opt/rocm}
if (( $# == 0 )); then
  echo "Usage: bash tools/amd/build.sh gfx1151 [gfx1100 ...]" >&2
  exit 2
fi
# Pack only an explicitly selected, clean directory. A stale binary from
# another revision must never be advertised as part of this build.
if [[ -d "$dest" && -n $(ls -A "$dest") ]]; then
  echo "Bundle directory is nonempty. Choose a fresh BUNDLE_DIR." >&2
  exit 2
fi
mkdir -p "$dest/share/superroc/eval" "$dest/share/superroc/models/minimax_h3"
install -m644 tests/models/deepseek_v4_flash/fixtures/antirez-ds4.json "$dest/share/superroc/eval/"
install -m644 src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json "$dest/share/superroc/models/minimax_h3/"
"${CXX:-c++}" -std=c++17 -D__HIP_PLATFORM_AMD__ -I"$rocm/include" tools/amd/detect.cpp \
  -L"$rocm/lib" -Wl,-rpath,"$rocm/lib" -lamdhip64 -o "$dest/detect-amd"
install -m755 tools/amd/launch.sh "$dest/superroc"
install -m755 tools/amd/check-split.sh "$dest/check-split.sh"
cp LICENSE NOTICE THIRD_PARTY_NOTICES.md docs/AMD-PREVIEW.md "$dest/"
cp -R licenses "$dest/"
mkdir -p "$dest/lemonade"
install -m755 tools/lemonade/setup.sh tools/lemonade/install.sh tools/lemonade/llama-server "$dest/lemonade/"
install -m644 tools/lemonade/superroc-models.json "$dest/lemonade/"
mkdir -p "$dest/lemonade/recipes"
install -m644 tools/lemonade/recipes/*.recipe.json "$dest/lemonade/recipes/"
for a in "$@"; do
  [[ $a =~ ^gfx[0-9]+$ ]] || exit 2
  b="$base/$a"
  map="-ffile-prefix-map=$root=superroc -ffile-prefix-map=$b=superroc/build"
  cmake -S . -B "$b" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DSUPERROC_RELOCATABLE=ON -DSUPERROC_RELEASE_VERSION="${PREVIEW_VERSION:-development}" \
    -DSUPERROC_REVISION="${PREVIEW_REVISION:-unknown}" \
    "-DCMAKE_C_FLAGS=$map" "-DCMAKE_CXX_FLAGS=$map" "-DCMAKE_HIP_FLAGS=$map" \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON "-DCMAKE_INSTALL_RPATH=\$ORIGIN/../lib;$rocm/lib" \
    -DCMAKE_EXE_LINKER_FLAGS=-Wl,--disable-new-dtags \
    -DCMAKE_PREFIX_PATH="$rocm" -DCMAKE_HIP_COMPILER="$rocm/lib/llvm/bin/clang++" \
    -DENGINE_ENABLE_HIP=ON -DBUILD_TESTING=ON -DSUPERROC_EXPERIMENTAL_AMD=ON \
    -DCMAKE_HIP_ARCHITECTURES="$a" -DGPU_TARGETS="$a"
  cmake --build "$b" --parallel "${JOBS:-8}" --target superroc superroc-amd-placement-test superroc-amd-layout-test superroc-amd-check32 superroc-amd-check64
  "$b/superroc-amd-layout-test"
  "$b/superroc-amd-placement-test"
  "$b/superroc" --version | tee "$dest/VERSION"
  mkdir -p "$dest/$a"
  for file in superroc superroc-amd-check32 superroc-amd-check64;do
    install -m755 "$b/$file" "$dest/$a/$file"
  done
done
# Match the regular Ubuntu release for systems with different ICU or image
# libraries. Keep the system OpenSSL and ROCm. This is optional for local builds.
if [[ ${BUNDLE_SYSTEM_LIBS:-0} == 1 ]]; then
  mkdir -p "$dest/lib"
  libs=(libicuuc.so.74 libicui18n.so.74 libicudata.so.74 libjpeg.so.8
        libpng16.so.16 libwebp.so.7 libsharpyuv.so.0)
  for lib in "${libs[@]}"; do
    install -m644 "${SUPERROC_SYSLIB_DIR:-/usr/lib/x86_64-linux-gnu}/$lib" "$dest/lib/$lib"
  done
  for pkg in libicu74 libjpeg-turbo8 libpng16-16t64 libwebp7 libsharpyuv0; do
    install -m644 "/usr/share/doc/$pkg/copyright" "$dest/licenses/$pkg.copyright"
  done
  for a in "$@"; do
    deps=$(env -u LD_LIBRARY_PATH ldd "$dest/$a/superroc")
    if grep -Fq 'not found' <<< "$deps"; then echo "$deps" >&2; exit 1; fi
    for lib in "${libs[@]}"; do
      grep -Fq "/../lib/$lib " <<< "$deps" || { echo "Unresolved local library: $lib" >&2; exit 1; }
    done
  done
fi
(cd "$dest" && find . -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >SHA256SUMS)
echo "Bundle: $dest"
