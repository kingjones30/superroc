#!/usr/bin/env bash
# Run the same two GPU probes as --gpu-report without building the engine.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
case "${1:-}" in
  gfx110[0-3]|gfx115[0-2]|gfx120[01]) target=$1 ;;
  *) echo "Usage: bash tools/amd/check-matrix.sh gfx1201" >&2; exit 2 ;;
esac
if [[ -n ${HSA_OVERRIDE_GFX_VERSION:-} ]]; then
  echo "Unset HSA_OVERRIDE_GFX_VERSION before checking the physical GPU." >&2
  exit 2
fi
hipcc="${ROCM_PATH:-/opt/rocm}/bin/hipcc"
if [[ ! -x $hipcc ]]; then hipcc=hipcc; fi
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
mkdir "$tmp/superroc"
sed "s/@SUPERROC_COMPILED_TARGET@/$target/g" src/core/amd/compiled_target.hpp.in \
  > "$tmp/superroc/compiled_target.hpp"
for wave in 32 64; do
  flags=()
  if [[ $wave == 64 ]]; then flags+=(-mwavefrontsize64); fi
  "$hipcc" -O3 -std=c++20 --offload-arch="$target" -I. -I"$tmp" \
    -DSR_TEST_WAVE="$wave" "${flags[@]}" tests/core/amd_matrix.hip -o "$tmp/check$wave"
  "$tmp/check$wave"
done
