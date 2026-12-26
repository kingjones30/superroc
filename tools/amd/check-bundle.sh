#!/usr/bin/env bash
# Offline smoke test of an extracted bundle. No models, drivers or GPU needed.
set -euo pipefail
cd "${1:?Usage: bash tools/amd/check-bundle.sh /path/to/bundle}"
sha256sum --quiet -c SHA256SUMS
./superroc --help | grep -F -- '--gpu-report'
./superroc --help-placement | grep -F -- '--cpu-layers'
./superroc --version | cmp - VERSION
# An override is rejected on real inference. Exact help must stay offline.
HSA_OVERRIDE_GFX_VERSION=disabled ./superroc serve llm --help > /dev/null
HSA_OVERRIDE_GFX_VERSION=disabled ./superroc prompt -h > /dev/null
mapfile -t targets < <(./superroc --list-targets)
(( ${#targets[@]} > 0 ))
for target in "${targets[@]}"; do
  [[ $target =~ ^gfx[0-9]+$ ]]
  for exe in superroc superroc-amd-check32 superroc-amd-check64; do
    test -x "$target/$exe"
  done
done
reject() {
  local status=0
  ./superroc "$@" >/dev/null 2>&1 || status=$?
  [[ $status == 2 ]] || { echo "Unexpected exit $status for $1" >&2; exit 1; }
}
unset SUPERROC_GPU_LAYERS SUPERROC_WEIGHT_MIB
HSA_OVERRIDE_GFX_VERSION=disabled reject prompt -p --help
reject --gpu-layers -1 prompt
reject --gpu-layers auto serve
reject --weight-budget-mib 1.5 prompt
reject --weight-budget-mib 12
reject --weight-budget-mib 1 bench
SUPERROC_GPU_LAYERS=0 reject --weight-budget-mib 1 prompt
echo "PASS checksums, offline CLI, invalid options, ${#targets[@]} target directories"
