#!/usr/bin/env bash
# Test on a GGUF that fits the ordinary GPU path. No uploads or server.
set -euo pipefail
umask 077
if [[ $# != 1 || ! -f $1 ]]; then
  echo "Usage: bash check-split.sh /path/to/model.gguf" >&2
  exit 2
fi
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
temp=$(mktemp -d)
cleanup() {
  for f in normal split placement; do
    if [[ -f "$temp/$f" ]]; then unlink "$temp/$f"; fi
  done
  rmdir "$temp"
}
trap cleanup EXIT
unset SUPERROC_WEIGHT_MIB SUPERROC_GPU_LAYERS
"$root/superroc" --check-gpu
sha256sum -- "$1" | cut -d' ' -f1
for prompt in 'Name the capital of France. One word only.' 'What is 17 times 23?' 'Write Python to square an input.'; do
  args=(prompt -m "$1" -t 0 -n 24 -p "$prompt")
  "$root/superroc" "${args[@]}" | sed '/^\[Model Load\]:/d' >"$temp/normal"
  "$root/superroc" --weight-budget-mib "${TEST_WEIGHT_MIB:-256}" "${args[@]}" \
    2> "$temp/placement" | sed '/^\[Model Load\]:/d' >"$temp/split" || {
      cat "$temp/placement" >&2
      exit 1
    }
  grep -E '^\[placement\].* mapped_weight_bytes=[1-9]' "$temp/placement" ||
    { echo "No overflow tested. Reduce TEST_WEIGHT_MIB." >&2; exit 1; }
  grep -q '[^[:space:]]' "$temp/split"
  cmp "$temp/normal" "$temp/split"
  echo "PASS matched generated text for $prompt"
done
