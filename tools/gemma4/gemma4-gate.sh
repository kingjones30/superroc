#!/bin/bash
# gemma4-gate.sh — the gemma4 merge gate (PHASE2-SPEC section 6).
#
# Usage: gemma4-gate.sh BUILD_DIR [item ...]
#   items: 1 2 (default: 1 2). Further items join as their tools land.
# Environment:
#   GEMMA4_FILE    the 4-bit 102 artifact (required for item 2)
#   GEMMA4_TRACES  folder of cached CPU-reference traces (item 2); created on
#                  first use with gemma4_reference_test --sums
#   GEMMA4_PROMPTS reference records folder (NAME.bin) for item 2's prompts
#   GEMMA4_BLOCKS  blocks of item 2 (default "0 5 29"; nightly: all 30)
#   GEMMA4_EXPORT_FLAGS  CPU-reference numerics of item 2's export
#
# Run inside one GPU ticket. Model-file steps run one at a time (-j 1).
# Every item prints one line `GATE <item> PASS|FAIL|PENDING: <detail>`; the
# script exits non-zero when any item fails.
set -u
B=${1:?usage: gemma4-gate.sh BUILD_DIR [item ...]}
shift
items=${*:-1 2}
fail=0
say() { echo "GATE $*"; }

item1() {
  # Unit kernels on synthetic data (no model file), then the shared-kernel
  # tests whose old modes must stay bit-identical.
  local log
  log=$(mktemp)
  if ! (cd "$B" && ctest -j 1 -L gemma4_unit --output-on-failure) >"$log" 2>&1; then
    say "1 FAIL: gemma4_unit: $(grep -E 'tests passed|tests failed' "$log" | tail -1)"
    fail=1
    rm -f "$log"
    return
  fi
  local units
  units=$(grep -E 'tests passed' "$log" | tail -1)
  if ! (cd "$B" && ctest -j 1 -L gemma4_shared --output-on-failure) >"$log" 2>&1; then
    say "1 FAIL: gemma4_shared: $(grep -E 'tests passed|tests failed' "$log" | tail -1)"
    fail=1
    rm -f "$log"
    return
  fi
  say "1 PASS: unit ${units:-none registered}; shared $(grep -E 'tests passed' "$log" | tail -1)"
  rm -f "$log"
}

item2() {
  # Per-block isolation: every listed block of the GPU forward, fed the CPU
  # reference's block input rows and K/V history, against the CPU
  # reference's traced tensors (1e-4 relative, same expert ids).
  local file=${GEMMA4_FILE:-} traces=${GEMMA4_TRACES:-} prompts=${GEMMA4_PROMPTS:-}
  local blocks=${GEMMA4_BLOCKS:-0 5 29}
  local gpu_test="$B/src/models/gemma4/gemma4_gpu_test"
  if [ ! -x "$gpu_test" ]; then
    say "2 PENDING: gemma4_gpu_test not built yet"
    return
  fi
  if [ -z "$file" ] || [ -z "$traces" ] || [ -z "$prompts" ]; then
    say "2 FAIL: GEMMA4_FILE, GEMMA4_TRACES and GEMMA4_PROMPTS are required"
    fail=1
    return
  fi
  mkdir -p "$traces"
  if [ ! -s "$traces/blocks.bin" ]; then
    # The decode path's integer GEMVs quantize activations to Q8_1 blocks
    # (f32 scale) and the GELU is exact: the CPU reference runs the same
    # numerics, scale once. GEMMA4_EXPORT_FLAGS overrides (e.g. a file whose
    # GEMVs take f32 activations).
    local flags=${GEMMA4_EXPORT_FLAGS:---numerics float --act attn=q81 --act dense=q81 --act experts=q81 --gelu exact}
    # shellcheck disable=SC2086
    "$B/gemma4_reference_test" "$file" --ref "$prompts" --prompts p2_chat \
      $flags --expert-scale-applications 1 \
      --export-blocks "$traces/blocks.bin" >"$traces/export.log" 2>&1
    if [ ! -s "$traces/blocks.bin" ]; then
      say "2 FAIL: CPU trace export failed ($traces/export.log)"
      fail=1
      return
    fi
  fi
  local out
  out=$("$gpu_test" "$file" --block-gate "$traces/blocks.bin" \
    --blocks "$blocks" 2>&1)
  local rc=$?
  echo "$out" | grep -E '^BLOCK ' || true
  if [ $rc -ne 0 ]; then
    say "2 FAIL: $(echo "$out" | grep -E '^RESULT' | tail -1)"
    fail=1
  else
    say "2 PASS: $(echo "$out" | grep -E '^RESULT' | tail -1)"
  fi
}

for i in $items; do
  case $i in
    1) item1 ;;
    2) item2 ;;
    *) say "$i PENDING: not in the script yet" ;;
  esac
done
exit $fail
