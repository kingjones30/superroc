#!/bin/bash
# gemma4-gate.sh — the gemma4 merge gate (PHASE2-SPEC section 6).
#
# Usage: gemma4-gate.sh BUILD_DIR [item ...]
#   items: 1 2 3 4 (default: 1 2 3 4). Further items join as their tools land.
# Environment:
#   GEMMA4_FILE    the 4-bit 102 artifact (required for item 2)
#   GEMMA4_TRACES  folder of cached CPU-reference exports and records (items
#                  2, 3); made on first use
#   GEMMA4_PROMPTS reference records folder (NAME.bin) for items 2 and 3
#   GEMMA4_GATE_RECORD  item 2's prompt record (default GEMMA4_PROMPTS/
#                  p2_chat.bin; one longer than the 1,024-row window covers it)
#   GEMMA4_BLOCKS  blocks of item 2 (default "0 5 29"; nightly: all 30)
#   GEMMA4_TWIN_FLAGS  CPU-twin numerics (CONTRACT 9.1)
#   GEMMA4_INJECT  item 2 with a deliberate engine defect (calibration only)
#   GEMMA4_TEACHER_PROMPTS  item 3's prompts (default p1_plain,p2_chat,p3_code)
#   GEMMA4_PPL_IDS item 4's ids (int32; long6k as a model turn)
#   GEMMA4_REF_PPL the reference engine's perplexity on those ids (25.0286)
#   GEMMA4_PPL_CTX item 4's context (default 4096; rows ctx/2 .. ctx-2 scored)
#
# Run inside one GPU ticket. Model-file steps run one at a time (-j 1).
# Every item prints one line `GATE <item> PASS|FAIL|PENDING: <detail>`; the
# script exits non-zero when any item fails.
set -u
B=${1:?usage: gemma4-gate.sh BUILD_DIR [item ...]}
shift
items=${*:-1 2 3 4}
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

# The CPU twin of the GPU decode path (CONTRACT 9.1): Q8_1 activations with an
# f32 scale, exact GELU, K/V stored F16, expert scale once. GEMMA4_TWIN_FLAGS
# overrides (a file whose GEMVs take other activations).
twin_flags() {
  echo "${GEMMA4_TWIN_FLAGS:---numerics float --act attn=q81 --act dense=q81 --act experts=q81 --gelu exact --kv-half}"
}
FLOAT_FLAGS="--numerics float --gelu exact --kv-half"

item2() {
  # Per-block isolation: every listed block of the GPU forward, fed the twin's
  # block input rows and K/V history, against the twin's traced tensors. Bar
  # per tensor: max(1e-4, 0.5 x the float floor's error), the floor being the
  # float numerics run on the twin's own block inputs (--replay-inputs).
  local file=${GEMMA4_FILE:-} traces=${GEMMA4_TRACES:-}
  local record=${GEMMA4_GATE_RECORD:-${GEMMA4_PROMPTS:-}/p2_chat.bin}
  local blocks=${GEMMA4_BLOCKS:-0 5 29}
  local gpu_test="$B/src/models/gemma4/gemma4_gpu_test"
  if [ ! -x "$gpu_test" ]; then
    say "2 PENDING: gemma4_gpu_test not built yet"
    return
  fi
  if [ -z "$file" ] || [ -z "$traces" ] || [ ! -s "$record" ]; then
    say "2 FAIL: GEMMA4_FILE, GEMMA4_TRACES and a record (GEMMA4_GATE_RECORD or GEMMA4_PROMPTS/p2_chat.bin) are required"
    fail=1
    return
  fi
  local rdir rname
  rdir=$(dirname "$record")
  rname=$(basename "$record" .bin)
  mkdir -p "$traces"
  if [ ! -s "$traces/blocks-$rname.bin" ] || [ ! -s "$traces/floor-$rname.bin" ]; then
    # shellcheck disable=SC2046
    "$B/gemma4_reference_test" "$file" --ref "$rdir" --prompts "$rname" \
      $(twin_flags) --expert-scale-applications 1 \
      --export-only "$blocks" \
      --export-blocks "$traces/blocks-$rname.bin" >"$traces/export-$rname.log" 2>&1
    # shellcheck disable=SC2086
    "$B/gemma4_reference_test" "$file" --ref "$rdir" --prompts "$rname" \
      $FLOAT_FLAGS --expert-scale-applications 1 \
      --replay-inputs "$traces/blocks-$rname.bin" --export-only "$blocks" \
      --export-blocks "$traces/floor-$rname.bin" >"$traces/floor-$rname.log" 2>&1
    if [ ! -s "$traces/blocks-$rname.bin" ] || [ ! -s "$traces/floor-$rname.bin" ]; then
      say "2 FAIL: CPU export failed ($traces/export-$rname.log, floor-$rname.log)"
      fail=1
      return
    fi
  fi
  local out
  out=$("$gpu_test" "$file" --block-gate "$traces/blocks-$rname.bin" \
    --floor "$traces/floor-$rname.bin" --blocks "$blocks" ${GEMMA4_INJECT:+--inject "$GEMMA4_INJECT"} 2>&1)
  local rc=$?
  echo "$out" | grep -E '^(BLOCK|STAGE) ' || true
  if [ $rc -ne 0 ]; then
    say "2 FAIL: $(echo "$out" | grep -E '^RESULT' | tail -1)"
    fail=1
  else
    say "2 PASS: $(echo "$out" | grep -E '^RESULT' | tail -1)"
  fi
}

item3() {
  # Teacher-forced decode steps (A4): the GPU over the twin's own records
  # (p1-p3), aggregate mean KL and top-1 against the bar = the CPU float
  # numerics teacher-forced over the same records (the floor).
  local file=${GEMMA4_FILE:-} traces=${GEMMA4_TRACES:-} prompts=${GEMMA4_PROMPTS:-}
  local names=${GEMMA4_TEACHER_PROMPTS:-p1_plain,p2_chat,p3_code}
  local gpu_test="$B/src/models/gemma4/gemma4_gpu_test"
  if [ -z "$file" ] || [ -z "$traces" ] || [ -z "$prompts" ]; then
    say "3 FAIL: GEMMA4_FILE, GEMMA4_TRACES and GEMMA4_PROMPTS are required"
    fail=1
    return
  fi
  mkdir -p "$traces/twin"
  local missing=0 n
  for n in ${names//,/ }; do
    [ -s "$traces/twin/$n.bin" ] || missing=1
  done
  if [ $missing -eq 1 ]; then
    # shellcheck disable=SC2046
    "$B/gemma4_reference_test" "$file" --ref "$prompts" --prompts "$names" \
      $(twin_flags) --expert-scale-applications 1 --save "$traces/twin" \
      >"$traces/twin.log" 2>&1
  fi
  local flog="$traces/floor-teacher-${names//,/-}.log"
  if [ ! -s "$flog" ] || ! grep -q '^RESULT' "$flog"; then
    # shellcheck disable=SC2086
    "$B/gemma4_reference_test" "$file" --ref "$traces/twin" --prompts "$names" \
      $FLOAT_FLAGS --expert-scale-applications 1 --forced \
      >"$flog" 2>&1
  fi
  local floor kl top1
  floor=$(grep -E '^RESULT' "$flog" | tail -1)
  kl=$(echo "$floor" | sed -nE 's/.*mean KL ([0-9.e+-]+).*/\1/p')
  top1=$(echo "$floor" | sed -nE 's/.*top1 ([0-9]+)\/([0-9]+).*/\1 \2/p' | awk '{printf "%.6f", $1/$2}')
  if [ -z "$kl" ] || [ -z "$top1" ]; then
    say "3 FAIL: no floor ($flog)"
    fail=1
    return
  fi
  local recs="" out rc
  for n in ${names//,/ }; do
    recs="$recs${recs:+,}$traces/twin/$n.bin"
  done
  out=$("$gpu_test" "$file" --teacher "$recs" --max-kl "$kl" --min-top1 "$top1" \
    --max-context 4096 2>&1)
  rc=$?
  echo "$out" | grep -E '^PROMPT ' || true
  if [ $rc -ne 0 ]; then
    say "3 FAIL: $(echo "$out" | grep -E '^RESULT' | tail -1)"
    fail=1
  else
    say "3 PASS: $(echo "$out" | grep -E '^RESULT' | tail -1)"
  fi
}

item4() {
  # Perplexity (CONTRACT 9.1.1, the binding quality bar): GPU (prompt pass
  # then decode steps, the serving path) within 0.5 % of the CPU twin, 1 % of
  # the CPU float numerics, 2 % of the reference engine (GEMMA4_REF_PPL);
  # prompt pass + steps against steps only within 0.5 %.
  local file=${GEMMA4_FILE:-} traces=${GEMMA4_TRACES:-} ids=${GEMMA4_PPL_IDS:-}
  local ref=${GEMMA4_REF_PPL:-} ctx=${GEMMA4_PPL_CTX:-4096}
  local gpu_test="$B/src/models/gemma4/gemma4_gpu_test"
  if [ -z "$file" ] || [ -z "$traces" ] || [ ! -s "$ids" ] || [ -z "$ref" ]; then
    say "4 FAIL: GEMMA4_FILE, GEMMA4_TRACES, GEMMA4_PPL_IDS and GEMMA4_REF_PPL are required"
    fail=1
    return
  fi
  mkdir -p "$traces"
  local tag mode
  for tag in twin float; do
    if [ "$tag" = twin ]; then mode=$(twin_flags); else mode=$FLOAT_FLAGS; fi
    if ! grep -q '^RESULT PPL' "$traces/ppl-$tag.log" 2>/dev/null; then
      # shellcheck disable=SC2086
      "$B/gemma4_reference_test" "$file" --ppl "$ids" --ctx "$ctx" --chunks 1 \
        --max-context "$ctx" $mode --expert-scale-applications 1 \
        >"$traces/ppl-$tag.log" 2>&1
    fi
  done
  local out
  out=$("$gpu_test" "$file" --ppl "$ids" --ctx "$ctx" --chunks 1 2>&1)
  echo "$out" | grep -E '^RESULT' || true
  local gpu steps twin flt
  gpu=$(echo "$out" | sed -nE 's/.*prompt pass \+ steps ppl ([0-9.]+).*/\1/p')
  steps=$(echo "$out" | sed -nE 's/.*steps only ppl ([0-9.]+).*/\1/p')
  twin=$(sed -nE 's/^RESULT PPL.* ppl ([0-9.]+),.*/\1/p' "$traces/ppl-twin.log")
  flt=$(sed -nE 's/^RESULT PPL.* ppl ([0-9.]+),.*/\1/p' "$traces/ppl-float.log")
  if [ -z "$gpu" ] || [ -z "$steps" ] || [ -z "$twin" ] || [ -z "$flt" ]; then
    say "4 FAIL: a perplexity is missing (gpu '$gpu' steps '$steps' twin '$twin' float '$flt')"
    fail=1
    return
  fi
  local verdict
  verdict=$(awk -v g="$gpu" -v s="$steps" -v t="$twin" -v f="$flt" -v r="$ref" 'function d(a,b){x=(a/b-1)*100; return x<0?-x:x}
    BEGIN { ok = d(g,t)<=0.5 && d(g,f)<=1 && d(g,r)<=2 && d(g,s)<=0.5;
      printf "%s: GPU %.4f; vs twin %.4f %.3f %% (<=0.5), vs float %.4f %.3f %% (<=1), vs reference engine %.4f %.3f %% (<=2), prompt pass vs steps only %.4f %.3f %% (<=0.5)", ok?"PASS":"FAIL", g, t, d(g,t), f, d(g,f), r, d(g,r), s, d(g,s) }')
  case $verdict in
    PASS*) say "4 $verdict" ;;
    *) say "4 $verdict"; fail=1 ;;
  esac
}

for i in $items; do
  case $i in
    1) item1 ;;
    2) item2 ;;
    3) item3 ;;
    4) item4 ;;
    *) say "$i PENDING: not in the script yet" ;;
  esac
done
exit $fail
