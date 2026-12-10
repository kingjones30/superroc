#!/bin/bash
# gemma4-gate.sh — the gemma4 merge gate (PHASE2-SPEC section 6).
#
# Usage: gemma4-gate.sh BUILD_DIR [item ...]
#   items: 1 2 3 4 5 6 (default: 1 2 3 4 5). Further items join as their tools land.
# Environment:
#   GEMMA4_FILE    the 4-bit 102 artifact (required for items 2 and 6)
#   GEMMA4_TRACES  folder of cached CPU-reference exports and records (items
#                  2, 3, 6); made on first use
#   GEMMA4_PROMPTS reference records folder (NAME.bin) for items 2 and 3
#   GEMMA4_GATE_RECORD  item 2's prompt record (default GEMMA4_PROMPTS/
#                  p2_chat.bin; one longer than the 1,024-row window covers it)
#   GEMMA4_BLOCKS  blocks of item 2 (default "0 5 29"; nightly: all 30)
#   GEMMA4_IDS_6   item 6's long raw-ids prompt (int32 ids, one per row).
#                  Item 6 runs on in-turn text (coordinator ruling): the ids
#                  are a model turn, not plain prose.
#   GEMMA4_ROWS_FROM_6  item 6's first exported row (default: ids rows - 256,
#                  the last 256 rows of the prompt)
#   GEMMA4_BLOCKS_6  blocks of item 6 (default "0 5 11 29")
#   GEMMA4_TWIN_FLAGS  CPU-twin numerics (CONTRACT 9.1)
#   GEMMA4_INJECT  item 2 with a deliberate engine defect (calibration only)
#   GEMMA4_TEACHER_PROMPTS  item 3's prompts (default p1_plain,p2_chat,
#                  p3_code,p4_long,p5_window: the ruled five-prompt set)
#   GEMMA4_PPL_IDS items 4 and 5: space-separated id files (int32), one
#                  sequence each, >= 4, both card corpora as model turns
#   GEMMA4_REF_PPL the reference engine's aggregate perplexity on those ids
#   GEMMA4_PPL_CTX item 4's context (default 4096; rows ctx/2 .. ctx-2 scored)
#
# Run inside one GPU ticket. Model-file steps run one at a time (-j 1).
# Every item prints one line `GATE <item> PASS|FAIL|PENDING: <detail>`; the
# script exits non-zero when any item fails.
set -u
B=${1:?usage: gemma4-gate.sh BUILD_DIR [item ...]}
shift
items=${*:-1 2 3 4 5}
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
  local names=${GEMMA4_TEACHER_PROMPTS:-p1_plain,p2_chat,p3_code,p4_long,p5_window}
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
  # Perplexity (CONTRACT 9.1.3, the binding quality bar) over the sequences
  # in GEMMA4_PPL_IDS (at least 4 of ctx tokens, rows ctx/2 .. ctx-2 scored,
  # both card corpora), on the AGGREGATE (mean nll over all scored rows):
  #  (a) both GPU paths (prompt pass then steps; steps only) inside the
  #      envelope of the CPU variants (twin, float + F16 K/V, float f32 K/V)
  #      widened by 0.25 % on each side; a miss is a finding, not noise;
  #  (b) both GPU paths within 1 % of the reference engine (GEMMA4_REF_PPL,
  #      its aggregate on the same ids);
  #  (c) the two GPU paths within 0.5 % of each other, and the last-row KL of
  #      the prompt pass against steps at 16 .. 2049 tokens <= 2e-2 with the
  #      same top token at every length.
  local file=${GEMMA4_FILE:-} traces=${GEMMA4_TRACES:-} seqs=${GEMMA4_PPL_IDS:-}
  local ref=${GEMMA4_REF_PPL:-} ctx=${GEMMA4_PPL_CTX:-4096}
  local gpu_test="$B/src/models/gemma4/gemma4_gpu_test"
  if [ -z "$file" ] || [ -z "$traces" ] || [ -z "$seqs" ] || [ -z "$ref" ]; then
    say "4 FAIL: GEMMA4_FILE, GEMMA4_TRACES, GEMMA4_PPL_IDS and GEMMA4_REF_PPL are required"
    fail=1
    return
  fi
  mkdir -p "$traces"
  local n=0 ids tag mode name sums=""
  for ids in $seqs; do
    n=$((n + 1))
    name=$(basename "$ids" .bin)
    for tag in twin float floatf32; do
      case $tag in
        twin) mode=$(twin_flags) ;;
        float) mode=$FLOAT_FLAGS ;;
        floatf32) mode="--numerics float --gelu exact" ;;
      esac
      if ! grep -q '^RESULT PPL' "$traces/ppl-$tag-$name.log" 2>/dev/null; then
        # shellcheck disable=SC2086
        "$B/gemma4_reference_test" "$file" --ppl "$ids" --ctx "$ctx" --chunks 1 \
          --max-context "$ctx" $mode --expert-scale-applications 1 \
          >"$traces/ppl-$tag-$name.log" 2>&1
      fi
      sums="$sums $tag $(sed -nE 's/^RESULT PPL.* mean nll ([0-9.]+),.*/\1/p' "$traces/ppl-$tag-$name.log")"
    done
    "$gpu_test" "$file" --ppl "$ids" --ctx "$ctx" --chunks 1 >"$traces/ppl-gpu-$name.log" 2>&1
    sums="$sums gpu $(sed -nE 's/.*prompt pass \+ steps ppl ([0-9.]+).*/\1/p' "$traces/ppl-gpu-$name.log")"
    sums="$sums steps $(sed -nE 's/.*steps only ppl ([0-9.]+).*/\1/p' "$traces/ppl-gpu-$name.log")"
    echo "PPL $name: $(grep -h '^RESULT PPL' "$traces"/ppl-*-"$name".log | sed -nE 's/.* ppl ([0-9.]+),.*/\1/p' | tr '\n' ' ')| $(grep '^RESULT ppl' "$traces/ppl-gpu-$name.log")"
  done
  local first
  first=$(echo "$seqs" | awk '{print $1}')
  local pvs
  pvs=$("$gpu_test" "$file" --prompt-vs-step "$first" --lens "16 64 256 1000 1024 1025 1100 2049" 2>&1)
  echo "$pvs" | grep -E '^PVS' || true
  local verdict
  verdict=$( { echo "$sums"; echo "$pvs" | grep -E '^PVS'; } | awk -v n="$n" -v r="$ref" '
    NR == 1 { for (i = 1; i < NF; i += 2) { k = $i; v = $(i + 1);
                if (k == "gpu" || k == "steps") s[k] += log(v); else s[k] += v; c[k]++ } next }
    /^PVS/ { kl = $7 + 0; if (kl > klmax) klmax = kl; if ($0 ~ /DIFFERS/) differ++; pv++ }
    function d(a, b) { x = (a / b - 1) * 100; return x < 0 ? -x : x }
    END {
      if (c["twin"] != n || c["float"] != n || c["floatf32"] != n || c["gpu"] != n || c["steps"] != n || pv != 8) {
        print "FAIL: missing results"; exit }
      t = exp(s["twin"] / n); f = exp(s["float"] / n); f32 = exp(s["floatf32"] / n)
      g = exp(s["gpu"] / n); st = exp(s["steps"] / n)
      lo = t; if (f < lo) lo = f; if (f32 < lo) lo = f32
      hi = t; if (f > hi) hi = f; if (f32 > hi) hi = f32
      lo = lo * 0.9975; hi = hi * 1.0025
      a = g >= lo && g <= hi && st >= lo && st <= hi
      b = d(g, r) <= 1 && d(st, r) <= 1
      cc = d(g, st) <= 0.5 && klmax <= 2e-2 && differ == 0
      printf "%s: %d sequences; GPU %.4f, steps only %.4f; (a) envelope [%.4f, %.4f] (twin %.4f, float+F16 %.4f, float f32 %.4f) %s; (b) reference engine %.4f: %.3f %% / %.3f %% %s; (c) paths %.3f %%, last-row KL max %.2e, top-1 differs %d %s",
        (a && b && cc) ? "PASS" : "FAIL", n, g, st, lo, hi, t, f, f32, a ? "ok" : "MISS (a finding)",
        r, d(g, r), d(st, r), b ? "ok" : "MISS", d(g, st), klmax, differ, cc ? "ok" : "MISS" }')
  case $verdict in
    PASS*) say "4 $verdict" ;;
    *) say "4 $verdict"; fail=1 ;;
  esac
}

item5() {
  # Session state (A6): snapshot, restore (cold and over a warm session) and
  # rollback replay bit-identical logits; refusals fail closed.
  local file=${GEMMA4_FILE:-} seqs=${GEMMA4_PPL_IDS:-}
  local gpu_test="$B/src/models/gemma4/gemma4_gpu_test"
  local first out rc
  first=$(echo "$seqs" | awk '{print $1}')
  if [ -z "$file" ] || [ ! -s "$first" ]; then
    say "5 FAIL: GEMMA4_FILE and GEMMA4_PPL_IDS are required"
    fail=1
    return
  fi
  out=$("$gpu_test" "$file" --state "$first" --starts "300 1100 2100" 2>&1)
  rc=$?
  echo "$out" | grep -E '^STATE' || true
  if [ $rc -ne 0 ]; then
    say "5 FAIL: $(echo "$out" | grep -E '^RESULT' | tail -1)"
    fail=1
  else
    say "5 PASS: $(echo "$out" | grep -E '^RESULT' | tail -1)"
  fi
}

item6() {
  # The long-window stage: item 2's BlockGate (its stage checks and bars) on
  # rows at DEPTH. The twin exports the tail of a long raw-ids prompt
  # (GEMMA4_IDS_6) at GEMMA4_ROWS_FROM_6, the float floor replays the twin
  # file, and the gate compares with item 2's per-tensor bar, ids rule and
  # the CONTRACT 9.1.4/9.1.5 expert stages. One export pair per file (the
  # weights differ), tagged by the file name.
  local file=${GEMMA4_FILE:-} traces=${GEMMA4_TRACES:-}
  local ids=${GEMMA4_IDS_6:-} from=${GEMMA4_ROWS_FROM_6:-}
  local blocks=${GEMMA4_BLOCKS_6:-0 5 11 29}
  local gpu_test="$B/src/models/gemma4/gemma4_gpu_test"
  if [ ! -x "$gpu_test" ]; then
    say "6 PENDING: gemma4_gpu_test not built yet"
    return
  fi
  if [ -z "$file" ] || [ -z "$traces" ] || [ ! -s "$ids" ]; then
    say "6 FAIL: GEMMA4_FILE, GEMMA4_TRACES and GEMMA4_IDS_6 are required"
    fail=1
    return
  fi
  if [ -z "$from" ]; then
    from=$(( $(wc -c <"$ids") / 4 - 256 ))
  fi
  local tag
  tag=$(basename "$file" .gguf)
  mkdir -p "$traces"
  if [ ! -s "$traces/blocks-6-$tag.bin" ] || [ ! -s "$traces/floor-6-$tag.bin" ]; then
    # shellcheck disable=SC2046
    "$B/gemma4_reference_test" "$file" --export-ids "$ids" \
      --export-rows-from "$from" \
      $(twin_flags) --expert-scale-applications 1 \
      --export-only "$blocks" \
      --export-blocks "$traces/blocks-6-$tag.bin" >"$traces/export-6-$tag.log" 2>&1
    # shellcheck disable=SC2086
    "$B/gemma4_reference_test" "$file" --export-ids "$ids" \
      --export-rows-from "$from" \
      $FLOAT_FLAGS --expert-scale-applications 1 \
      --replay-inputs "$traces/blocks-6-$tag.bin" --export-only "$blocks" \
      --export-blocks "$traces/floor-6-$tag.bin" >"$traces/floor-6-$tag.log" 2>&1
    if [ ! -s "$traces/blocks-6-$tag.bin" ] || [ ! -s "$traces/floor-6-$tag.bin" ]; then
      say "6 FAIL: CPU export failed ($traces/export-6-$tag.log, floor-6-$tag.log)"
      fail=1
      return
    fi
  fi
  local out
  out=$("$gpu_test" "$file" --block-gate "$traces/blocks-6-$tag.bin" \
    --floor "$traces/floor-6-$tag.bin" --blocks "$blocks" ${GEMMA4_INJECT:+--inject "$GEMMA4_INJECT"} 2>&1)
  local rc=$?
  echo "$out" | grep -E '^(BLOCK|STAGE) ' || true
  if [ $rc -ne 0 ]; then
    say "6 FAIL: $(echo "$out" | grep -E '^RESULT' | tail -1)"
    fail=1
  else
    say "6 PASS: $(echo "$out" | grep -E '^RESULT' | tail -1)"
  fi
}

for i in $items; do
  case $i in
    1) item1 ;;
    2) item2 ;;
    3) item3 ;;
    4) item4 ;;
    5) item5 ;;
    6) item6 ;;
    *) say "$i PENDING: not in the script yet" ;;
  esac
done
exit $fail
