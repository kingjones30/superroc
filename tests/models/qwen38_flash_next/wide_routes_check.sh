#!/bin/bash
# wide_routes_check.sh TEST_BINARY : the 4-8-row expert routes at 7 and 10 slots per token, byte for byte against the generic
# route. Runs the expert ops test (SUPERROC_TEST_THIN_ONLY=1 SUPERROC_TEST_WIDE27=1) once per switch set in its own folder and
# compares wide27.bin (7 slots), wide27-10.bin (10), wide27-8.bin (8) and wide27-6.bin (6) with the run without switches. Needs a GPU.
set -u
T=$(readlink -f "${1:?test binary}"); W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
SETS=(
  "base|"
  "seat|SUPERROC_FN_PLAN33=1 SUPERROC_FN_GU27=1 SUPERROC_FN_WIDE38=2 SUPERROC_FN_DOWN27=1 SUPERROC_FN_WIDE34=1"
  "cap4|SUPERROC_FN_PLAN33=1 SUPERROC_FN_GU27=1 SUPERROC_FN_WIDE38=1 SUPERROC_FN_DOWN27=1 SUPERROC_FN_WIDE34=2"
  "waves8|SUPERROC_FN_GU27=1 SUPERROC_FN_WIDE38=2 SUPERROC_FN_DOWN27=1 SUPERROC_FN_WIDE34=4"
  "waves1|SUPERROC_FN_GU27=1 SUPERROC_FN_WIDE38=2 SUPERROC_FN_DOWN27=1 SUPERROC_FN_WIDE34=3"
  "gu27|SUPERROC_FN_GU27=1 SUPERROC_FN_DOWN27=1"
  "gu35|SUPERROC_FN_GU27=1 SUPERROC_FN_GU35=2 SUPERROC_FN_DOWN27=1 SUPERROC_FN_WIDE34=1"
  "int35|SUPERROC_FN_GU27=1 SUPERROC_FN_INT35=1 SUPERROC_FN_WIDE38=2 SUPERROC_FN_DOWN27=1 SUPERROC_FN_WIDE34=1"
  "expert32|SUPERROC_FN_GU27=1 SUPERROC_FN_EXPERT32=1 SUPERROC_FN_DOWN27=1 SUPERROC_FN_WIDE34=1"
  "plan33|SUPERROC_FN_PLAN33=1"
)
fail=0
for e in "${SETS[@]}"; do
  name=${e%%|*}; vars=${e#*|}; mkdir -p "$W/$name"
  ( cd "$W/$name" && env $vars SUPERROC_TEST_THIN_ONLY=1 SUPERROC_TEST_WIDE27=1 "$T" > run.log 2>&1 ) || { echo "RUN-FAIL $name (exit $?)"; tail -3 "$W/$name/run.log"; fail=1; continue; }
  # Which specialised routes ran (each prints one line per row count the first time).
  echo "ROUTES $name: $(grep -o -E 'SUPERROC_FN_(WIDE38|WIDE34|GU27|GU35|INT35|EXPERT32|PLAN33|DOWN27)[^,(]*' "$W/$name/run.log" | sort | uniq -c | tr -s ' ' | tr '\n' ';')"
  for f in wide27.bin wide27-10.bin wide27-8.bin wide27-6.bin; do
    [ -s "$W/$name/$f" ] || { echo "MISSING $name $f"; fail=1; continue; }
    [ "$name" = base ] && continue
    if cmp -s "$W/base/$f" "$W/$name/$f"; then echo "EQUAL $name $f"; else echo "DIFF $name $f"; fail=1; fi
  done
done
echo "WIDE_ROUTES fail=$fail"; exit $fail
