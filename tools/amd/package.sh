#!/usr/bin/env bash
# package.sh LABEL OUT_DIR CHIP: builds the preview bundle for one AMD chip from
# this source tree, checks it without a GPU and packs it as
#   superroc-<LABEL>-preview-linux-x86_64-rocm7.2-<CHIP>.tar.gz
# LABEL is the version (0.27.1) or the name of a nightly build. The chips are
# the ones cmake/AmdTarget.cmake lists; `package.sh --chips` prints them.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
chips() {
  sed -n 's/^set(_superroc_preview \(.*\))$/\1/p' "$root/cmake/AmdTarget.cmake"
}
if [[ "${1:-}" == --chips ]]; then
  chips
  exit 0
fi
label=${1:?Usage: bash tools/amd/package.sh LABEL OUT_DIR CHIP}
out=${2:?output directory}
chip=${3:?chip, one of: $(chips)}
[[ " $(chips) " == *" $chip "* ]] || {
  echo "$chip is not a preview chip ($(chips))" >&2
  exit 2
}
name="superroc-$label-preview-linux-x86_64-rocm7.2-$chip"
revision=${PREVIEW_REVISION:-$(git -C "$root" rev-parse HEAD)}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$out"
out=$(cd "$out" && pwd -P)
BUNDLE_DIR="$work/$name" BUNDLE_SYSTEM_LIBS=1 PREVIEW_VERSION="$label-preview" \
  PREVIEW_REVISION="$revision" bash "$root/tools/amd/build.sh" "$chip"
bash "$root/tools/amd/check-bundle.sh" "$work/$name"
[[ "$("$work/$name/superroc" --list-targets)" == "$chip" ]]
[[ "$(cat "$work/$name/VERSION")" == "Super Roc $label-preview "* ]]
tar -C "$work" --sort=name --owner=0 --group=0 --numeric-owner \
  -czf "$out/$name.tar.gz" "$name"
(cd "$out" && sha256sum "$name.tar.gz")
