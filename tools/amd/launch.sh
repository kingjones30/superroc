#!/usr/bin/env bash
# Local, offline preview bundle. Preserve the caller's cwd for relative GGUF paths.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
case "${1:-}" in
  --version|-v) cat "$root/VERSION"; exit 0 ;;
  --help|-h|'')
    cat <<'HELP'
Super Roc AMD preview
  --list-targets        List the packaged architectures
  --check-gpu           Check GPU arithmetic without a model
  --gpu-report          Print a local hardware and test summary for feedback
  --help-placement      Show how to split weights and CPU work
  prompt --help         Show prompt options
  serve llm --help      Show text serving options
See AMD-PREVIEW.md for the tested configurations and limitations.
HELP
    exit 0 ;;
esac
if [[ "${1:-}" == "--list-targets" ]]; then
  for exe in "$root"/gfx*/superroc; do
    [[ -x "$exe" ]] || continue
    basename "$(dirname "$exe")"
  done
  exit 0
fi
case "${1:-}" in
  --help-placement)
    echo 'Usage: superroc [--weight-budget-mib auto|N | --gpu-layers N] prompt|serve ...'
    echo 'Use prompt -m MODEL --plan-weights for an estimate before uploading weights.'
    echo 'GPU kernels can read overflow weights from pinned RAM. This can be slow.'
    echo 'For dense qwen35 text, prompt --cpu-layers N executes the first N blocks on CPU.'
    exit 0 ;;
  --weight-budget-mib|--gpu-layers)
    if [[ "${3:-}" != prompt && "${3:-}" != serve ]]; then
      echo "Supply the placement flag and value before prompt or serve." >&2
      exit 2
    fi
    if [[ "${SUPERROC_GPU_LAYERS+x}" || "${SUPERROC_WEIGHT_MIB+x}" ]]; then
      echo "Choose a single placement option." >&2
      exit 2
    fi
    if [[ $1 == --gpu-layers ]]; then
      [[ $2 =~ ^[0-9]+$ ]] || { echo "Expected an unsigned layer count." >&2; exit 2; }
      export SUPERROC_GPU_LAYERS="$2"
    else
      [[ $2 == auto || $2 =~ ^[0-9]+$ ]] || { echo "Expected auto or MiB." >&2; exit 2; }
      export SUPERROC_WEIGHT_MIB="$2"
    fi
    shift 2 ;;
esac
# Only exact help invocations may bypass GPU detection. A value such as
# prompt -p "--help" must never disable the numerical guard.
if { [[ $# == 2 && ( "$2" == --help || "$2" == -h ) ]]; } ||
   { [[ $# == 3 && $1 == serve && $2 == llm && ( $3 == --help || $3 == -h ) ]]; }; then
  for exe in "$root"/gfx*/superroc; do
    if [[ -x "$exe" ]]; then exec "$exe" "$@"; fi
  done
fi
target=$("$root/detect-amd")
if [[ ! $target =~ ^gfx[0-9]+$ || ! -x "$root/$target/superroc" ]]; then
  printf 'No Super Roc binary for %s. Use --list-targets or select another device with HIP_VISIBLE_DEVICES.\n' "$target" >&2
  exit 2
fi
bin="$root/$target"
if [[ "${1:-}" == --gpu-report ]]; then
  cat "$root/VERSION"
  "$root/detect-amd" --report
fi
if [[ "${1:-}" == "--check-gpu" || "${1:-}" == --gpu-report ]]; then
  "$bin/superroc-amd-check32"
  "$bin/superroc-amd-check64"
  exit 0
fi
# Test on the actual device before a preview inference command. A failed
# numerical check stops execution. Diagnostics and help still work.
case "${1:-}" in
  prompt|serve|chat|bench|eval|transcribe|video)
    if [[ "$target" != gfx1151 ]]; then
      "$bin/superroc-amd-check32" >&2
      "$bin/superroc-amd-check64" >&2
    fi ;;
esac
exec "$bin/superroc" "$@"
