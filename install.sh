#!/bin/sh
# install.sh - check a Super Roc install. Prints PASS or FAIL for each check and,
# for every FAIL, the fix command for Ubuntu/Debian, Fedora and Arch, or the
# one-line container command. It never installs, configures or downloads
# anything; every line it prints is a check or an instruction for a human.
#
# Checks:
#   1  the GPU is an AMD gfx1151 part and the kernel driver is up
#   2  the archive includes ROCm or the system has ROCm 7.2
#   3  every library bin/superroc needs is found (the package carries its own
#      ICU/libjpeg/libpng/libwebp/libsharpyuv in lib/, so only the ROCm and base
#      system libraries can be missing)
#   4  total memory
#
# Usage: install.sh [path-to-bin-directory]
#   No argument: look for bin/superroc next to this script (an unpacked release
#   archive, /opt/superroc, the repository build tree) or in /opt/superroc.
# Exit status: 0 when all four checks pass, 1 when any of them fails.
set -u

bin_dir=${1:-}
if [ -z "$bin_dir" ]; then
  here=$(cd "$(dirname "$0")" 2>/dev/null && pwd)
  for d in "$here/bin" "$here" /opt/superroc/bin; do
    [ -x "$d/superroc" ] && { bin_dir=$d; break; }
  done
fi
bin="$bin_dir/superroc"
standalone=no
[ -d "$bin_dir/../lib/rocm" ] && standalone=yes

say_fix() {  # say_fix SONAME... - one fix block per missing library
  for soname in "$@"; do
    case $soname in
      libamdhip64.so.*|libhsa-runtime64.so.*|libamd_comgr.so.*|libhipblas.so.*|\
      libhipblaslt.so.*|librocblas.so.*|librocsolver.so.*|librocroller.so.*|\
      libroctx64.so.*|librocprofiler-register.so.*)
        if [ "$standalone" = yes ]; then
          echo "  missing $soname in lib/rocm/lib. Unpack the full standalone archive again."
          continue
        fi
        fix_rocm; return ;;
      libelf.so.1)         deb=libelf1t64; arch=libelf ;;
      libdrm.so.2)         deb=libdrm2; arch=libdrm ;;
      libdrm_amdgpu.so.1)  deb=libdrm-amdgpu1; arch=libdrm ;;
      libnuma.so.1)        deb=libnuma1; arch=numactl ;;
      libzstd.so.1)        deb=libzstd1; arch=zstd ;;
      libicuuc.so.74|libicui18n.so.74|libicudata.so.74) deb=libicu74; arch=icu ;;
      libjpeg.so.8)        deb=libjpeg-turbo8; arch=libjpeg-turbo ;;
      libpng16.so.16)      deb=libpng16-16t64; arch=libpng ;;
      libwebp.so.7)        deb=libwebp7; arch=libwebp ;;
      libsharpyuv.so.0)    deb=libsharpyuv0; arch=libwebp ;;
      libcrypto.so.3)      deb=libssl3t64; arch=openssl ;;
      libcurl.so.4)        deb=libcurl4t64; arch=curl ;;
      libgomp.so.1)        deb=libgomp1; arch=gcc-libs ;;
      libz.so.1)           deb=zlib1g; arch=zlib ;;
      libstdc++.so.6)      deb=libstdc++6; arch=gcc-libs ;;
      libgcc_s.so.1)       deb=libgcc-s1; arch=gcc-libs ;;
      *)                   deb=""; arch="" ;;
    esac
    echo "  fix for $soname:"
    if [ -n "$deb" ]; then
      echo "    Ubuntu/Debian: sudo apt install $deb"
      echo "    Fedora:        sudo dnf install '$soname()(64bit)'"
      echo "    Arch:          sudo pacman -S --needed $arch"
    else
      echo "    not a known distribution library; install the package that provides it"
    fi
    echo "    container:     podman run --rm --device /dev/kfd --device /dev/dri --group-add keep-groups \\"
    echo "                     --security-opt label=disable -p 8080:8080 -v \$PWD/models:/models:Z \\"
    echo "                     ghcr.io/kingjones30/superroc:<version> serve --help"
  done
}

fix_rocm() {
  echo "  fix for the ROCm runtime (Ubuntu/Debian, AMD 7.2 repository):"
  echo "    curl -fsSL https://repo.radeon.com/rocm/rocm.gpg.key | sudo gpg --dearmor --output /etc/apt/keyrings/rocm.gpg"
  echo "    echo 'deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/rocm/apt/7.2.4 noble main' \\"
  echo "      | sudo tee /etc/apt/sources.list.d/rocm.list"
  echo "    sudo apt update && sudo apt install hip-runtime-amd hipblas rocblas hipblaslt"
  echo "  fix for the ROCm runtime (Fedora/Arch): no distribution package - use the container:"
  echo "    podman run --rm --device /dev/kfd --device /dev/dri --group-add keep-groups \\"
  echo "      --security-opt label=disable -p 8080:8080 -v \$PWD/models:/models:Z \\"
  echo "      ghcr.io/kingjones30/superroc:<version> serve --help"
}

fix_gpu() {
  echo "  fix for a missing gfx1151 GPU:"
  echo "    Ubuntu/Debian: sudo modprobe amdgpu   (if that fails: sudo apt install linux-modules-extra-\$(uname -r))"
  echo "    Fedora:        sudo modprobe amdgpu   (if that fails: sudo dnf install kernel-modules-\$(uname -r))"
  echo "    Arch:          sudo modprobe amdgpu"
  echo "    container:     run it with --device /dev/kfd --device /dev/dri --group-add keep-groups \\"
  echo "                     --security-opt label=disable (see README/INSTALL.md)"
}

fail=0
pass=0
report() {  # report N PASS|FAIL TEXT
  printf '[%s/4] %-24s %s\n' "$1" "$2" "$3"
}

echo "Super Roc install check"
if [ ! -x "$bin" ]; then
  echo "[0/4] binary               FAIL ($bin is not executable)"
  echo "  give the bin directory as the first argument: install.sh /path/to/archive/bin"
  echo "  container: ghcr.io/kingjones30/superroc:<version>"
  exit 1
fi
unset LD_LIBRARY_PATH
started=no
if output=$("$bin" --version 2>&1); then
  case $output in "Super Roc "*) started=yes ;; esac
fi
version=$(printf '%s\n' "$output" | head -1)
[ "$started" = yes ] || version="cannot start it: $version"
echo "binary: $bin ($version)"
echo

# 1 GPU
gpu=UNKNOWN; gpu_detail=""
if [ "$standalone" = no ] && { command -v rocminfo > /dev/null 2>&1 || [ -x /opt/rocm/bin/rocminfo ]; }; then
  [ -x /opt/rocm/bin/rocminfo ] && PATH=/opt/rocm/bin:$PATH
  gpu_detail=$(rocminfo 2>/dev/null | awk '$1 == "Name:" && $2 == "gfx1151" {print "rocminfo gfx1151"; exit}')
  [ -n "$gpu_detail" ] && gpu=OK
fi
if [ "$gpu" != OK ] && [ -d /sys/class/kfd ]; then
  # gfx1151 is gfx_target_version 110501 in the kernel topology
  if grep -qs "gfx_target_version 110501" /sys/class/kfd/kfd/topology/nodes/*/properties; then
    gpu=OK; gpu_detail="kernel topology: gfx_target_version 110501"
  elif ls /sys/class/kfd/kfd/topology/nodes/*/gpu_id > /dev/null 2>&1; then
    gpu=WRONG; gpu_detail="a GPU is present but no node reports gfx_target_version 110501"
  else
    gpu=DRIVER; gpu_detail="/sys/class/kfd exists but no GPU node is listed"
  fi
elif [ "$gpu" != OK ]; then
  gpu=DRIVER; gpu_detail="no rocminfo and no /sys/class/kfd: the kernel driver is not loaded"
fi
if [ "$gpu" = OK ]; then
  pass=$((pass + 1)); report 1 PASS "GPU gfx1151 ($gpu_detail)"
else
  fail=$((fail + 1)); report 1 FAIL "GPU gfx1151 ($gpu_detail)"; fix_gpu
fi

# 2 ROCm runtime
rocm_ver=unknown
[ "$standalone" = no ] && [ -r /opt/rocm/.info/version ] && rocm_ver=$(cat /opt/rocm/.info/version)
# Use a single loader snapshot for both checks and retain its exit status.
loader_ok=no
if deps=$(LC_ALL=C ldd "$bin" 2>&1); then loader_ok=yes; fi
rocm_lib=$(printf '%s\n' "$deps" | awk '$1 == "libamdhip64.so.7" && $2 == "=>" && $3 ~ /^\// {print $3; exit}')
case $rocm_ver in
  7.2|7.2.*|7.2-*) supported=yes ;;
  *) supported=no ;;
esac
if [ "$standalone" = yes ]; then
  case "$rocm_lib" in
    */lib/rocm/lib/libamdhip64.so.7)
      pass=$((pass + 1)); report 2 PASS "ROCm: comes with this archive" ;;
    *)
      fail=$((fail + 1)); report 2 FAIL "ROCm: comes with this archive, but lib/rocm did not load"
      echo "  check: ldd \"$bin\"" ;;
  esac
elif [ "$rocm_ver" = unknown ]; then
  fail=$((fail + 1)); report 2 FAIL "ROCm runtime (no /opt/rocm/.info/version)"; fix_rocm
elif [ "$supported" = no ]; then
  fail=$((fail + 1)); report 2 FAIL "ROCm runtime 7.2 (found $rocm_ver)"; fix_rocm
elif [ "$loader_ok" = no ]; then
  fail=$((fail + 1)); report 2 FAIL "ROCm runtime $rocm_ver (ldd failed)"
  echo "  check: ldd \"$bin\""
elif [ -z "$rocm_lib" ]; then
  fail=$((fail + 1)); report 2 FAIL "ROCm runtime $rocm_ver (libamdhip64.so.7 not found)"; fix_rocm
else
  pass=$((pass + 1)); report 2 PASS "ROCm runtime $rocm_ver ($rocm_lib)"
fi

# 3 libraries
missing=$(printf '%s\n' "$deps" | awk '$2 == "=>" && $3 == "not" && $4 == "found" {print $1}')
total=$(printf '%s\n' "$deps" | awk '$2 == "=>" && $3 ~ /^\// {n++} END {print n+0}')
if [ -n "$missing" ]; then
  fail=$((fail + 1)); report 3 FAIL "binary libraries ($total resolved, missing: $(echo $missing))"
  say_fix $missing
elif [ "$loader_ok" = no ] || [ "$total" -eq 0 ]; then
  fail=$((fail + 1)); report 3 FAIL "binary libraries (could not verify dependencies)"
  echo "  check: ldd \"$bin\""
elif [ "$started" != yes ]; then
  fail=$((fail + 1)); report 3 FAIL "binary libraries ($total resolved, startup failed)"
  echo "  check: \"$bin\" --version"
else
  pass=$((pass + 1)); report 3 PASS "binary libraries ($total resolved, 0 missing)"
fi

# 4 memory
mem_kb=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo 2>/dev/null)
if [ -z "$mem_kb" ]; then
  fail=$((fail + 1)); report 4 FAIL "total memory (no /proc/meminfo)"
elif [ "$mem_kb" -lt 16777216 ]; then
  fail=$((fail + 1)); report 4 FAIL "total memory (${mem_kb} kB, this GPU shares memory with the CPU: 16 GiB or more)"
  echo "  fix for memory: no command adds memory; run a smaller model or context:"
  echo "    superroc serve -i 127.0.0.1 -p 8080 llm -m /models/model.gguf --context 8192"
  echo "    container:     podman run --rm --device /dev/kfd --device /dev/dri --group-add keep-groups \\"
  echo "                     --security-opt label=disable -p 8080:8080 -v \$PWD/models:/models:Z \\"
  echo "                     ghcr.io/kingjones30/superroc:<version> serve -i 127.0.0.1 -p 8080 llm \\"
  echo "                     -m /models/model.gguf --context 8192"
else
  pass=$((pass + 1)); report 4 PASS "total memory ($mem_kb kB)"
fi

echo
echo "summary: $pass/4 PASS, $fail FAIL"
[ "$fail" -eq 0 ]
