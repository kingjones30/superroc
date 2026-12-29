#!/bin/bash
# package-linux.sh STAGE_DIR OUT_DIR VERSION [LABEL]
# Packages a build-linux.sh install (STAGE_DIR/usr/local) as the archive that is
# attached to a GitHub release:
#   superroc-<LABEL>-linux-x86_64-rocm7.2-gfx1151.tar.gz
#   SHA256SUMS
# VERSION is what `superroc --version` must report: X.Y.Z for a release, or
# `development` for a nightly build. LABEL names the archive (default VERSION).
set -euo pipefail
stage=${1:?stage dir}; out=${2:?out dir}; version=${3:?version}; label=${4:-$3}
here=$(cd "$(dirname "$0")" && pwd)
prefix="$stage/usr/local"
[ -x "$prefix/bin/superroc" ] || { echo "no $prefix/bin/superroc" >&2; exit 1; }
reported=$("$prefix/bin/superroc" --version 2>&1 | head -1)
case "$reported" in
  "Super Roc $version "*) ;;
  *) echo "the binary reports '$reported', not Super Roc $version" >&2; exit 1 ;;
esac
revision=$(printf '%s\n' "$reported" | sed -n 's/^Super Roc [^ ]* (\([0-9a-f]*\)).*/\1/p')

name="superroc-$label-linux-x86_64-rocm7.2-gfx1151"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/$name"
cp -a "$prefix/bin" "$prefix/share" "$tmp/$name/"
strip --strip-unneeded "$tmp/$name/bin/superroc"
"$tmp/$name/bin/superroc" --version > /dev/null

# ICU 74 and libjpeg 8 ship as library directories the build machine already has,
# but a distribution can ship a different soname of the same library (Fedora has
# neither soname). Copy the four libraries the binary links as real files (cp -L,
# not the symlink chains) into lib/, so the unpacked archive is self-contained
# except for ROCm. The binary finds them through the $ORIGIN/../lib run path the
# release build sets as old-style DT_RPATH, which is searched for the ICU data
# library too (it is a dependency of libicuuc, not of the binary); the check
# below fails the package if any of the four is not taken from lib/.
syslib=${SUPERROC_SYSLIB_DIR:-/usr/lib/x86_64-linux-gnu}
mkdir -p "$tmp/$name/lib"
# libsharpyuv is a dependency of libwebp, not of the binary; the rest are the
# binary's own dependencies whose sonames a distribution can lack.
# libcrypto.so.3 is NOT packed: the system libcurl and libssl the binary loads
# need the system's own libcrypto (a newer OpenSSL 3 adds symbol versions an
# older packed copy lacks, and the run path would put that older copy first).
# Every OpenSSL 3 release keeps the libcrypto.so.3 ABI, so the system copy works.
packed="libicuuc.so.74 libicui18n.so.74 libicudata.so.74 libjpeg.so.8 \
libpng16.so.16 libwebp.so.7 libsharpyuv.so.0"
for lib in $packed; do
  [ -e "$syslib/$lib" ] || { echo "no $syslib/$lib to copy into lib/" >&2; exit 1; }
  cp -L "$syslib/$lib" "$tmp/$name/lib/$lib"
done
# AMD's HRX runtime for --runtime hrx, built by tools/hrx/build.sh. It answers
# only when it is asked for, so it stays out of the run path.
if [ -n "${SUPERROC_HRX_DIR:-}" ]; then
  [ -f "$SUPERROC_HRX_DIR/libamdhip64.so.7" ] || { echo "no HRX library in $SUPERROC_HRX_DIR" >&2; exit 1; }
  mkdir -p "$tmp/$name/lib/hrx"
  cp -a "$SUPERROC_HRX_DIR/." "$tmp/$name/lib/hrx/"
  "$tmp/$name/bin/superroc" --runtime hrx --version > /dev/null
fi
pick=$(printf '%s\n' $packed | sed 's/^/ -e /' | tr -d '\n')
missing=$(env -u LD_LIBRARY_PATH ldd "$tmp/$name/bin/superroc" | awk '/not found/ {print $1}')
if [ -n "$missing" ]; then
  echo "the unpacked archive would not start on a machine without the build" >&2
  echo "machine's libraries; these are not found and not in lib/:" >&2
  printf '%s\n' "$missing" >&2
  exit 1
fi
outside=$(env -u LD_LIBRARY_PATH ldd "$tmp/$name/bin/superroc" | grep -F $pick |
  grep -Fv -e "$tmp/$name/bin/../lib/" -e "$tmp/$name/lib/" || true)
if [ -n "$outside" ]; then
  echo "bin/superroc does not take the packaged libraries from lib/:" >&2
  printf '%s\n' "$outside" >&2
  exit 1
fi
# A library may be packed only if no system library the binary loads from
# outside lib/ also needs it: the run path makes such a library take the packed
# copy too, which breaks it when the system one is newer (0.26.3 shipped
# libcrypto.so.3 this way and did not start next to OpenSSL 3.5).
shared=""
for dep in $(env -u LD_LIBRARY_PATH ldd "$tmp/$name/bin/superroc" | awk '$3 ~ /^\// {print $3}'); do
  case "$dep" in "$tmp/$name/"*|/opt/rocm*) continue ;; esac
  needs=$(readelf -d "$dep" 2>/dev/null | sed -n 's/.*Shared library: \[\(.*\)\]/\1/p')
  for lib in $packed; do
    printf '%s\n' "$needs" | grep -qx "$lib" && shared="$shared $(basename "$dep")->$lib"
  done
done
if [ -n "$shared" ]; then
  echo "packed libraries that a system library outside lib/ also needs:$shared" >&2
  exit 1
fi
cp "$prefix/share/licenses/superroc/LICENSE" "$prefix/share/licenses/superroc/NOTICE" \
  "$prefix/share/licenses/superroc/THIRD_PARTY_NOTICES.md" "$tmp/$name/"
sed -e "s/@VERSION@/$version/g" -e "s/@NAME@/$name/g" -e "s/@REVISION@/${revision:-unknown}/g" \
  "$here/INSTALL.md.in" > "$tmp/$name/INSTALL.md"
# The install check looks for bin/superroc beside itself.
install -m 755 "$here/../../install.sh" "$tmp/$name/install.sh"
mkdir -p "$out"
tar -C "$tmp" --owner=0 --group=0 --numeric-owner --sort=name -czf "$out/$name.tar.gz" "$name"
(cd "$out" && sha256sum "$name.tar.gz" > SHA256SUMS)
ls -l "$out/$name.tar.gz"
cat "$out/SHA256SUMS"
