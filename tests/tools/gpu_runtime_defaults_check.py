#!/usr/bin/env python3
"""Every program of a build that uses the GPU runtime applies the engine's
runtime defaults (src/core/gpu_runtime_environment.hpp).

Usage: gpu_runtime_defaults_check.py BUILD_DIR
Reads only the ELF headers. Exit 1 names the programs without the mark, or
says that the build has no GPU program at all.
"""
import os
import struct
import sys

MARK = b"superroc_gpu_defaults"
RUNTIME = b"libamdhip64"


def sections(f):
    """Yields (name, type, offset, size, link) of a 64-bit little-endian ELF."""
    head = f.read(64)
    if len(head) < 64 or head[:6] != b"\x7fELF\x02\x01":
        return []
    kind, = struct.unpack_from("<H", head, 16)
    if kind not in (2, 3):  # programs only, no object files
        return []
    table, = struct.unpack_from("<Q", head, 40)
    size, count, names = struct.unpack_from("<HHH", head, 58)
    f.seek(table)
    raw = f.read(size * count)
    rows = []
    for i in range(count):
        name, typ = struct.unpack_from("<II", raw, i * size)
        offset, length, link = struct.unpack_from("<QQI", raw, i * size + 24)
        rows.append([name, typ, offset, length, link])
    f.seek(rows[names][2])
    text = f.read(rows[names][3])
    for row in rows:
        row[0] = text[row[0]:text.index(b"\0", row[0])]
    return rows


def look(path):
    """(uses the GPU runtime, has the mark) of one file."""
    with open(path, "rb") as f:
        rows = sections(f)
        uses = False
        for _, typ, offset, length, link in rows:
            if typ != 6:  # SHT_DYNAMIC
                continue
            f.seek(offset)
            raw = f.read(length)
            f.seek(rows[link][2])
            text = f.read(rows[link][3])
            for at in range(0, len(raw) - 15, 16):
                tag, value = struct.unpack_from("<qQ", raw, at)
                if tag == 1 and text[value:].startswith(RUNTIME):
                    uses = True
        return uses, any(row[0] == MARK for row in rows)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    seen, missing = 0, []
    for folder, below, files in os.walk(sys.argv[1]):
        below[:] = [d for d in below if d != "CMakeFiles"]
        for name in files:
            path = os.path.join(folder, name)
            if os.path.islink(path) or not os.access(path, os.X_OK):
                continue
            if ".so" in name:
                continue
            uses, marked = look(path)
            seen += uses
            if uses and not marked:
                missing.append(os.path.relpath(path, sys.argv[1]))
    for path in sorted(missing):
        print("does not apply the engine's GPU runtime defaults:", path)
    print(f"{seen} programs use the GPU runtime, {len(missing)} without the "
          "engine's defaults")
    return 1 if missing or seen == 0 else 0


if __name__ == "__main__":
    sys.exit(main())
