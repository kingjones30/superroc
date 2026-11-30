#!/usr/bin/env python3
"""Print a GGUF file's metadata and tensor shapes without loading data.

Pure-stdlib header reader (GGUF v2/v3). Usage:

    gguf_header.py <file.gguf> [--grep SUBSTR] [--all-tensors]

By default only tensors whose name contains "ffn" and "exp" are printed
(the routed expert stacks), plus every metadata key. Tensor dimensions are
printed in the stored ggml order: dim 0 is the fastest-varying extent.
"""

import struct
import sys

_TYPE_FMT = {
    0: ("B", 1),  # UINT8
    1: ("b", 1),  # INT8
    2: ("H", 2),  # UINT16
    3: ("h", 2),  # INT16
    4: ("I", 4),  # UINT32
    5: ("i", 4),  # INT32
    6: ("f", 4),  # FLOAT32
    7: ("?", 1),  # BOOL
    10: ("Q", 8),  # UINT64
    11: ("q", 8),  # INT64
    12: ("d", 8),  # FLOAT64
}
STRING = 8
ARRAY = 9


class Reader:
    def __init__(self, fh, version):
        self.fh = fh
        self.version = version

    def take(self, fmt):
        data = self.fh.read(struct.calcsize("<" + fmt))
        if len(data) != struct.calcsize("<" + fmt):
            raise ValueError("short read")
        return struct.unpack("<" + fmt, data)[0]

    def string(self):
        n = self.take("I" if self.version == 1 else "Q")
        return self.fh.read(n).decode("utf-8", "replace")

    def value(self, vtype):
        if vtype == STRING:
            return self.string()
        if vtype == ARRAY:
            elem = self.take("I")
            count = self.take("I" if self.version == 1 else "Q")
            if elem == STRING:
                # Long string arrays (vocabularies) are only counted.
                for _ in range(count):
                    n = self.take("I" if self.version == 1 else "Q")
                    self.fh.seek(n, 1)
                return f"<{count} strings>"
            items = [self.value(elem) for _ in range(count)]
            if len(items) > 8:
                return items[:8] + ["..."]
            return items
        fmt, _ = _TYPE_FMT[vtype]
        return self.take(fmt)


def main(argv):
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    path = argv[1]
    grep = None
    all_tensors = False
    i = 2
    while i < len(argv):
        if argv[i] == "--grep" and i + 1 < len(argv):
            grep = argv[i + 1]
            i += 2
        elif argv[i] == "--all-tensors":
            all_tensors = True
            i += 1
        else:
            i += 1
    with open(path, "rb") as fh:
        magic = fh.read(4)
        if magic != b"GGUF":
            print(f"not a GGUF file (magic {magic!r})", file=sys.stderr)
            return 1
        probe = Reader(fh, 2)
        version = probe.take("I")
        r = Reader(fh, version)
        n_tensors = r.take("I" if version == 1 else "Q")
        n_kv = r.take("I" if version == 1 else "Q")
        print(f"version={version} tensors={n_tensors} kv={n_kv}")
        for _ in range(n_kv):
            key = r.string()
            vtype = r.take("I")
            val = r.value(vtype)
            text = str(val)
            if len(text) > 160:
                text = text[:160] + "..."
            print(f"kv {key} = {text}")
        shown = 0
        for _ in range(n_tensors):
            name = r.string()
            nd = r.take("I")
            dims = [r.take("Q") for _ in range(nd)]
            ttype = r.take("I")
            offset = r.take("Q")
            show = all_tensors or ("ffn" in name and "exp" in name)
            if grep is not None:
                show = grep in name
            if show:
                shown += 1
                print(f"tensor {name} dims={dims} type={ttype} offset={offset}")
        print(f"tensors-shown={shown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
