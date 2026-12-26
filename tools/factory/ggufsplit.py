#!/usr/bin/env python3
"""Split one GGUF file into shards the engine (and any GGUF reader) loads as one model.

Each shard is a complete GGUF file named STEM-00001-of-0000N.gguf. The first carries every
metadata key of the source plus split.no, split.count and split.tensors.count; the others carry
the split keys, the architecture and the alignment. Tensors keep their order, their bytes and their alignment. The source is
memory-mapped and copied in pieces, so a file larger than memory is fine. Standard library only.

  ggufsplit.py SRC.gguf DEST_STEM MAX_BYTES     writes DEST_STEM-00001-of-0000N.gguf ...
"""
import mmap
import os
import struct
import sys

SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
SPLIT_KEYS = ("split.no", "split.count", "split.tensors.count")
COPY = 64 << 20


class SplitError(ValueError):
    pass


def _string(mm, o):
    (n,) = struct.unpack_from("<Q", mm, o)
    if n > len(mm) - o - 8:
        raise SplitError("a string runs past the end of the file")
    return bytes(mm[o + 8:o + 8 + n]), o + 8 + n


def _skip_value(mm, o, vt):
    if vt in SCALAR:
        return o + SCALAR[vt]
    if vt == 8:
        return _string(mm, o)[1]
    if vt == 9:
        et, cn = struct.unpack_from("<IQ", mm, o)
        o += 12
        if et in SCALAR:
            return o + SCALAR[et] * cn
        for _ in range(cn):
            o = _skip_value(mm, o, et)
        return o
    raise SplitError("unknown metadata type %d" % vt)


def layout(mm):
    """Where things are in a GGUF: metadata entries, tensor entries, the data section."""
    if len(mm) < 24 or bytes(mm[0:4]) != b"GGUF":
        raise SplitError("not a GGUF file")
    (version,) = struct.unpack_from("<I", mm, 4)
    if version < 2:
        raise SplitError("GGUF version %d is not supported" % version)
    n_tensors, n_kv = struct.unpack_from("<QQ", mm, 8)
    o, kvs, alignment = 24, [], 32
    for _ in range(n_kv):
        start = o
        key, o = _string(mm, o)
        (vt,) = struct.unpack_from("<I", mm, o)
        vstart = o + 4
        o = _skip_value(mm, vstart, vt)
        kvs.append((key.decode("utf-8", "replace"), start, o))
        if key == b"general.alignment" and vt in (4, 5, 10, 11):
            alignment = struct.unpack_from("<I", mm, vstart)[0]
    if alignment <= 0 or alignment & (alignment - 1):
        raise SplitError("alignment %d is not a power of two" % alignment)
    tensors = []
    for _ in range(n_tensors):
        start = o
        _name, o = _string(mm, o)
        (nd,) = struct.unpack_from("<I", mm, o)
        o += 4 + 8 * nd + 4
        (off,) = struct.unpack_from("<Q", mm, o)
        tensors.append({"info": (start, o), "offset": off})
        o += 8
    data_start = (o + alignment - 1) // alignment * alignment
    order = sorted(range(len(tensors)), key=lambda i: tensors[i]["offset"])
    for pos, i in enumerate(order):
        nxt = tensors[order[pos + 1]]["offset"] if pos + 1 < len(order) else len(mm) - data_start
        if tensors[i]["offset"] % alignment or nxt < tensors[i]["offset"]:
            raise SplitError("tensor offsets are not aligned or not ordered")
        tensors[i]["size"] = nxt - tensors[i]["offset"]
    return {"version": version, "kvs": kvs, "tensors": tensors, "alignment": alignment, "data_start": data_start}


def _kv(key, fmt, vt, value):
    k = key.encode()
    return struct.pack("<Q", len(k)) + k + struct.pack("<I", vt) + struct.pack(fmt, value)


def plan_shards(tensors, max_bytes):
    """Consecutive tensors per shard, each shard's tensor data at most max_bytes (one tensor at least)."""
    shards, cur, used = [], [], 0
    for i, t in enumerate(tensors):
        if cur and used + t["size"] > max_bytes:
            shards.append(cur)
            cur, used = [], 0
        cur.append(i)
        used += t["size"]
    if cur:
        shards.append(cur)
    return shards


def split_gguf(src, dest_stem, max_bytes):
    """Write the shards and return their paths. The source must be laid out in tensor order (as the
    quantizer writes it); a file that is not is refused, nothing is written."""
    if max_bytes <= 0:
        raise SplitError("the shard size must be positive")
    with open(src, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            lay = layout(mm)
            tensors, al = lay["tensors"], lay["alignment"]
            if any(tensors[i]["offset"] > tensors[i + 1]["offset"] for i in range(len(tensors) - 1)):
                raise SplitError("tensor data is not in the order of the tensor list")
            if any(k in SPLIT_KEYS for k, _, _ in lay["kvs"]):
                raise SplitError("the file is already a shard of a split model")
            groups = plan_shards(tensors, max_bytes)
            if len(groups) > 99999:
                raise SplitError("more than 99999 shards")
            n, paths = len(groups), []
            kept = b"".join(bytes(mm[a:b]) for _, a, b in lay["kvs"])
            # What a reader needs to open a later shard by itself: where its data starts, and which model it belongs to.
            own = [bytes(mm[a:b]) for key, a, b in lay["kvs"] if key in ("general.architecture", "general.alignment")]
            for k, group in enumerate(groups):
                path = "%s-%05d-of-%05d.gguf" % (dest_stem, k + 1, n)
                meta = (kept if k == 0 else b"".join(own)) + _kv("split.no", "<H", 2, k) + _kv("split.count", "<H", 2, n) \
                    + _kv("split.tensors.count", "<i", 5, len(tensors))
                infos, off = [], 0
                for i in group:
                    a, b = tensors[i]["info"]
                    infos.append(bytes(mm[a:b]) + struct.pack("<Q", off))
                    off += (tensors[i]["size"] + al - 1) // al * al
                head = b"GGUF" + struct.pack("<IQQ", lay["version"], len(group), (len(lay["kvs"]) if k == 0 else len(own)) + 3) \
                    + meta + b"".join(infos)
                head += b"\0" * ((len(head) + al - 1) // al * al - len(head))
                with open(path + ".part", "wb") as out:
                    out.write(head)
                    for i in group:
                        pos, left = lay["data_start"] + tensors[i]["offset"], tensors[i]["size"]
                        while left:
                            step = min(left, COPY)
                            out.write(mm[pos:pos + step])
                            pos += step
                            left -= step
                        pad = (tensors[i]["size"] + al - 1) // al * al - tensors[i]["size"]
                        if pad and i != group[-1]:
                            out.write(b"\0" * pad)
                os.replace(path + ".part", path)
                paths.append(path)
            return paths
        finally:
            mm.close()


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    if len(a) != 3:
        sys.stderr.write(__doc__)
        return 2
    try:
        for p in split_gguf(a[0], a[1], int(a[2])):
            print("%d  %s" % (os.path.getsize(p), p))
    except (SplitError, OSError, struct.error) as e:
        sys.stderr.write("ggufsplit: %s\n" % e)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
