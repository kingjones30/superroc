#!/usr/bin/env python3
"""tools/factory/ggufsplit.py: the shards hold every key and every tensor byte of the source, in order,
aligned, with the split keys the engine's reader checks. Standard library only."""
import os
import struct
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "factory"))
import build_model as bm  # noqa: E402
import ggufsplit  # noqa: E402

FAILS = 0


def check(ok, what):
    global FAILS
    print(("PASS " if ok else "FAIL ") + what)
    FAILS += 0 if ok else 1


def s(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, tensors, extra_kv=b"", n_extra=0, alignment=None):
    """tensors: [(name, nbytes)]; the bytes of tensor i are (i * 37 + position) % 251."""
    kv = s("general.architecture") + struct.pack("<I", 8) + s("testarch")
    kv += s("test.count") + struct.pack("<II", 4, 7)
    kv += s("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 3) + s("a") + s("bb") + s("ccc")
    n_kv = 3
    if alignment:
        kv += s("general.alignment") + struct.pack("<II", 4, alignment)
        n_kv += 1
    al = alignment or 32
    infos, off, blobs = b"", 0, []
    for i, (name, n) in enumerate(tensors):
        infos += s(name) + struct.pack("<I", 1) + struct.pack("<Q", n) + struct.pack("<I", 24) + struct.pack("<Q", off)
        blobs.append(bytes((i * 37 + k) % 251 for k in range(n)))
        off += (n + al - 1) // al * al
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), n_kv + n_extra) + kv + extra_kv + infos
    head += b"\0" * ((len(head) + al - 1) // al * al - len(head))
    with open(path, "wb") as f:
        f.write(head)
        for i, b in enumerate(blobs):
            f.write(b)
            if i != len(blobs) - 1:
                f.write(b"\0" * ((len(b) + al - 1) // al * al - len(b)))
    return blobs


def read_shard(path):
    data = open(path, "rb").read()
    h = bm.parse_gguf_header(data)
    kv = bm.kv_dict(h)
    al = int(kv.get("general.alignment", 32))
    start = (h["header_len"] + al - 1) // al * al
    return h, kv, data, start


def main():
    tmp = tempfile.mkdtemp(prefix="split-test-")
    src = os.path.join(tmp, "m.gguf")
    sizes = [("t0", 100), ("t1", 64), ("t2", 1000), ("t3", 33), ("t4", 500), ("t5", 7)]
    blobs = write_gguf(src, sizes)
    stem = os.path.join(tmp, "out", "Model-Q4")
    os.makedirs(os.path.dirname(stem))
    paths = ggufsplit.split_gguf(src, stem, 700)
    check([os.path.basename(p) for p in paths] == ["Model-Q4-%05d-of-00003.gguf" % k for k in (1, 2, 3)], "shard names: %s" % [os.path.basename(p) for p in paths])
    names, ok_bytes, ok_align, counts = [], True, True, []
    for k, p in enumerate(paths):
        h, kv, data, start = read_shard(p)
        counts.append(len(h["tensors"]))
        check(kv.get("split.no") == k and kv.get("split.count") == 3 and kv.get("split.tensors.count") == 6, "shard %d carries the split keys" % (k + 1))
        if k == 0:
            check(kv.get("general.architecture") == "testarch" and kv.get("test.count") == 7 and kv.get("tokenizer.ggml.tokens") == ["a", "bb", "ccc"]
                  and len(h["kv"]) == 6, "the first shard keeps every metadata key")
        else:
            check(sorted(kv) == ["general.architecture", "split.count", "split.no", "split.tensors.count"],
                  "shard %d holds the split keys and the architecture" % (k + 1))
        for t in h["tensors"]:
            i = [n for n, _ in sizes].index(t["name"])
            names.append(t["name"])
            ok_align &= t["offset"] % 32 == 0
            ok_bytes &= data[start + t["offset"]:start + t["offset"] + sizes[i][1]] == blobs[i]
    check(names == [n for n, _ in sizes], "every tensor once, in the source's order: %s" % names)
    check(ok_bytes, "every tensor's bytes equal the source's")
    check(ok_align, "every tensor starts on the alignment")
    check(counts == [2, 1, 3], "a tensor larger than the limit gets a shard of its own: %s" % counts)
    one = ggufsplit.split_gguf(src, os.path.join(tmp, "one"), 10 ** 9)
    h, kv, data, start = read_shard(one[0])
    check(len(one) == 1 and one[0].endswith("one-00001-of-00001.gguf") and kv.get("split.count") == 1 and len(h["tensors"]) == 6, "a limit above the size gives one shard")
    # another alignment
    src64 = os.path.join(tmp, "m64.gguf")
    blobs64 = write_gguf(src64, sizes, alignment=64)
    p64 = ggufsplit.split_gguf(src64, os.path.join(tmp, "a64"), 700)
    ok = True
    for p in p64:
        h, kv, data, start = read_shard(p)
        for t in h["tensors"]:
            i = [n for n, _ in sizes].index(t["name"])
            ok &= t["offset"] % 64 == 0 and start % 64 == 0 and data[start + t["offset"]:start + t["offset"] + sizes[i][1]] == blobs64[i]
    check(ok and len(p64) > 1, "a file with 64-byte alignment keeps it")
    # refusals: nothing is written
    for label, make, word in (
            ("a shard", lambda: ggufsplit.split_gguf(paths[1], os.path.join(tmp, "again"), 100), "already a shard"),
            ("not a GGUF", lambda: (open(os.path.join(tmp, "x.bin"), "wb").write(b"hello world, not a model file"),
                                    ggufsplit.split_gguf(os.path.join(tmp, "x.bin"), os.path.join(tmp, "x"), 100)), "not a GGUF"),
            ("a zero limit", lambda: ggufsplit.split_gguf(src, os.path.join(tmp, "z"), 0), "positive")):
        try:
            make()
            check(False, "%s is refused" % label)
        except ggufsplit.SplitError as e:
            check(word in str(e), "%s is refused: %s" % (label, e))
    check(not [n for n in os.listdir(tmp) if n.startswith(("again", "x-", "z-"))], "a refused split writes no file")
    check(ggufsplit.main([src, os.path.join(tmp, "cli"), "700"]) == 0 and ggufsplit.main([os.path.join(tmp, "x.bin"), os.path.join(tmp, "c2"), "700"]) == 1,
          "command line: 0 on success, 1 on a refusal")
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    print("FAILURES %d" % FAILS)
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
