#!/usr/bin/env python3
"""Build the draft-head row list from tokenizer id streams and a GGUF vocabulary.

The id streams are raw little-endian int32, the form produced by
gemma4_tokenizer_test --encode. Ranking is by count. Every unknown, control
and user-defined token (GGUF token_type 2, 3 and 4), every byte-fallback
token whose text is <0xXX>, and every token whose text is only digits,
punctuation or whitespace is kept even when its count is zero. The list
length is --size unless the kept classes are larger than that, or the
corpus does not contain that many positively counted ids.

Usage:
  build_head_list.py --gguf MODEL --part NAME=IDS.bin [--part NAME=IDS.bin ...]
      --out PATH [--size 32768] [--files NAME=LIST.txt]
"""

import argparse
import array
import hashlib
import os
import re
import struct
import sys
import unicodedata

BYTE_FALLBACK = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")
TYPE_UNKNOWN = 2
TYPE_CONTROL = 3
TYPE_USER = 4

_SCALAR = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}
_STRING = 8
_ARRAY = 9


class Gguf:
    def __init__(self, fh):
        self.fh = fh
        magic = fh.read(4)
        if magic != b"GGUF":
            raise ValueError("not a GGUF file")
        self.version = struct.unpack("<I", fh.read(4))[0]
        if self.version not in (2, 3):
            raise ValueError(f"unsupported GGUF version {self.version}")

    def _take(self, fmt):
        size = struct.calcsize("<" + fmt)
        data = self.fh.read(size)
        if len(data) != size:
            raise ValueError("short read")
        return struct.unpack("<" + fmt, data)[0]

    def _u(self):
        return self._take("Q" if self.version >= 2 else "I")

    def string(self):
        n = self._u()
        data = self.fh.read(n)
        if len(data) != n:
            raise ValueError("short string")
        return data.decode("utf-8", "replace")

    def skip(self, vtype):
        if vtype == _STRING:
            n = self._u()
            self.fh.seek(n, 1)
            return
        if vtype == _ARRAY:
            elem = self._take("I")
            count = self._u()
            for _ in range(count):
                self.skip(elem)
            return
        if vtype not in _SCALAR:
            raise ValueError(f"unknown GGUF type {vtype}")
        self.fh.seek(struct.calcsize("<" + _SCALAR[vtype]), 1)

    def value(self, vtype):
        if vtype == _STRING:
            return self.string()
        if vtype == _ARRAY:
            elem = self._take("I")
            count = self._u()
            if elem == _STRING:
                return [self.string() for _ in range(count)]
            if elem in (4, 5):
                fmt = "<" + _SCALAR[elem]
                size = struct.calcsize(fmt)
                raw = self.fh.read(size * count)
                if len(raw) != size * count:
                    raise ValueError("short array")
                return list(struct.unpack("<" + _SCALAR[elem] * count, raw))
            items = [self.value(elem) for _ in range(count)]
            return items
        if vtype not in _SCALAR:
            raise ValueError(f"unknown GGUF type {vtype}")
        return self._take(_SCALAR[vtype])


def read_vocab(path):
    with open(path, "rb") as fh:
        gg = Gguf(fh)
        n_tensors = gg._u()
        n_kv = gg._u()
        tokens = None
        types = None
        del n_tensors
        for _ in range(n_kv):
            key = gg.string()
            vtype = gg._take("I")
            if key == "tokenizer.ggml.tokens" and vtype == _ARRAY:
                tokens = gg.value(vtype)
            elif key == "tokenizer.ggml.token_type" and vtype == _ARRAY:
                types = gg.value(vtype)
            else:
                gg.skip(vtype)
    if not isinstance(tokens, list) or not tokens or not isinstance(tokens[0], str):
        raise ValueError("tokenizer.ggml.tokens is not a string array")
    if not isinstance(types, list) or not types:
        raise ValueError("tokenizer.ggml.token_type is not an integer array")
    if len(types) != len(tokens):
        raise ValueError(
            f"token_type length {len(types)} != vocabulary {len(tokens)}"
        )
    return tokens, [int(t) for t in types]


def is_structural(text):
    if text == "":
        return False
    for ch in text:
        if ch.isdigit() or ch.isspace():
            continue
        if unicodedata.category(ch).startswith("P"):
            continue
        return False
    return True


def kept_classes(tokens, types):
    """Ids that are always kept, and the size of each class (an id may be in several)."""
    must = set()
    unknown = control = user = byte = structural = 0
    for i, text in enumerate(tokens):
        typ = types[i]
        keep = False
        if typ == TYPE_UNKNOWN:
            unknown += 1
            keep = True
        elif typ == TYPE_CONTROL:
            control += 1
            keep = True
        elif typ == TYPE_USER:
            user += 1
            keep = True
        if BYTE_FALLBACK.match(text):
            byte += 1
            keep = True
        if is_structural(text):
            structural += 1
            keep = True
        if keep:
            must.add(i)
    return must, {
        "unknown": unknown,
        "control": control,
        "user_defined": user,
        "byte_fallback": byte,
        "digit_punct_space": structural,
        "union": len(must),
    }


def choose(counts, must, target):
    """Frequency order, must-keep always present. Returns (ids, reason)."""
    positive = [i for i, c in enumerate(counts) if c > 0]
    positive.sort(key=lambda i: (-counts[i], i))
    reason = "target"
    limit = target
    if len(must) > target:
        limit = len(must)
        reason = "kept classes exceed the target"
    selected = set(must)
    for i in positive:
        if len(selected) >= limit:
            break
        selected.add(i)
    if len(selected) < target and reason == "target":
        reason = "fewer positively counted ids than the target"
    ranked = sorted(selected, key=lambda i: (-counts[i], i))
    return ranked, reason


def accumulate(path, counts, seen):
    total = 0
    overflow = 0
    vocab = len(counts)
    with open(path, "rb") as fh:
        while True:
            raw = fh.read(4 << 20)
            if not raw:
                break
            if len(raw) % 4 != 0:
                raise ValueError(f"{path} is not a whole number of int32s")
            nums = array.array("i")
            nums.frombytes(raw)
            if sys.byteorder != "little":
                nums.byteswap()
            for ident in nums:
                total += 1
                if ident < 0 or ident >= vocab:
                    overflow += 1
                    continue
                if seen[ident] == 0:
                    seen[ident] = 1
                counts[ident] += 1
    return total, overflow


def coverage_of(path, selected, vocab):
    chosen = bytearray(vocab)
    for ident in selected:
        if 0 <= ident < vocab:
            chosen[ident] = 1
    total = 0
    covered = 0
    seen = bytearray(vocab)
    distinct = 0
    with open(path, "rb") as fh:
        while True:
            raw = fh.read(4 << 20)
            if not raw:
                break
            if len(raw) % 4 != 0:
                raise ValueError(f"{path} is not a whole number of int32s")
            nums = array.array("i")
            nums.frombytes(raw)
            if sys.byteorder != "little":
                nums.byteswap()
            for ident in nums:
                total += 1
                if ident < 0 or ident >= vocab:
                    continue
                if seen[ident] == 0:
                    seen[ident] = 1
                    distinct += 1
                if chosen[ident]:
                    covered += 1
    return total, distinct, covered


def write_inc(path, ranked, lines):
    with open(path, "w", encoding="utf-8") as fh:
        for line in lines:
            fh.write("// " + line + "\n")
        fh.write("static const std::int32_t kDraftHeadRows[] = {\n")
        row = []
        for ident in ranked:
            row.append(str(ident))
            if len(row) == 8:
                fh.write("    " + ", ".join(row) + ",\n")
                row = []
        if row:
            fh.write("    " + ", ".join(row) + ",\n")
        fh.write("};\n")
        fh.write("static constexpr std::size_t kDraftHeadRowsCount =\n")
        fh.write("    sizeof(kDraftHeadRows) / sizeof(kDraftHeadRows[0]);\n")


def self_test():
    tokens = ["<unk>", "<eos>", "<pad>", "hello", "123", "...", " ", "<0x0A>", "ab"]
    types = [TYPE_UNKNOWN, TYPE_CONTROL, TYPE_USER, 1, 1, 1, 1, 1, 1]
    must, classes = kept_classes(tokens, types)
    expect = {0, 1, 2, 4, 5, 6, 7}
    if must != expect:
        raise SystemExit(f"self-test must {sorted(must)} != {sorted(expect)}")
    if classes["unknown"] != 1 or classes["control"] != 1 or classes["user_defined"] != 1:
        raise SystemExit(f"self-test class counts {classes}")
    if classes["byte_fallback"] != 1 or classes["digit_punct_space"] != 3:
        raise SystemExit(f"self-test text classes {classes}")
    counts = [0] * len(tokens)
    counts[3] = 50
    counts[8] = 40
    counts[4] = 5
    ranked, reason = choose(counts, must, 8)
    if set(ranked) != expect | {3} or reason != "target":
        raise SystemExit(f"self-test ranked set {ranked} {reason}")
    if ranked[0] != 3 or ranked[1] != 4:
        raise SystemExit(f"self-test order {ranked}")
    wider, _why = choose(counts, must, 9)
    if wider[0] != 3 or wider[1] != 8:
        raise SystemExit(f"self-test wider {wider}")
    big, why = choose(counts, must, 3)
    if why != "kept classes exceed the target" or len(big) != len(must):
        raise SystemExit(f"self-test overflow {why} {len(big)}")
    short, why = choose([0, 0, 0, 1, 0, 0, 0, 0, 0], must, 100)
    if len(short) != len(must | {3}) or why != "fewer positively counted ids than the target":
        raise SystemExit(f"self-test short {why} {short}")
    if not is_structural("\n\t") or is_structural("12a") or is_structural(""):
        raise SystemExit("self-test structural")
    print("SELF_TEST PASS")
    return 0


def parse_pair(text):
    if "=" not in text:
        raise argparse.ArgumentTypeError(f"expected NAME=PATH, got {text}")
    name, path = text.split("=", 1)
    if not name or not path:
        raise argparse.ArgumentTypeError(f"expected NAME=PATH, got {text}")
    return name, path


def main(argv):
    if len(argv) >= 2 and argv[1] == "--self-test":
        return self_test()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", required=True)
    parser.add_argument("--part", action="append", type=parse_pair, default=[])
    parser.add_argument("--files", action="append", type=parse_pair, default=[])
    parser.add_argument("--out", required=True)
    parser.add_argument("--size", type=int, default=32768)
    args = parser.parse_args(argv[1:])
    if args.size < 1:
        print("size must be positive", file=sys.stderr)
        return 2
    if not args.part:
        print("at least one --part NAME=IDS.bin is required", file=sys.stderr)
        return 2
    tokens, types = read_vocab(args.gguf)
    must, classes = kept_classes(tokens, types)
    counts = [0] * len(tokens)
    seen = bytearray(len(tokens))
    overflows = []
    for name, path in args.part:
        _total, overflow = accumulate(path, counts, seen)
        overflows.append((name, overflow))
    ranked, reason = choose(counts, must, args.size)
    selected = set(ranked)
    by_count = len(selected - must)
    lines = [
        "Draft head rows. Built by tools/gemma4/build_head_list.py.",
        "Ranked by count. Unknown (token_type 2), control (3), user-defined (4),",
        "byte-fallback <0xXX>, and digit / punctuation / whitespace tokens are kept.",
        f"gguf: {os.path.basename(args.gguf)}",
        f"size: {len(ranked)} ({reason}; target {args.size})",
        f"vocabulary: {len(tokens)}",
        f"kept_unknown: {classes['unknown']}",
        f"kept_control: {classes['control']}",
        f"kept_user_defined: {classes['user_defined']}",
        f"kept_byte_fallback: {classes['byte_fallback']}",
        f"kept_digit_punct_space: {classes['digit_punct_space']}",
        f"kept_union: {classes['union']}",
        f"kept_by_count: {by_count}",
    ]
    total_tokens = 0
    part_rows = []
    for name, path in args.part:
        total, distinct, covered = coverage_of(path, selected, len(tokens))
        total_tokens += total
        pct = 100.0 * covered / total if total else 0.0
        overflow = dict(overflows)[name]
        row = (
            f"part {name}: file {os.path.basename(path)} tokens {total} distinct {distinct} "
            f"covered {covered} ({pct:.4f}%) out_of_range {overflow}"
        )
        lines.append(row)
        part_rows.append((name, total, distinct, covered, pct, overflow))
    distinct_ids = sum(seen)
    lines.insert(6, f"total_tokens: {total_tokens}")
    lines.insert(7, f"distinct_ids: {distinct_ids}")
    file_lists = {name: path for name, path in args.files}
    for name, path in args.part:
        list_path = file_lists.get(name)
        if list_path is None:
            continue
        # Only the count and a digest of the file list are recorded: the
        # list itself holds machine-specific absolute paths.
        with open(list_path, encoding="utf-8", errors="replace") as fh:
            items = [raw.strip() for raw in fh if raw.strip()]
        digest = hashlib.sha256("\n".join(items).encode("utf-8")).hexdigest()
        lines.append(
            f"files {name}: {len(items)} listed in {os.path.basename(list_path)}, "
            f"sha256 {digest}"
        )
    write_inc(args.out, ranked, lines)
    print(f"HEADLIST size={len(ranked)} reason={reason} target={args.size}")
    print(f"HEADLIST total_tokens={total_tokens}")
    print(f"HEADLIST distinct_ids={distinct_ids}")
    print(f"HEADLIST vocabulary={len(tokens)}")
    for key in (
        "unknown",
        "control",
        "user_defined",
        "byte_fallback",
        "digit_punct_space",
        "union",
    ):
        print(f"HEADLIST kept_{key}={classes[key]}")
    print(f"HEADLIST kept_by_count={by_count}")
    for name, total, distinct, covered, pct, overflow in part_rows:
        print(
            f"HEADLIST part {name} tokens={total} distinct={distinct} "
            f"covered={covered} pct={pct:.4f} out_of_range={overflow}"
        )
    print(f"HEADLIST out={args.out}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv))
    except (OSError, ValueError) as exc:
        print(f"HEADLIST_FAIL {exc}", file=sys.stderr)
        raise SystemExit(1)
