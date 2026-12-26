#!/usr/bin/env python3
"""A GGUF source that its publisher cut into parts (NAME-00001-of-00003.gguf): the hub holds no larger files.

Every part has a header with its own tensors; only the first one has the model's settings. join() makes one
candidate of the parts that are all there, with the header the whole file would have. The quantizer reads the
parts itself, given the first one."""
import os
import re

PART = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")
KEYS = ("split.no", "split.count", "split.tensors.count")


def names_of(first):
    """The file names of all parts, from the name of any of them; [name] when it is not a part."""
    m = PART.match(first)
    return ["%s-%05d-of-%s.gguf" % (m.group(1), i + 1, m.group(3)) for i in range(int(m.group(3)))] if m else [first]


def value(header, key):
    return next((v for k, _, v in header["kv"] if k == key), None)


def merged(headers):
    """The header of the whole file from its parts' headers in order, or None when they do not belong together."""
    if [value(h, "split.no") for h in headers] != list(range(len(headers))) or any(value(h, "split.count") != len(headers) for h in headers):
        return None
    tensors = [t for h in headers for t in h["tensors"]]
    if value(headers[0], "split.tensors.count") not in (None, len(tensors)):
        return None
    return dict(headers[0], tensors=tensors, kv=[x for x in headers[0]["kv"] if x[0] not in KEYS],
                whole={k: v for k, v in headers[0]["whole"].items() if k not in KEYS})


def join(cands):
    """CANDS with every complete set of parts replaced by one candidate that names its `parts`."""
    out, by_name, done = [], {c["file"]: c for c in cands}, set()
    for c in cands:
        names = names_of(c["file"])
        parts = [by_name.get(n) for n in names]
        if len(names) == 1 or any(p is None or p.get("header") is None for p in parts):
            out.append(c)
            continue
        if names[0] in done:
            continue
        whole = merged([p["header"] for p in parts])
        if whole is None:
            out.append(c)
            continue
        done.add(names[0])
        sizes = [p.get("size") for p in parts]
        out.append(dict(parts[0], header=whole, parts=parts, size=sum(sizes) if all(sizes) else None))
    return out


def beside(path):
    """A local part and the other parts beside it; [path] for a whole file."""
    d = os.path.dirname(path)
    parts = [os.path.join(d, n) for n in names_of(os.path.basename(path))]
    return parts if all(os.path.isfile(p) for p in parts) else [path]


def local_header(path, read):
    """What READ(path) says for a whole file, and the same for the whole model when PATH is its first part."""
    parts = beside(path)
    if len(parts) == 1:
        return read(path)
    got = [read(p) for p in parts]
    return merged([h for h, _ in got]) or got[0][0], sum(n for _, n in got)
