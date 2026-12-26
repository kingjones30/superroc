#!/usr/bin/env python3
"""The SHA-256 of files of many gigabytes, and the proof that a file did not change while something used it.
Standard library only."""
import hashlib
import os

_SHA_SEEN = {}


def stamp(path):
    """What changes when a file is replaced or written to."""
    st = os.stat(path)
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def sha_file(path, chunk=1 << 22):
    """The file's SHA-256. One run asks for the same 50 GB several times: an unchanged file is read once."""
    key = stamp(path)
    if key not in _SHA_SEEN:
        got = _sha_file(path, chunk)
        if key != stamp(path):
            return got  # written to while it was read
        _SHA_SEEN[key] = got
    return _SHA_SEEN[key]


def remember_sha(path, sha):
    """The hash of a file that was read while it was written, for later questions."""
    if sha:
        _SHA_SEEN[stamp(path)] = sha
    return sha


def _sha_file(path, chunk):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()


def used(paths, before):
    """The hashes of PATHS after they were used. BEFORE is their stamps from before that; ValueError when one of
    them is no longer the file it was."""
    out = [sha_file(p) for p in paths]
    changed = [os.path.basename(p) for p, b in zip(paths, before) if stamp(p) != b]
    if changed:
        raise ValueError("%s changed while it was being tested" % ", ".join(changed))
    return out
