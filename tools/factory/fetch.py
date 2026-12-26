#!/usr/bin/env python3
"""Downloads for the factory: byte ranges for headers, and whole files written in place.

A file is fetched as pieces side by side. Each piece is read a few megabytes at a time and written straight
to its place in DEST.part, so the disk holds the file once and memory holds only what is in flight: a 100 GB
source costs 100 GB of disk and a few tens of megabytes of memory. One small marker per finished piece lets
a stopped download go on where it was."""
import concurrent.futures
import errno
import os
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request

SEG_BYTES = int(os.environ.get("BUILD_MODEL_SEG_BYTES", str(64 * 1024 * 1024)))
FETCH_WORKERS = int(os.environ.get("BUILD_MODEL_FETCH_WORKERS", "16"))
MAX_SEGS = 512
CHUNK = 4 * 1024 * 1024
NO_RETRY_ERRNO = (errno.EFBIG, errno.ENOSPC, errno.EDQUOT, errno.EROFS, errno.EACCES)  # the disk says no: trying again changes nothing


def eprint(*a):
    print(*a, file=sys.stderr, flush=True)


def _request(url, start=None, end=None):
    req = urllib.request.Request(url, headers={"Range": "bytes=%d-%d" % (start, end)} if start is not None else {})
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok and "huggingface.co" in url:
        req.add_header("Authorization", "Bearer " + tok)
    return req


def _attempts(what, start, fn):
    """Run fn(); a failure in passing (a dropped connection, a busy server) is tried again with a growing pause,
    because the factory runs for minutes to hours and one bad second must not end a build. A refusal (4xx) and a
    disk that says no are not retried."""
    tries = max(1, int(os.environ.get("BUILD_MODEL_FETCH_TRIES", "4")))
    for n in range(tries):
        try:
            return fn()
        except urllib.error.HTTPError as e:
            if e.code == 416 and what == "range":
                return 416, b""
            if e.code not in (408, 429) and e.code < 500 or n == tries - 1:
                raise
            why = "HTTP %d" % e.code
        except (urllib.error.URLError, OSError, EOFError) as e:  # timeouts, resets, short reads
            if n == tries - 1 or getattr(e, "errno", None) in NO_RETRY_ERRNO:
                raise
            why = type(e).__name__
        eprint("fetch: %s at byte %d, try %d of %d" % (why, start, n + 2, tries))
        time.sleep(float(os.environ.get("BUILD_MODEL_FETCH_BACKOFF", "2")) * (2 ** n))


def fetch_range(url, start, end, timeout=120):
    """(status, bytes) of one byte range, held in memory: for headers and other small reads."""
    def once():
        with urllib.request.urlopen(_request(url, start, end), timeout=timeout) as r:
            return r.status, r.read()
    return _attempts("range", start, once)


def fetch_range_into(url, start, end, fd, timeout=120, tell=None):
    """One byte range written to its place in the open file FD, a chunk at a time. TELL(offset) hears how far it
    is. A further try goes on behind the last chunk, so no byte that was told of is written again."""
    at = [start]

    def once():
        with urllib.request.urlopen(_request(url, at[0], end), timeout=timeout) as r:
            if r.status == 200 and at[0] > 0:
                raise RuntimeError("the server ignored the byte range and sent the file from its start")
            while at[0] <= end:
                chunk = r.read(min(CHUNK, end - at[0] + 1))
                if not chunk:
                    break
                done = 0
                while done < len(chunk):
                    done += os.pwrite(fd, chunk[done:] if done else chunk, at[0] + done)
                at[0] += len(chunk)
                if tell:
                    tell(at[0])
        if at[0] != end + 1:
            raise EOFError("short read: %d of %d bytes" % (at[0] - start, end - start + 1))
    return _attempts("piece", start, once)


def fetch_one(url, dest, size, sha256, segs_dir, timeout=120, arriving=None):
    """Download one file to DEST. SEGS_DIR holds one small marker per finished piece of DEST.part.
    ARRIVING (ahead.Arriving) hears how much of a file of known size is there without a gap."""
    os.makedirs(segs_dir, exist_ok=True)
    part = dest + ".part"
    if size is None:  # no size known: one stream, start to end
        def whole():
            with urllib.request.urlopen(_request(url), timeout=timeout) as r, open(part, "wb") as f:
                shutil.copyfileobj(r, f, CHUNK)
        _attempts("file", 0, whole)
        os.replace(part, dest)
        return
    seglen = max(SEG_BYTES, (size + MAX_SEGS - 1) // MAX_SEGS)
    nseg = max(1, (size + seglen - 1) // seglen)
    mark = lambda i: os.path.join(segs_dir, "seg-%04d" % i)  # noqa: E731
    if not (os.path.exists(part) and os.path.getsize(part) == size):  # nothing to go on from
        for n in os.listdir(segs_dir):
            os.remove(os.path.join(segs_dir, n))
        with open(part, "wb") as f:
            f.truncate(size)
    missing = [(i, i * seglen, min(size, (i + 1) * seglen) - 1) for i in range(nseg) if not os.path.exists(mark(i))]
    ends = [min(size, (i + 1) * seglen) for i in range(nseg)]
    at, first, lock = list(ends), [0], threading.Lock()  # how far each piece is; the first one that is not there
    for i, s, _ in missing:
        at[i] = s

    def tell(i=None, off=0):
        with lock:
            if i is not None:
                at[i] = off
            while first[0] < nseg and at[first[0]] == ends[first[0]]:
                first[0] += 1
            arriving.advance(at[first[0]] if first[0] < nseg else size)
    fd = os.open(part, os.O_WRONLY)
    if arriving:
        arriving.opened()
        tell()
    try:
        def get_one(job):
            i, s, e = job
            fetch_range_into(url, s, e, fd, timeout, (lambda off: tell(i, off)) if arriving else None)
            os.fsync(fd)  # the piece is on the disk before its marker says so
            with open(mark(i) + ".tmp", "w") as f:
                f.write("%d-%d\n" % (s, e))
            os.replace(mark(i) + ".tmp", mark(i))
        if missing:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(FETCH_WORKERS, len(missing)))) as ex:
                list(ex.map(get_one, missing))
    finally:
        os.close(fd)
    os.replace(part, dest)
