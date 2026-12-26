#!/usr/bin/env python3
"""Checks of tools/factory/fetch.py: a file is written in place piece by piece (the disk holds it once, memory
holds a few megabytes), a stopped download goes on from its markers, a failure in passing is retried, a server
that ignores byte ranges is refused, and a disk that says no is not retried."""
import concurrent.futures
import contextlib
import errno
import hashlib
import io
import os
import resource
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "factory"))
import ahead  # noqa: E402
import fetch  # noqa: E402

FAILS = []


def check(ok, what):
    if not ok:
        FAILS.append(what)
        print("FAIL " + what)


class Srv:
    BLOB = bytes((i * 7 + (i >> 8)) & 255 for i in range(3 * 1024 * 1024 + 12345))
    LOG, FAIL_FROM, FAIL_NEXT, IGNORE_RANGE, CUT, LOCK = [], None, 0, False, 0, threading.Lock()

    @classmethod
    def start(cls):
        class H(BaseHTTPRequestHandler):
            def log_message(self, *x):
                pass

            def do_GET(self):
                rng = self.headers.get("Range") or ""
                Srv.LOG.append(rng)
                a, b = (int(x) for x in rng.split("=")[1].split("-")) if rng else (0, len(Srv.BLOB) - 1)
                if (Srv.FAIL_FROM is not None and a >= Srv.FAIL_FROM) or Srv.FAIL_NEXT > 0:
                    Srv.FAIL_NEXT -= 1
                    self.send_response(503)
                    self.end_headers()
                    return
                body = Srv.BLOB if Srv.IGNORE_RANGE or not rng else Srv.BLOB[a:b + 1]
                with Srv.LOCK:
                    cut, Srv.CUT = Srv.CUT > 0 and len(body) > 2 * fetch.CHUNK, Srv.CUT - (Srv.CUT > 0 and len(body) > 2 * fetch.CHUNK)
                self.send_response(200 if Srv.IGNORE_RANGE or not rng else 206)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body[:fetch.CHUNK + 7] if cut else body)
                except (BrokenPipeError, ConnectionResetError):
                    pass
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        return "http://127.0.0.1:%d/f.bin" % cls.httpd.server_address[1]


def main():
    url = Srv.start()
    size, want = len(Srv.BLOB), hashlib.sha256(Srv.BLOB).hexdigest()
    fetch.SEG_BYTES, fetch.CHUNK = 256 * 1024, 64 * 1024
    os.environ["BUILD_MODEL_FETCH_BACKOFF"] = "0"
    nseg = (size + fetch.SEG_BYTES - 1) // fetch.SEG_BYTES
    with tempfile.TemporaryDirectory() as tmp:
        dest, segs = os.path.join(tmp, "a.bin"), os.path.join(tmp, "segs-a")
        fetch.fetch_one(url, dest, size, None, segs)
        marks = sorted(os.listdir(segs))
        check(hashlib.sha256(open(dest, "rb").read()).hexdigest() == want, "the file arrives whole")
        check(len(marks) == nseg and sum(os.path.getsize(os.path.join(segs, m)) for m in marks) < 64 * nseg and not os.path.exists(dest + ".part"),
              "the disk holds the file once: %d markers of a few bytes, no second copy" % len(marks))
        check(len(Srv.LOG) == nseg and len(set(Srv.LOG)) == nseg, "one request per piece: %d" % len(Srv.LOG))

        # what is told of is there, in order, and is never written again: a broken piece goes on behind its last chunk
        for name, cut in (("whole", 0), ("broken", 2)):
            dest, segs = os.path.join(tmp, name), os.path.join(tmp, "segs-" + name)
            told, arr = [], ahead.Arriving(dest + ".part")
            keep = arr.advance

            def advance(n):
                told.append(n)
                check(os.pread(arr.fd, n, 0) == Srv.BLOB[:n], "%s: the first %d bytes are there when they are told of" % (name, n))
                keep(n)
            arr.advance, Srv.LOG, Srv.CUT = advance, [], cut
            hashed = concurrent.futures.ThreadPoolExecutor(1).submit(arr.sha256)
            fetch.fetch_one(url, dest, size, None, segs, arriving=arr)
            arr.end()
            check(hashed.result(30) == want and max(told) == size and Srv.CUT == 0, "%s: the hash is made while the file arrives" % name)
            again = [r for r in Srv.LOG if int(r.split("=")[1].split("-")[0]) % fetch.SEG_BYTES]
            check(len(again) == cut, "%s: %d pieces went on where they broke off: %s" % (name, cut, again))
        # a download that stops goes on from its markers
        dest, segs = os.path.join(tmp, "b.bin"), os.path.join(tmp, "segs-b")
        Srv.FAIL_FROM = 5 * fetch.SEG_BYTES
        os.environ["BUILD_MODEL_FETCH_TRIES"] = "1"
        try:
            fetch.fetch_one(url, dest, size, None, segs)
            check(False, "a server that fails ends the download")
        except Exception:
            pass
        done = [m for m in os.listdir(segs) if not m.endswith(".tmp")]
        check(len(done) == 5 and os.path.getsize(dest + ".part") == size and not os.path.exists(dest), "five pieces are marked, the rest is not: %s" % sorted(done))
        Srv.FAIL_FROM, Srv.LOG[:] = None, []
        fetch.fetch_one(url, dest, size, None, segs)
        check(len(Srv.LOG) == nseg - 5 and hashlib.sha256(open(dest, "rb").read()).hexdigest() == want,
              "the second try asks only for the missing pieces (%d) and the file is whole" % len(Srv.LOG))

        # markers without their file mean nothing: start again
        dest2 = os.path.join(tmp, "b2.bin")
        Srv.LOG[:] = []
        fetch.fetch_one(url, dest2, size, None, segs)
        check(len(Srv.LOG) == nseg and open(dest2, "rb").read() == Srv.BLOB, "old markers beside no file are dropped")

        # a failure in passing is tried again
        os.environ["BUILD_MODEL_FETCH_TRIES"] = "4"
        Srv.FAIL_NEXT, err = 3, io.StringIO()
        with contextlib.redirect_stderr(err):
            fetch.fetch_one(url, os.path.join(tmp, "c.bin"), size, None, os.path.join(tmp, "segs-c"))
        check(open(os.path.join(tmp, "c.bin"), "rb").read() == Srv.BLOB and err.getvalue().count("fetch: HTTP 503") == 3, "three busy answers are retried: %s" % err.getvalue()[-200:])

        # a server that ignores the byte range must not fill the file with the wrong bytes
        Srv.IGNORE_RANGE = True
        os.environ["BUILD_MODEL_FETCH_TRIES"] = "1"
        try:
            fetch.fetch_one(url, os.path.join(tmp, "d.bin"), size, None, os.path.join(tmp, "segs-d"))
            check(False, "a server that ignores ranges is refused")
        except RuntimeError as e:
            check("ignored the byte range" in str(e) and not os.path.exists(os.path.join(tmp, "d.bin")), "refused with the reason: %s" % e)
        Srv.IGNORE_RANGE = False

        # no size known: one stream
        fetch.fetch_one(url, os.path.join(tmp, "e.bin"), None, None, os.path.join(tmp, "segs-e"))
        check(open(os.path.join(tmp, "e.bin"), "rb").read() == Srv.BLOB, "a file of unknown size comes as one stream")

        # a small read for a header
        st, got = fetch.fetch_range(url, 10, 19)
        check(st == 206 and got == Srv.BLOB[10:20], "a byte range for a header")

        # a disk that says no (here: a file-size limit) is not tried again
        os.environ["BUILD_MODEL_FETCH_TRIES"] = "4"
        soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
        resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, hard))
        Srv.LOG[:], err = [], io.StringIO()
        try:
            with contextlib.redirect_stderr(err):
                fetch.fetch_one(url, os.path.join(tmp, "f.bin"), size, None, os.path.join(tmp, "segs-f"))
            got_errno = None
        except OSError as e:
            got_errno = e.errno
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
        check(got_errno == errno.EFBIG and "try 2" not in err.getvalue(), "a file-size limit ends the download at once: errno %s %s" % (got_errno, err.getvalue()[-120:]))
    print("FAILURES %d" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
