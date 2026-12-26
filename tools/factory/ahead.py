#!/usr/bin/env python3
"""Work on a source file while it is still being downloaded.

`Arriving` knows how much of the file is there without a gap. Two things follow it: the file's SHA-256, which is
done a moment after the last byte, and `QuantizeAhead`, the quantizer, which reads each tensor as soon as it is
there. The quantizer publishes nothing before it is told that the whole file is there and has the right hash, so
a download that breaks off or brings the wrong file leaves no model behind. `run` then takes the finished build
only if it is the one its quantize stage would make now, else it makes that one."""
import hashlib
import os
import subprocess
import sys
import threading


class Arriving:
    """The bytes of one file that are there, counted from its start."""

    def __init__(self, part):
        self.part, self.ready, self.over, self.fd = part, 0, False, None
        self.cond = threading.Condition()

    def opened(self):
        """The file is there (still empty); it may be renamed before anyone reads it."""
        self.fd = os.open(self.part, os.O_RDONLY)

    def advance(self, n):
        with self.cond:
            if n > self.ready:
                self.ready = n
                self.cond.notify_all()

    def end(self):
        """No more will come: the file is whole, or its download failed."""
        with self.cond:
            self.over = True
            self.cond.notify_all()

    def more_than(self, seen):
        """Wait for more bytes than SEEN; returns what is there, SEEN when no more will come."""
        with self.cond:
            self.cond.wait_for(lambda: self.ready > seen or self.over)
            return self.ready

    def sha256(self, chunk=1 << 22):
        """The hash of all that arrives, read right behind the download."""
        h, at = hashlib.sha256(), 0
        try:
            while True:
                there = self.more_than(at)
                if there <= at:
                    return h.hexdigest()
                while at < there:  # unbuffered: a byte behind THERE may not have come yet
                    b = os.pread(self.fd, min(chunk, there - at), at)
                    if not b:
                        return None
                    h.update(b)
                    at += len(b)
        finally:
            if self.fd is not None:
                os.close(self.fd)


class QuantizeAhead:
    """The quantizer on a file that is still arriving. ARGV is the plain command of the quantize stage, SUMS the
    file that names the hash the source must have; it goes when the source turns out to be something else. TOOLS are
    the quantizer and the matrix as they were before the start: path, size and hash."""

    def __init__(self, argv, sums, tools=()):
        self.argv, self.sums, self.arriving, self.proc, self.feeder = argv, sums, None, None, None
        self.tools = list(tools)

    def follow(self, arriving):
        """The download of the file has started."""
        self.arriving, self.feeder = arriving, threading.Thread(target=self._feed, daemon=True)
        self.feeder.start()

    def _feed(self):
        seen = 0
        while True:
            there = self.arriving.more_than(seen)
            if there <= seen:
                return
            seen = there
            try:
                if self.proc is None:
                    self.proc = subprocess.Popen(self.argv[:1] + ["--input-part", self.arriving.part] + self.argv[1:], stdin=subprocess.PIPE)
                    os.setpriority(os.PRIO_PROCESS, self.proc.pid, 5)  # the download goes first
                self.proc.stdin.write(b"%d\n" % there)
                self.proc.stdin.flush()
            except OSError:  # the quantizer has stopped: the quantize stage runs it again and shows why
                return

    def close(self, good):
        """The download is over. GOOD: the file is whole and has the right hash."""
        if not good and os.path.exists(self.sums):
            os.remove(self.sums)
        if self.feeder is None:  # the file was there already
            return
        self.arriving.end()
        self.feeder.join()
        if self.proc is None:
            return
        try:
            if good:
                self.proc.stdin.write(b"ok\n")
            self.proc.stdin.close()
        except OSError:
            pass
        if not good:
            self.proc.wait()

    def result(self, argv, inputs=()):
        """The finished run, or None when it failed or was a run for something else than ARGV or with other tools
        than the stage's INPUTS name: the paths in ARGV say nothing about a file that was replaced meanwhile."""
        if self.proc is None:
            return None
        rc = self.proc.wait()
        replaced = [os.path.basename(t["path"]) for t in self.tools if t not in inputs]
        if rc == 0 and argv == self.argv and not replaced:
            return subprocess.CompletedProcess(argv, 0)
        print("quantize: the build made during the download is not used (%s)"
              % ("exit %d" % rc if rc else "%s was replaced" % ", ".join(replaced) if replaced else "other settings"),
              file=sys.stderr, flush=True)
        return None


def can_quantize_ahead(plan, quant_out):
    """The one file of a build that can be quantized while it arrives, or None: one GGUF of known size and hash
    from a repository, no build in the folder that parts could be taken from."""
    files = [f for f in plan.get("files") or [] if f.get("kind") != "adapter"]
    if os.environ.get("BUILD_MODEL_NO_EARLY") or plan.get("local_root") or (plan.get("picked") or {}).get("kind") != "gguf" or len(files) != 1 or os.path.exists(quant_out):
        return None
    f = files[0]
    return f if f.get("size") and f.get("sha256") and f["sha256"] == plan["picked"].get("sha256") else None
