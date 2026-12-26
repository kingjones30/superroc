#!/usr/bin/env python3
"""What pictures do to the rest of a NemoChonk server: its memory, the streams
of other users, the stall timeout, and a picture that fails.

    python3 vision_load_check.py MODEL PROJECTOR [--superroc PROGRAM]
        [--logs DIR] [--only NAME[,NAME]] [--count N] [-- MORE SERVER OPTIONS]

Beside vision_server_check.py, which checks the answers. Runs on a machine
with the model, about 65 GB of free memory and ten minutes of time; prints one
line per check and exits with 0 only when all of them passed. The checks are
memory, stream, document and failure.
"""

import argparse
import http.client
import json
import re
import struct
import sys
import tempfile
import threading
import time
import zlib
from pathlib import Path

from vision_server_check import (FIRST, READ, Report, Server, part, printed, text, user)

CONTEXT = 70000
PAGE = (1092, 1540)
PAGES = 29
COUNTED = 1400


def small_png(number):
    """1540 x 1540 pixels of one bit, about 1 KB; each number another file."""

    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    rows = bytearray((b"\0" + b"\xff" * 193) * 1540)
    rows[1:5] = struct.pack(">I", number)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", 1540, 1540, 1, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes(rows), 9)) + chunk(b"IEND", b""))


def memory(server, name):
    status = Path(f"/proc/{server.process.pid}/status").read_text()
    return int(re.search(name + r":\s+(\d+)", status)[1]) / 1024


class Stream(threading.Thread):
    """A long answer of another user, with the time of every piece."""

    def __init__(self, server, tokens):
        super().__init__()
        self.times, self.error, self.finish = [], "", None
        self.address = server.base.removeprefix("http://")
        self.body = json.dumps({
            "model": server.model["id"], "stream": True, "max_tokens": tokens, "temperature": 0,
            "reasoning_effort": "none", "messages": [user(text(
                "Write the numbers from 1 to 5000 in words, one per line, without stopping."))]})
        self.start()

    def run(self):
        line = http.client.HTTPConnection(self.address, timeout=900)
        try:
            line.request("POST", "/v1/chat/completions", self.body,
                         {"Content-Type": "application/json"})
            for raw in line.getresponse():
                if not raw.startswith(b"data: ") or raw.startswith(b"data: [DONE]"):
                    continue
                event = json.loads(raw[6:])
                if "error" in event:
                    self.error = json.dumps(event["error"])[:300]
                for choice in event.get("choices", []):
                    if choice.get("delta", {}).get("content"):
                        self.times.append(time.monotonic())
                    self.finish = choice.get("finish_reason") or self.finish
        except (OSError, ValueError, http.client.HTTPException) as error:
            self.error = repr(error)
        finally:
            line.close()

    def wait_for(self, pieces):
        while len(self.times) < pieces and self.is_alive():
            time.sleep(0.01)

    def gap(self, begin, end):
        """The longest wait for a piece between two times, and the pieces."""
        times = [t for t in self.times if begin <= t <= end]
        marks = [begin, *times, end]
        return max(b - a for a, b in zip(marks, marks[1:])), len(times)


def check_memory(server, check, count):
    question = {"model": server.model["id"], "messages": [
        user(*[part(small_png(i)) for i in range(count)], text(READ))]}
    # The peak starts again from what the server holds now.
    Path(f"/proc/{server.process.pid}/clear_refs").write_text("5")
    before = memory(server, "VmRSS")
    begin = time.monotonic()
    status, body = server.post("/v1/messages/count_tokens", to_messages(question))
    seconds = time.monotonic() - begin
    extra = memory(server, "VmHWM") - before
    tokens = body.get("input_tokens", 0) if status == 200 else 0
    check(f"counting {count} small files of 1540 x 1540 pixels", status == 200
          and tokens > count * 3080 and extra < 200,
          f"{status}, {tokens} tokens in {seconds:.2f} s, at most {extra:.0f} MB extra "
          f"for {len(json.dumps(question)) / 1e6:.2f} MB of request")


def to_messages(question):
    """The same request with the image blocks of the Messages interface."""
    content = [block if block["type"] == "text" else {"type": "image", "source": {
        "type": "base64", "media_type": "image/png",
        "data": block["image_url"]["url"].split(",", 1)[1]}}
        for block in question["messages"][0]["content"]]
    return {**question, "messages": [{"role": "user", "content": content}]}


def check_stream(server, check):
    page = printed(FIRST, 7, *PAGE)
    stream = Stream(server, 3000)
    stream.wait_for(30)
    quiet, _ = stream.gap(stream.times[5], time.monotonic())
    begin = time.monotonic()
    reply = server.chat([user(part(page), text(READ))])
    end = time.monotonic()
    gap, pieces = stream.gap(begin, end)
    check("a page is read beside a stream", all(line in reply.text for line in FIRST), reply)
    check("the stream gets a token at least every second", gap < 1 and not stream.error
          and stream.is_alive(), f"longest wait {gap:.2f} s while the page took {end - begin:.1f} s, "
          f"{pieces} pieces in that time; {quiet:.2f} s without the page {stream.error}")
    stream.join()
    check("the stream ends as it should", stream.finish == "length" and not stream.error,
          f"{stream.finish} after {len(stream.times)} pieces {stream.error}")


def check_document(server, check, log):
    # All codes at once: asked for one page of 29, the model sometimes drops the
    # end of a number that it gives in full here.
    codes = [str((i + 11) * 7919) for i in range(PAGES)]
    pages = [printed([f"ORDER {i + 1}", f"CODE {code}"], 7, *PAGE) for i, code in enumerate(codes)]
    reply = server.chat([user(*[part(page) for page in pages],
                              text("Write the CODE of every page in the order of the pages, "
                                   "one number per line, nothing else."))], 12 * PAGES)
    lost = "event=device_lost" in Path(log).read_text(errors="replace")
    check(f"{PAGES} pages with --stall-timeout-ms 60000", reply.text.split() == codes
          and server.process.poll() is None and not lost, f"{reply}, device lost: {lost}")
    reply = server.chat([user(text("What is 17 times 23? Answer only the number."))])
    check("the server is still there", "391" in reply.text, reply)


def check_failure(server, check, log):
    """The first picture of this server fails in the middle of the tower."""
    page = printed(FIRST)
    stream = Stream(server, 600)
    stream.wait_for(30)
    begin = time.monotonic()
    reply = server.chat([user(part(page), text(READ))])
    named = "image tower: out of memory" in Path(log).read_text(errors="replace")
    check("the picture that fails gets an error", reply.status == 500 and named,
          f"{reply}, the reason is in the log: {named}")
    stream.join()
    check("the stream beside it goes on", stream.finish == "length" and not stream.error
          and stream.times[-1] > begin + 0.5, f"{stream.finish}, {len(stream.times)} pieces "
          f"{stream.error}")
    for name, words, asked in (
            ("the next text request works", "391", [text("What is 17 times 23? Only the number.")]),
            ("the same picture works the next time", "47183", [part(page), text(READ)])):
        reply = server.chat([user(*asked)])
        check(name, words in reply.text, reply)


def main():
    more = []
    given = sys.argv[1:]
    if "--" in given:
        more = given[given.index("--") + 1:]
        given = given[:given.index("--")]
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model")
    parser.add_argument("projector")
    parser.add_argument("--superroc", default="build/superroc")
    parser.add_argument("--logs")
    parser.add_argument("--only", default="memory,stream,document,failure")
    parser.add_argument("--count", type=int, default=COUNTED,
                        help="pictures of the memory check; less for a program that decodes them")
    options = parser.parse_args(given)
    wanted = options.only.split(",")
    check = Report()
    logs = Path(options.logs or tempfile.mkdtemp(prefix="vision-logs-"))
    logs.mkdir(parents=True, exist_ok=True)
    if {"memory", "stream", "document"} & set(wanted):
        options.more = ["-j", "2", "--stall-timeout-ms", "60000", *more]
        log = logs / "server-load.log"
        server = Server(options, log, options.projector, "off", CONTEXT)
        try:
            if "memory" in wanted:
                check_memory(server, check, options.count)
            if "stream" in wanted:
                check_stream(server, check)
            if "document" in wanted:
                check_document(server, check, log)
        finally:
            server.stop()
    if "failure" in wanted:
        options.more = ["-j", "2", *more]
        log = logs / "server-failure.log"
        server = Server(options, log, options.projector, "off",
                        environment={"SUPERROC_NEMO_VISION_TEST_FAIL": "1"})
        try:
            check_failure(server, check, log)
        finally:
            server.stop()
    print(f"{'PASS' if not check.failed else str(check.failed) + ' checks failed'}")
    return 1 if check.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
