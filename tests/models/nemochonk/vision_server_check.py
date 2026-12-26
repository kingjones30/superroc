#!/usr/bin/env python3
"""Image input of the NemoChonk server, end to end, on a machine with the model.

    python3 vision_server_check.py MODEL PROJECTOR [--superroc PROGRAM]
        [--pictures DIR] [--logs DIR] [-- MORE SERVER OPTIONS]

Starts the server four times on a free local port: without the projector, with
it, with it again on the same disk cache, and with it and the drafter of the
model. Prints one line per check and exits with 0 only when all of them passed.
The pictures are drawn here; with --pictures, DIR/NAME.png of the names in
PRINTED are transcribed as well and must be read without an error. Needs about
60 GB of free memory.
"""

import argparse
import base64
import http.client
import json
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

FREE_GB = 60
CONTEXT = 16384
RECEIPT = "ORDER 47183 3 x lamp 59.70 1 x desk 210.00 TOTAL 269.70"
PRINTED = {
    "codes": "K7QX-2094 Invoice 88315 Due 14 March 2027 Paid 1,562.40 EUR",
    "words": "The gray fox waited beside platform nine while seven trains left without her.",
    "receipt": RECEIPT,
    "receipt44": RECEIPT,
    "receipt28": RECEIPT,
    "receipt18": RECEIPT,
    "receiptsmall": RECEIPT,
    "receiptbig": RECEIPT,
}
# Five by seven dots, one number per row of a letter. The zero has no stroke:
# with one, the model reads 0 as 9 in three of five full pages.
FONT = {
    "0": "0E11111111110E", "1": "040C040404040E", "2": "0E11010204081F",
    "3": "1F02040201110E", "4": "02060A121F0202", "5": "1F101E0101110E",
    "6": "0608101E11110E", "7": "1F010204080808", "8": "0E11110E11110E",
    "9": "0E11110F01020C", ".": "00000000000C0C", " ": "00000000000000",
    "A": "0E11111F111111", "C": "0E11101010110E", "D": "1C12111111121C",
    "E": "1F10101E10101F", "I": "0E04040404040E", "L": "1010101010101F",
    "N": "11111915131111", "O": "0E11111111110E", "R": "1E11111E141211",
    "T": "1F040404040404", "V": "11111111110A04",
}


def png(width, height, pixels):
    """An RGB file from rows of bytes."""

    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    head = struct.pack(">2I5B", width, height, 8, 2, 0, 0, 0)
    raw = b"".join(b"\0" + row for row in pixels)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head)
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def damaged(picture):
    """The same file with other bytes where its pixels are compressed."""
    size = struct.unpack(">I", picture[33:37])[0]
    assert picture[37:41] == b"IDAT"
    body = b"IDAT" + b"\x55" * size
    return picture[:37] + body + struct.pack(">I", zlib.crc32(body)) + picture[45 + size:]


def printed(lines, dot=8, width=1024, height=512):
    """Black letters on white."""
    ink = [bytearray(b"\xff" * width * 3) for _ in range(height)]
    for number, line in enumerate(lines):
        for column, letter in enumerate(line):
            rows = bytes.fromhex(FONT[letter])
            for y, bits in enumerate(rows):
                for x in range(5):
                    if not bits >> (4 - x) & 1:
                        continue
                    left = (6 + column * 6 + x) * dot
                    top = (5 + number * 12 + y) * dot
                    for row in range(top, min(top + dot, height)):
                        ink[row][left * 3:(left + dot) * 3] = bytes(dot * 3)
    return png(width, height, [bytes(row[:width * 3]) for row in ink])


def plain(colour, width=224, height=224):
    return png(width, height, [bytes(colour) * width] * height)


def part(data, detail=None):
    url = {"url": "data:image/png;base64," + base64.b64encode(data).decode()}
    if detail:
        url["detail"] = detail
    return {"type": "image_url", "image_url": url}


def text(words):
    return {"type": "text", "text": words}


def user(*content):
    return {"role": "user", "content": list(content)}


class Server:
    def __init__(self, options, log, projector, disk, context=CONTEXT, environment=None):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        self.base = f"http://127.0.0.1:{port}"
        self.log = open(log, "w")
        command = [options.superroc, "serve", "llm", "-m", options.model,
                   "--mmproj", projector, "--host", "127.0.0.1", "--port", str(port),
                   "--context", str(context), "--cache-disk", disk, *options.more]
        self.process = subprocess.Popen(command, stdout=self.log, stderr=self.log,
                                        env={**os.environ, **(environment or {})})
        begin = time.monotonic()
        while True:
            if self.process.poll() is not None or time.monotonic() - begin > 900:
                self.stop()
                raise SystemExit(f"FAIL the server did not start, see {log}")
            try:
                self.model = self.get("/v1/models")["data"][0]
                break
            except (OSError, ValueError, LookupError):
                time.sleep(1)
        print(f"-- server ready after {time.monotonic() - begin:.0f} s, log {log}", flush=True)

    def stop(self):
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
            try:
                self.process.wait(180)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.log.close()

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=30) as reply:
            return json.load(reply)

    def post(self, path, body):
        """The status and the answer, whatever the status; 0 when the server is gone."""
        request = urllib.request.Request(self.base + path, json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=1800) as reply:
                return reply.status, json.load(reply)
        except urllib.error.HTTPError as error:
            raw = error.read().decode(errors="replace")
            try:
                return error.code, json.loads(raw)
            except ValueError:
                return error.code, raw
        except (OSError, http.client.HTTPException) as error:
            return 0, repr(error)

    def chat(self, messages, tokens=80, effort="none", **more):
        begin = time.monotonic()
        status, body = self.post("/v1/chat/completions", {
            "model": self.model["id"], "messages": messages, "max_tokens": tokens,
            "temperature": 0, "reasoning_effort": effort, **more})
        return Reply(status, body, time.monotonic() - begin)


class Reply:
    def __init__(self, status, body, seconds):
        self.status, self.body, self.seconds = status, body, seconds
        message = body["choices"][0]["message"] if status == 200 else {}
        self.text = " ".join((message.get("content") or "").split())
        self.thought = message.get("reasoning_content") or message.get("reasoning") or ""
        self.calls = message.get("tool_calls") or []
        self.message = message
        usage = body.get("usage", {}) if status == 200 else {}
        self.prompt = usage.get("prompt_tokens", 0)
        self.cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        self.error = json.dumps(body)[:300] if status != 200 else ""

    def __str__(self):
        return (f"{self.status} {self.seconds:.2f} s, {self.prompt} prompt tokens, "
                f"{self.cached} from cache: {self.text[:160] or self.calls or self.error}")


class Report:
    def __init__(self):
        self.failed = 0

    def __call__(self, name, good, detail=""):
        self.failed += not good
        print(f"{'ok  ' if good else 'FAIL'} {name} | {detail}", flush=True)
        return good


def modalities(server):
    return server.model.get("architecture", {}).get("input_modalities", [])


def disk_hit(body):
    if isinstance(body, dict):
        return any(value is True if key == "cache_disk_hit" else disk_hit(value)
                   for key, value in body.items())
    return isinstance(body, list) and any(disk_hit(value) for value in body)


TEXT = [{"role": "user", "content": "Name the planets of the solar system in order, one line."}]
FIRST = ["ORDER 47183", "TOTAL 269.70"]
SECOND = ["INVOICE 88315", "TOTAL 512.40"]
READ = "Transcribe all text exactly."
CACHED = "Here is a scanned page. What is the number on its first line? Answer with the number only."


def without_projector(server, check):
    check("the model list has no images", "image" not in modalities(server), modalities(server))
    reply = server.chat([user(text(READ), part(printed(FIRST)))])
    check("an image is refused", reply.status == 400
          and "does not support image input" in reply.error, reply)
    return server.chat(TEXT)


def with_projector(server, check, plain_text, pictures):
    first, second = printed(FIRST), printed(SECOND)
    check("the model list names images", "image" in modalities(server), modalities(server))
    reply = server.chat(TEXT)
    check("text answers are the same with a projector", reply.text == plain_text.text, reply)

    colours = [server.chat([user(part(plain(colour)), text("What color fills this image? One word."))])
               for colour in ((255, 0, 0), (0, 0, 255), (255, 0, 0))]
    check("one prompt, three pictures: red, blue, red",
          [c.text.lower().strip(" .!") for c in colours] == ["red", "blue", "red"],
          " / ".join(c.text for c in colours))

    reply = server.chat([user(part(first), text(READ))])
    check("printed text", all(line in reply.text for line in FIRST), reply)
    reply = server.chat([user(text("Picture one:"), part(first), text("Picture two:"), part(second),
                              text("Give the TOTAL of picture two, then the TOTAL of picture one."))])
    check("two pictures in order", re.search(r"512\.40.*269\.70", reply.text) is not None, reply)

    # A conversation: the picture stays in an earlier turn.
    talk = [{"role": "system", "content": "You read scanned pages."},
            user(text("Look at this page."), part(first), text("What is the order number?"))]
    one = server.chat(talk)
    talk += [{"role": "assistant", "content": one.text}, user(text("And the total on that page?"))]
    two = server.chat(talk)
    check("a picture of an earlier turn", "47183" in one.text and "269.70" in two.text, two)
    check("the next turn reuses the picture", two.cached >= one.prompt * 9 // 10, two)
    talk += [{"role": "assistant", "content": two.text},
             user(text("Now this one."), part(second), text("Its total?"))]
    three = server.chat(talk)
    check("a second picture in a later turn", "512.40" in three.text
          and three.cached >= two.prompt * 9 // 10, three)

    # One layout, two pictures: only the text before the picture is shared.
    a = server.chat([user(text(CACHED), part(first))])
    b = server.chat([user(text(CACHED), part(second))])
    again = server.chat([user(text(CACHED), part(first))])
    check("a changed picture is read anew", "47183" in a.text and "88315" in b.text
          and a.prompt == b.prompt and b.cached < b.prompt // 4, b)
    check("the same picture comes from the cache", again.text == a.text
          and again.cached >= again.prompt * 9 // 10, again)

    low = server.chat([user(part(first, "low"), text(READ))])
    high = server.chat([user(part(first, "high"), text(READ))])
    check("detail low costs fewer tokens", "47183" in low.text and low.prompt < high.prompt // 2,
          f"{low.prompt} against {high.prompt} prompt tokens: {low.text[:80]}")

    tool = {"type": "function", "function": {
        "name": "book", "description": "Books a payment.",
        "parameters": {"type": "object", "required": ["order", "total"], "properties": {
            "order": {"type": "string"}, "total": {"type": "string"}}}}}
    ask = user(part(first), text("Book this payment with the tool."))
    for effort in ("none", "high"):
        reply = server.chat([ask], 1200, effort, tools=[tool])
        given = reply.calls[0]["function"]["arguments"] if reply.calls else ""
        check(f"a tool call from a picture, thinking {effort}",
              "47183" in given and "269.7" in given and bool(reply.thought) == (effort != "none"),
              f"{given} after {len(reply.thought)} characters of thought, {reply.seconds:.2f} s")
    call = {"id": "abcdefghi", "type": "function",
            "function": {"name": "screenshot", "arguments": "{}"}}
    reply = server.chat([
        user(text("Take a screenshot and tell me the invoice number.")),
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": [text("done"), part(second)]}],
        tools=[{"type": "function", "function": {
            "name": "screenshot", "parameters": {"type": "object", "properties": {}}}}])
    check("a picture in a tool result", "88315" in reply.text, reply)

    data = base64.b64encode(second).decode()
    status, body = server.post("/v1/responses", {
        "model": server.model["id"], "max_output_tokens": 80, "temperature": 0,
        "reasoning": {"effort": "none"}, "input": [{"role": "user", "content": [
            {"type": "input_image", "image_url": "data:image/png;base64," + data},
            {"type": "input_text", "text": READ}]}]})
    check("Responses reads a picture", status == 200 and "88315" in json.dumps(body), status)
    question = {"model": server.model["id"], "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}},
        {"type": "text", "text": READ}]}]}
    status, body = server.post("/v1/messages", {**question, "max_tokens": 80, "temperature": 0})
    used = body.get("usage", {}) if status == 200 else {}
    check("Messages reads a picture", status == 200 and "88315" in json.dumps(body), status)
    status, body = server.post("/v1/messages/count_tokens", question)
    total = sum(used.get(k) or 0 for k in ("input_tokens", "cache_read_input_tokens",
                                           "cache_creation_input_tokens"))
    check("token counting includes the picture", status == 200
          and abs(body["input_tokens"] - total) <= 4, f"{body} against {used}")

    errors(server, check, first)
    users(server, check, first, second)
    for name, words in PRINTED.items():
        path = Path(pictures or "", name + ".png")
        if pictures and path.exists():
            reply = server.chat([user(part(path.read_bytes()), text(READ))])
            check(f"printed picture {name}", reply.text == words, reply)
    return a


def errors(server, check, picture):
    broken = [("a file that is no picture", b"hello, this is not a picture"),
              ("a picture that is cut off", picture[:len(picture) // 2]),
              ("a picture with damaged pixels", damaged(picture))]
    for name, data in broken:
        reply = server.chat([user(part(data), text(READ))])
        check(f"{name} is refused", reply.status == 400, reply)
    large = [part(plain((200, 200, 40 * i), 1540, 1540)) for i in range(6)]
    reply = server.chat([user(*large, text(READ))])
    check("pictures past the context are refused", reply.status == 400
          and "do not fit" in reply.error, reply)
    # A client that leaves while its picture is being read.
    body = json.dumps({"model": server.model["id"], "max_tokens": 80, "messages": [
        user(part(printed(FIRST, 11, 1540, 1540)), text(READ))]}).encode()
    host, port = server.base.removeprefix("http://").split(":")
    with socket.create_connection((host, int(port))) as line:
        line.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Type: "
                     b"application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
        time.sleep(0.3)
    reply = server.chat([user(part(picture), text(READ))])
    check("the server goes on after errors and a client that left", "47183" in reply.text, reply)


def users(server, check, first, second):
    jobs = [([user(part(first), text(READ))], "47183"), ([user(part(second), text(READ))], "88315"),
            ([user(text("What is 17 times 23? Answer only the number."))], "391"),
            ([user(part(printed(["ORDER 90210"])), text(READ))], "90210")] * 2
    replies = [None] * len(jobs)

    def run(index):
        replies[index] = server.chat(jobs[index][0])

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(jobs))]
    begin = time.monotonic()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    good = [reply is not None and words in reply.text for reply, (_, words) in zip(replies, jobs)]
    check("eight users at once, six with pictures", all(good),
          f"{sum(good)} of {len(good)} right in {time.monotonic() - begin:.1f} s")


def drafts(server, check):
    """The drafter works behind a picture, read anew or taken from the cache."""
    lines = ["ORDER 47183", "CODE 60517", "DATE 24.12", "INVOICE 88315", "TOTAL 269.70", "LINE 3",
             "CARD 9042", "DOOR 17"]
    page = part(printed(lines, height=1024))
    # Words of the prompt are easier to guess than words on a picture (27 of 32 drafts accepted
    # against 23 of 40 for this page), so each has a limit of its own.
    asked = {"text": (0.7, [text("\n".join(lines) + "\nRepeat these lines exactly.")]),
             "picture": (0.4, [page, text(READ)]), "picture again": (0.4, [page, text(READ)])}
    rates = {}
    for name, (limit, content) in asked.items():
        reply = server.chat([user(*content)], 160)
        usage = reply.body["usage"] if reply.status == 200 else {}
        accepted, offered = usage.get("draft_tokens_accepted", 0), usage.get("draft_tokens", 0)
        rates[name] = accepted / max(offered, 1)
        check(f"drafts behind a {name}", all(line in reply.text for line in lines)
              and offered > 10 and rates[name] > limit,
              f"{accepted} of {offered} accepted, {reply}")
    # Not equal: the first step after the cache has no hidden row to draft from and runs alone.
    check("a picture from the cache drafts like a new one",
          abs(rates["picture again"] - rates["picture"]) < 0.1, rates)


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
    parser.add_argument("--pictures")
    parser.add_argument("--logs")
    options = parser.parse_args(given)
    options.more = more
    for path in (options.model, options.projector, options.superroc):
        if not os.path.exists(path):
            raise SystemExit(f"FAIL {path} does not exist")
    free = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) / 2**20
    if free < FREE_GB:
        raise SystemExit(f"FAIL {free:.0f} GB of memory are free and the check needs {FREE_GB}")
    check = Report()
    with tempfile.TemporaryDirectory(prefix="vision-cache-") as disk:
        logs = Path(options.logs or tempfile.mkdtemp(prefix="vision-logs-"))
        logs.mkdir(parents=True, exist_ok=True)
        server = Server(options, logs / "server-text.log", "off", "off")
        try:
            plain_text = without_projector(server, check)
        finally:
            server.stop()
        server = Server(options, logs / "server-images.log", options.projector, disk)
        try:
            known = with_projector(server, check, plain_text, options.pictures)
        finally:
            server.stop()
        server = Server(options, logs / "server-again.log", options.projector, disk)
        try:
            reply = server.chat([user(text(CACHED), part(printed(FIRST)))])
            check("after a restart the picture comes from the disk cache",
                  reply.text == known.text and reply.cached >= reply.prompt * 9 // 10
                  and disk_hit(reply.body), reply)
            reply = server.chat([user(text(CACHED), part(printed(["ORDER 60606"])))])
            check("and another picture does not", "60606" in reply.text
                  and reply.cached < reply.prompt // 4, reply)
        finally:
            server.stop()
        options.more = [*more, "--speculative", "mtp", "--draft-tokens", "2"]
        server = Server(options, logs / "server-drafts.log", options.projector, "off")
        try:
            drafts(server, check)
        finally:
            server.stop()
    print(f"{'PASS' if not check.failed else str(check.failed) + ' checks failed'}")
    return 1 if check.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
