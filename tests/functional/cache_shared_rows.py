#!/usr/bin/env python3
"""Saved conversations that share their rows (SUPERROC_KVC_SHARED=1).

One growing chat runs twice, with whole copies and with shared rows, through
the same events: a restart, a second server on the same directory, a server
killed while it writes, and a full disk. Every reply, and the number of tokens
taken from the cache for it, has to be the same in both runs. With
--damage-packs the shared run finds damaged rows after its restart, so the test
has to fail: that shows it would notice.
"""

import argparse
import contextlib
import json
import os
from pathlib import Path
import re
import socket
import time

import continuation
from cache_lifecycle import wait_until
from metrics import Recorder
from run import option, server

SUFFIXES = (".kvc", ".kvs", ".kvp")


class Chat:
    """The chat and its events, against servers that store in one way."""

    def __init__(self, args, command, name, shared):
        self.args, self.command, self.name = args, command, name
        self.folder = args.output / name
        self.cache, self.gate = self.folder / "cache", self.folder / "gate"
        self.gate.mkdir(parents=True)
        self.environment = {
            **os.environ, "SUPERROC_KVC_SHARED": "1" if shared else "0",
            "LD_PRELOAD": str(args.fault_library),
            "SUPERROC_TEST_DISK_GATE": str(self.gate),
            "SUPERROC_TEST_DISK_DIRECTORY": str(self.cache)}
        self.messages, self.rows, self.starts = [], [], 0

    def files(self):
        return sorted(path.name for path in self.cache.glob("*")
                      if path.suffix in SUFFIXES)

    def unfinished(self):
        return sorted(self.cache.glob(".tmp-*"))

    def settled(self):
        """The saved files once no save was in progress for two seconds."""
        files, since = None, time.monotonic()
        deadline = since + 120
        while time.monotonic() - since < 2:
            assert time.monotonic() < deadline, "the saves do not end"
            now = self.files()
            if now != files or self.unfinished():
                files, since = now, time.monotonic()
            time.sleep(0.05)
        return files

    @contextlib.contextmanager
    def serve(self):
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        self.starts += 1
        command = self.command + [
            "--host", "127.0.0.1", "--port", str(port), "--cache-disk",
            str(self.cache), "--served-model-name", "chat"]
        with server(command, self.folder / f"server-{self.starts}.log",
                    self.args.startup_timeout, self.environment) as process:
            self.settled()
            yield f"http://127.0.0.1:{port}", process

    def turn(self, url, wait=True, from_disk=False):
        number = len(self.rows) + 1
        lines = " ".join(f"entry {number}-{line} is {line * number % 97};"
                         for line in range(self.args.lines))
        self.messages.append({
            "role": "user", "content": f"Part {number} of the list: {lines} "
            f"What is the value of entry {number}-{number + 3}?"})
        result = continuation.call(url, {
            "model": "chat", "temperature": 0, "max_completion_tokens": 40,
            "messages": self.messages})
        message = result["choices"][0]["message"]
        measured = continuation.metrics(result)
        text = (message.get("reasoning_content") or "") + (
            message.get("content") or "")
        assert text.strip(), f"turn {number} has no text to compare"
        self.messages.append({"role": "assistant",
                              "content": message.get("content") or "Noted."})
        self.rows.append({"message": message, "cached": measured["cached"],
                          "disk": bool(measured["disk"])})
        if from_disk and not self.args.damage_packs:
            assert measured["disk"], f"turn {number} was not read from the disk"
        if wait:
            self.settled()

    def run(self):
        with self.serve() as (url, _):
            for _ in range(4):
                self.turn(url)
        if self.args.damage_packs:
            for pack in self.cache.glob("*.kvp"):
                with pack.open("r+b") as file:
                    file.write(b"damaged")
        with self.serve() as (url, _):
            self.turn(url, from_disk=True)
            self.turn(url)
            if self.args.second_server:
                with self.serve() as (second, _):
                    self.turn(second, from_disk=True)
                    self.turn(url)
                    self.turn(second)
        with self.serve() as (url, process):
            (self.gate / "armed").touch()
            self.turn(url, wait=False, from_disk=True)
            wait_until((self.gate / "blocked").exists, "a save in progress")
            assert self.unfinished(), "the kill has to hit a file being written"
            process.kill()
            process.wait()
            (self.gate / "armed").unlink()
        with self.serve() as (url, _):
            assert not self.unfinished(), "the next start removes unfinished files"
            self.turn(url, from_disk=True)
            before = self.files()
            (self.gate / "full").touch()
            self.turn(url)
            assert self.files() == before and not self.unfinished(), \
                "a save on a full disk leaves nothing"
            (self.gate / "full").unlink()
            self.turn(url)
            assert self.files() != before, "with room again the chat is saved"
        with self.serve() as (url, _):
            self.turn(url, from_disk=True)

    def saves(self):
        """(tokens, bytes of the copy, bytes written for it) of every save."""
        found = []
        for log in sorted(self.folder.glob("server-*.log")):
            for line in log.read_text().splitlines():
                if "event=disk_cache action=stored " in line:
                    fields = dict(re.findall(r"(\w+)=(\S+)", line))
                    found.append([int(fields[name]) for name in (
                        "tokens", "file_bytes", "written_bytes")])
        return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fault-library", type=Path, required=True,
                        help="the CMake target cache_disk_faults")
    parser.add_argument("--startup-timeout", type=float, default=240)
    parser.add_argument("--lines", type=int, default=190,
                        help="length of a turn; a turn has to be longer than "
                        "the 2,048 tokens between two saves")
    parser.add_argument("--no-second-server", dest="second_server",
                        action="store_false",
                        help="for a model that does not fit in memory twice")
    parser.add_argument("--damage-packs", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if len(command) < 3 or command[1] != "serve" or "llm" not in command:
        parser.error("pass a production superroc serve llm command after --")
    for flag in ("--host", "--port", "--api-key", "--cache-disk",
                 "--served-model-name"):
        if option(command, flag) is not None:
            parser.error(f"the runner owns {flag}; omit it")
    args.fault_library = args.fault_library.resolve(strict=True)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    continuation.TRACE = Recorder(args.output / "requests.requests.json")

    whole = Chat(args, command, "whole", False)
    shared = Chat(args, command, "shared", True)
    for chat in (whole, shared):
        chat.run()
        (chat.folder / "turns.json").write_text(json.dumps(chat.rows, indent=1))
    assert not list(whole.cache.glob("*.kv[sp]")) and \
        list(shared.cache.glob("*.kvp")), "each run stores in its own way"
    for number, (old, new) in enumerate(zip(whole.rows, shared.rows,
                                            strict=True), 1):
        assert old == new, f"turn {number} differs: {old} against {new}"
    for chat in (whole, shared):
        for tokens, copy, written in chat.saves():
            print(f"{chat.name}: tokens={tokens} copy={copy} written={written}")
    total = [sum(row[2] for row in chat.saves()) for chat in (whole, shared)]
    assert total[1] < total[0], total
    print(f"shared rows passed: {len(whole.rows)} turns with equal replies, "
          f"{total[0]} bytes written whole, {total[1]} shared")


if __name__ == "__main__":
    main()
