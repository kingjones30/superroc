#!/usr/bin/env python3
"""--cache-disk-expire-days against a running server.

A server saves a conversation in the automatic directory of its route. A second
start, of another route and with a model file that does not exist, expires the
directories next to its own before it fails. The running server's directory has
to survive that however old its files are; after it has stopped, the directory
goes once it is older than the given days.
"""

import argparse
import os
from pathlib import Path
import socket
import subprocess
import time

import continuation
from cache_lifecycle import wait_until
from metrics import Recorder
from run import option, server

DAY = 86400


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--startup-timeout", type=float, default=240)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if len(command) < 3 or command[1] != "serve" or "llm" not in command:
        parser.error("pass a production superroc serve llm command after --")
    for flag in ("--host", "--port", "--api-key", "--cache-disk",
                 "--served-model-name", "--cache-disk-expire-days"):
        if option(command, flag) is not None:
            parser.error(f"the runner owns {flag}; omit it")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    environment = {**os.environ, "XDG_CACHE_HOME": str(output / "xdg-cache")}
    directory = output / "xdg-cache" / "superroc" / "kvcache" / "old-route"
    continuation.TRACE = Recorder(output / "requests.requests.json")

    def saved():
        return sorted(path for path in directory.rglob("*")
                      if path.suffix in (".kvc", ".bin"))

    def settled():
        """The saved files once none was added for two seconds."""
        files, since = saved(), time.monotonic()
        while time.monotonic() - since < 2:
            time.sleep(0.1)
            if saved() != files:
                files, since = saved(), time.monotonic()
        return files

    def age(days):
        for path in [*directory.rglob("*"), directory]:
            os.utime(path, (time.time() - days * DAY,) * 2)

    def expire(name):
        """Starts another route that expires after three days."""
        result = subprocess.run(
            [command[0], "serve", "llm", "--model", "missing.gguf",
             "--served-model-name", "new-route",
             "--cache-disk-expire-days", "3"],
            env=environment, capture_output=True, text=True, timeout=120)
        (output / f"{name}.log").write_text(result.stdout + result.stderr)
        assert result.returncode == 1, result.stderr
        return "event=cache_disk_expired directories=1 " in result.stderr

    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        port = reserve.getsockname()[1]
    launch = command + ["--host", "127.0.0.1", "--port", str(port),
                        "--served-model-name", "old-route"]
    body = {"model": "old-route", "temperature": 0, "max_completion_tokens": 16,
            "messages": [{"role": "user", "content": "Count these: " + " ".join(
                f"item {number}" for number in range(1200))}]}
    with server(launch, output / "server.log", args.startup_timeout,
                environment):
        # The warm-up saves a short conversation of its own.
        before = settled()
        continuation.call(f"http://127.0.0.1:{port}", body)
        wait_until(lambda: saved() != before, "a saved conversation")
        files = settled()
        age(10)
        assert not expire("running"), "emptied the directory of a server"
        assert saved() == files
    assert not expire("stopped"), "a server that just stopped used its directory"
    assert saved() == files
    age(10)
    assert expire("idle"), "an idle directory was kept"
    assert not saved() and directory.is_dir()
    print("cache expiry passed:", len(files), "files")


if __name__ == "__main__":
    main()
