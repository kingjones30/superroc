#!/usr/bin/env python3
"""Checks of tools/factory/tune.py against a stand-in server whose speed depends on the drafter setting: the fastest
setting wins, one that is only fast on the first set of prompts does not, a drafter that slows the model down is left
out, and a changed reply, uneven runs and a server that does not start are named."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
TUNE = os.path.join(ROOT, "tools", "factory", "tune.py")
sys.path.insert(0, os.path.dirname(TUNE))
import tune  # noqa: E402
from factory_smoke_test import free_port  # noqa: E402

FAILS = []
SERVER = r'''#!%s
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
MODE, A = os.environ["STAND_IN"], sys.argv
off = "--speculative" not in A
n = int(A[A.index("--draft-tokens") + 1]) if "--draft-tokens" in A else 0
gate = os.environ.get("SUPERROC_MTP_PMIN")
if MODE == "dies" and not off: sys.exit(7)
if MODE == "limit" and n == 5: sys.exit(7)
count = os.path.join(os.path.dirname(A[0]), "starts-" + A[A.index("-p") + 1])  # one run keeps its port
starts = int(open(count).read()) if os.path.exists(count) else 0
open(count, "w").write(str(starts + 1))
def pause(first_set):
    if off: return 0.008 if MODE != "useless" else 0.002
    if MODE == "useless": return 0.008
    if MODE == "uneven" and starts > 8: return 0.016
    if MODE == "overfit" and n == 3 and not gate: return 0.002 if first_set else 0.012
    if n == 3 and gate == "0.3": return 0.002 if MODE in ("good", "limit", "drifts") else 0.006
    return 0.006
class H(BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"{}")
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); q = b["messages"][0]["content"]
        t = pause(any(w in q for w in ("harbour", "refrigerator", "prime", "ring buffer", "Three friends")))
        words = ["word "] * 16
        if MODE == "drifts" and n == 5: words[-1] = "other "
        out = [("reasoning_content", "hm ")] * 10 if b["chat_template_kwargs"]["enable_thinking"] else []
        out += [("content", w) for w in words]
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        due = time.monotonic()  # paced by the clock: a late wake-up does not add up
        for k, w in out:
            self.wfile.write(("data: " + json.dumps({"choices": [{"delta": {k: w}}]}) + "\n\n").encode()); self.wfile.flush()
            due += t; time.sleep(max(0.0, due - time.monotonic()))
        self.wfile.write(("data: " + json.dumps({"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": len(out)}}) + "\n\ndata: [DONE]\n\n").encode())
HTTPServer(("127.0.0.1", int(A[A.index("-p") + 1])), H).serve_forever()
'''


def check(ok, what):
    if not ok:
        FAILS.append(what)
        print("FAIL " + what)


def rule():
    """The decision alone, on speeds measured with a 26B model of 4 kinds of text."""
    def speeds(prose, code, thinking, long):
        return dict(prose=prose, code=code, thinking=thinking, long=long, mix=tune.mean([prose, code, thinking, long]))
    none, base = speeds(60.8, 60.3, 61.1, 56.5), speeds(60.7, 85.5, 122.6, 46.5)
    check(tune.better(speeds(79.8, 95.9, 112.9, 63.4), base, none), "21 % faster in all is worth 8 % less on one kind")
    check(not tune.better(speeds(79.8, 95.9, 90.0, 63.4), base, none), "but not 27 % less")
    check(not tune.better(speeds(61.0, 86.0, 123.0, 46.8), base, none), "a gain within the noise is none")
    check(not tune.better(speeds(66.0, 90.0, 113.0, 47.5), base, none), "a small gain allows a small loss only")
    quick = speeds(62.0, 62.0, 62.0, 62.0)
    check(not tune.better(speeds(120.0, 120.0, 120.0, 54.0), quick, speeds(60.0, 60.0, 60.0, 61.0)),
          "no kind may end up slower than without a drafter")


def main():
    rule()
    with tempfile.TemporaryDirectory() as tmp:
        srv = os.path.join(tmp, "superroc")
        with open(srv, "w") as f:
            f.write(SERVER % sys.executable)
        os.chmod(srv, 0o755)

        def once(mode, *more, **kw):
            port = free_port()
            out = os.path.join(tmp, mode + "-".join(more) + ".json")
            where = ["--work", kw["work"]] if "work" in kw else ["--model", "m.gguf", "--out", out, "--drafter=--speculative", "--drafter=mtp"]
            r = subprocess.run([sys.executable, TUNE, "--bin", srv, "--port", str(port)] + where + list(more),
                               env=dict(os.environ, STAND_IN=mode), capture_output=True, text=True, timeout=120)
            done = os.path.join(kw["work"], "tune.json") if "work" in kw else out
            if not os.path.exists(done):   # say why, not only that the file is missing
                raise RuntimeError("no result of %s: exit %d\n%s\n%s" % (mode, r.returncode, r.stdout[-1500:], r.stderr[-1500:]))
            return r.returncode, json.load(open(done))
        def run(mode, *more, **kw):
            # A busy machine stretches the stand-in's pauses; the tool then says so itself. Take its advice and measure again.
            for _ in range(3):
                rc, d = once(mode, *more, **kw)
                if rc != 5 or mode == "uneven":
                    break
            return rc, d
        # Side by side: every run waits on sleeps, not on the processor.
        jobs = {"good": ("good",), "overfit": ("overfit",), "useless": ("useless",), "limit": ("limit",), "drifts": ("drifts",),
                "drifts, allowed": ("drifts", "--drafter-may-differ"), "uneven": ("uneven",), "dies": ("dies",)}
        with ThreadPoolExecutor(len(jobs)) as pool:
            done = {k: f.result() for k, f in {k: pool.submit(run, *v) for k, v in jobs.items()}.items()}
        rc, d = done["good"]
        check(rc == 0 and d["choice"] == {"name": "--draft-tokens 3 SUPERROC_MTP_PMIN=0.3", "args": ["--draft-tokens", "3"], "env": {"SUPERROC_MTP_PMIN": "0.3"}},
              "the fastest setting is chosen: %s %s" % (rc, d["verdict"]))
        check(d["gain_over_default"] > 1.3 and d["gain_over_none"] > 1.3 and sorted(d["pick"][0]["speeds"]) == ["code", "long", "prose", "thinking"]
              and [r["name"] for r in d["check"]].count("engine default") == 2, "and compared twice on other prompts: %s" % d["verdict"])
        rc, d = done["overfit"]
        check(rc == 0 and d["choice"]["name"] == "engine default", "a setting that only wins on the first set is not kept: %s" % d["verdict"])
        rc, d = done["useless"]
        check(rc == 0 and d["choice"]["name"] == "no drafter" and d["verdict"].startswith("serve without the drafter"), "a drafter that slows the model down is left out: %s" % d["verdict"])
        rc, d = done["limit"]
        check(rc == 0 and d["choice"]["env"] and any("exited during load" in r.get("why", "") for r in d["pick"]), "a setting the engine refuses is skipped: %s" % d["verdict"])
        rc, d = done["drifts"]
        check(rc == 4 and d["choice"] is None and "changes the reply: --draft-tokens 5" in d["verdict"], "a changed reply is named: %s" % d["verdict"])
        rc, d = done["drifts, allowed"]
        check(rc == 0 and d["replies_changed"] == ["--draft-tokens 5"], "and only reported where the family says so: %s" % d["verdict"])
        rc, d = done["uneven"]
        check(rc == 5 and d["choice"] is None and "too noisy" in d["verdict"], "uneven runs decide nothing: %s %s" % (rc, d["verdict"]))
        rc, d = done["dies"]
        check(rc == 4 and "does not serve: engine default" in d["verdict"], "a drafter that does not load is named: %s" % d["verdict"])
        work = os.path.join(tmp, "work")
        os.makedirs(work)
        json.dump({"models": [{"slug": "m", "model": "upload/m.gguf"}]}, open(os.path.join(work, "intake.json"), "w"))
        rc, d = run("good", work=work)
        check(rc == 4 and d["choice"] is None and "no such file" in d["verdict"], "a work folder without its model: %s" % d["verdict"])
        os.makedirs(os.path.join(work, "upload"))
        with open(os.path.join(work, "upload", "m.gguf"), "wb") as f:
            f.write(b"GGUFm")
        rc, d = run("good", work=work)
        check(rc == 0 and d["verdict"] == "no drafter to tune", "a model without a drafter needs nothing: %s" % d["verdict"])
        json.dump({"models": [{"slug": "m", "model": "upload/m.gguf", "metadata": {"embedded_mtp": True}}]}, open(os.path.join(work, "intake.json"), "w"))
        rc, d = run("good", work=work)
        check(rc == 0 and d["drafter"] == ["--speculative", "mtp"] and d["choice"]["env"], "a work folder names its model and drafter: %s" % d["verdict"])
        check(d["model_sha256"] == [hashlib.sha256(b"GGUFm").hexdigest()] and d["drafter_sha256"] is None, "the result names the file it was measured on: %s" % d["model_sha256"])
    print("FAILURES %d" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
