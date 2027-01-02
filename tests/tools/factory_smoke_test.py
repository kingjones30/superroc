#!/usr/bin/env python3
"""Checks of tools/factory/smoke.py against a stand-in server: a good model passes, a model that thinks although
thinking is turned off fails with that reason first, and a cold second turn, a wrong answer, an ignored thinking
budget, a drafter that changes a reply or never drafts, a failed warm-up of the drafter and a server that does not
start are named. The one model that is known to multiply wrongly passes with its own wrong answer only. In a work folder of the factory it
serves the packaged projector without being told and writes down which files it tested."""
import hashlib
import json
import os
import random
import socket
import subprocess
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
SMOKE = os.path.join(ROOT, "tools", "factory", "smoke.py")
FAILS = []


def free_port():
    """A free port outside the range the system hands out by itself: another test of the same run cannot be given it
    between this look and the start of the stand-in server."""
    while True:
        port = random.randrange(20000, 30000)
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue


SERVER = r'''#!%s
import base64, json, os, sys, time, zlib
from http.server import BaseHTTPRequestHandler, HTTPServer
MODE = os.environ["STAND_IN"]
if MODE == "dies": sys.exit(7)
PROJ = sys.argv[sys.argv.index("--mmproj") + 1] if "--mmproj" in sys.argv else None
if PROJ and open(PROJ, "rb").read(4) != b"GGUF": sys.exit(8)
if MODE == "no draft warm-up" and "--speculative" in sys.argv: print("[WARN] [loader] event=warmup_drafted_failed no head", flush=True)
if MODE == "swaps": open(PROJ, "ab").write(b"x")
if os.environ.get("STAND_IN_LOG"): open(os.environ["STAND_IN_LOG"], "a").write(json.dumps(sys.argv) + "\\n")
def color(url):
    raw = base64.b64decode(url.split(",", 1)[1]); at = raw.index(b"IDAT") + 4; side = int.from_bytes(raw[16:20], "big")
    data = zlib.decompress(raw[at:at + int.from_bytes(raw[at - 8:at - 4], "big")]); drafted = "--speculative" in sys.argv
    def name(x, y): r, g, b = data[y * (3 * side + 1) + 1 + 3 * x:][:3]; return "Blue" if b > r and b > g else "Green" if g > r else "Yellow" if g > 100 else "Red"
    a, z = side // 4, side - side // 4; q = [name(a, a), name(z, a), name(a, z), name(z, z)]
    if MODE == "blind": return "Red."
    if MODE == "mixed" or MODE == "mixed when drafting" and drafted: q[1], q[2] = q[2], q[1]   # rows and columns of the patches change places
    return q[0] + "." if len(set(q)) == 1 else ", ".join(q)
class H(BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def do_GET(self):
        self.send_response(200); self.end_headers()
        self.wfile.write(json.dumps({"data": [{"id": "m", "architecture": {"input_modalities": ["text"] + ["image"] * bool(PROJ)}}]}).encode())
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); ms = b["messages"]
        if isinstance(ms[0]["content"], list) and MODE == "refuses when drafting" and "--speculative" in sys.argv: self.send_error(500); return
        if isinstance(ms[0]["content"], list):
            self.send_response(200); self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": {"content": color(ms[0]["content"][0]["image_url"]["url"])}}]}).encode()); return
        budget = b.get("reasoning_budget_tokens")
        assert budget == 40 or b["chat_template_kwargs"] == {"enable_thinking": False}
        drafter = "--speculative" in sys.argv
        words = sum(len(m["content"].split()) for m in ms); n = b["max_tokens"]
        text = {"wrong": ["13", "91"], "minus": ["-391"], "small": ["0.", "391"], "more": ["391", " or 392"], "says": ["17*23", " = 391."], "bold": ["**391", "**"], "tells": ["17 * 23 = 391\\n\\n", "The result is 391."], "other": ["391. Next is 24."], "small model": ["41", "61"], "broken": [" \ufffd", "der gives 391"], "cut": ["391", " \ufffd"]}.get(MODE, ["39", "1"]) if "17*23" in ms[0]["content"] else ["word "] * 20
        out = []
        if drafter: print("event=completed draft_accepted=%%d draft_proposed=%%d draft_rounds=3" %% ((0, 0) if MODE == "idle" else (0, 9) if MODE == "useless" else (6, 9)), flush=True)
        if MODE == "drifts" and drafter and n == 200: text = text[:-1] + ["other "]
        if budget: out = [("reasoning_content", "hmm ")] * (130 if MODE == "spends" else budget)
        elif MODE == "thinks":
            out = [("reasoning_content", "hm ")] * 40; text = text if n > 150 else []
        out += [("content", t) for t in text]
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        for k, t in out:
            self.wfile.write(("data: " + json.dumps({"choices": [{"delta": {k: t}}]}) + "\n\n").encode()); self.wfile.flush(); time.sleep(0.005)
        cached = 0 if MODE == "cold" or len(ms) < 3 else words - 8
        self.wfile.write(("data: " + json.dumps({"choices": [], "usage": {"prompt_tokens": words, "completion_tokens": len(out), "prompt_tokens_details": {"cached_tokens": cached}}}) + "\n\ndata: [DONE]\n\n").encode())
HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("-p") + 1])), H).serve_forever()
'''


def check(ok, what):
    if not ok:
        FAILS.append(what)
        print("FAIL " + what)


def folder_tests(tmp, srv):
    """--out in a work folder of the factory."""
    sha = lambda b: hashlib.sha256(b).hexdigest()

    def run(name, mode="good", mmproj="upload/mmproj-m.gguf", plan=None, model="upload/m-00001-of-00002.gguf", more=()):
        w = os.path.join(tmp, name)
        os.makedirs(os.path.join(w, "upload"))
        for f, b in (("upload/m-00001-of-00002.gguf", b"GGUF-1"), ("upload/m-00002-of-00002.gguf", b"GGUF-2"),
                     ("upload/mmproj-m.gguf", b"GGUFproj"), ("other-mmproj.gguf", b"GGUFelse")):
            with open(os.path.join(w, f), "wb") as out:
                out.write(b)
        rec = {"model": "upload/m-00001-of-00002.gguf"}
        rec.update({"mmproj": mmproj} if mmproj else {})
        for f, d in (("plan.json", plan or {"requires_vision": True}), ("intake.json", {"models": [rec]})):
            with open(os.path.join(w, f), "w") as out:
                json.dump(d, out)
        port = free_port()
        out, log = os.path.join(w, "check.json"), os.path.join(w, "argv.log")
        r = subprocess.run([sys.executable, SMOKE, "--bin", srv, "--model", os.path.join(w, model), "--out", out, "--port", str(port)]
                           + [m.replace("{w}", w) for m in more],
                           env=dict(os.environ, STAND_IN=mode, STAND_IN_LOG=log), capture_output=True, text=True, timeout=60)
        with open(out) as f:
            return r.returncode, json.load(f), os.path.exists(log)
    rc, d, _ = run("f1")
    check(rc == 0 and d["vision"]["answers"] == ["red", "blue", "red"], "the packaged projector is served without being named: %s %s" % (rc, d["failures"]))
    check(d.get("model_sha256") == [sha(b"GGUF-1"), sha(b"GGUF-2")] and d.get("mmproj_sha256") == sha(b"GGUFproj"),
          "the result names every shard and the projector it ran on: %s" % d.get("model_sha256"))
    rc, d, started = run("f2", mmproj=None)
    check(rc == 4 and not d["pass"] and d["failures"] == ["the model takes images and the package holds no image projector"] and not started,
          "a package without the projector fails before the server starts: %s %s" % (rc, d["failures"]))
    rc, d, _ = run("f3", more=("--arg=--mmproj", "--arg={w}/other-mmproj.gguf"))
    check(rc == 0 and d.get("mmproj_sha256") == sha(b"GGUFelse"), "a projector that was named is the one written down: %s" % d.get("mmproj_sha256"))
    rc, d, _ = run("f4", plan={"text_only": True, "requires_vision": False}, mmproj=None)
    check(rc == 0 and "vision" not in d and d.get("mmproj_sha256", 0) is None, "a text-only build has no image check: %s %s" % (rc, d["failures"]))
    rc, d, _ = run("f5", mode="blind")
    check(rc == 4 and "image API check failed" in d["failures"], "a model that sees one color is no model with image input: %s" % d["failures"])
    rc, d, _ = run("f8", mode="mixed")
    check(rc == 4 and d["vision"]["answers"] == ["red", "blue", "red"] and not d["vision"]["placed"] and "image API check failed" in d["failures"], "mixed-up patches are seen although every plain picture is right: %s %s" % (d["vision"], d["failures"]))
    drafter = ("--drafter=--speculative", "--drafter=mtp")
    rc, d, _ = run("f9", more=drafter)
    check(rc == 0 and d["drafter"]["quarters"] == "Red, Blue, Green, Yellow", "the picture is asked with the drafter too: %s %s" % (d.get("drafter"), d["failures"]))
    for k, mode in enumerate(("mixed when drafting", "refuses when drafting")):
        rc, d, _ = run("g%d" % k, mode=mode, more=drafter)
        check(rc == 4 and len(d["failures"]) == 1 and d["failures"][0].startswith("image API check with the drafter failed"), "%s: %s" % (mode, d["failures"]))
    rc, d, _ = run("g2", mode="refuses when drafting", more=drafter + ("--drafter-without-images",))
    check(rc == 0 and "quarters" not in d["drafter"], "a model whose page excludes it is not asked: %s" % d["failures"])
    rc, d, _ = run("f6", mode="swaps")
    check(rc == 4 and "mmproj-m.gguf changed while it was being tested" in d["failures"] and "model_sha256" not in d,
          "a file that changes during the test gives no result: %s" % d["failures"])
    rc, d, _ = run("f7", more=("--arg=-m", "--arg={w}/other-mmproj.gguf"))
    check(rc == 4 and d["failures"] == ["the model is given with --model, not with --arg"], "another model cannot be slipped in: %s" % d["failures"])


def main():
    with tempfile.TemporaryDirectory() as tmp:
        srv = os.path.join(tmp, "superroc")
        with open(srv, "w") as f:
            f.write(SERVER % sys.executable)
        os.chmod(srv, 0o755)

        def run(mode, *more, model="m.gguf"):
            port = free_port()
            out = os.path.join(tmp, mode + ".json")
            r = subprocess.run([sys.executable, SMOKE, "--bin", srv, "--model", model, "--out", out, "--port", str(port)] + list(more),
                               env=dict(os.environ, STAND_IN=mode), capture_output=True, text=True, timeout=60)
            return r.returncode, json.load(open(out))
        rc, d = run("good")
        check(rc == 0 and d["pass"] and d["thinks_when_off"] == 0 and d["arithmetic"], "a good model passes: %s %s" % (rc, d))
        check(d["thinking_on_budget"] == 160 and "drafter" not in d, "thinking on a budget is reported: %s" % d["thinking_on_budget"])
        drafter = ("--drafter=--speculative", "--drafter=mtp")
        rc, d = run("good", *drafter)
        check(rc == 0 and d["drafter"]["replies_changed"] == [] and sorted(d["drafter"]["decode_tps"]) == ["code", "code on a budget", "prose"],
              "a drafter that changes nothing passes: %s %s" % (rc, d["failures"]))
        rc, d = run("drifts", *drafter)
        check(rc != 0 and d["failures"] == ["the drafter changed the reply: code, prose, code on a budget"], "a changed reply is named: %s" % d["failures"])
        rc, d = run("drifts", "--drafter-may-differ", *drafter)
        check(rc == 0 and len(d["drafter"]["replies_changed"]) == 3, "and only reported where the family says so: %s" % d["failures"])
        check(d["drafter"]["draft_tokens_proposed"] == 27 and d["drafter"]["draft_tokens_accepted"] == 18, "the drafts are counted: %s" % d["drafter"])
        for mode, offered in (("idle", 0), ("useless", 27)):
            rc, d = run(mode, "--drafter-may-differ", *drafter)
            check(rc != 0 and d["failures"] == ["the drafter did nothing: %d draft tokens proposed, none accepted in three replies" % offered], "a drafter that never helps is named: %s" % d["failures"])
        rc, d = run("no draft warm-up", *drafter)
        check(rc != 0 and d["failures"] == ["warm-up failed: no head"], "a failed warm-up of the drafter is named: %s" % d["failures"])
        for mode, model, want in (("small model", "LFM2.5-1.2B-Instruct-Q4_0.gguf", 0), ("small model", "LFM2.5-8B-Q4_0.gguf", 4), ("wrong", "LFM2.5-1.2B-Instruct-Q4_0.gguf", 4), ("good", "LFM2.5-1.2B-Instruct-Q4_0.gguf", 0)):
            rc, d = run(mode, model=model)
            check(rc == want and d["arithmetic"] == (mode == "good") and ("arithmetic_known" in d) == (mode == "small model" and not want), "%s answers %s: %s %s" % (model, mode, rc, d["failures"]))
        rc, d = run("spends")
        check(rc != 0 and d["failures"] == ["reasoning_budget_tokens is ignored: 520 characters of thinking on a budget of 40 tokens"], "an ignored budget is named: %s" % d["failures"])
        rc, d = run("thinks")
        check(rc != 0 and not d["pass"] and d["failures"][0].startswith("thinking is on although") and d["thinks_when_off"] == 5,
              "thinking that was turned off is the first reason: %s %s" % (rc, d["failures"]))
        check(any("no answer within 128 tokens, all of them thinking" in x for x in d["failures"]), "a reply cut off while thinking is said as such: %s" % d["failures"])
        check(0 < d["decode_tps_code"] <= 200, "thinking tokens are timed as well as counted (one token every 5 ms): %s" % d["decode_tps_code"])
        rc, d = run("cold")
        check(rc != 0 and any(x.startswith("cache:") for x in d["failures"]), "a cold second turn is named: %s" % d["failures"])
        rc, d = run("wrong")
        check(rc != 0 and any("the answer is not 391: '1391'" in x for x in d["failures"]) and d["thinks_when_off"] == 0, "1391 is not 391: %s" % d["failures"])
        for mode in ("minus", "small", "more", "other"):
            rc, d = run(mode)
            check(rc != 0 and not d["arithmetic"] and any("the answer is not 391" in x for x in d["failures"]), "%s is a wrong answer: %s" % (mode, d["failures"]))
        for mode in ("says", "bold", "tells"):
            rc, d = run(mode)
            check(rc == 0 and d["arithmetic"], "%s is a right answer: %s" % (mode, d["failures"]))
        rc, d = run("broken")
        check(rc != 0 and d["failures"] == ["broken characters in the arithmetic reply"], "a character that is no text is named: %s" % d["failures"])
        rc, d = run("cut")
        check(rc == 0, "a character cut in half at the end is not a fault: %s" % d["failures"])
        rc, d = run("dies")
        check(rc != 0 and any("exited during load" in x for x in d["failures"]), "a server that does not start is named: %s" % d["failures"])
        folder_tests(tmp, srv)
    print("FAILURES %d" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
