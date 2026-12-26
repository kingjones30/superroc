#!/usr/bin/env python3
"""Checks tools/recipe/onboard_like.py against a stand-in server: no model file, no GPU.

A small script plays `superroc`: `recipe FILE` prints a family record, `serve ... llm ...` answers the chat API with fixed
replies. The tool then has to: pass every gate and write the proposal files; notice when the family's exact switches change a
greedy reply; report a server that exits during the requests; and refuse an unknown architecture and a server that never
comes up.
"""
import json, os, stat, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(ROOT, "tools", "recipe", "onboard_like.py")

FAKE = r'''#!/usr/bin/env python3
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
MODE = os.environ.get("FAKE_MODE", "ok")
a = sys.argv[1:]
if a and a[0] == "--version":
    print("Super Roc stand-in"); sys.exit(0)
if a and a[0] == "recipe":
    arch = "no-such-arch" if MODE == "unknown" else "inkling2_loop"
    print(json.dumps({"model": os.path.basename(a[1]), "architecture": arch, "family_known": MODE != "unknown", "name": "Stand-in",
                      "tensor_types": {"F32": {"tensors": 2, "elements": 8, "bytes": 32}, "Q9_NEW": {"tensors": 1, "elements": 4, "bytes": 4}},
                      "tensors": 3, "has_mtp_tensors": MODE in ("mtpfile", "mtpbad"), "has_vision_tensors": False,
                      "layout_id": "00000000000000ab", "checked_layouts": ["00000000000000cd"], "default_applies_exact": MODE != "newlayout", "default_applies_tuned": MODE == "passedlayout",
                      "exact": {"SUPERROC_INK_LOOP_FUSE": "1"}, "tuned": {"SUPERROC_INK_CTRL_MMA": "1"}}))
    sys.exit(0)
port = int(a[a.index("-p") + 1]); recipe = a[a.index("--recipe") + 1]; drafter = "--speculative" in a
if MODE == "mtpbad" and drafter:
    print("mtp: this file's draft head cannot be used", flush=True); sys.exit(1)
if MODE == "noload":
    print("weights: blk.0.attn_q.weight has unsupported type Q9_NEW", flush=True); sys.exit(1)
print("[recipe] family env SUPERROC_INK_LOOP_FUSE=1" if recipe != "off" else "no recipe", flush=True)
KNOWN = {"17 times 23": "391", "capital of Australia": "Canberra", "leap year": "366", "3/4 or 2/3": "3/4", "symbol for gold": "Au", "2, 4, 8, 16": "32"}
TOOLS = {"weather in Paris and": [("get_weather", {"city": "Paris"}), ("get_time", {"city": "Tokyo"})], "weather in Paris": [("get_weather", {"city": "Paris", "unit": "celsius"})],
         "time is it in Tokyo": [("get_time", {"city": "Tokyo"})], "solid-state": [("search_web", {"query": "solid-state batteries", "max_results": 3})],
         "Email bob": [("send_email", {"to": "bob@example.com", "subject": "Lunch", "body": "10 minutes late"})], "17 * 23": [("calculator", {"expression": "17*23+4"})],
         "Rome": [("search_web", {"query": "Rome"})]}
state = {"last": None, "n": 0}
def text(msgs):
    last = msgs[-1]["content"]; flat = json.dumps(msgs)
    if isinstance(last, list): return "A red circle sits to the left of a blue square."
    if "colour is the circle" in last: return "Red"
    for k, v in KNOWN.items():
        if k in last: return v
    words = [w for w in last.replace("\n", " ").split() if w.isalpha()][:12]
    body = "Answer %d: " % (sum(map(ord, flat)) % 9973) + " ".join(words)
    if MODE == "inexact" and recipe != "off" and "haiku" in last: body += " (changed)"
    if recipe == "tuned" and "mutex" in last: body += " tuned wording"
    return body
class H(BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def _send(self, obj, ctype="application/json"):
        data = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.send_response(200); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        if self.path == "/health": return self._send({"status": "ok"})
        if self.path == "/props": return self._send({"recipe": {} if recipe == "off" else {"family": {"architecture": "inkling2_loop", "tier": recipe}}})
        self.send_response(404); self.end_headers()
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); msgs = body["messages"]; state["n"] += 1
        if MODE == "die" and state["n"] > 6:
            print("LaunchKQuantWmmaGEMM: unsupported type 99", flush=True); os._exit(134)
        ptok = max(4, len(json.dumps(msgs)) // 4)
        last = state["last"]; cached = 0
        if last is not None and msgs[:len(last)] == last: cached = max(4, len(json.dumps(last)) // 4)
        state["last"] = msgs
        usage = {"prompt_tokens": ptok, "completion_tokens": 24, "prompt_tokens_details": {"cached_tokens": cached}, "completion_tokens_per_second": 60.0 if drafter else (50.0 if recipe != "off" else 45.0)}
        msg = {"role": "assistant", "content": text(msgs)}; finish = "stop"
        if body.get("tools"):
            q = msgs[-1]["content"]; calls = next((v for k, v in TOOLS.items() if k in q), None)
            if calls is None and body.get("tool_choice") != "auto": calls = [("get_time", {"city": "Paris"})]
            if calls:
                msg = {"role": "assistant", "content": None, "tool_calls": [{"id": "c%d" % i, "type": "function", "function": {"name": n, "arguments": json.dumps(args)}} for i, (n, args) in enumerate(calls)]}
                finish = "tool_calls"
        if body.get("temperature", 0) > 0: msg["content"] = "sampled seed %s line one, line two" % body.get("seed")
        if body.get("stream"):
            out = b""
            for piece in (msg["content"] or "").split(" "):
                out += b"data: " + json.dumps({"choices": [{"delta": {"content": piece + " "}}]}).encode() + b"\n\n"
            out += b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\n\ndata: [DONE]\n\n"
            return self._send(out, "text/event-stream")
        self._send({"choices": [{"message": msg, "finish_reason": finish}], "usage": usage})
HTTPServer(("127.0.0.1", port), H).serve_forever()
'''

failures = 0


def check(ok, what):
    global failures
    print(("PASS " if ok else "FAIL ") + what)
    failures += 0 if ok else 1


FAKE_PPL = r'''#!/usr/bin/env python3
import os, sys
# Stand-in for a family perplexity tool: MODEL CORPUS CTX CHUNKS. The exact switch changes nothing; the tuned switch moves the
# number a little (FAKE_MODE=ok) or far past the limit (FAKE_MODE=pplbad); FAKE_MODE=pplinexact makes the exact switch move it.
mode = os.environ.get("FAKE_MODE", "ok")
ppl = 7.5
if os.environ.get("SUPERROC_INK_LOOP_FUSE") == "1" and mode == "pplinexact": ppl += 0.0004
if os.environ.get("SUPERROC_INK_CTRL_MMA") == "1": ppl += 0.6 if mode == "pplbad" else 0.011
print("[1]%.4f," % ppl)
print("Final estimate: PPL = %.4f +/- 0.30000" % ppl)
print("PPL %.5f scored_tokens=2047 n_chunk=%s n_ctx=%s corpus=%s" % (ppl, sys.argv[4], sys.argv[3], sys.argv[2]))
'''


def load_tool():
    import importlib.util
    spec = importlib.util.spec_from_file_location("onboard_like", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pick():
    tool = load_tool()

    def arm(decode, prefill, ok=True, **more):
        return dict({"gates": [["alive", ok, ""]], "speeds": {"mean_decode": decode, "mean_prefill": prefill}}, **more)

    base = {"off": arm(40, 1000), "family": arm(44, 1000)}
    check(tool.pick_arm(base, True)[0] == "family", "pick: the exact default when nothing is faster")
    check(tool.pick_arm(dict(base, tuned=arm(45.0, 1000, recipe="tuned")), True)[0] == "tuned", "pick: tuned at decode +2 %")
    pick, why = tool.pick_arm(dict(base, tuned=arm(44.0, 1100, recipe="tuned")), True)
    check(pick == "tuned" and "perplexity" in why, "pick: tuned at prompt +10 % and equal decode, with the quality note")
    check(tool.pick_arm(dict(base, tuned=arm(42.7, 1300, recipe="tuned")), True)[0] == "family", "pick: tuned is not taken when decode drops 3 %")
    pick, why = tool.pick_arm(dict(base, draft=arm(46.5, 1000, based_on="family", recipe="family")), True)
    check(pick == "draft" and "perplexity" not in why, "pick: the drafter on the exact default, no quality note")
    check(tool.pick_arm(dict(base, tuned=arm(60, 2000, ok=False, recipe="tuned")), True)[0] == "family", "pick: a faster arm that fails a gate is not taken")
    check(tool.pick_arm({"off": arm(40, 1000), "family": arm(44, 1000, ok=False)}, True)[0] == "off", "pick: no switches when the family arm fails a gate")
    check(tool.pick_arm(base, False)[0] == "off", "pick: no switches when the exact switches are not exact on the file")
    check(tool.pick_arm({"off": arm(40, 1000, ok=False), "family": arm(44, 1000, ok=False)}, True)[0] is None, "pick: nothing when no arm passes")
    check(tool.pick_arm({"family": arm(44, 1000)}, True)[0] == "family", "pick: a family without exact switches has no off arm")
    fast_tuned = dict(base, tuned=arm(50, 1500, recipe="tuned"), draft=arm(55, 1500, based_on="tuned", recipe="tuned"))
    pick, why = tool.pick_arm(fast_tuned, True, True)
    check(pick == "draft" and "inside the limit" in why and "check its perplexity" not in why, "pick: a measured tuned setup carries no open quality note")
    check(tool.pick_arm(fast_tuned, True, False)[0] == "family", "pick: tuned and a drafter built on it are not proposed when the perplexity is outside the limit")
    check(tool.parse_ppl("[1]7.5,\nFinal estimate: PPL = 7.5792 +/- 0.3\nPPL 7.57917 scored_tokens=2047\n") == {"ppl": "7.57917"}, "the PPL line of a tool is read")
    check(tool.parse_ppl("PPL 12.0000\nCHUNK 1 PPL 9.1\nPPL 9.1234\n") == {"ppl": "9.1234"}, "the last PPL line wins")
    check(tool.parse_ppl("DUAL ppl_decode_full=8.11295 ppl_decode_paired=8.2 ppl_prefill=3.30203 scored_tokens=1\n") == {"decode": "8.11295", "decode32": "8.2", "prompt32": "3.30203"}, "the dual line is read")
    legs = tool.PPL_TOOLS["qwen35moe"][1]
    check(legs["prompt"]("4096", "8") == ["4096", "prompt", "8"] and "dual" in legs, "qwen35moe: the batched prompt pass is scored, which is what its tuned switches change")
    check(tool.parse_running("[1]8.1, chunk_ppl=8.1 prompt_s=2.1\n[2]7.9, chunk_ppl=7.7 prompt_s=2.1\n") == [8.1, 7.9], "the running perplexity of qwen35_ppl's prompt mode is read")
    def rec(v, limit=1.02):
        return {"limit": limit, "legs": {"prompt": {"values": {"ppl": v}}}}
    c, ok = tool.ppl_checks({"off": rec("7.5"), "family": rec("7.5"), "tuned": rec("7.6")})
    check(ok is True and [x[1] for x in c] == [True, True], "perplexity checks: same exact value, tuned x1.013 passes")
    c, ok = tool.ppl_checks({"off": rec("7.5"), "family": rec("7.5001"), "tuned": rec("7.7", 1.02)})
    check(ok is False and [x[1] for x in c] == [False, False], "perplexity checks: an exact tier that moves the number fails, tuned x1.027 fails")
    check(tool.ppl_checks({"family": rec("7.5")}) == ([], None), "perplexity checks: nothing to compare is not a verdict")
    check(tool.parse_running("[1]37.6539,[2]26.6798,\nFinal estimate: PPL = 26.6798 +/- 1.5\n") == [37.6539, 26.6798] and tool.parse_running("PPL 9.1\n") == [], "the running perplexity of every window is read")
    n, worse, mean, se = tool.paired_windows([20.0, 20.0, 20.0], [22.0, 20.0, 20.0])
    check(n == 3 and worse == 1 and abs(mean) < 1e-9 and se > 0, "paired windows: the losses of each window are recovered from the running values")
    check(tool.paired_windows([20.0], [21.0])[3] is None and tool.paired_windows([20.0, 21.0], [21.0]) is None and tool.paired_windows([], []) is None, "paired windows: one window has no standard error, unequal lists do not pair")
    def recw(v, run, limit=1.02):
        return {"limit": limit, "legs": {"prompt": {"values": {"ppl": v}, "running": run}}}
    c, ok = tool.ppl_checks({"family": recw("25.4451", [30.0, 26.0, 25.4451]), "tuned": recw("26.0192", [31.0, 27.0, 26.0192])})
    check(ok is False and "worse in 2 of 3 windows" in c[0][2] and "inside the window scatter" in c[0][2], "perplexity checks: the tuned line says how the windows pair up; the verdict stays the ratio")
    c, ok = tool.ppl_checks({"family": recw("16.48", [16.48]), "tuned": recw("17.54", [17.54])})
    check(ok is False and "one window" in c[0][2], "perplexity checks: one window is named as such")
    check((tool.READY_POLL_S, tool.PORT_POLL_S, tool.AFTER_STOP_S) == (2.0, 1.0, 2.0), "a real run keeps its waits: 2 s between tries, 1 s for the port, 2 s after a stop (this test passes shorter ones)")
    check(tool.degenerate("") and tool.degenerate("the cat sat " * 30) and not tool.degenerate("A short answer."), "degenerate replies are recognised")


def run(tmp, mode, name, extra=()):
    out = os.path.join(tmp, name)
    env = dict(os.environ, FAKE_MODE=mode)
    cmd = [sys.executable, TOOL, "run", "--bin", os.path.join(tmp, "superroc"), "--model", os.path.join(tmp, "model.gguf"), "--slug", "stand-in",
           "--box", "testbox", "--out", out, "--port", str(18940 + len(name)), "--emit", "entry,card,gateway,registry", "--box-api", "127.0.0.1:1", "--settle-s", "0", "--poll-s", "0.05", "--after-stop-s", "0.05"] + list(extra)
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    return r.returncode, r.stdout + r.stderr, out


def main():
    test_pick()
    with tempfile.TemporaryDirectory(prefix="onboard_like_test_") as tmp:
        fake = os.path.join(tmp, "superroc")
        open(fake, "w").write(FAKE.replace("#!/usr/bin/env python3", "#!" + sys.executable, 1))
        os.chmod(fake, os.stat(fake).st_mode | stat.S_IXUSR)
        open(os.path.join(tmp, "model.gguf"), "wb").write(b"GGUF")
        open(os.path.join(tmp, "mmproj.gguf"), "wb").write(b"GGUF")
        open(os.path.join(tmp, "drafter.gguf"), "wb").write(b"GGUF")

        rc, log, out = run(tmp, "ok", "good", ["--mmproj", os.path.join(tmp, "mmproj.gguf"), "--drafter", "dspark:" + os.path.join(tmp, "drafter.gguf") + ":7"])
        check(rc == 0, "a model that passes everything exits 0" + ("" if rc == 0 else ": rc %d\n%s" % (rc, log[-1500:])))
        if rc == 0:
            gate = json.load(open(os.path.join(out, "gate.json")))
            check(sorted(gate["arms"]) == ["draft", "family", "off", "tuned"], "four arms ran")
            check(all(g[1] for a in gate["arms"].values() for g in a["gates"]), "every gate passed in every arm")
            cross = {c[0]: c[1] for c in gate["cross"]}
            check(cross.get("exact_family_vs_off") is True, "family replies equal the no-switch replies")
            check(gate["pick"] in ("family", "tuned", "draft"), "a passing arm is picked: " + str(gate["pick"]))
            check(gate["facts"]["unproven_types"] == ["Q9_NEW"], "a storage type the family was not served with is flagged")
            names = sorted(os.listdir(os.path.join(out, "proposed")))
            check(names == ["card-draft.md", "gateway-route.json", "llama-swap-entry.yaml", "proven-types.json", "registry-stand-in.json"], "proposal files written: " + str(names))
            entry = open(os.path.join(out, "proposed", "llama-swap-entry.yaml")).read()
            want = {"family": "--recipe family", "tuned": "--recipe tuned", "draft": "--speculative dspark"}[gate["pick"]]
            check("stand-in-superroc:" in entry and "${PORT}" in entry and want in entry and "--served-model-name stand-in-superroc" in entry, "the serving entry carries the picked command")
            reg = json.load(open(os.path.join(out, "proposed", "registry-stand-in.json")))
            numbers = open(os.path.join(out, "numbers.txt")).read()
            quotes = [f["quote"] for f in reg["facts"]] + [m["quote"] for m in reg["measurements"]]
            check(all(q in numbers for q in quotes), "every registry quote is a line of numbers.txt")
            check(all(str(v) in m["quote"] for m in reg["measurements"] for v in m["values"].values()), "every registry value appears in its quote")
            proven = json.load(open(os.path.join(out, "proposed", "proven-types.json")))
            check("Q9_NEW" in proven["families"]["inkling2_loop"]["types"], "a passing run proposes the extended type list")
            rc2, log2, _ = run(tmp, "ok", "good", ["--mmproj", os.path.join(tmp, "mmproj.gguf"), "--drafter", "dspark:" + os.path.join(tmp, "drafter.gguf") + ":7"])
            check(rc2 == 0 and log2.count("kept (already in") == 4, "a second call keeps the finished arms")

        ppl_tool = os.path.join(tmp, "family_ppl")
        open(ppl_tool, "w").write(FAKE_PPL.replace("#!/usr/bin/env python3", "#!" + sys.executable, 1))
        os.chmod(ppl_tool, os.stat(ppl_tool).st_mode | stat.S_IXUSR)
        open(os.path.join(tmp, "corpus.txt"), "w").write("A text to score. " * 50)
        with_ppl = ["--ppl-corpus", os.path.join(tmp, "corpus.txt"), "--ppl-tool", ppl_tool]
        rc, log, out = run(tmp, "ok", "ppl", with_ppl)
        gate = json.load(open(os.path.join(out, "gate.json"))) if os.path.isfile(os.path.join(out, "gate.json")) else {}
        cross = {c[0]: c[1] for c in gate.get("cross", [])}
        numbers = open(os.path.join(out, "numbers.txt")).read() if os.path.isfile(os.path.join(out, "numbers.txt")) else ""
        check(rc == 0 and cross.get("ppl_exact_family_vs_off") is True and cross.get("ppl_tuned_vs_family") is True, "perplexity: exact equals no switches and tuned is inside the limit (rc %d)" % rc)
        check("ppl family prompt ppl 7.50000 ctx 4096 chunks 1 tool family_ppl corpus corpus.txt sha256 " in numbers and "ppl tuned decode ppl 7.51100" in numbers, "perplexity values are lines of numbers.txt, one per leg")
        check("Perplexity, `corpus.txt`" in open(os.path.join(out, "REPORT.md")).read() if rc == 0 else False, "the report has the perplexity table")
        rc2, log2, _ = run(tmp, "ok", "ppl", with_ppl)
        check(rc2 == 0 and "perplexity " not in log2, "a second call keeps the finished perplexity runs")

        rc, log, out = run(tmp, "pplbad", "pplbad", with_ppl)
        gate = json.load(open(os.path.join(out, "gate.json"))) if os.path.isfile(os.path.join(out, "gate.json")) else {}
        cross = {c[0]: c[1] for c in gate.get("cross", [])}
        check(rc == 4 and cross.get("ppl_tuned_vs_family") is False and gate.get("pick") == "family", "tuned switches outside the perplexity limit fail the run and are not proposed (rc %d, pick %s)" % (rc, gate.get("pick")))

        rc, log, out = run(tmp, "pplinexact", "pplinexact", with_ppl)
        gate = json.load(open(os.path.join(out, "gate.json"))) if os.path.isfile(os.path.join(out, "gate.json")) else {}
        cross = {c[0]: c[1] for c in gate.get("cross", [])}
        check(rc == 4 and cross.get("ppl_exact_family_vs_off") is False and gate.get("pick") == "off", "an exact switch that moves the perplexity fails the run and the pick falls back to no switches (rc %d)" % rc)

        rc, log, out = run(tmp, "ok", "pplnone", ["--ppl-corpus", os.path.join(tmp, "corpus.txt")])
        check(rc == 0 and "perplexity: skipped" in log and "not measured" in open(os.path.join(out, "REPORT.md")).read(), "a family without a perplexity tool is reported as not measured (rc %d)" % rc)

        rc, log, out = run(tmp, "mtpfile", "mtpfile")
        gate = json.load(open(os.path.join(out, "gate.json"))) if os.path.isfile(os.path.join(out, "gate.json")) else {}
        check(rc == 0 and "draft" in gate.get("arms", {}) and "--speculative mtp" in " ".join(gate["arms"]["draft"]["command"]), "a file with MTP tensors gets a draft arm without --drafter (rc %d)" % rc)
        rc, log, out = run(tmp, "mtpfile", "mtpnone", ["--drafter", "none"])
        gate = json.load(open(os.path.join(out, "gate.json"))) if os.path.isfile(os.path.join(out, "gate.json")) else {}
        check(rc == 0 and "draft" not in gate.get("arms", {}), "--drafter none leaves the draft arm out (rc %d)" % rc)
        rc, log, out = run(tmp, "mtpbad", "mtpbad")
        gate = json.load(open(os.path.join(out, "gate.json"))) if os.path.isfile(os.path.join(out, "gate.json")) else {}
        report = open(os.path.join(out, "REPORT.md")).read() if os.path.isfile(os.path.join(out, "REPORT.md")) else ""
        check(rc == 4 and gate.get("pick") in ("family", "tuned") and "draft head cannot be used" in report, "a draft arm that does not come up is reported and the default is still proposed (rc %d, pick %s)" % (rc, gate.get("pick")))

        rc, log, out = run(tmp, "mtpfile", "mtpbad")
        gate = json.load(open(os.path.join(out, "gate.json"))) if os.path.isfile(os.path.join(out, "gate.json")) else {}
        check(rc == 0 and "did not come up last time" in log and "draft" in gate.get("arms", {}) and log.count("kept (already in") == 3,
              "a second call tries an arm again whose server did not come up, and keeps the finished ones (rc %d)" % rc)

        rc, log, out = run(tmp, "newlayout", "newlayout", ["--arms", "off,family"])
        report = open(os.path.join(out, "REPORT.md")).read() if os.path.isfile(os.path.join(out, "REPORT.md")) else ""
        numbers = open(os.path.join(out, "numbers.txt")).read() if os.path.isfile(os.path.join(out, "numbers.txt")) else ""
        card = open(os.path.join(out, "proposed", "card-draft.md")).read() if os.path.isfile(os.path.join(out, "proposed", "card-draft.md")) else ""
        check(rc == 0 and "holds this family's exact switches back" in log and "kCheckedLayouts" in report and "0x00000000000000abULL" in report,
              "a file of an unchecked storage layout: the run says the default holds the switches back and, once exact, names the row to add (rc %d)" % rc)
        check("checked-layout candidate inkling2_loop 00000000000000ab model.gguf" in numbers and "--recipe family" in card,
              "the candidate row is a line of numbers.txt and the card draft keeps --recipe family")
        good_card = open(os.path.join(tmp, "good", "proposed", "card-draft.md")).read() if os.path.isfile(os.path.join(tmp, "good", "proposed", "card-draft.md")) else ""
        check("--recipe family" not in good_card, "a checked layout's card draft does not type --recipe family")
        rc, log, out = run(tmp, "passedlayout", "passedlayout", ["--arms", "off,family"])
        card = open(os.path.join(out, "proposed", "card-draft.md")).read() if os.path.isfile(os.path.join(out, "proposed", "card-draft.md")) else ""
        check(rc == 0 and "--recipe family" in card, "where the default would apply the tuned switches, a card for the family arm types --recipe family (rc %d)" % rc)

        rc, log, out = run(tmp, "inexact", "inexact")
        gate = json.load(open(os.path.join(out, "gate.json"))) if os.path.isfile(os.path.join(out, "gate.json")) else {}
        cross = {c[0]: c[1] for c in gate.get("cross", [])}
        check(rc == 4 and cross.get("exact_family_vs_off") is False and gate.get("pick") == "off", "an exact switch that changes a reply fails the run and the pick falls back to no switches (rc %d)" % rc)

        rc, log, out = run(tmp, "die", "die")
        arm = json.load(open(os.path.join(out, "arm-off.json"))) if os.path.isfile(os.path.join(out, "arm-off.json")) else {}
        alive = [g for g in arm.get("gates", []) if g[0] == "alive"]
        check(rc == 4 and alive and alive[0][1] is False and "unsupported type 99" in alive[0][2], "a server that exits during the requests is reported with the engine's message (rc %d)" % rc)

        rc, log, out = run(tmp, "noload", "noload")
        check(rc == 3 and "unsupported type Q9_NEW" in log, "a server that never comes up is refused with its last lines (rc %d)" % rc)

        rc, log, out = run(tmp, "unknown", "unknown")
        check(rc == 3 and "not a family this build serves" in log, "an unknown architecture is refused before any server starts (rc %d)" % rc)

        rc, log, out = run(tmp, "ok", "budget", ["--budget-s", "1", "--arm-estimate-s", "60"])
        check(rc == 5 and "OUT OF BUDGET" in log, "a run that does not fit its budget stops and says how to resume (rc %d)" % rc)
    print("onboard_like_test %s" % ("PASS" if failures == 0 else "FAIL (%d)" % failures))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
