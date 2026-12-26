#!/usr/bin/env python3
"""Smoke-check a served model: arithmetic, a 2k prompt, cache reuse, thinking off and
on a budget, code/prose speed, and the same replies with a drafter as without.

Starts ``BIN serve ...`` , waits for /v1/ready, then drives
/v1/chat/completions (temperature 0, streamed with usage). With --drafter a second
server with those options repeats three requests. Writes check.json.
Exit 0 on pass, 4 on fail. The server is always stopped, also on Ctrl-C.
Standard library only.
"""
import argparse
import json
import re
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import filesha  # noqa: E402  (beside this file)
import splitsource  # noqa: E402
import vision_check  # noqa: E402

DEFAULT_TEXT = os.path.join(HERE, "README.md")

ARITH_PROMPT = "What is 17*23? Reply with the number only."
FOLLOWUP_PROMPT = "Answer in one short sentence: what was the text about?"
CODE_PROMPT = "Write a Python function that returns the first 20 prime numbers, with a short docstring."
PROSE_PROMPT = "Write one short paragraph describing a harbour at dawn in winter."
BUDGET = 40  # reasoning tokens; a token of thinking is a word at most, so 12 characters each is generous
BUDGET_CHARS = BUDGET * 12


def parse_args(argv):
    p = argparse.ArgumentParser(prog="smoke.py")
    p.add_argument("--bin", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--port", type=int, default=18790)
    p.add_argument("--context", type=int, default=32768)
    p.add_argument("--arg", action="append", default=[])
    p.add_argument("--text", default=None)
    p.add_argument("--drafter", action="append", default=[], metavar="ARG",
                   help="engine option of the drafter, repeatable: --drafter=--speculative --drafter=mtp")
    p.add_argument("--drafter-without-images", action="store_true",
                   help="do not ask about a picture on the server with the drafter (models whose page says that the two do not go together)")
    p.add_argument("--drafter-may-differ", action="store_true",
                   help="report replies that change with the drafter instead of failing (families whose verify pass rounds differently)")
    return p.parse_args(argv)


def build_long_prompt(path):
    if path:
        with open(path, encoding="utf-8") as f:
            base = f.read()
    else:
        with open(DEFAULT_TEXT, encoding="utf-8") as f:
            base = f.read()
    if not base.strip():
        base = "harbour winter dawn "
    target_chars = 8000  # about 2,000 tokens at ~4 chars per token
    reps = max(1, (target_chars + len(base) - 1) // len(base))
    # Some models answer a bare text with nothing at all when thinking is off.
    return (base * reps)[: target_chars + 2000] + "\n\nWhat is the text above about?"


def broken_text(replies):
    """Names of the replies with a character that is no text. The last two characters do not count: the token limit
    can cut one in half. A model that gets a prompt it does not know often starts its reply like this."""
    return [name for name, text in replies.items() if "\ufffd" in text[:-2]]


THOUGHTS = []  # characters of thinking in each reply to a request that turned thinking off


# Models that cannot multiply two-digit numbers: part of the file name -> the wrong answer that every version of the engine gets from them. Any other answer fails.
KNOWN_WRONG = {"lfm2.5-1.2b-instruct": "4161"}


def says_391(reply, answer="391"):
    """The answer, perhaps with the question or a sentence around it. No other number may appear: 1391, -391, 0.391 and "391 or 392" are wrong answers."""
    numbers = re.findall(r"-?\d+(?:[.,]\d+)*", re.sub(r"(?<=\d)\s*-\s*(?=\d)", " ", reply))
    return bool(numbers) and numbers[-1] == answer and set(numbers) <= {"17", "23", answer} and not re.search(r"\b(not|isn't)\b", reply)


def known_wrong(model, reply):
    """The wrong answer that this model is known for, if this is it."""
    name = os.path.basename(model).lower()
    return next((a for part, a in KNOWN_WRONG.items() if part in name and says_391(reply, a)), None)


def post_chat(base, messages, max_tokens, timeout=240, budget=None, thoughts=None, think=False):
    """One greedy request, thinking off, on, or on with a budget. `thoughts` receives the thinking."""
    body = {"model": "m", "messages": messages, "max_tokens": max_tokens,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
    if budget is None:
        body["chat_template_kwargs"] = {"enable_thinking": think}
    else:
        body["reasoning_budget_tokens"] = budget
    req = urllib.request.Request(base + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    first = last = None
    text = thought = ""
    usage = {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            try:
                line = raw.decode("utf-8", "replace").strip()
            except Exception:
                continue
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                d = json.loads(payload)
            except Exception:
                continue
            usage = d.get("usage") or usage
            for ch in d.get("choices") or []:
                t = (ch.get("delta") or {}).get("reasoning_content") or ""
                c = (ch.get("delta") or {}).get("content") or ""
                thought += t
                if t or c:  # both are generated tokens, and the usage counts both
                    text += c
                    now = time.time()
                    if first is None:
                        first = now
                    last = now
    if thought and budget is None and not think:
        THOUGHTS.append(len(thought))
    if thoughts is not None:
        thoughts.append(thought)
    ttft = (first - t0) if first else 0.0
    return text, usage, ttft, first, last, t0


def decode_tps(usage, first, last):
    n = usage.get("completion_tokens", 0) or 0
    if first and last and last > first and n > 1:
        return (n - 1) / (last - first)
    return 0.0


class Server:
    """The engine with these options until the block ends, also on Ctrl-C."""

    def __init__(self, args, extra, log_path, env=None):
        self.cmd = [args.bin, "serve", "-i", "127.0.0.1", "-p", str(args.port), "-j", "1",
                    "llm", "-m", args.model, "--served-model-name", "m",
                    "--context", str(args.context), "--cache-disk", "off"] + list(args.arg or []) + list(extra)
        self.base = "http://127.0.0.1:%d" % args.port
        self.log_path = log_path
        self.env = dict(os.environ, **(env or {}))

    def __enter__(self):
        self.log = open(self.log_path, "wb")
        self.proc = subprocess.Popen(self.cmd, stdout=self.log, stderr=subprocess.STDOUT, env=self.env)
        return self

    def __exit__(self, *exc):
        try:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        finally:
            self.log.close()

    def wait_ready(self):
        """None once it answers, or why it does not."""
        deadline = time.time() + 180
        while time.time() < deadline:
            if self.proc.poll() is not None:
                return "server exited during load (rc=%s)" % self.proc.returncode
            try:
                with urllib.request.urlopen(self.base + "/v1/ready", timeout=2) as r:
                    if r.status == 200:
                        return None
            except Exception:
                time.sleep(0.1)
        return "server not ready within 180 s"

    def log_text(self):
        with open(self.log_path, "rb") as f:
            return f.read().decode("utf-8", "replace")


def log_failures(text, who):
    bad = []
    if "[ERROR]" in text:
        bad.append("%s log holds [ERROR]" % who)
    failed = re.search(r"event=warmup\w*_failed(.*)", text)  # also the warm-up of the drafter
    if failed:
        bad.append("warm-up failed: " + failed[1].strip()[:160])
    return bad


def served_files(args):
    """(model files, projector or None) as the engine gets them. An option of --arg wins over the record."""
    given = [a.split("=", 1) for a in args.arg or []]
    if any(g[0] in ("-m", "--model") for g in given):
        raise ValueError("the model is given with --model, not with --arg")
    mm = [g[1] if len(g) == 2 else ((given + [[""]])[i + 1][0]) for i, g in enumerate(given) if g[0] == "--mmproj"]
    return splitsource.beside(args.model), mm[-1] if mm and mm[-1] not in ("", "auto", "off") else None


def compared_replies(base):
    """The replies a drafter must not change: {name: (thinking and text, tok/s)}."""
    out = {}
    for name, prompt, budget in (("code", CODE_PROMPT, None), ("prose", PROSE_PROMPT, None), ("code on a budget", CODE_PROMPT, BUDGET)):
        thoughts = []
        text, usage, _, first, last, _ = post_chat(base, [{"role": "user", "content": prompt}], 200, budget=budget, thoughts=thoughts)
        out[name] = (thoughts[0], text, round(decode_tps(usage, first, last), 1))
    return out


def check_drafter(args, plain, log_path, result):
    """The same requests with the drafter, and the picture with four quarters where the plain server read it; failures as text."""
    with Server(args, args.drafter, log_path) as server:
        why = server.wait_ready()
        if why:
            return ["drafter: " + why]
        drafted = compared_replies(server.base)
        log = server.log_text()  # without the picture: its short reply says nothing about drafts
        seen = None
        if (result.get("vision") or {}).get("placed") and not args.drafter_without_images:
            try:
                seen = vision_check.quarters(server.base)
            except Exception as e:
                seen = (str(e), False)
        failures = log_failures(server.log_text(), "drafter server")
    changed = [k for k in plain if plain[k][:2] != drafted[k][:2]]
    result["drafter"] = {"replies_changed": changed, "decode_tps": {k: v[2] for k, v in drafted.items()},
                         "decode_tps_without": {k: v[2] for k, v in plain.items()}}
    if seen:
        result["drafter"]["quarters"] = seen[0]
        if not seen[1]:
            failures.append("image API check with the drafter failed: %r" % seen[0][:160])
    offered, taken = (sum(int(n) for n in re.findall(r"\bdraft_%s=(\d+)" % what, log)) for what in ("proposed", "accepted"))
    result["drafter"].update(draft_tokens_proposed=offered, draft_tokens_accepted=taken)
    if not taken:  # equal replies prove nothing about a drafter that never ran
        failures.append("the drafter did nothing: %d draft tokens proposed, none accepted in three replies" % offered)
    if changed and not args.drafter_may_differ:
        failures.append("the drafter changed the reply: %s" % ", ".join(changed))
    return failures


def main(argv=None):
    args = parse_args(argv or sys.argv[1:])
    t_start = time.time()
    failures = []
    plan, record = vision_check.folder(args.out)
    images = vision_check.required(plan, dict(record, **({} if record else {"model": args.model, "mmproj": any(
        a.split("=")[0] == "--mmproj" for a in args.arg or [])})))
    log_path = (args.out + ".server.log") if not args.out.endswith(".json") else (args.out[: -5] + ".server.log")
    result = {"pass": False, "failures": [], "arithmetic": False, "cached_tokens": 0,
              "prompt_tokens": 0, "prefill_tps": 0.0, "decode_tps_code": 0.0,
              "decode_tps_prose": 0.0, "load_seconds": 0.0, "seconds": 0.0,
              "server_log": log_path}
    used = stamps = None
    if record:  # a work folder of the factory: serve what it packaged, and write down which files that were
        try:
            if images and not any(a.split("=")[0] == "--mmproj" for a in args.arg):
                packaged = os.path.join(os.path.dirname(os.path.abspath(args.out)), record.get("mmproj") or "none")
                if not os.path.isfile(packaged):
                    raise ValueError("the model takes images and the package holds no image projector")
                args.arg += ["--mmproj", packaged]
            used, projector = served_files(args)
            used = used + ([projector] if projector else [])
            stamps = [filesha.stamp(p) for p in used]
        except (OSError, ValueError) as e:
            result["failures"] = [str(e)]
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)
            return 4
    with Server(args, [], log_path) as server:
        base = server.base
        why = server.wait_ready()
        result["load_seconds"] = round(time.time() - t_start, 2)
        plain = None
        if why:
            failures.append(why)
        else:
            if images:
                try:
                    result["vision"] = vision_check.probe(base)
                    if not vision_check.passed(result):
                        failures.append("image API check failed")
                except Exception as e:
                    failures.append("image API check failed: " + str(e))
            s1, u1, _, _, _, _ = post_chat(base, [{"role": "user", "content": ARITH_PROMPT}], 128)
            arith_ok = says_391(s1)
            result["arithmetic"] = bool(arith_ok)
            if not s1:
                failures.append("arithmetic: no answer within 128 tokens%s" % (", all of them thinking" if THOUGHTS else ""))
            elif known_wrong(args.model, s1):
                result["arithmetic_known"] = "this model answers %s in every version" % known_wrong(args.model, s1)
            elif not arith_ok:
                failures.append("arithmetic: the answer is not 391: %r" % s1[-60:])
            long_prompt = build_long_prompt(args.text)
            s2, u2, ttft2, f2, l2, _ = post_chat(base, [{"role": "user", "content": long_prompt}], 128)
            pt2 = u2.get("prompt_tokens", 0) or 0
            result["prompt_tokens"] = pt2
            result["prefill_tps"] = round(pt2 / ttft2, 1) if ttft2 > 0 and pt2 else 0.0
            if not s2:
                failures.append("long-prompt reply empty")
            s3, u3, _, _, _, _ = post_chat(base, [{"role": "user", "content": long_prompt},
                                                  {"role": "assistant", "content": s2},
                                                  {"role": "user", "content": FOLLOWUP_PROMPT}], 64)
            cached = ((u3.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
            result["cached_tokens"] = cached
            if pt2 and cached < 0.9 * pt2:
                failures.append("cache: cached_tokens %s < 90%% of %s" % (cached, pt2))
            if not s3:
                failures.append("follow-up reply empty")
            plain = compared_replies(base)
            result["decode_tps_code"], result["decode_tps_prose"] = plain["code"][2], plain["prose"][2]
            for name, (thought, text, _) in plain.items():
                if not text:
                    failures.append("%s reply empty" % name)
            broken = broken_text({"arithmetic": s1, "long-prompt": s2, "follow-up": s3, **{n: r[1] for n, r in plain.items()}})
            if broken:
                failures.append("broken characters in the %s reply" % " and the ".join(broken))
            result["thinking_on_budget"] = len(plain["code on a budget"][0])
            if result["thinking_on_budget"] > BUDGET_CHARS:
                failures.append("reasoning_budget_tokens is ignored: %d characters of thinking on a budget of %d tokens"
                                % (result["thinking_on_budget"], BUDGET))
            result["thinks_when_off"] = len(THOUGHTS)
            if THOUGHTS:  # says why the replies above are empty: the short ones were spent on thinking
                failures.insert(0, "thinking is on although every request turned it off (%d of 5 replies)" % len(THOUGHTS))
        log_text = server.log_text()
    failures += log_failures(log_text, "server")
    if args.drafter and plain:
        failures += check_drafter(args, plain, log_path[: -len(".server.log")] + ".drafter.log", result)
    if used:
        try:
            shas = filesha.used(used, stamps)
            result["mmproj_sha256"] = shas.pop() if projector else None
            result["model_sha256"] = shas
        except (OSError, ValueError) as e:
            failures.append(str(e))
    result["server_log"] = log_text[-20000:]
    result["failures"] = failures
    result["pass"] = not failures
    result["seconds"] = round(time.time() - t_start, 2)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return 0 if result["pass"] else 4


if __name__ == "__main__":
    raise SystemExit(main())
