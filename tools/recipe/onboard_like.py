#!/usr/bin/env python3
"""onboard_like.py: one command from "a GGUF of a family Super Roc already serves" to a reviewed serving proposal.

  onboard_like.py run --bin SUPERROC --model FILE.gguf --slug NAME --box BOX --out DIR
        [--mmproj FILE] [--drafter KIND[:FILE[:TOKENS]] | none] [--context N] [--arg ARG ...] [--env K=V ...]
        [--arms off,family,tuned,draft] [--budget-s N] [--settle-s N] [--poll-s S] [--after-stop-s S] [--port N] [--redo]
        [--ppl-corpus TEXT [--ppl-ctx N] [--ppl-chunks N] [--ppl-legs L,..] [--ppl-limit X] [--ppl-dir DIR | --ppl-tool FILE]]
        [--title T] [--base-repo R] [--license L] [--hf-repo R] [--emit entry,card[,gateway,registry]] [--entry-name NAME] [--box-api HOST:PORT]
  onboard_like.py report DIR          rebuild REPORT.md, gate.json and the proposal files from the arms already in DIR
  onboard_like.py probe --port N --out FILE.json [--image] [--drafted-image]   the probe set against a running server

What `run` does, in order:
  1. facts    `SUPERROC recipe FILE` (header only, no GPU): architecture, tensor types, the family's exact and tuned switches.
              An architecture no family serves is REFUSED here.
  2. arms     one fresh server per arm, each given the same probe set:
                off     --recipe off                   the engine with no switch (the reference for "exact")
                family  --recipe family                the built-in exact switches (what `serve -m FILE` alone does,
                                                       but for a model file that passed with the tuned ones)
                tuned   --recipe tuned                 exact + the family's quality-gated switches (skipped when it has none)
                draft   best of the above + drafter    with --drafter (KIND = dspark | dflash2 | mtp); without it, a file that
                                                       carries MTP tensors gets --speculative mtp (--drafter none: no draft arm)
              A server that does not come up is REFUSED with the loader's own last lines (an unsupported tensor type is named
              there by the engine, not guessed here). When only the tuned or the draft arm does not come up, the run goes on
              and reports it.
  3. gates    per arm: every greedy reply non-empty and not degenerate; six one-answer questions (at most one wrong); tool
              calls (required and auto, five of seven right); turn-2 prompt-cache
              reuse >= 90 % of the first turn's prompt; a seeded sampled request, twice, same text; with --mmproj the image
              probe (first request, after a text request, follow-up turn), in the draft arm with the drafter loaded.
              Across arms: family == off byte for byte on every greedy reply (content and reasoning); tuned and draft are
              compared and their differences listed.
  4. quality  only with --ppl-corpus TEXT: the family's perplexity tool (flint_ppl, inkling2_ppl, ling3_ppl, qwen35_ppl, ... beside --bin or
              in --ppl-dir; `cmake --build BUILD --target NAME` builds one) scores TEXT with no switch, the exact switches and
              the tuned switches. Exact must print the same perplexity as no switch; tuned must stay within --ppl-limit
              (default 1.02) of exact, or the tuned setup is not proposed.
  5. pick     the fastest arm that passes its gates (mean of the three decode speeds); tuned or draft must beat family by 2 %.
  6. files    DIR/facts.json, DIR/arm-<name>.json, DIR/gate.json, DIR/numbers.txt, DIR/REPORT.md and, for review only, in
              DIR/proposed/: llama-swap-entry.yaml (a llama-swap model entry) and card-draft.md (a model card in the repository's
              layout). --emit entry,card,gateway,registry adds gateway-route.json (the body of a LiteLLM /model/new call, with
              --box-api HOST:PORT) and registry-<slug>.json (a model record whose sources point at numbers.txt).
              NOTHING is applied to a server, a gateway or a registry.

Run it inside the box's GPU ticket wrapper; with --budget-s it stops before an arm that would not fit and a second call resumes
(finished arms are kept unless --redo). Python 3.9+, standard library only. Exit 0 = proposal written, 3 = refused, 4 = a gate failed
(files still written), 5 = out of budget (resume), 2 = usage.
"""
import argparse, base64, hashlib, json, math, os, re, shlex, signal, socket, subprocess, sys, threading, time, urllib.error, urllib.request

VERSION = "2"
PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAcAAAAHACAIAAAC6Ry8kAAAHoUlEQVR42u3WwQnDQBAEQQVx4Tj/KJSL/TToKZtFM1fFRLAnGh1v"
    "AG45nABAQAEEFEBAAQQUAAEFEFAAAQUQUAABBUBAAQQUQEABBBRAQAEQUAABBRBQAAEFQEABBBRAQAEEFEBAARBQAAEFEFAAAQUQ"
    "UAAEFEBAAQQUQEABEFAAAQUQUAABBRBQAAQUQEABBBRAQAEEFAABBRBQAAEFEFAABBRAQAEEFEBAAQQUAAEFEFAAAQUQUAABBUBA"
    "AQQUQEABBBQAAQUQUAABBRBQAAEFQEABBBRAQAEEFEBAARBQAAEFEFAAAQUQUAAEFEBAAQQUQEABEFAAAQUQUAABBRBQAAQUQEAB"
    "BBRAQAEEFAABBRBQAAEFEFAABBRAQAEEFEBAAQQUAAEFEFAAAQUQUAABBUBAAQQUQEABBBQAAQUQUAABBRBQAAEFQEABBBRAQAEE"
    "FEBAARBQAAEFEFAAAQVAQAEEFEBAAQQUQEABEFAAAQUQUAABBRBQAAQUQEDLnWs5Aggo1zL+d04KAqqYegoCqpizxdRTEFDdVFIQ"
    "UN1UUhBQmrqppCCg0imjIKC6qaQgoNIpo4CAbp1OGQUBlU4ZBQFVTw0FAZVOGQUBlU4ZBQRUPTUUBFQ6ZfQX63Va+gRUPTVUQE1A"
    "pVNGBdQEVD1th4aqj4AKqHpqqIAKqICqp4YKqAmoemqogJqASqc1Z1R9BFRA1VNDBVRABVQ9NVRATUDVU0MF1ARUPa25oeojoAKq"
    "nhoqoAIqoOqpoQJqAqqeFtFQ9RFQARVQARVQARVQ9dRQATUBVU+LaKj6CKiAqqeGCqiACqh6aqiAmoCqp0U0VH0EVEBNQAVUQAVU"
    "PTVUQE1A1dMiGqo+AiqgJqACKqACqp4aKqAmoOppEQ1VHwEVUBNQARVQAVVPDRVQE1ABNQE1AVVPa26o+gjoLgEVGg0VUBNQATUB"
    "NQFVTwtvqPoIqICagAqogAqoemqogJqACqgJqAmoelpzQ9VHQAXUBFRABVRABVRABdQEVD0toqHqI6ACagIqoAIqoOppsw1VHwEV"
    "UBNQARVQARVQE1ATUPW0iIaqj4AKqAmogAqogAqoCagJqHpaREPVR0AF1ARUQAVUQAXUBNQEVD0toqHqI6ACagIqoAIqoAJqAmoC"
    "KqAmoCagAmoCagIaElDJsMmGqo+ACqgJqIAKqIAKqAmoCaiAmoCagAqoCagJaEJAxcKGG6o+AiqgJqACKqACKhYmoCagAmoCagIq"
    "oCagJqACagIqoAIqoCagAmoCKqAmoCagAmoCagIqoCagJqACagIqoAIqoCagAmoCKqAmoCag6mklDVUfAfUHauopoAIqoGJhAmoC"
    "KqAmoCagAmoCagIqoCagAiqgAmoCKqAmoAJqAmoCKqAmoCagAmoCagIqoCagAiqgAmoCKqAmoAJqAmoCKqAmoCagDwuohtpkPQVU"
    "QAXUBFRABVRABdQE1ARUQE1ATUAF1ATUBDQnoBpqY/UUUAEVUBNQARVQARVQE1ATUAE1ATUBFVATUBPQqIBqqM3UU0AFVEBNQAVU"
    "QAVUQE1ATUA11CLqKaACKqAmoAIqoAIqoCagJqAaahH1FFABFVATUAEVUAEVUBNQE1ANtYh6CqiACqgJqIAKqIBqqM3WU0AFVEBN"
    "QAVUQAVUQE1ATUA11CLqKaACKqAmoAIqoAKqoeopoCagAmoCagKqodZcTwEVUAE1ARVQARVQDVVPATUB1VCLqKeACqiAmoAKqIAK"
    "qIaqp4CagAqoCagJqIZacz0FVEA3DaiGqqeAmoAKqIAKqAmohlpaPQVUQLcOqIaqp4CagAqogAqoCaiGWk49BVRABVRD1VNABVRA"
    "NVQ9BdQEVEMtop4CKqACqqHqKaACKqACKqACagKqoRZRTwEVUAHVUPUUUAEVUA1VTwE1AdVQS/lI1EdABVRD1VNABVRANVQ9BdQE"
    "VEPVU0BNQGXUOtMpoAIqoBqqngIqoAKqoeopoCagGqqeAmoCqqFWXk8BFVABlVHpFFABFVANVU8BNQGVUekUUBNQDbXmegqogAqo"
    "jEonCKiMSicIqIaqJwiojEonIKAyKp0goDIqnSCgSqqbIKAyKp2AgO5QUk8GAqqkugkCqqS6CQLKE3rq4CCgeqqYIKDc7awjgIAC"
    "CCgAAgogoAACCiCgAAIKgIACCCiAgAIIKAACCiCgAAIKIKAAAgqAgAIIKICAAggogIACIKAAAgogoAACCoCAAggogIACCCiAgAIg"
    "oAACCiCgAAIKIKAACCiAgAIIKICAAiCgAAIKIKAAAgogoAAIKICAAggogIACCCgAAgogoAACCiCgAAIKgIACCCiAgAIIKAACCiCg"
    "AAIKIKAAAgqAgAIIKICAAggogIACIKAAAgogoAACCoCAAggogIACCCiAgAIgoAACCiCgAAIKIKAACCiAgAIIKICAAiCgAAIKIKAA"
    "AgogoAAIKICAAggogIACCCgAAgogoAACCiCgAAgogIACCCiAgAIIKAACCiCgAAIKIKAAAgqAgAIIKICAAggogIACIKAAAgogoAAC"
    "CoCAAggogIACCCiAgAIgoAACCiCgAAIKIKAACCiAgAIIKICAAvD1AWB0ajIUfFjoAAAAAElFTkSuQmCC"
)

TEXT_PROMPTS = [
    "Explain why the sky is blue in two sentences.",
    "What is 17 times 23? Reply with the number only.",
    "List three differences between a mutex and a semaphore.",
    "Write a haiku about a river in winter.",
    "A train leaves at 9:40 and arrives at 13:05. How long is the trip? Show the steps.",
    "Summarise the plot of Cinderella in three sentences.",
    "Translate into French: The library closes at six on Sundays.",
    "Fix the bug in this C code: int a[10]; for (int i = 0; i <= 10; i++) a[i] = i;",
]
CODE_PROMPTS = [
    "Write a Python class implementing an LRU cache with get and put in O(1), with type hints and a short docstring.",
    "Write a Rust function that parses a semantic version string like 1.2.3-beta into a struct, returning a Result.",
    "Write a Python function that merges overlapping intervals and include three unit tests using pytest.",
    "Write a SQL schema for users, orders and order_items with foreign keys, then a query for monthly revenue per user.",
]
# Questions with one right answer: a reply can be fluent and wrong, so the gate also asks for these.
KNOWN = [
    ("What is 17 times 23? Reply with the number only.", "391"),
    ("What is the capital of Australia? Answer with one word.", "canberra"),
    ("How many days are in a leap year? Answer with the number only.", "366"),
    ("Which is larger, 3/4 or 2/3? Answer with the fraction only.", "3/4"),
    ("What is the chemical symbol for gold? Answer with the symbol only.", "au"),
    ("What number comes next: 2, 4, 8, 16, ? Answer with the number only.", "32"),
]
PARA = ("The river town kept a ledger of every boat that passed the lock, noting the cargo, the crew, the hour and the weather. "
        "Over decades the ledger grew into a record of trade, floods, festivals and quarrels, and the clerks who kept it learned "
        "to read the town's moods from it. ")
IMG_Q = "Describe the shapes in this image and their colors in one sentence."


def fn(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required}}}


TOOLS = [
    fn("get_weather", "Current weather for a city", {"city": {"type": "string"},
       "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, ["city"]),
    fn("get_time", "Current local time in a city", {"city": {"type": "string"}}, ["city"]),
    fn("search_web", "Search the web", {"query": {"type": "string"}, "max_results": {"type": "integer"}}, ["query"]),
    fn("send_email", "Send an email", {"to": {"type": "string"}, "subject": {"type": "string"},
       "body": {"type": "string"}}, ["to", "subject", "body"]),
    fn("calculator", "Evaluate an arithmetic expression", {"expression": {"type": "string"}}, ["expression"]),
]
TOOL_SCHEMA = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}
# Eight cases. "hello" has no right tool: it counts for VALID under tool_choice required
# and is left out of the "correct" count (7 cases).
TOOL_CASES = [
    ("weather", "What is the weather in Paris in celsius?", "required"),
    ("time", "What time is it in Tokyo?", "required"),
    ("search", "Find me three recent articles about solid-state batteries.", "required"),
    ("email", "Email bob@example.com with subject 'Lunch' and say I will be 10 minutes late.", "required"),
    ("math", "What is 17 * 23 + 4?", "required"),
    ("hello", "Hello! How are you today?", "required"),
    ("two", "What is the weather in Paris and what time is it in Tokyo?", "required"),
    ("named", "Tell me something about Rome.", {"type": "function", "function": {"name": "search_web"}}),
]
TOOL_EXPECT = {"weather": {"get_weather"}, "time": {"get_time"}, "search": {"search_web"}, "email": {"send_email"},
               "math": {"calculator"}, "two": {"get_weather", "get_time"}, "named": {"search_web"}}


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def say(msg):
    print("%s %s" % (time.strftime("%H:%M:%S", time.gmtime()), msg), flush=True)


# ---------------------------------------------------------------- HTTP

class Client:
    def __init__(self, port, model="m"):
        self.url = "http://127.0.0.1:%s/v1/chat/completions" % port
        self.base = "http://127.0.0.1:%s" % port
        self.model = model

    def get(self, path, timeout=5):
        return urllib.request.urlopen(self.base + path, timeout=timeout).read()

    def chat(self, messages, timeout=900, **kw):
        body = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": 200}
        body.update(kw)
        t0 = time.time()
        try:
            r = urllib.request.urlopen(urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                       headers={"Content-Type": "application/json"}), timeout=timeout)
            j = json.load(r)
        except urllib.error.HTTPError as e:
            return {"http": e.code, "error": e.read().decode("utf-8", "replace")[:400], "seconds": round(time.time() - t0, 2)}
        except Exception as e:
            return {"http": 0, "error": "%s: %s" % (type(e).__name__, str(e)[:300]), "seconds": round(time.time() - t0, 2)}
        ch = (j.get("choices") or [{}])[0]
        m = ch.get("message") or {}
        u = j.get("usage") or {}
        return {"http": 200, "content": m.get("content") or "", "reasoning": m.get("reasoning_content") or "",
                "tool_calls": m.get("tool_calls") or [], "finish": ch.get("finish_reason"),
                "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
                "tok_s": u.get("completion_tokens_per_second"), "draft": u.get("draft_tokens"),
                "draft_accepted": u.get("draft_tokens_accepted"), "seconds": round(time.time() - t0, 2)}

    def stream(self, messages, timeout=900, **kw):
        """Streaming request: prompt tok/s = prompt tokens / time to first token; decode tok/s over the generated tokens."""
        body = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": 200, "stream": True,
                "stream_options": {"include_usage": True}}
        body.update(kw)
        t0 = time.time(); first = last = None; n = 0; usage = {}; content = reasoning = ""
        try:
            r = urllib.request.urlopen(urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                       headers={"Content-Type": "application/json"}), timeout=timeout)
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    j = json.loads(data)
                except Exception:
                    continue
                if j.get("usage"):
                    usage = j["usage"]
                for ch in j.get("choices", []):
                    d = ch.get("delta", {})
                    c, rs = d.get("content") or "", d.get("reasoning_content") or ""
                    if c or rs:
                        now = time.time()
                        first = first or now
                        last = now; n += 1; content += c; reasoning += rs
        except Exception as e:
            return {"http": getattr(e, "code", 0), "error": "%s: %s" % (type(e).__name__, str(e)[:300])}
        ptok = usage.get("prompt_tokens"); ctok = usage.get("completion_tokens") or n
        row = {"http": 200, "content": content, "reasoning": reasoning, "prompt_tokens": ptok, "completion_tokens": ctok,
               "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
               "draft": usage.get("draft_tokens"), "draft_accepted": usage.get("draft_tokens_accepted"),
               "ttft_s": round(first - t0, 3) if first else None, "seconds": round(time.time() - t0, 2)}
        if ptok and first:
            row["prefill_tok_s"] = round(ptok / (first - t0), 1)
        if ctok and ctok > 1 and first and last and last > first:
            row["decode_tok_s"] = round((ctok - 1) / (last - first), 1)
        return row


# ---------------------------------------------------------------- probes

def text_of(r):
    return (r.get("content") or "") + (("\n[reasoning]\n" + r["reasoning"]) if r.get("reasoning") else "")


def degenerate(text):
    """True for an empty reply or one that is mostly one short piece repeated."""
    t = text.strip()
    if not t:
        return True
    words = t.split()
    if len(words) >= 40:
        grams = [" ".join(words[i:i + 4]) for i in range(len(words) - 3)]
        top = max(grams.count(g) for g in set(grams))
        if top / float(len(grams)) > 0.2:
            return True
    return False


def user(text):
    return [{"role": "user", "content": text}]


def image_message(text=IMG_Q):
    url = "data:image/png;base64," + "".join(PNG_B64)
    return {"role": "user", "content": [{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": url}}]}


def names_shapes(text):
    t = text.lower()
    return all(w in t for w in ("red", "circle", "blue", "square"))


def probe_tools(c, mode):
    rows = []
    for key, question, choice in TOOL_CASES:
        r = c.chat(user(question), tools=TOOLS, tool_choice=("auto" if mode == "auto" and choice == "required" else choice),
                   max_tokens=3000 if mode == "auto" else 1500, timeout=600)    # room for a model that reasons before it calls
        valid, detail, names = False, "", set()
        if r["http"] != 200:
            detail = "HTTP %s %s" % (r["http"], (r.get("error") or "")[:160])
        elif r["finish"] != "tool_calls" or not r["tool_calls"]:
            detail = "no tool call (finish=%s content=%r)" % (r["finish"], r["content"][:100])
        else:
            valid = True
            for call in r["tool_calls"]:
                name = call["function"]["name"]; names.add(name)
                if name not in TOOL_SCHEMA:
                    valid, detail = False, "invented name %s" % name; break
                try:
                    args = json.loads(call["function"]["arguments"])
                except Exception:
                    valid, detail = False, "arguments not JSON"; break
                props, req = TOOL_SCHEMA[name]["properties"], TOOL_SCHEMA[name]["required"]
                if not isinstance(args, dict) or [k for k in args if k not in props] or [k for k in req if k not in args]:
                    valid, detail = False, "%s: wrong keys %s" % (name, sorted(args) if isinstance(args, dict) else "not an object"); break
            if valid:
                detail = " ; ".join("%s(%s)" % (x["function"]["name"], x["function"]["arguments"]) for x in r["tool_calls"])
        right = key in TOOL_EXPECT and valid and names == TOOL_EXPECT[key]
        rows.append({"case": key, "http": r["http"], "valid": valid, "right": right if key in TOOL_EXPECT else None, "detail": detail,
                     "seconds": r.get("seconds")})
    return {"rows": rows, "valid": sum(1 for x in rows if x["valid"]), "of": len(rows),
            "right": sum(1 for x in rows if x["right"]), "right_of": len(TOOL_EXPECT)}


def run_probes(c, image=False, drafted_image=False, quick=False):
    """The probe set against a running server. Returns a dict with every reply in full."""
    out = {"utc": utc()}
    out["text"] = [dict(prompt=p, **c.chat(user(p), max_tokens=200)) for p in TEXT_PROMPTS]
    out["code"] = [dict(prompt=p, **c.chat(user(p), max_tokens=256)) for p in CODE_PROMPTS]
    out["known"] = [dict(prompt=q, expect=want, **c.chat(user(q), max_tokens=400)) for q, want in KNOWN]
    doc1 = "".join("Entry %d: " % i + PARA for i in range(1, 24))
    doc8 = "".join("Entry %d: " % i + PARA for i in range(1, 121))
    out["speed"] = {}
    for name, doc in (("p1k", doc1),) + (() if quick else (("p8k", doc8),)):
        r = c.stream(user("Run like-%s\n\n%s\n\nSummarise the text above in five sentences." % (name, doc)), max_tokens=192)
        r["prompt"] = name; out["speed"][name] = r
    out["tools_required"] = probe_tools(c, "required")
    out["tools_auto"] = probe_tools(c, "auto")
    # two turns: the second must reuse the first one's prompt from the cache
    doc = "".join("Entry %d: " % i + PARA for i in range(1, 48))
    m1 = [{"role": "system", "content": "You are a concise assistant."},
          {"role": "user", "content": doc + "\n\nWrite a five-sentence summary of what the ledger records and why it mattered."}]
    t1 = c.chat(m1, max_tokens=220)
    m2 = m1 + [{"role": "assistant", "content": t1.get("content") or ""},
               {"role": "user", "content": "Now rewrite that summary as six short bullet points, one fact each."}]
    t2 = c.chat(m2, max_tokens=220)
    out["two_turn"] = {"t1": t1, "t2": t2}
    # a seeded sampled request, twice
    sp = "Write four lines about a lighthouse keeper who collects clocks."
    out["sampled"] = [c.chat(user(sp), temperature=1.0, seed=7, max_tokens=120) for _ in range(2)]
    if image:
        img = {}
        if drafted_image:
            img["text_first"] = c.chat(user("Name three rivers in Europe."), max_tokens=60)
        img["image"] = c.chat([image_message()], max_tokens=600)
        img["again"] = c.chat([image_message()], max_tokens=600)
        img["system"] = c.chat([{"role": "system", "content": "You are a careful assistant. Answer in plain English."}, image_message()], max_tokens=600)
        f1 = c.chat([image_message()], max_tokens=600)
        img["followup"] = c.chat([image_message(), {"role": "assistant", "content": f1.get("content") or ""},
                                  {"role": "user", "content": "What colour is the circle? One word."}], max_tokens=200)
        out["image"] = img
    return out


def gate_arm(p, need_image):
    """Per-arm gates from a probe record: list of (name, pass, detail)."""
    g = []
    greedy = p["text"] + p["code"] + (p.get("known") or []) + list(p["speed"].values())
    bad = [i for i, r in enumerate(greedy) if r.get("http") != 200]
    g.append(("requests", not bad, "all %d greedy requests answered" % len(greedy) if not bad else "failed: %s" % [(i, greedy[i].get("http"), (greedy[i].get("error") or "")[:80]) for i in bad]))
    deg = [i for i, r in enumerate(greedy) if r.get("http") == 200 and degenerate(text_of(r))]
    g.append(("coherent", not deg, "no empty or repeating reply" if not deg else "empty or repeating replies at %s" % deg))
    known = p.get("known") or []
    right = [r for r in known if r.get("http") == 200 and r["expect"] in (r.get("content") or "").lower()]
    g.append(("known_answers", len(right) >= len(known) - 1, "%d of %d one-answer questions right%s" % (len(right), len(known),
              "" if len(right) == len(known) else "; wrong: %s" % [(r["prompt"][:40], (r.get("content") or "")[:40]) for r in known if r not in right])))
    tr, ta = p["tools_required"], p["tools_auto"]
    g.append(("tools_required", tr["right"] >= 5, "valid %d/%d correct %d/%d" % (tr["valid"], tr["of"], tr["right"], tr["right_of"])))
    g.append(("tools_auto", ta["right"] >= 5, "valid %d/%d correct %d/%d" % (ta["valid"], ta["of"], ta["right"], ta["right_of"])))
    t1, t2 = p["two_turn"]["t1"], p["two_turn"]["t2"]
    need = int(0.9 * (t1.get("prompt_tokens") or 0))
    ok = t2.get("http") == 200 and (t1.get("prompt_tokens") or 0) > 0 and (t2.get("cached") or 0) >= need and bool(text_of(t2).strip())
    g.append(("cache_turn2", ok, "turn 2 cached %s of %s prompt tokens (turn 1 prompt %s, need >= %d)" % (t2.get("cached"), t2.get("prompt_tokens"), t1.get("prompt_tokens"), need)))
    s = p["sampled"]
    ok = all(x.get("http") == 200 and text_of(x).strip() for x in s)
    same = ok and text_of(s[0]) == text_of(s[1])
    g.append(("sampled", ok, "seeded sampled request answered twice; same text twice: %s" % ("yes" if same else "no")))
    if need_image:
        img = p.get("image") or {}
        parts = {k: (v.get("http") == 200 and (names_shapes(v.get("content") or "") if k != "followup" and k != "text_first" else True)) for k, v in img.items()}
        if "followup" in img:
            parts["followup"] = img["followup"].get("http") == 200 and "red" in (img["followup"].get("content") or "").lower()
        if "again" in img:
            parts["again_cached"] = (img["again"].get("cached") or 0) > 0
        ok = bool(img) and all(parts.values())
        g.append(("image", ok, "red circle + blue square named: %s; first reply %r" % (parts, (img.get("image") or {}).get("content", "")[:90])))
    return g


def speeds(p):
    s = p["speed"]
    code = [r["tok_s"] for r in p["code"] if r.get("tok_s")]
    out = {"p1k_prefill": (s.get("p1k") or {}).get("prefill_tok_s"), "p1k_decode": (s.get("p1k") or {}).get("decode_tok_s"),
           "p1k_tokens": (s.get("p1k") or {}).get("prompt_tokens"),
           "p8k_prefill": (s.get("p8k") or {}).get("prefill_tok_s"), "p8k_decode": (s.get("p8k") or {}).get("decode_tok_s"),
           "p8k_tokens": (s.get("p8k") or {}).get("prompt_tokens"),
           "code_mean": round(sum(code) / len(code), 1) if code else None}
    parts = [x for x in (out["p1k_decode"], out["p8k_decode"], out["code_mean"]) if x]
    out["mean_decode"] = round(sum(parts) / len(parts), 2) if parts else None
    pf = [x for x in (out["p1k_prefill"], out["p8k_prefill"]) if x]
    out["mean_prefill"] = round(sum(pf) / len(pf), 1) if pf else None
    return out


def greedy_digest(p):
    rows = [text_of(r) for r in p["text"] + p["code"] + (p.get("known") or []) + list(p["speed"].values())]
    return rows, hashlib.sha256(json.dumps(rows).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- server

def port_open(port):
    s = socket.socket()
    s.settimeout(1)
    try:
        s.connect(("127.0.0.1", int(port))); return True
    except Exception:
        return False
    finally:
        s.close()


READY_POLL_S = 2.0       # a starting server is asked again after this long
PORT_POLL_S = 1.0        # a stopped server's port is looked at again after this long, for 10 s at most
AFTER_STOP_S = 2.0       # rest between a stopped server and the next one


class Server:
    def __init__(self, cmd, env, log_path, port, poll_s=READY_POLL_S, after_stop_s=AFTER_STOP_S):
        self.cmd, self.log_path, self.port = cmd, log_path, port
        self.poll_s, self.after_stop_s = poll_s, after_stop_s
        e = dict(os.environ)
        e.setdefault("LD_LIBRARY_PATH", "/opt/rocm/lib")
        for kv in env:
            k, v = kv.split("=", 1); e[k] = v
        self.log = open(log_path, "w")
        self.p = subprocess.Popen(cmd, env=e, stdout=self.log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)

    def wait_ready(self, timeout=600):
        c = Client(self.port); t0 = time.time()
        while time.time() - t0 < timeout:
            if self.p.poll() is not None:
                return False
            try:
                c.get("/health", timeout=3)
                r = c.chat(user("Say ok."), max_tokens=8, timeout=120)   # weights resident before anything is measured
                if r.get("http") == 200:
                    return True
            except Exception:
                pass
            time.sleep(self.poll_s)
        return False

    def tail(self, n=25):
        self.log.flush()
        try:
            return open(self.log_path, errors="replace").read().strip().split("\n")[-n:]
        except Exception:
            return []

    def stop(self):
        for _ in range(2):          # these servers can survive one TERM
            if self.p.poll() is None:
                self.p.send_signal(signal.SIGTERM)
                try:
                    self.p.wait(timeout=15)
                except Exception:
                    pass
        if self.p.poll() is None:
            self.p.kill(); self.p.wait()
        self.log.close()
        t0 = time.time()
        while port_open(self.port) and time.time() - t0 < 10:
            time.sleep(min(PORT_POLL_S, self.poll_s))
        time.sleep(self.after_stop_s)


class LoadWatch:
    """Host load while an arm runs: a build or another job beside a speed measurement moves the numbers."""
    def __init__(self):
        self.max = 0.0; self.before = os.getloadavg()[0]; self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True); self._t.start()

    def _run(self):
        while not self._stop.wait(10):
            self.max = max(self.max, os.getloadavg()[0])

    def stop(self):
        self._stop.set(); self.max = max(self.max, os.getloadavg()[0])
        return {"load_before": round(self.before, 2), "load_max": round(self.max, 2), "noisy": self.max > 6.0}


def wait_quiet(limit_s=120):
    """Give a busy host up to limit_s to settle (1-minute load under 4) before an arm starts."""
    t0 = time.time()
    while limit_s > 0 and os.getloadavg()[0] >= 4.0 and time.time() - t0 < limit_s:
        time.sleep(5)
    return round(time.time() - t0, 1)


# ---------------------------------------------------------------- run

def parse_drafter(spec):
    if not spec:
        return None
    parts = spec.split(":")
    kind = parts[0]
    if kind not in ("dspark", "dflash2", "mtp"):
        raise SystemExit("--drafter KIND must be dspark, dflash2 or mtp")
    f = parts[1] if len(parts) > 1 and parts[1] else None
    n = parts[2] if len(parts) > 2 else None
    args = ["--speculative", kind]
    if f:
        args += [{"dspark": "--dspark-model", "dflash2": "--dflash-model", "mtp": "--mtp-model"}[kind], f]
    if n:
        args += ["-d", n]
    return {"kind": kind, "file": f, "tokens": n, "args": args}


def facts_of(binary, model):
    r = subprocess.run([binary, "recipe", model], capture_output=True, text=True)
    if r.returncode != 0:
        return None, (r.stderr or r.stdout).strip()[-600:]
    try:
        return json.loads(r.stdout.strip().split("\n")[-1]), ""
    except Exception as e:
        return None, "cannot parse `recipe` output: %s" % e


def arm_command(a, name, recipe, with_drafter):
    cmd = [a.bin, "serve", "-i", "127.0.0.1", "-p", str(a.port), "-j", "1", "llm", "-m", a.model]
    if a.mmproj:
        cmd += ["--mmproj", a.mmproj]
    # Every arm reads its prompts itself: nothing saved by the arm before.
    cmd += ["--context", str(a.context), "--served-model-name", "m", "--recipe", recipe, "--cache-disk", "off"]
    cmd += list(a.arg or [])
    if with_drafter:
        cmd += a.drafter_spec["args"]
    return cmd


def run(a):
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    for f in (a.bin, a.model) + ((a.mmproj,) if a.mmproj else ()):
        if not os.path.isfile(f):
            say("REFUSED: no such file %s" % f); return 3
    facts, err = facts_of(a.bin, a.model)
    if facts is None:
        say("REFUSED: `%s recipe` failed: %s" % (os.path.basename(a.bin), err)); return 3
    if a.drafter in (None, "auto"):
        a.drafter = "mtp" if facts.get("has_mtp_tensors") else None
        if a.drafter:
            say("drafter: the file carries MTP tensors, so the draft arm uses --speculative mtp (--drafter none turns it off)")
    elif a.drafter == "none":
        a.drafter = None
    a.drafter_spec = parse_drafter(a.drafter)
    facts["binary"] = a.bin
    facts["binary_sha256"] = hashlib.sha256(open(a.bin, "rb").read()).hexdigest()
    facts["binary_version"] = subprocess.run([a.bin, "--version"], capture_output=True, text=True).stdout.strip()
    facts["model_path"] = a.model; facts["model_bytes"] = os.path.getsize(a.model)
    json.dump(facts, open(os.path.join(a.out, "facts.json"), "w"), indent=1)
    if not facts.get("family_known"):
        say("REFUSED: architecture %r is not a family this build serves" % facts.get("architecture"))
        json.dump({"refused": "unknown architecture %r" % facts.get("architecture"), "utc": utc()}, open(os.path.join(a.out, "gate.json"), "w"), indent=1)
        return 3
    proven_path = a.proven or os.path.join(os.path.dirname(os.path.abspath(__file__)), "proven-types.json")
    proven = json.load(open(proven_path)) if os.path.isfile(proven_path) else {"schema": "superroc-proven-types/1", "families": {}}
    known_types = set((proven["families"].get(facts["architecture"]) or {}).get("types", []))
    facts["unproven_types"] = sorted(set(facts.get("tensor_types", {})) - known_types)
    json.dump(facts, open(os.path.join(a.out, "facts.json"), "w"), indent=1)
    if facts["unproven_types"]:
        say("note: storage types not served in this family before: %s (the gates below decide)" % ", ".join(facts["unproven_types"]))
    say("facts: %s, %d tensors, types %s, exact switches %d, tuned %d" % (facts["architecture"], facts.get("tensors", 0),
        ",".join(sorted(facts.get("tensor_types", {}))), len(facts.get("exact", {})), len(facts.get("tuned", {}))))
    facts["exact_unchecked"] = bool(facts.get("exact")) and facts.get("default_applies_exact") is False
    json.dump(facts, open(os.path.join(a.out, "facts.json"), "w"), indent=1)
    if facts["exact_unchecked"]:
        say("note: `serve -m FILE` alone holds this family's exact switches back for this file (its storage layout %s is not one they were "
            "checked with); the family arm applies them with --recipe family and the exact check below decides" % facts.get("layout_id"))
    want = [x for x in (a.arms.split(",") if a.arms else ["off", "family", "tuned", "draft"]) if x]
    arms = []
    for name in want:
        if name == "off" and not facts.get("exact"):
            say("arm off: skipped (this family has no exact switches, so the family arm already is the engine with none)")
            continue
        if name == "tuned" and not facts.get("tuned"):
            continue
        if name == "draft" and not a.drafter_spec:
            continue
        arms.append(name)
    costs = []
    for name in arms:
        path = os.path.join(a.out, "arm-%s.json" % name)
        if os.path.isfile(path) and not a.redo:
            if "probes" in json.load(open(path)):
                say("arm %s: kept (already in %s)" % (name, a.out)); continue
            say("arm %s: its server did not come up last time; trying again" % name)
        need = (max(costs) if costs else a.arm_estimate_s) + 30
        if a.budget_s and time.time() - t0 + need > a.budget_s:
            say("OUT OF BUDGET before arm %s (%d s used, next needs ~%d s): run the same command again to resume" % (name, time.time() - t0, need))
            return 5
        recipe = {"off": "off", "family": "family", "tuned": "tuned"}.get(name)
        based_on = None
        if name == "draft":
            done = {n: json.load(open(os.path.join(a.out, "arm-%s.json" % n))) for n in ("family", "tuned") if os.path.isfile(os.path.join(a.out, "arm-%s.json" % n))}
            best = max(done, key=lambda n: (done[n]["speeds"].get("mean_decode") or 0) if all(x[1] for x in done[n]["gates"]) else -1) if done else "family"
            recipe = based_on = best
        cmd = arm_command(a, name, recipe, name == "draft")
        waited = wait_quiet(a.settle_s)
        ta = time.time(); watch = LoadWatch()
        say("arm %s%s: %s" % (name, " (waited %.0f s for the host to settle)" % waited if waited > 1 else "", " ".join(shlex.quote(x) for x in (list(a.env or []) + cmd))))
        srv = Server(cmd, a.env or [], os.path.join(a.out, "server-%s.log" % name), a.port, a.poll_s, a.after_stop_s)
        rec = {"arm": name, "recipe": recipe, "based_on": based_on, "command": cmd, "env": list(a.env or []), "utc": utc(),
               "binary_sha256": facts["binary_sha256"]}
        try:
            if not srv.wait_ready():
                rec["refused"] = srv.tail()
                say("REFUSED: the server did not come up for arm %s. Last lines:\n  %s" % (name, "\n  ".join(rec["refused"][-12:])))
                json.dump(rec, open(path, "w"), indent=1)
                if name in ("tuned", "draft"):
                    continue                      # the default setup is still a valid proposal; the report names this arm
                return 3
            c = Client(a.port)
            try:
                rec["props_recipe"] = json.loads(c.get("/props")).get("recipe")
            except Exception:
                rec["props_recipe"] = None
            rec["probes"] = run_probes(c, image=bool(a.mmproj), drafted_image=(name == "draft"))
            rec["server_exit_during_probes"] = srv.p.poll()      # None = still serving after the last probe
        finally:
            srv.stop()
            rec["load"] = watch.stop()
        log_lines = open(os.path.join(a.out, "server-%s.log" % name), errors="replace").read().split("\n")
        rec["recipe_lines"] = [l for l in log_lines if l.startswith("[recipe]")]
        # What the engine itself said went wrong (a kernel that has no reader for a weight type says so here, not at load).
        rec["server_errors"] = [l[:300] for l in log_lines if re.search(r"unsupported|not supported|refus|\[ERROR\]|runtime_error|what\(\)", l, re.I)][:30]
        rec["gates"] = gate_arm(rec["probes"], bool(a.mmproj))
        died = rec.get("server_exit_during_probes")
        rec["gates"].insert(0, ("alive", died is None, "the server answered to the end" if died is None else
                                "the server exited (code %s) during the probes; engine said: %s" % (died, " | ".join(rec["server_errors"][-4:]) or "nothing matching")))
        rec["speeds"] = speeds(rec["probes"])
        rec["greedy"], rec["greedy_sha"] = greedy_digest(rec["probes"])
        rec["seconds"] = round(time.time() - ta, 1); costs.append(rec["seconds"])
        json.dump(rec, open(path, "w"), indent=1)
        say("arm %s: %.0f s, gates %s, greedy sha %s, speeds %s" % (name, rec["seconds"], " ".join("%s=%s" % (n, "ok" if ok else "FAIL") for n, ok, _ in rec["gates"]), rec["greedy_sha"], rec["speeds"]))
    if run_ppl(a, facts, t0) == 5:
        return 5
    return report(a)


# ---------------------------------------------------------------- perplexity (optional)

# The repository's perplexity tools, one per family (not in the default build: `cmake --build BUILD --target NAME`).
# Per leg, the arguments after MODEL CORPUS given (context, chunks): "prompt" scores the batched prompt pass, "decode" feeds
# the text token by token, "dual" (qwen35_ppl) does the decode pass and re-scores 32 positions through the prompt pass. A setup
# that only changes the prompt pass (every tuned switch of qwen35moe) shows in "prompt", which scores half of every window;
# the 32 positions of "dual" are too few for a small limit.
# A key ending in * matches every architecture that starts with it.
PPL_TOOLS = {
    "flint": ("flint_ppl", {"prompt": lambda c, n: [c, n, "prefill"], "decode": lambda c, n: [c, n]}),
    "inkling2_loop": ("inkling2_ppl", {"prompt": lambda c, n: [c, n, "prompt"], "decode": lambda c, n: [c, n]}),   # prompt leg: context <= 2048
    "bailingmoe3": ("ling3_ppl", {"prompt": lambda c, n: [n, c], "decode": lambda c, n: [n, c, "--step", n]}),
    "raon1": ("raon1_ppl", {"prompt": lambda c, n: [c, n, "--batched"], "decode": lambda c, n: [c, n]}),
    "qwen35moe": ("qwen35_ppl", {"prompt": lambda c, n: [c, "prompt", n], "dual": lambda c, n: [c, "dual", n, "32"]}),
    "qwen*": ("qwen35_ppl", {"dual": lambda c, n: [c, "dual", n, "32"]}),
    "qwen4exp": ("qfn_ppl", {"tool": lambda c, n: [c, n]}),
    "muse-glimmer": ("glimmer_ppl", {"tool": lambda c, n: [c, n]}),
    "lfm2": ("lfm2_ppl", {"tool": lambda c, n: [c, n]}),
    "lfm2moe": ("lfm2_ppl", {"tool": lambda c, n: [c, n]}),
}


def ppl_tool_for(a, facts):
    """(path or None, legs, why not) for this file's family."""
    arch = facts["architecture"]
    entry = PPL_TOOLS.get(arch) or next((v for k, v in PPL_TOOLS.items() if k.endswith("*") and arch.startswith(k[:-1])), None)
    legs = entry[1] if entry else {"tool": lambda c, n: [c, n]}
    if a.ppl_tool:
        return (a.ppl_tool if os.path.isfile(a.ppl_tool) else None), legs, "no such file %s" % a.ppl_tool
    if not entry:
        return None, legs, "no perplexity tool is listed for family %s (name one with --ppl-tool)" % arch
    for d in ([a.ppl_dir] if a.ppl_dir else []) + [os.path.dirname(os.path.abspath(a.bin))]:
        p = os.path.join(d, entry[0])
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p, legs, ""
    return None, legs, "%s is not beside %s nor in --ppl-dir (build it: cmake --build BUILD --target %s)" % (entry[0], a.bin, entry[0])


def parse_ppl(text):
    """{name: value as printed} from a perplexity tool's output."""
    dual = re.findall(r"^DUAL .*$", text, re.M)
    if dual:
        out = {}
        for key, name in (("ppl_decode_full", "decode"), ("ppl_prefill", "prompt32"), ("ppl_decode_paired", "decode32")):
            m = re.search(r"\b%s=([0-9][0-9.eE+-]*)" % key, dual[-1])
            if m:
                out[name] = m.group(1)
        return out
    m = re.findall(r"^PPL ([0-9][0-9.eE+-]*)", text, re.M) or re.findall(r"Final estimate: PPL = ([0-9][0-9.]*)", text)
    return {"ppl": m[-1]} if m else {}


def parse_running(text):
    """The running perplexity a tool prints after every window ("[3]25.6350,"), in order; [] when it prints none."""
    return [float(v) for v in re.findall(r"\[\d+\]([0-9][0-9.]*),", text)]


def paired_windows(base, arm):
    """An arm's windows against the base's, from both running lists: (windows, windows where the arm is worse, mean difference
    of the window losses in nats, its standard error or None for one window). None when the lists do not pair up.
    Every window scores the same number of tokens, so window k's mean loss is k*ln(run[k]) - (k-1)*ln(run[k-1])."""
    if not base or not arm or len(base) != len(arm) or min(base + arm) <= 0:
        return None
    def losses(run):
        return [(k + 1) * math.log(run[k]) - k * math.log(run[k - 1]) if k else math.log(run[0]) for k in range(len(run))]
    d = [x - y for x, y in zip(losses(arm), losses(base))]
    n = len(d)
    mean = sum(d) / n
    se = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1) / n) if n > 1 else None
    return n, sum(1 for x in d if x > 0), mean, se


def run_ppl(a, facts, t0):
    """With --ppl-corpus: the family's perplexity tool for the off, family and tuned switch sets. 0, or 5 = out of budget."""
    if not getattr(a, "ppl_corpus", None):
        return 0
    skip = os.path.join(a.out, "ppl-skipped.json")
    tool, legs, why = (None, {}, "no such file %s" % a.ppl_corpus) if not os.path.isfile(a.ppl_corpus) else ppl_tool_for(a, facts)
    if not tool:
        say("perplexity: skipped, %s" % why)
        json.dump({"skipped": why, "utc": utc()}, open(skip, "w"), indent=1)
        return 0
    if os.path.isfile(skip):
        os.remove(skip)
    names = [l for l in (a.ppl_legs.split(",") if a.ppl_legs else list(legs)) if l in legs]
    corpus = {"file": os.path.basename(a.ppl_corpus), "sha256": hashlib.sha256(open(a.ppl_corpus, "rb").read()).hexdigest()}
    exact = dict(facts.get("exact") or {})
    sets = ([("off", {})] if exact else []) + [("family", exact)] + ([("tuned", dict(exact, **facts["tuned"]))] if facts.get("tuned") else [])
    only = a.arms.split(",") if a.arms else None
    for name, switches in sets:
        if only and name not in only:
            continue
        path = os.path.join(a.out, "ppl-%s.json" % name)
        rec = json.load(open(path)) if os.path.isfile(path) and not a.redo else {}
        if rec.get("corpus") != corpus:
            rec = {"setup": name, "switches": switches, "tool": os.path.basename(tool), "corpus": corpus, "legs": {}}
        rec["limit"] = a.ppl_limit
        for leg in names:
            old = rec["legs"].get(leg) or {}
            if old.get("values") and old.get("ctx") == a.ppl_ctx and old.get("chunks") == a.ppl_chunks:
                continue          # a leg is kept per (context, chunks): two calls can give the legs different sizes
            if a.budget_s and time.time() - t0 + min(a.ppl_timeout_s, 120) > a.budget_s:
                say("OUT OF BUDGET before perplexity %s/%s (%d s used): run the same command again to resume" % (name, leg, time.time() - t0))
                return 5
            argv = [tool, a.model, a.ppl_corpus] + legs[leg](str(a.ppl_ctx), str(a.ppl_chunks))
            env = dict(os.environ)
            for kv in a.env or []:
                k, _, v = kv.partition("="); env[k] = v
            env.update(switches)
            ta = time.time()
            log = os.path.join(a.out, "ppl-%s-%s.log" % (name, leg))
            with open(log, "w") as fh:
                p = subprocess.Popen(argv, env=env, stdout=fh, stderr=subprocess.STDOUT)
                try:
                    rc = p.wait(timeout=a.ppl_timeout_s)
                except subprocess.TimeoutExpired:
                    p.terminate()
                    try:
                        p.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        p.kill(); p.wait()
                    rc = "timeout after %d s" % a.ppl_timeout_s
            out = open(log, errors="replace").read()
            rec["legs"][leg] = {"argv": argv, "ctx": a.ppl_ctx, "chunks": a.ppl_chunks, "rc": rc, "seconds": round(time.time() - ta, 1), "values": parse_ppl(out) if rc == 0 else {},
                                "running": parse_running(out) if rc == 0 else [], "tail": [l[:240] for l in out.strip().split("\n")[-4:]]}
            rec["utc"] = utc()
            json.dump(rec, open(path, "w"), indent=1)
            say("perplexity %s/%s: %s in %.0f s%s" % (name, leg, rec["legs"][leg]["values"] or "NO VALUE (rc %s)" % rc, rec["legs"][leg]["seconds"],
                                                   "" if rec["legs"][leg]["values"] else "; last lines: " + " | ".join(rec["legs"][leg]["tail"])))
    return 0


def ppl_checks(ppl):
    """Cross checks from the perplexity records {setup: record}: ([(name, pass, text)], tuned_ok or None)."""
    def vals(n):
        return {(leg, k, r.get("ctx"), r.get("chunks")): v for leg, r in ppl[n]["legs"].items() for k, v in (r.get("values") or {}).items()}
    out, tuned_ok = [], None
    if "off" in ppl and "family" in ppl:
        x, y = vals("off"), vals("family")
        both = sorted(set(x) & set(y))
        if both:
            diff = ["%s %s: %s vs %s" % (q[0], q[1], x[q], y[q]) for q in both if x[q] != y[q]]
            out.append(("ppl_exact_family_vs_off", not diff, "the exact switches print the same perplexity as no switches (%s)" % ", ".join("%s %s %s" % (q[0], q[1], y[q]) for q in both)
                        if not diff else "the exact tier changes the perplexity, so it is NOT exact on this file: " + "; ".join(diff)))
    if "family" in ppl and "tuned" in ppl:
        x, y = vals("family"), vals("tuned")
        both = sorted(set(x) & set(y))
        if both:
            limit = ppl["tuned"].get("limit", 1.02)
            ratios = [(q, float(y[q]) / float(x[q])) for q in both]
            tuned_ok = all(r <= limit for _, r in ratios)
            # The verdict is the ratio. Beside it: how the windows pair up, because a setup that only changes rounding can move
            # one window by a few percent in either direction on some files, and one or two windows cannot tell that from a loss.
            notes = []
            for leg in sorted({q[0] for q in both}):
                pw = paired_windows((ppl["family"]["legs"].get(leg) or {}).get("running"), (ppl["tuned"]["legs"].get(leg) or {}).get("running"))
                if not pw:
                    continue
                n, worse, mean, se = pw
                if n == 1:
                    notes.append("%s: one window, which cannot tell a loss from window-to-window scatter (score more: --ppl-chunks)" % leg)
                else:
                    notes.append("%s: tuned is worse in %d of %d windows, mean window loss difference %+.4f +/- %.4f nats%s" % (
                        leg, worse, n, mean, se, "" if abs(mean) > 2 * se else ", inside the window scatter"))
            out.append(("ppl_tuned_vs_family", tuned_ok, "tuned / exact perplexity %s (limit %.3g)%s" % (
                ", ".join("%s %s x%.4f (%s vs %s)" % (q[0], q[1], r, y[q], x[q]) for q, r in ratios), limit, "".join("; " + t for t in notes))))
    return out, tuned_ok


def pick_arm(arms, exact_ok, tuned_quality=None):
    """The setup to propose: the default (family) unless tuned or the drafter is clearly faster. Returns (name or None, why).

    tuned_quality: None = the tuned switches' perplexity was not measured (the pick then carries a note), True = measured and
    inside the limit, False = outside it (tuned, and a drafter arm built on tuned, are then not proposed).

    arms: {name: {"gates": [[name, pass, detail], ...], "speeds": {"mean_decode": x, "mean_prefill": y}, "based_on"/"recipe": ...}}.
    A faster arm replaces the pick when its mean decode is 2 % up, or when its prompt speed is 5 % up at a decode within 1 %.
    """
    def passes(n):
        return all(g[1] for g in arms[n]["gates"])

    def sp(n, k):
        return arms[n]["speeds"].get(k) or 0

    cands = [n for n in ("family", "tuned", "draft") if n in arms and passes(n)]
    if "family" in cands and exact_ok:
        pick = "family"
        why = ("the built-in exact switches (default): same replies as no switches, mean decode %s vs %s tok/s" % (sp("family", "mean_decode"), sp("off", "mean_decode"))
               if "off" in arms else "the default setup (this family has no exact switches)")
        for n in ("tuned", "draft"):
            if n not in cands:
                continue
            on_tuned = n == "tuned" or (arms[n].get("based_on") or arms[n].get("recipe")) == "tuned"
            if on_tuned and tuned_quality is False:
                continue
            dec = sp(n, "mean_decode") / sp(pick, "mean_decode") if sp(pick, "mean_decode") else 0
            pf = sp(n, "mean_prefill") / sp(pick, "mean_prefill") if sp(pick, "mean_prefill") else 0
            if dec >= 1.02 or (dec >= 0.99 and pf >= 1.05):
                why = "%s is faster than %s (decode x%.3f, prompt x%.3f) and passes every gate" % (n, pick, dec, pf)
                if on_tuned and tuned_quality is None:
                    why += "; its replies differ from the default's, so check its perplexity before serving it (the exact default is the family arm)"
                elif on_tuned:
                    why += "; the tuned switches' perplexity is inside the limit"
                pick = n
        return pick, why
    if "off" in arms and passes("off"):
        return "off", "the family arm is missing, fails a gate or is not exact on this file"
    return None, "no arm passes its gates"


def report(a):
    facts = json.load(open(os.path.join(a.out, "facts.json")))
    arms, not_up = {}, {}
    for name in ("off", "family", "tuned", "draft"):
        p = os.path.join(a.out, "arm-%s.json" % name)
        if os.path.isfile(p):
            arms[name] = json.load(open(p))
            if "probes" in arms[name]:
                arms[name]["speeds"] = speeds(arms[name]["probes"])
            else:
                not_up[name] = arms.pop(name).get("refused") or []       # an arm whose server never came up
    if not arms:
        say("no arm in %s" % a.out); return 2
    cross = []
    def same(x, y):
        gx, gy = arms[x]["greedy"], arms[y]["greedy"]
        diff = [i for i, (p, q) in enumerate(zip(gx, gy)) if p != q]
        return len(gx) == len(gy) and not diff, diff
    if "off" in arms and "family" in arms:
        ok, diff = same("off", "family")
        cross.append(("exact_family_vs_off", ok, "the family's exact switches leave all %d greedy replies byte-identical" % len(arms["off"]["greedy"]) if ok else "replies differ at %s: the exact tier is NOT exact on this file" % diff))
    if "tuned" in arms and "family" in arms:
        ok, diff = same("family", "tuned")
        cross.append(("tuned_vs_family", None, "identical" if ok else "%d of %d greedy replies differ (the tuned switches move logits inside the family's quality gate): %s" % (len(diff), len(arms["family"]["greedy"]), diff)))
    if "draft" in arms:
        base = arms["draft"].get("based_on") or arms["draft"].get("recipe") or "family"
        if base in arms:
            ok, diff = same(base, "draft")
            cross.append(("draft_vs_%s" % base, None, "identical: drafting changes no greedy reply" if ok else "%d of %d greedy replies differ from the same setup without the drafter: %s" % (len(diff), len(arms[base]["greedy"]), diff)))
    ppl = {n: json.load(open(os.path.join(a.out, "ppl-%s.json" % n))) for n in ("off", "family", "tuned") if os.path.isfile(os.path.join(a.out, "ppl-%s.json" % n))}
    more, tuned_quality = ppl_checks(ppl)
    cross += more
    pick, why = pick_arm(arms, all(c[1] is not False for c in cross if "exact" in c[0]), tuned_quality)
    failed = [(n, g) for n in arms for g in arms[n]["gates"] if not g[1]] + [("cross", c) for c in cross if c[1] is False]
    failed += [(n, ("alive", False, "the server did not come up: " + " | ".join(l[-3:]))) for n, l in not_up.items()]
    # numbers.txt: one fact per line, quoted by the registry proposal
    lines = ["like-onboarding %s slug=%s box=%s utc=%s" % (VERSION, a.slug, a.box, utc()),
             "binary %s sha256 %s" % (facts.get("binary_version"), facts.get("binary_sha256")),
             "model %s architecture %s tensors %s types %s" % (facts["model"], facts["architecture"], facts.get("tensors"),
                 " ".join("%s:%d" % (k, v["tensors"]) for k, v in sorted(facts.get("tensor_types", {}).items())))]
    for n, r in arms.items():
        s = r["speeds"]
        lines.append("arm %s recipe %s p1k %s tok prefill %s decode %s p8k %s tok prefill %s decode %s code_mean %s mean_decode %s" % (
            n, r["recipe"], s.get("p1k_tokens"), s.get("p1k_prefill"), s.get("p1k_decode"), s.get("p8k_tokens"), s.get("p8k_prefill"), s.get("p8k_decode"), s.get("code_mean"), s.get("mean_decode")))
        tr, ta = r["probes"]["tools_required"], r["probes"]["tools_auto"]
        lines.append("arm %s tools required %d/%d auto %d/%d greedy_sha %s" % (n, tr["right"], tr["right_of"], ta["right"], ta["right_of"], r["greedy_sha"]))
        if (r.get("binary_sha256") and r["binary_sha256"] != facts.get("binary_sha256")) or (not r.get("binary_sha256") and r["command"][0] != facts.get("binary")):
            lines.append("arm %s ran with another binary than the one named above: %s sha256 %s" % (n, r["command"][0], r.get("binary_sha256") or "not recorded"))
        if r.get("load"):
            lines.append("arm %s host load before %s max %s%s" % (n, r["load"]["load_before"], r["load"]["load_max"], " NOISY" if r["load"]["noisy"] else ""))
        for g in r["gates"]:
            lines.append("arm %s gate %s %s: %s" % (n, g[0], "PASS" if g[1] else "FAIL", g[2]))
    for n, r in ppl.items():
        for leg, l in r["legs"].items():
            for k, v in (l.get("values") or {}).items():
                lines.append("ppl %s %s %s %s ctx %s chunks %s tool %s corpus %s sha256 %s" % (n, leg, k, v, l.get("ctx"), l.get("chunks"), r["tool"], r["corpus"]["file"], r["corpus"]["sha256"][:12]))
    for n, l in not_up.items():
        lines.append("arm %s NOT UP: %s" % (n, " | ".join(l[-3:])))
    for c in cross:
        lines.append("cross %s %s: %s" % (c[0], "PASS" if c[1] else ("FAIL" if c[1] is False else "INFO"), c[2]))
    lines.append("pick %s: %s" % (pick, why))
    open(os.path.join(a.out, "numbers.txt"), "w").write("\n".join(lines) + "\n")
    gate = {"version": VERSION, "utc": utc(), "slug": a.slug, "box": a.box, "facts": facts, "pick": pick, "why": why,
            "cross": cross, "ppl": ppl, "arms": {n: {"recipe": r["recipe"], "gates": r["gates"], "speeds": r["speeds"], "greedy_sha": r["greedy_sha"],
                                         "recipe_lines": r.get("recipe_lines"), "command": r["command"], "env": r["env"]} for n, r in arms.items()},
            "failed": [[n, list(g)] for n, g in failed]}
    json.dump(gate, open(os.path.join(a.out, "gate.json"), "w"), indent=1)
    md = ["# Like-model onboarding: %s on %s" % (a.slug, a.box), "", "%s, `%s`, %s tensors (%s)." % (facts["architecture"], facts["model"], facts.get("tensors"),
          ", ".join("%s x%d" % (k, v["tensors"]) for k, v in sorted(facts.get("tensor_types", {}).items()))), "",
          "| Arm | Recipe | Prompt 1K tok/s | Decode 1K | Prompt 8K tok/s | Decode 8K | Code mean | Tools req / auto | Gates |", "|---|---|---:|---:|---:|---:|---:|---|---|"]
    for n, r in arms.items():
        s = r["speeds"]; tr, ta = r["probes"]["tools_required"], r["probes"]["tools_auto"]
        bad = [g[0] for g in r["gates"] if not g[1]]
        if (r.get("load") or {}).get("noisy"):
            n = n + " (busy host, load %s: speeds not comparable)" % r["load"]["load_max"]
        md.append("| %s | %s | %s | %s | %s | %s | %s | %d/%d / %d/%d | %s |" % (n, r["recipe"], s.get("p1k_prefill"), s.get("p1k_decode"), s.get("p8k_prefill"), s.get("p8k_decode"), s.get("code_mean"),
                  tr["right"], tr["right_of"], ta["right"], ta["right_of"], "all pass" if not bad else "FAIL: " + ", ".join(bad)))
    for n, r in arms.items():
        if r.get("server_errors") and any(not g[1] for g in r["gates"]):
            md += ["", "Engine messages in arm %s (server log):" % n] + ["- `%s`" % l for l in r["server_errors"][:12]]
    for n, l in not_up.items():
        md += ["", "Arm %s: the server did not come up. Its last lines:" % n] + ["- `%s`" % x[:300] for x in l[-8:]]
    if ppl:
        any_r = next(iter(ppl.values()))
        cols = sorted({(leg, k, l.get("ctx"), l.get("chunks")) for r in ppl.values() for leg, l in r["legs"].items() for k in (l.get("values") or {})})
        md += ["", "Perplexity, `%s` (sha256 %s), `%s`; columns are leg, value, context x chunks:" % (any_r["corpus"]["file"], any_r["corpus"]["sha256"][:12], any_r["tool"]), "",
               "| Switches | " + " | ".join("%s %s, %s x %s" % c for c in cols) + " |", "|---|" + "---:|" * len(cols)]
        for n, r in ppl.items():
            md.append("| %s | " % n + " | ".join(str((r["legs"][leg].get("values") or {}).get(k, "")) if leg in r["legs"] and (r["legs"][leg].get("ctx"), r["legs"][leg].get("chunks")) == (c, ch) else "" for leg, k, c, ch in cols) + " |")
    elif os.path.isfile(os.path.join(a.out, "ppl-skipped.json")):
        md += ["", "Perplexity: not measured (%s)." % json.load(open(os.path.join(a.out, "ppl-skipped.json")))["skipped"]]
    md += ["", "Cross-arm checks:"] + ["- %s: %s — %s" % (c[0], "PASS" if c[1] else ("FAIL" if c[1] is False else "info"), c[2]) for c in cross]
    if facts.get("exact_unchecked"):
        exact_pass = [c for c in cross if "exact" in c[0]]
        if exact_pass and all(c[1] for c in exact_pass):
            md += ["", "This file's storage layout `%s` was not on the family's checked list, so `serve -m FILE` alone leaves the exact switches off for it. "
                   "This run is that check and it passed: add the row `{family, 0x%sULL, \"%s\"}` to `kCheckedLayouts` in `src/cli/serve/recipe.cpp` and the default applies them. "
                   "The proposed entry asks for them with `--recipe family` either way." % (facts.get("layout_id"), facts.get("layout_id"), facts["model"])]
            lines_extra = "checked-layout candidate %s %s %s" % (facts["architecture"], facts.get("layout_id"), facts["model"])
            open(os.path.join(a.out, "numbers.txt"), "a").write(lines_extra + "\n")
        else:
            md += ["", "This file's storage layout `%s` is not on the family's checked list and this run did not show the exact switches to be exact on it." % facts.get("layout_id")]
    md += ["", "Pick: **%s** (%s)." % (pick, why), "", "Nothing was applied. Proposal files for review are in `proposed/`."]
    if pick is not None:
        emit = set((a.emit or "entry,card").split(","))
        steps = ["Add `proposed/llama-swap-entry.yaml` to the box's llama-swap configuration (and its name to the group the box's models are in); "
                 "replace the binary path with the installed `superroc` if this run used a build tree."]
        if "gateway" in emit:
            steps.append("Create the gateway route with the body in `proposed/gateway-route.json` and send one completion through the gateway.")
        if "registry" in emit:
            steps.append("Copy this run folder to where the registry keeps the box's runs, then add `proposed/registry-%s.json` as the model's record." % a.slug)
        steps.append("Fill the card draft's base model, license and quality rows before publishing it.")
        md += ["", "To serve the pick:", ""] + ["%d. %s" % (i + 1, t) for i, t in enumerate(steps)]
    open(os.path.join(a.out, "REPORT.md"), "w").write("\n".join(md) + "\n")
    if pick is None:
        say("GATE FAILED: no arm passes; see REPORT.md"); return 4
    propose(a, facts, arms, pick, ppl)
    say("pick %s; wrote REPORT.md, gate.json, numbers.txt and proposed/ in %s" % (pick, a.out))
    return 4 if failed else 0


def propose(a, facts, arms, pick, ppl=None):
    d = os.path.join(a.out, "proposed"); os.makedirs(d, exist_ok=True)
    r = arms[pick]; seat = a.entry_name or "%s-superroc" % a.slug
    cmd = [x if x != "m" else seat for x in r["command"]]
    i = cmd.index("-p"); cmd[i + 1] = "${PORT}"
    # llama-swap runs the command without a shell, so variables go through `env`.
    line = " ".join((["env"] + list(r["env"]) if r["env"] else []) + [shlex.quote(x) if x != "${PORT}" else x for x in cmd])
    s = r["speeds"]
    yaml = ["  %s:" % seat,
            "    # Proposed by onboard_like.py %s on %s (%s). Gates: see %s/REPORT.md. NOT applied." % (VERSION, a.box, utc(), a.out),
            "    # %s, recipe %s: prompt %s tok/s at %s tokens, decode %s tok/s, code mean %s tok/s." % (facts["architecture"], r["recipe"], s.get("p1k_prefill"), s.get("p1k_tokens"), s.get("p1k_decode"), s.get("code_mean")),
            "    cmd: |", "      %s" % line, "    proxy: http://127.0.0.1:${PORT}", "    ttl: 900", "",
            "# Also add `%s` to the llama-swap group this box uses for its models." % seat]
    open(os.path.join(d, "llama-swap-entry.yaml"), "w").write("\n".join(yaml) + "\n")
    emit = set((a.emit or "entry,card").split(","))
    if not any(not g[1] for n in arms for g in arms[n]["gates"]):
        # Every arm passed: this file's storage types are now served in the family.
        proven_path = getattr(a, "proven", None) or os.path.join(os.path.dirname(os.path.abspath(__file__)), "proven-types.json")
        proven = json.load(open(proven_path)) if os.path.isfile(proven_path) else {"schema": "superroc-proven-types/1", "families": {}}
        fam = proven["families"].setdefault(facts["architecture"], {"types": []})
        fam["types"] = sorted(set(fam["types"]) | set(facts.get("tensor_types", {})))
        json.dump(proven, open(os.path.join(d, "proven-types.json"), "w"), indent=1)
    if "gateway" in emit:
        api = a.box_api or "BOX-HOST:PORT"
        route = {"model_name": "%s@%s" % (seat, a.box), "litellm_params": {"model": "hosted_vllm/%s" % seat, "api_base": "http://%s/v1" % api},
                 "model_info": {"description": "%s on Super Roc (%s), proposed by onboard_like.py; not created yet" % (a.title or a.slug, a.box)}}
        json.dump(route, open(os.path.join(d, "gateway-route.json"), "w"), indent=1)
    run_dir = os.path.basename(os.path.normpath(a.out))
    src = "%s/%s/numbers.txt" % ((a.registry_runs or "runs/{box}/runs").format(box=a.box), run_dir)
    lines = open(os.path.join(a.out, "numbers.txt")).read().split("\n")
    arm_line = next(l for l in lines if l.startswith("arm %s recipe" % pick))
    tool_line = next(l for l in lines if l.startswith("arm %s tools" % pick))
    tr, ta = r["probes"]["tools_required"], r["probes"]["tools_auto"]
    values = {k: v for k, v in (("p1k_prefill", s.get("p1k_prefill")), ("p1k_decode", s.get("p1k_decode")), ("p8k_prefill", s.get("p8k_prefill")),
                                ("p8k_decode", s.get("p8k_decode")), ("code_mean", s.get("code_mean"))) if v is not None}
    files = [{"role": "model", "name": facts["model"], "hf_repo": a.hf_repo, "published": "public" if a.hf_repo else "no", "note": ""}]
    if a.mmproj:
        files.append({"role": "mmproj", "name": os.path.basename(a.mmproj), "hf_repo": a.hf_repo, "published": "public" if a.hf_repo else "no", "note": ""})
    if a.drafter_spec and a.drafter_spec["file"] and pick == "draft":
        files.append({"role": "drafter", "name": os.path.basename(a.drafter_spec["file"]), "hf_repo": a.hf_repo, "published": "public" if a.hf_repo else "no", "note": ""})
    reg = {"slug": a.slug, "title": a.title or a.slug, "status": "building",
           "summary": "%s (%s) on Super Roc: onboarded with the family's built-in recipe (%s); proposal, not wired." % (a.title or a.slug, facts["architecture"], r["recipe"]),
           "family": facts["architecture"], "base_model": {"repo": a.base_repo, "license": a.license}, "routes": [],
           "files": files, "recipe": "The file as it is; engine switches from the built-in %s recipe (%s)." % (facts["architecture"], r["recipe"]),
           "facts": [{"label": "Greedy replies with the built-in exact switches vs none", "value": "identical",
                      "source": src, "quote": next((l for l in lines if l.startswith("cross exact_family_vs_off")), None)}],
           "measurements": [{"label": "Like-model onboarding, arm %s" % pick, "route": None, "box": a.box, "date": utc()[:10],
                             "build": (facts.get("binary_sha256") or "")[:8], "source": src, "quote": arm_line, "values": values},
                            {"label": "Tool calls, arm %s" % pick, "route": None, "box": a.box, "date": utc()[:10], "build": (facts.get("binary_sha256") or "")[:8],
                             "source": src, "quote": tool_line,
                             "values": {"tools_required": "%d/%d" % (tr["right"], tr["right_of"]), "tools_auto": "%d/%d" % (ta["right"], ta["right_of"])}}],
           "history": [{"date": utc()[:10], "event": "Onboarded with onboard_like.py on %s: pick %s; nothing wired yet" % (a.box, pick), "source": src}],
           "cards": [], "notes": ["The sources point at %s; that copy of %s must exist in the registry before this record is added." % (src, a.out)]}
    reg["facts"] = [f for f in reg["facts"] if f["quote"]]
    if "registry" in emit:
        json.dump(reg, open(os.path.join(d, "registry-%s.json" % a.slug), "w"), indent=1)
    if "card" not in emit:
        return
    # A model-card draft in the repository's card layout, numbers from this run only.
    serve = [x if x != "m" else a.slug for x in r["command"]]
    serve[0] = "superroc"; serve[serve.index("-p") + 1] = "8080"
    for flag in ("-m", "--mmproj", "--dspark-model", "--dflash-model", "--mtp-model"):
        if flag in serve:
            k = serve.index(flag) + 1; serve[k] = "/path/to/" + os.path.basename(serve[k])
    if "--recipe" in serve and serve[serve.index("--recipe") + 1] == "family" and not facts.get("exact_unchecked") \
            and not facts.get("default_applies_tuned"):
        # The default for a file of a checked storage layout: not typed on a card. A model file that passed with the tuned switches gets
        # those by default, and this run picked the arm without them.
        k = serve.index("--recipe"); del serve[k:k + 2]
    code = [x for x in r["probes"]["code"] if x.get("tok_s")]
    acc = sum(x.get("draft_accepted") or 0 for x in code); drafted = sum(x.get("draft") or 0 for x in code)
    types = ", ".join("%s (%d tensors)" % (k, v["tensors"]) for k, v in sorted(facts.get("tensor_types", {}).items(), key=lambda kv: -kv[1]["bytes"]))
    card = ["# %s" % (a.title or a.slug), "",
            "DRAFT from one onboarding run on %s (%s); every number below is in numbers.txt of that run. Quality (perplexity against the" % (a.box, utc()[:10]),
            "unquantized model) was not measured by this run and must be added before the card is published.", "",
            "| | |", "|---|---|", "| Base model | %s |" % (a.base_repo or "TO FILL"), "| License | %s |" % (a.license or "TO FILL"),
            "| Architecture | `%s`, %s tensors: %s |" % (facts["architecture"], facts.get("tensors"), types), "",
            "## Serve", "", "```sh", " ".join((list(r["env"]) if r["env"] else []) + [shlex.quote(x) for x in serve]), "```", "",
            "## Measured on Super Roc", "",
            "One request at a time, temperature 0, cold prompt cache, drafter as in the serve command.", "",
            "| Measurement | Result |", "|---|---:|",
            "| Prompt processing, %s-token prompt | %s tok/s |" % (s.get("p1k_tokens"), s.get("p1k_prefill")),
            "| Generation after that prompt | %s tok/s |" % s.get("p1k_decode"),
            "| Prompt processing, %s-token prompt | %s tok/s |" % (s.get("p8k_tokens"), s.get("p8k_prefill")),
            "| Generation after that prompt | %s tok/s |" % s.get("p8k_decode"),
            "| Code generation, %d prompts, up to 256 tokens each, mean (range) | %s tok/s (%s-%s) |" % (len(code), s.get("code_mean"),
                round(min(x["tok_s"] for x in code), 1) if code else None, round(max(x["tok_s"] for x in code), 1) if code else None),
            "| Drafted tokens accepted on those prompts | %s |" % ("%d of %d" % (acc, drafted) if drafted else "no drafter"),
            "| Tool calls correct, tool_choice required / auto | %d/%d / %d/%d |" % (tr["right"], tr["right_of"], ta["right"], ta["right_of"])]
    base = r.get("based_on") or r["recipe"]
    for leg, l in sorted(((ppl or {}).get(base) or {}).get("legs", {}).items()):
        for k, v in sorted((l.get("values") or {}).items()):
            card.append("| Perplexity of this file, `%s`, %s-token context, %s chunk(s) (%s %s) | %s |" % (ppl[base]["corpus"]["file"], l.get("ctx"), l.get("chunks"), leg, k, v))
    card.append("")
    open(os.path.join(d, "card-draft.md"), "w").write("\n".join(card) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("run"); rp = sub.add_parser("report"); pr = sub.add_parser("probe")
    for p in (r, rp):
        p.add_argument("--slug", default=None); p.add_argument("--box", default=None); p.add_argument("--title"); p.add_argument("--base-repo")
        p.add_argument("--license"); p.add_argument("--hf-repo"); p.add_argument("--box-api"); p.add_argument("--mmproj"); p.add_argument("--drafter")
        p.add_argument("--emit", default="entry,card", help="proposal files to write: entry,card[,gateway,registry]")
        p.add_argument("--entry-name", help="name of the proposed serving entry (default: <slug>-superroc)")
        p.add_argument("--proven", help="proven-types.json (default: beside this script)")
        p.add_argument("--registry-runs", help="where the registry keeps this box's run folders (default runs/{box}/runs)")
    r.add_argument("--bin", required=True); r.add_argument("--model", required=True); r.add_argument("--out", required=True)
    r.add_argument("--context", type=int, default=32768); r.add_argument("--arg", action="append"); r.add_argument("--env", action="append")
    r.add_argument("--arms"); r.add_argument("--budget-s", type=int, default=0); r.add_argument("--arm-estimate-s", type=int, default=240)
    r.add_argument("--port", type=int, default=18905); r.add_argument("--redo", action="store_true")
    r.add_argument("--settle-s", type=int, default=120, help="longest wait for a busy host (load >= 4) before an arm")
    r.add_argument("--poll-s", type=float, default=READY_POLL_S, help="how often a starting server is asked whether it is ready")
    r.add_argument("--after-stop-s", type=float, default=AFTER_STOP_S, help="rest between a stopped server and the next one")
    r.add_argument("--ppl-corpus", help="a text file: score it with the family's perplexity tool for each switch set")
    r.add_argument("--ppl-dir", help="where the perplexity tools are (default: beside --bin)"); r.add_argument("--ppl-tool", help="the perplexity tool to run (default: by family)")
    r.add_argument("--ppl-ctx", type=int, default=4096); r.add_argument("--ppl-chunks", type=int, default=1)
    r.add_argument("--ppl-legs", help="legs to run, e.g. prompt,decode (default: every leg the family's tool has)")
    r.add_argument("--ppl-limit", type=float, default=1.02, help="largest tuned / exact perplexity ratio that still passes")
    r.add_argument("--ppl-timeout-s", type=int, default=300, help="longest one perplexity run may take")
    rp.add_argument("out")
    pr.add_argument("--port", type=int, required=True); pr.add_argument("--out", required=True); pr.add_argument("--image", action="store_true")
    pr.add_argument("--drafted-image", action="store_true"); pr.add_argument("--model-name", default="m")
    a = ap.parse_args()
    if a.cmd == "run":
        if not a.slug or not a.box or not re.match(r"^[a-z0-9.-]+$", a.slug):
            print("run needs --slug (lowercase letters, digits, . and -) and --box", file=sys.stderr); return 2
        return run(a)
    if a.cmd == "report":
        meta = json.load(open(os.path.join(a.out, "gate.json"))) if os.path.isfile(os.path.join(a.out, "gate.json")) else {}
        a.slug = a.slug or meta.get("slug"); a.box = a.box or meta.get("box"); a.drafter_spec = parse_drafter(a.drafter)
        return report(a)
    if a.cmd == "probe":
        p = run_probes(Client(a.port, a.model_name), image=a.image, drafted_image=a.drafted_image)
        gates = gate_arm(p, a.image)
        json.dump({"probes": p, "gates": gates, "speeds": speeds(p)}, open(a.out, "w"), indent=1)
        for g in gates:
            print("%-16s %s  %s" % (g[0], "PASS" if g[1] else "FAIL", g[2]))
        return 0 if all(g[1] for g in gates) else 4
    ap.print_help(); return 2


if __name__ == "__main__":
    sys.exit(main())
