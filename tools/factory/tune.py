#!/usr/bin/env python3
"""Pick a model's drafter setting by measurement: which draft length and confidence gate generate fastest,
with the same replies as without a drafter.

    tune.py --bin superroc --work DIR                      a work folder of build_model.py (writes DIR/tune.json)
    tune.py --bin superroc --model FILE --out tune.json --drafter=--speculative --drafter=mtp

Every setting serves the same prompts (prose, code, thinking, a long prompt). The fastest one on the first set of
prompts then meets the engine's own choice and no drafter on a second set, in both orders, and is kept only if it
wins there too. Exit 0 with a choice, 4 when a reply changes or nothing starts, 5 when two runs of the same setting differ
too much to decide (something else used the machine). Standard library only.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import filesha  # noqa: E402
import smoke  # noqa: E402
import splitsource  # noqa: E402

GATE = "SUPERROC_MTP_PMIN"
# Settings worth trying besides the engine's own choice: (draft tokens or None, {variable: value}).
CANDIDATES = {
    "mtp": [(2, {}), (3, {}), (4, {}), (5, {}), (3, {GATE: "0.3"}), (3, {GATE: "0.7"})],
    "dflash2": [(3, {}), (5, {}), (7, {})],
    "dspark": [(2, {}), (3, {}), (5, {})],
}


def source(name):
    """One of our own files, cut to about 5,000 tokens, for the long prompts."""
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return f.read(16000)


SETS = {
    "pick": [("prose", "Write one short paragraph describing a harbour at dawn in winter."),
             ("prose", "Explain in about 150 words how a refrigerator works."),
             ("code", smoke.CODE_PROMPT),
             ("code", "Write a small C++ class for a ring buffer of ints with push and pop."),
             ("thinking", "Three friends split a bill of 84 euros so that one pays twice as much as each of the others. Who pays what?"),
             ("long", source("smoke.py") + "\n\nExplain in about 150 words what this file does and when it reports a failure.")],
    "check": [("prose", "Give me five practical tips for sleeping better, one sentence each."),
              ("prose", "Summarize the causes of the French Revolution for a school pupil."),
              ("code", "Write a bash script that finds the ten largest files under a folder."),
              ("code", "Write a SQL query that lists each customer's latest order, and explain it briefly."),
              ("thinking", "A train leaves at 9:40 and arrives at 13:05. How long is the trip?"),
              ("long", source("handoff.py") + "\n\nList the functions of this file, each with one sentence about what it does.")],
}
KEEP = 1.03   # a setting must beat the engine's own choice by this much on the second set
LOSE = 0.97   # a kind of text may fall to this share of it, or lose half as much as the mix gains
NOISE = 0.05  # two runs of the same setting further apart than this decide nothing


def mean(values):
    """Harmonic mean: the speed of doing the same amount of each."""
    values = [v for v in values if v > 0]
    return len(values) / sum(1 / v for v in values) if values else 0.0


def name_of(tokens, env):
    return " ".join((["--draft-tokens %d" % tokens] if tokens else ["engine default"]) + ["%s=%s" % kv for kv in sorted(env.items())])


def arm(tokens, env):
    return {"name": name_of(tokens, env), "args": ["--draft-tokens", str(tokens)] if tokens else [], "env": env}


OFF = {"name": "no drafter", "args": None, "env": {}}


def measure(args, setting, which, tokens):
    """{speeds by kind, mix, replies} of one setting on one set of prompts, or {"why": ...} when it does not serve."""
    extra = [] if setting["args"] is None else args.drafter + setting["args"]
    if setting["args"] is None and args.off:
        extra = args.off
    out, replies = {}, []
    with smoke.Server(args, extra, args.log, env=setting["env"]) as server:
        why = server.wait_ready()
        if why:
            return {"name": setting["name"], "why": why}
        smoke.post_chat(server.base, [{"role": "user", "content": SETS[which][2][1]}], tokens)  # first use of the drafter's code paths
        for kind, prompt in SETS[which]:
            thoughts = []
            text, usage, _, first, last, _ = smoke.post_chat(server.base, [{"role": "user", "content": prompt}], tokens,
                                                             thoughts=thoughts, think=kind == "thinking")
            replies.append([thoughts[0], text])
            if kind != "thinking" or thoughts[0]:  # a model that cannot think has no speed there
                out.setdefault(kind, []).append(smoke.decode_tps(usage, first, last))
        bad = smoke.log_failures(server.log_text(), "server")
    if bad:
        return {"name": setting["name"], "why": bad[0]}
    speeds = {k: round(mean(v), 1) for k, v in out.items()}
    return {"name": setting["name"], "speeds": speeds, "mix": round(mean(speeds.values()), 1), "replies": replies}


def pooled(runs):
    kinds = {k: mean([r["speeds"][k] for r in runs]) for k in runs[0]["speeds"]}
    return dict(kinds, mix=mean(kinds.values()))


def better(won, base, none):
    """Whether a setting replaces the engine's own choice: speeds by kind of the setting, the choice and no drafter."""
    if won["mix"] < KEEP * base["mix"]:
        return False
    floor = min(LOSE, 1 - (won["mix"] / base["mix"] - 1) / 2)
    # A small loss on one kind is the price of a large gain on the others, but never below serving without a drafter.
    return all(won[k] >= base[k] or (won[k] >= floor * base[k] and won[k] >= LOSE * none[k]) for k in base)


def from_work(args):
    """The model and drafter of a factory work folder, as its record describes them."""
    with open(os.path.join(args.work, "intake.json"), encoding="utf-8") as f:
        model = json.load(f)["models"][0]
    import handoff
    args.model = args.model or os.path.join(args.work, model["model"])
    args.out = args.out or os.path.join(args.work, "tune.json")
    if not args.drafter:
        args.drafter = handoff.drafter_args(model, args.work)


def parse_args(argv):
    p = argparse.ArgumentParser(prog="tune.py")
    p.add_argument("--bin", required=True)
    p.add_argument("--work", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--drafter", action="append", default=[], metavar="ARG")
    p.add_argument("--off", action="append", default=[], metavar="ARG", help="option that serves without the drafter, where the engine drafts unasked")
    p.add_argument("--drafter-may-differ", action="store_true")
    p.add_argument("--arg", action="append", default=[])
    p.add_argument("--port", type=int, default=18791)
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--tokens", type=int, default=160)
    args = p.parse_args(argv)
    if args.work:
        from_work(args)
    if not args.model or not args.out:
        p.error("--work, or --model with --out")
    return args


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    result = {"schema": "superroc-tune/1", "model": os.path.basename(args.model), "drafter": [os.path.basename(a) for a in args.drafter]}
    own_file = [a for a in args.drafter if a.endswith(".gguf")][-1:]
    used, stamps = [], []

    def finish(rc, verdict, choice=None):
        if used:  # the review counts this result only for the files it was measured on
            try:
                shas = filesha.used(used, stamps)
                result["drafter_sha256"] = shas.pop() if own_file else None
                result["model_sha256"] = shas
            except (OSError, ValueError) as e:
                rc, verdict, choice = 4, str(e), None
        result.update(verdict=verdict, choice=choice)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print("tune: " + verdict)
        return rc
    if args.work:
        paths = splitsource.beside(args.model) + own_file
        gone = [p for p in paths if not os.path.isfile(p)]
        if gone:
            return finish(4, "no such file: %s" % ", ".join(gone))
        used, stamps = paths, [filesha.stamp(p) for p in paths]
    if not args.drafter:
        return finish(0, "no drafter to tune")
    args.log = os.path.splitext(args.out)[0] + ".server.log"
    kind = args.drafter[args.drafter.index("--speculative") + 1] if "--speculative" in args.drafter else "mtp"
    default = arm(None, {})
    settings = [OFF, default] + [arm(*c) for c in CANDIDATES.get(kind, [])]
    picked = []
    for s in settings:
        r = measure(args, s, "pick", args.tokens)
        picked.append(dict(r, setting=s))
        print("%-46s %s" % (r["name"], r.get("why") or "%.1f  %s" % (r["mix"], r["speeds"])), flush=True)
    result["pick"] = [{k: v for k, v in r.items() if k not in ("replies", "setting")} for r in picked]
    off, first = picked[0], picked[1]
    if "why" in off or "why" in first:
        return finish(4, "does not serve: %s: %s" % ((off["name"], off["why"]) if "why" in off else (first["name"], first["why"])))
    served = [r for r in picked[1:] if "why" not in r]
    changed = [r["name"] for r in served if r["replies"] != off["replies"]]
    best = max(served, key=lambda r: r["mix"])["setting"]
    order = [default, best, OFF, best, default] if best is not default else [default, OFF, default]
    runs = {}
    for s in order:
        r = measure(args, s, "check", args.tokens)
        if "why" in r:
            return finish(4, "does not serve: %s: %s" % (r["name"], r["why"]))
        runs.setdefault(s["name"], []).append(r)
        print("check %-40s %.1f  %s" % (r["name"], r["mix"], r["speeds"]), flush=True)
    result["check"] = [{k: v for k, v in r.items() if k != "replies"} for rs in runs.values() for r in rs]
    changed += [n + " (second set)" for n, rs in runs.items() if any(r["replies"] != runs[OFF["name"]][0]["replies"] for r in rs)]
    result["replies_changed"] = changed
    if changed and not args.drafter_may_differ:
        return finish(4, "the drafter changes the reply: %s" % ", ".join(changed))
    for n, rs in runs.items():
        if len(rs) == 2 and abs(rs[0]["mix"] - rs[1]["mix"]) > NOISE * max(rs[0]["mix"], rs[1]["mix"]):
            return finish(5, "too noisy to decide: %s ran at %.1f and %.1f tok/s; measure again on a quiet machine" % (n, rs[0]["mix"], rs[1]["mix"]))
    speeds = {n: pooled(rs) for n, rs in runs.items()}
    base, won, none = speeds[default["name"]], speeds[best["name"]], speeds[OFF["name"]]
    if not better(won, base, none):
        best, won = default, base
    if won["mix"] < none["mix"]:
        return finish(0, "serve without the drafter: %.1f tok/s with it at best, %.1f without" % (won["mix"], none["mix"]), {"name": OFF["name"], "args": [], "env": {}})
    slower = [k for k in none if k != "mix" and won[k] < LOSE * none[k]]
    result["gain_over_default"], result["gain_over_none"] = round(won["mix"] / base["mix"], 3), round(won["mix"] / none["mix"], 3)
    return finish(0, "%s: %.1f tok/s against %.1f by default and %.1f without a drafter%s"
                  % (best["name"], won["mix"], base["mix"], none["mix"], "; slower than without one on %s" % ", ".join(slower) if slower else ""), best)


if __name__ == "__main__":
    raise SystemExit(main())
