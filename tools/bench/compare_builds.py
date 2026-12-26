#!/usr/bin/env python3
"""Compare the speed of builds or settings on one machine, one run at a time.

  compare_builds.py --arm "old=/opt/old/superroc" --arm "new=/opt/new/superroc SUPERROC_X=1" \\
      -- bench -m MODEL.gguf -p 2048,8192 -n 1 -r 3

An arm is NAME=PROGRAM, then environment settings KEY=VALUE for that arm. Every arm runs PROGRAM with the arguments after
`--`. PROGRAM prints a table with the rows of `superroc bench` (`| pp8192 | 3381.33 ± 30.93 |`). The first arm is the base.

Plain rounds give wrong small differences for two reasons. The first run after a pause is too fast, because the machine is
still cool: on a Ryzen AI Max+ 395 its lead over the next round at 8,192 tokens was 1.4 percentage points larger than the
lead of the other arms. And a warming machine gets slower during the measurement, so an arm that always runs later loses.

So this tool:
  1. runs the first arm once and does not count it;
  2. runs mirrored rounds: the arms in order, then in reverse order;
  3. compares arms only inside one half of a round. What a half has in common, such as its temperature, cancels out;
     a steady drift cancels between the two halves;
  4. stops after two mirrored rounds. It adds a third one only if the two disagree by more than the limit of the row
     (--limit-prompt, --limit-decode). The size and the sign of the difference itself never play a part, so the rule does
     not favour a result. There is no fourth round: if three do not settle it, the difference is too small to measure here.

Differences are in percent of the base arm. A difference smaller than the limit is not a result. Check a machine first by
giving the same build twice: each difference must stay below the limit.
"""

import argparse
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time

ROW = re.compile(r"\|\s*((?:pp|tg)\d+[^|]*?)\s*\|\s*([0-9.]+)\s*(?:±\s*([0-9.]+))?")


def parse_arm(text):
    name, _, rest = text.partition("=")
    words = shlex.split(rest)
    if not name.strip() or not words or any("=" not in w for w in words[1:]):
        raise SystemExit("not an arm (NAME=PROGRAM KEY=VALUE ...): %s" % text)
    return name.strip(), words[0], dict(w.split("=", 1) for w in words[1:])


def round_differences(first, second, base):
    """The two halves of a mirrored round, each {arm: {row: speed}} -> {(arm, row): percent against base}.

    Speeds are compared inside a half only: what the half has in common drops out of the ratio."""
    out = {}
    for row in set.intersection(*(set(speeds) for half in (first, second) for speeds in half.values())):
        for arm in first:
            if arm != base:
                logs = [math.log(half[arm][row] / half[base][row]) for half in (first, second)]
                out[arm, row] = 100 * (math.exp(sum(logs) / 2) - 1)
    return out


def limit_of(row, limits):
    return limits["prompt"] if row.startswith("pp") else limits["decode"]


def disagree(rounds, limits):
    """The rows whose rounds differ by more than the limit. Looks at the spread only, never at the difference."""
    return sorted({"%s %s" % key for key in rounds[0]
                   if max(r[key] for r in rounds) - min(r[key] for r in rounds) > limit_of(key[1], limits)})


def measure(arms, run, limits, may_continue=lambda: True, say=print):
    """Run the plan. arms: names, base first. run(arm) -> {row: tokens per second}. Returns the record."""
    base, record = arms[0], {"arms": arms, "limits": limits, "runs": []}

    def one(arm, place):
        t = time.time()
        rows = run(arm)
        record["runs"].append({"arm": arm, "place": place, "rows": rows, "seconds": round(time.time() - t, 1)})
        say("%-8s %-12s %s" % (place, arm, "  ".join("%s %.2f" % kv for kv in rows.items())))
        return rows

    def mirrored(number):
        first = {arm: one(arm, "%d ->" % number) for arm in arms}
        second = {arm: one(arm, "%d <-" % number) for arm in reversed(arms)}
        record.setdefault("halves", []).extend([first, second])
        return round_differences(first, second, base)

    warm = one(base, "not used")
    rounds = [mirrored(1), mirrored(2)]
    record["unsettled"] = disagree(rounds, limits)
    if record["unsettled"]:
        if may_continue():
            rounds.append(mirrored(3))
        else:
            say("no time for a third round")
    record["first_run_excess"] = {row: 100 * (value / record["halves"][0][base][row] - 1) for row, value in warm.items()
                                  if row in record["halves"][0][base]}
    record["result"] = []
    for arm, row in sorted(rounds[0], key=lambda key: (key[1][:2], int(re.sub(r"\D.*", "", key[1][2:])), arms.index(key[0]))):
        values = [r[arm, row] for r in rounds]
        mean = sum(values) / len(values)
        record["result"].append({
            "arm": arm, "row": row, "percent": round(mean, 3), "rounds": [round(v, 3) for v in values],
            "base_mean": round(sum(h[base][row] for h in record["halves"]) / len(record["halves"]), 2),
            "arm_mean": round(sum(h[arm][row] for h in record["halves"]) / len(record["halves"]), 2),
            "is_result": abs(mean) >= limit_of(row, limits) and (min(values) > 0 or max(values) < 0)})
    return record


def table(record):
    lines = ["%-12s %-10s %10s %10s %9s  %-24s %s" % ("arm", "row", "base", "arm", "percent", "per mirrored round", "")]
    for r in record["result"]:
        lines.append("%-12s %-10s %10.2f %10.2f %+8.2f%%  %-24s %s" % (
            r["arm"], r["row"], r["base_mean"], r["arm_mean"], r["percent"], " ".join("%+.2f" % v for v in r["rounds"]),
            "" if r["is_result"] else "no difference that can be measured here (limit %.1f %%)" % limit_of(r["row"], record["limits"])))
    if record["first_run_excess"]:
        lines.append("first run, not used, against the next run of the same arm: "
                     + ", ".join("%s %+.2f%%" % kv for kv in record["first_run_excess"].items()))
    return "\n".join(lines)


def main():
    argv = sys.argv[1:]
    if "--" not in argv:
        argv, command = argv, []
    else:
        cut = argv.index("--")
        argv, command = argv[:cut], argv[cut + 1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog="See the text at the top of this file.")
    ap.add_argument("--arm", action="append", default=[], metavar="NAME=PROGRAM [KEY=VALUE ...]", help="two or more; the first is the base")
    ap.add_argument("--limit-prompt", type=float, default=0.4, help="smallest difference in percent that counts, for pp rows")
    ap.add_argument("--limit-decode", type=float, default=1.0, help="smallest difference in percent that counts, for tg rows")
    ap.add_argument("--budget-s", type=float, default=0, help="longest time for all runs; a plan that does not fit stops after the first run")
    ap.add_argument("--out", help="write the record as JSON")
    a = ap.parse_args(argv)
    arms = [parse_arm(text) for text in a.arm]
    if len(arms) < 2 or len({n for n, _, _ in arms}) != len(arms) or not command:
        ap.error("give at least two --arm with different names, and the program's arguments after --")
    by_name, started = {n: (program, env) for n, program, env in arms}, time.time()
    names, spent = [n for n, _, _ in arms], []

    def run(name):
        program, env = by_name[name]
        t = time.time()
        r = subprocess.run([program] + command, env=dict(os.environ, **env), capture_output=True, text=True)
        spent.append(time.time() - t)
        rows = {m[0].strip(): float(m[1]) for m in ROW.findall(r.stdout)}
        if r.returncode != 0 or not rows:
            raise SystemExit("%s: rc %d, no speeds. %s" % (name, r.returncode, (r.stderr or r.stdout)[-400:]))
        if a.budget_s and len(spent) == 1 and spent[0] * (1 + 4 * len(names)) > a.budget_s:
            raise SystemExit("one run takes %.0f s; %d runs do not fit into %.0f s. Use fewer arms, rows or repetitions." % (
                spent[0], 1 + 4 * len(names), a.budget_s))
        return rows

    def fits():
        return not a.budget_s or time.time() - started + 2 * len(names) * max(spent[1:]) <= a.budget_s

    record = measure(names, run, {"prompt": a.limit_prompt, "decode": a.limit_decode}, fits)
    record["command"] = command
    record["programs"] = {n: {"program": p, "env": e} for n, p, e in arms}
    print(table(record))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(record, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
