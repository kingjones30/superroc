#!/usr/bin/env python3
"""Checks tools/bench/compare_builds.py on a made-up machine: no GPU, no model.

The machine is fast on its first run and gets slower while it warms up. The tool has to report the real difference between
two builds, no difference between a build and itself, and to decide on a third round without looking at the difference.
"""
import importlib.util
import json
import os
import random
import stat
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(ROOT, "tools", "bench", "compare_builds.py")
SPEC = importlib.util.spec_from_file_location("compare_builds", TOOL)
CB = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CB)
LIMITS = {"prompt": 0.4, "decode": 1.0}


class Machine:
    """Speed = the build's speed, plus 1.4 % on the first run, minus 0.12 % for each run before, plus noise."""

    def __init__(self, speeds, noise=0.0, seed=1, drift=0.0012, first=0.014):
        self.speeds, self.noise, self.drift, self.first = speeds, noise, drift, first
        self.random, self.order = random.Random(seed), []

    def __call__(self, arm):
        n = len(self.order)
        self.order.append(arm)
        factor = (1 - self.drift * n) * (1 + (self.first if n == 0 else 0)) * (1 + self.random.gauss(0, self.noise))
        return {"pp8192": self.speeds[arm] * factor, "tg128": self.speeds[arm] / 50 * factor}


def measured(machine, arms, **more):
    return CB.measure(arms, machine, LIMITS, say=lambda *_: None, **more)


class CompareBuildsTest(unittest.TestCase):
    def test_order_is_mirrored_and_the_first_run_does_not_count(self):
        m = Machine({"a": 3000, "b": 3000, "c": 3000})
        r = measured(m, ["a", "b", "c"])
        self.assertEqual("".join(m.order), "a" + "abccba" * 2)
        self.assertEqual(r["runs"][0]["place"], "not used")
        self.assertEqual(len(r["halves"]), 4)
        self.assertAlmostEqual(r["first_run_excess"]["pp8192"], 1.5, delta=0.1)

    def test_a_build_against_itself_shows_nothing(self):
        for seed in range(20):
            r = measured(Machine({"a": 3400, "b": 3400}, noise=0.001, seed=seed), ["a", "b"])
            for row in r["result"]:
                self.assertLess(abs(row["percent"]), 0.25, row)
                self.assertFalse(row["is_result"], row)

    def test_plain_rounds_would_have_shown_a_difference(self):
        # The made-up machine does have the two faults: one plain round is wrong by the lead of the first run and the drift.
        m = Machine({"a": 3400, "b": 3400})
        a, b = m("a")["pp8192"], m("b")["pp8192"]
        self.assertGreater(100 * (a / b - 1), 1.4)

    def test_a_real_difference_is_found_wherever_the_arm_stands(self):
        for arms in (["base", "same", "slow"], ["base", "slow", "same"]):
            for seed in range(10):
                r = measured(Machine({"base": 3400, "same": 3400, "slow": 3400 * 0.99}, noise=0.0008, seed=seed), arms)
                by = {(x["arm"], x["row"]): x for x in r["result"]}
                self.assertAlmostEqual(by["slow", "pp8192"]["percent"], -1.0, delta=0.25)
                self.assertTrue(by["slow", "pp8192"]["is_result"])
                self.assertFalse(by["same", "pp8192"]["is_result"])

    def test_third_round_depends_on_the_spread_only(self):
        def scripted(first, second, third):
            values = iter([100] + [v for d in (first, second, third) for v in (100, 100 + d, 100 + d, 100)])
            return lambda arm: {"pp8192": next(values)}

        # A large but steady difference: two rounds are enough. A small one that changes: a third.
        r = CB.measure(["a", "b"], scripted(9, 9.1, 0), LIMITS, say=lambda *_: None)
        self.assertEqual((len(r["halves"]), r["unsettled"]), (4, []))
        r = CB.measure(["a", "b"], scripted(-0.3, 0.3, 0.3), LIMITS, say=lambda *_: None)
        self.assertEqual((len(r["halves"]), r["unsettled"]), (6, ["b pp8192"]))
        self.assertFalse(r["result"][0]["is_result"])
        # Without time for it, the two rounds stand and the record says what is not settled.
        r = CB.measure(["a", "b"], scripted(-0.3, 0.3, 0), LIMITS, may_continue=lambda: False, say=lambda *_: None)
        self.assertEqual((len(r["halves"]), r["unsettled"]), (4, ["b pp8192"]))

    def test_rounds_that_do_not_agree_on_the_sign_are_not_a_result(self):
        values = iter([100] + [100, 102, 102, 100, 100, 99.9, 99.9, 100, 100, 102, 102, 100])
        r = CB.measure(["a", "b"], lambda arm: {"pp8192": next(values)}, LIMITS, say=lambda *_: None)
        self.assertGreater(r["result"][0]["percent"], 0.4)
        self.assertFalse(r["result"][0]["is_result"])

    def test_command_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            program = os.path.join(tmp, "superroc")
            with open(program, "w") as f:
                f.write("#!%s\nimport os,sys\n" % sys.executable
                        + "assert sys.argv[1:] == ['bench', '-p', '8192']\n"
                        + "x = 50.0 if os.environ.get('SLOW') else 100.0\n"
                        + "print('| model | a | b |\\n| m | pp8192 | %.2f \\u00b1 0.10 |\\n| m | tg128 | %.2f \\u00b1 0.10 |' % (x, x / 2))\n")
            os.chmod(program, os.stat(program).st_mode | stat.S_IXUSR)
            out = os.path.join(tmp, "r.json")
            cmd = [sys.executable, TOOL, "--arm", "base=" + program, "--arm", "slow=%s SLOW=1" % program, "--out", out]
            r = subprocess.run(cmd + ["--", "bench", "-p", "8192"], capture_output=True, text=True, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
            self.assertEqual(r.returncode, 0, r.stderr)
            with open(out) as f:
                result = json.load(f)["result"]
            self.assertEqual([(x["row"], round(x["percent"])) for x in result], [("pp8192", -50), ("tg128", -50)])
            # Too long for the time given: it stops after one run and says so.
            r = subprocess.run(cmd + ["--budget-s", "0.01", "--", "bench", "-p", "8192"], capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("9 runs do not fit", r.stderr)


if __name__ == "__main__":
    unittest.main()
