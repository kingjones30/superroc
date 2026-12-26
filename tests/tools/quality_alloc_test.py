import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


def entry(tensors, elements, kl101, kl100, b101, b100, kl6=None, b6=None,
          kl8=None, b8=None):
    e = {"tensors": tensors, "elements": elements,
         "q101": {"kl_mean": kl101, "kl_p999": 0.2, "top1_agree": 0.9,
                  "class_bytes": b101, "changed": tensors},
         "q100": {"kl_mean": kl100, "kl_p999": 0.1, "top1_agree": 0.95,
                  "class_bytes": b100, "changed": tensors}}
    if kl6 is not None:
        e["q6k"] = {"kl_mean": kl6, "kl_p999": 0.01, "top1_agree": 0.99,
                    "class_bytes": b6, "changed": tensors}
    if kl8 is not None:
        e["q8"] = {"kl_mean": kl8, "kl_p999": 0.001, "top1_agree": 0.999,
                   "class_bytes": b8, "changed": tensors}
    return e


def run_qalloc(sens, budget):
    root = Path(__file__).resolve().parents[2]
    qalloc = root / "tools" / "quality" / "qalloc.py"
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "sens.json"
        rp = Path(td) / "rules.txt"
        op = Path(td) / "out.json"
        sp.write_text(json.dumps(sens))
        cmd = [sys.executable, str(qalloc), "--sens", str(sp),
               "--budget-bytes", str(budget), "--solver", "greedy",
               "--out-rules", str(rp), "--out-json", str(op)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        return json.loads(op.read_text()), rp.read_text()


def sens2():
    # elements 3200 -> q8 bytes 3400; b101/b100 mimic 17/18 bytes per 32.
    return {"classes": {
        "a": entry(1, 3200, 0.10, 0.04, 1700, 1800),
        "b": entry(1, 3200, 0.01, 0.004, 1700, 1800)}}


def score(kl, ppl_ratio, top1):
    docs = [{"doc": "d%d" % i, "positions": 10, "kl_mean": kl, "ppl_ref": 10.0,
             "ppl_model": 10.0 * ppl_ratio, "top1_agree": top1} for i in range(4)]
    return {"kl_mean": kl, "ppl_ratio": ppl_ratio, "top1_agree": top1, "per_document": docs}


def run_objective(objective, scores, budget=100, expect=0):
    """Two classes; the budget pays for one step. Returns the picked ids (or stderr on a refusal)."""
    root = Path(__file__).resolve().parents[2]
    qalloc = root / "tools" / "quality" / "qalloc.py"
    with tempfile.TemporaryDirectory() as td:
        sp, rp, op, sd = Path(td) / "sens.json", Path(td) / "rules.txt", Path(td) / "out.json", Path(td) / "scores"
        sd.mkdir()
        sp.write_text(json.dumps(sens2()))
        for name, sc in scores.items():
            (sd / ("score_%s.json" % name)).write_text(json.dumps(sc))
        cmd = [sys.executable, str(qalloc), "--sens", str(sp), "--budget-bytes", str(budget), "--scores-dir", str(sd),
               "--objective", objective, "--solver", "greedy", "--min-z", "2", "--out-rules", str(rp), "--out-json", str(op)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        assert p.returncode == expect, (p.returncode, p.stderr)
        if expect:
            return p.stderr
        out = json.loads(op.read_text())
        return [k["id"] for k in out["picks"]], out


# Class a: its better type removes much divergence and changes no top token. Class b: little divergence, many top tokens.
SCORES = {"a_101": score(0.10, 1.10, 0.90), "a_100": score(0.04, 1.09, 0.90),
          "b_101": score(0.01, 1.20, 0.90), "b_100": score(0.004, 1.02, 0.97)}


class ObjectiveTest(unittest.TestCase):
    def test_divergence_buys_the_divergence_class(self):
        picks, out = run_objective("kl", SCORES)
        self.assertEqual(picks, ["a:100"])
        self.assertEqual(out["objective"], "kl")
        self.assertAlmostEqual(out["predicted_kl"], 0.11 - 0.06, places=9)

    def test_top1_buys_the_class_that_flips_tokens(self):
        picks, out = run_objective("top1", SCORES)
        self.assertEqual(picks, ["b:100"])
        self.assertAlmostEqual(out["total_101_damage"], 0.20, places=9)
        self.assertAlmostEqual(out["predicted_damage"], 0.20 - 0.07, places=9)
        self.assertIsNone(out["predicted_kl"])

    def test_perplexity_uses_the_log_ratio(self):
        picks, out = run_objective("ppl", SCORES)
        self.assertEqual(picks, ["b:100"])
        import math
        self.assertAlmostEqual(out["total_101_damage"], math.log(1.10) + math.log(1.20), places=9)

    def test_standard_weighs_all_three_as_shares(self):
        picks, out = run_objective("standard", SCORES)
        self.assertEqual(picks, ["b:100"])
        self.assertAlmostEqual(out["total_101_damage"], 1.0, places=9)
        import math
        share_b = (0.006 / 0.11 + (math.log(1.20) - math.log(1.02)) / (math.log(1.10) + math.log(1.20)) + 0.07 / 0.20) / 3
        self.assertAlmostEqual(out["picks"][0]["gain"], share_b, places=9)

    def test_a_missing_score_file_is_refused(self):
        partial = {k: v for k, v in SCORES.items() if k != "b_100"}
        err = run_objective("standard", partial, expect=2)
        self.assertIn("no score file for b at q100", err)

    def test_noise_rule_reads_the_objective(self):
        # b's top-token gain exists in one document only: not sure enough at 2 standard errors.
        noisy = dict(SCORES)
        noisy["b_100"] = json.loads(json.dumps(SCORES["b_100"]))
        for i, d in enumerate(noisy["b_100"]["per_document"]):
            d["top1_agree"] = 0.90 if i else 1.0
        picks, out = run_objective("top1", noisy)
        self.assertNotIn("b:100", picks)
        self.assertIn("b:100", out["not_bought"])


def run_solver(sens, budget, solver, extra=()):
    root = Path(__file__).resolve().parents[2]
    qalloc = root / "tools" / "quality" / "qalloc.py"
    with tempfile.TemporaryDirectory() as td:
        sp, rp, op = Path(td) / "sens.json", Path(td) / "rules.txt", Path(td) / "out.json"
        sp.write_text(json.dumps(sens))
        cmd = [sys.executable, str(qalloc), "--sens", str(sp), "--budget-bytes", str(budget), "--solver", solver,
               "--out-rules", str(rp), "--out-json", str(op)] + list(extra)
        p = subprocess.run(cmd, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        return json.loads(op.read_text()), rp.read_text()


class ExactSolverTest(unittest.TestCase):
    def sens(self):
        # a: a cheap step with the best gain per byte. b: one large step worth more than a's whole ladder.
        # Budget 1700: greedy takes a's cheap step first and can then no longer afford b.
        return {"classes": {
            "a": entry(1, 3200, 0.030, 0.010, 1700, 1800),      # 100: gain 0.020 for 100 bytes; Q8: 0.030 for 1700
            "b": entry(1, 3200, 0.100, 0.099, 1700, 1800)}}     # 100: gain 0.001 for 100; Q8: 0.100 for 1700

    def test_exact_finds_what_greedy_misses(self):
        g, _ = run_solver(self.sens(), 1700, "greedy")
        e, rules = run_solver(self.sens(), 1700, "exact")
        self.assertEqual(g["solver"], "greedy")
        self.assertEqual(e["solver"], "exact")
        self.assertEqual([p["id"] for p in e["picks"]], ["b:Q8_0"])
        self.assertLess(e["predicted_kl"], g["predicted_kl"])
        self.assertAlmostEqual(e["predicted_kl"], 0.030, places=9)
        self.assertLessEqual(e["used_extra"], 1700)
        self.assertIn("b.weight$ Q8_0", rules)
        self.assertIn("a.weight$ Q4_0_ROCMFP4_FAST", rules)

    def test_exact_is_the_default_and_the_noise_rule_is_off(self):
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as td:
            sp, rp, op = Path(td) / "sens.json", Path(td) / "rules.txt", Path(td) / "out.json"
            sp.write_text(json.dumps(self.sens()))
            p = subprocess.run([sys.executable, str(root / "tools" / "quality" / "qalloc.py"), "--sens", str(sp), "--budget-bytes", "1700",
                                "--out-rules", str(rp), "--out-json", str(op)], capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            out = json.loads(op.read_text())
            self.assertEqual((out["solver"], out["min_z"], [k["id"] for k in out["picks"]]), ("exact", None, ["b:Q8_0"]))

    def test_exact_never_predicts_worse_than_greedy(self):
        for budget in (0, 50, 100, 200, 1700, 1800, 3400, 5000):
            g, _ = run_solver(self.sens(), budget, "greedy")
            e, _ = run_solver(self.sens(), budget, "exact")
            self.assertLessEqual(e["predicted_kl"], g["predicted_kl"] + 1e-12, budget)
            self.assertLessEqual(e["used_extra"], budget + 1e-9, budget)

    def test_exact_takes_a_token_embd_rung(self):
        sens = {"classes": {"token_embd": entry(1, 3200, 0.05, 0.04, 1700, 1800, kl6=0.001, b6=2100, kl8=0.0001, b8=3400)}}
        e, rules = run_solver(sens, 500, "exact")
        self.assertEqual([p["id"] for p in e["picks"]], ["token_embd:Q6_K"])
        self.assertIn("=token_embd.weight Q6_K", rules)

    def test_exact_obeys_the_noise_rule(self):
        # b's better type helps in one document only: under the rule it is not a choice, and a is taken.
        scores = dict(SCORES)
        scores["b_100"] = json.loads(json.dumps(SCORES["b_100"]))
        for i, d in enumerate(scores["b_100"]["per_document"]):
            d["kl_mean"] = 0.01 if i else -0.02
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as td:
            sp, rp, op, sd = Path(td) / "sens.json", Path(td) / "rules.txt", Path(td) / "out.json", Path(td) / "scores"
            sd.mkdir()
            sens = sens2()
            sens["classes"]["b"]["q100"]["kl_mean"] = 0.0025
            sp.write_text(json.dumps(sens))
            for name, sc in scores.items():
                (sd / ("score_%s.json" % name)).write_text(json.dumps(sc))
            for z, want in (("0", {"a:100", "b:100"}), ("2", {"a:100"})):
                cmd = [sys.executable, str(root / "tools" / "quality" / "qalloc.py"), "--sens", str(sp), "--budget-bytes", "200",
                       "--scores-dir", str(sd), "--solver", "exact", "--min-z", z, "--out-rules", str(rp), "--out-json", str(op)]
                p = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertEqual({k["id"] for k in json.loads(op.read_text())["picks"]}, want, z)


class QualityAllocTest(unittest.TestCase):
    def test_budget_respected(self):
        out, _ = run_qalloc(sens2(), 100)
        self.assertLessEqual(out["used_extra"], 100 + 1e-6)
        self.assertEqual(len(out["picks"]), 1)
        self.assertEqual(out["picks"][0]["id"], "a:100")

    def test_order_by_gain_per_byte(self):
        sens = {"classes": {
            "big": entry(1, 32000, 0.20, 0.12, 17000, 18000),
            "small": entry(1, 3200, 0.05, 0.04, 1700, 1800)}}
        out, _ = run_qalloc(sens, 1000)
        self.assertEqual(out["picks"][0]["id"], "small:100")

    def test_token_embd_ladder_q6k(self):
        # elements 25600 -> q8 bytes 27200; q6k bytes 21000.
        sens = {"classes": {
            "token_embd": entry(1, 25600, 0.03, 0.028, 13600, 14400,
                                kl6=0.001, b6=21000, kl8=0.0, b8=27200)}}
        out, rules = run_qalloc(sens, 8000)
        ids = [p["id"] for p in out["picks"]]
        self.assertIn("token_embd:Q6_K", ids)
        self.assertNotIn("token_embd:Q8_0", ids)
        self.assertIn("=token_embd.weight Q6_K", rules)

    def test_token_embd_ladder_q8_with_budget(self):
        sens = {"classes": {
            "token_embd": entry(1, 25600, 0.03, 0.028, 13600, 14400,
                                kl6=0.001, b6=21000, kl8=0.0, b8=27200)}}
        out, rules = run_qalloc(sens, 20000)
        ids = [p["id"] for p in out["picks"]]
        self.assertEqual(ids[-1], "token_embd:Q8_0")
        self.assertIn("=token_embd.weight Q8_0", rules)
        self.assertAlmostEqual(out["predicted_kl"], 0.0)

    def test_negative_intermediate_gain_still_upgrades(self):
        # 100 is worse than 101 here (like attn_gate noise), but Q8_0
        # directly from base still removes kl101.
        sens = {"classes": {
            "c": entry(1, 3200, 0.02, 0.025, 1700, 1800)}}
        out, rules = run_qalloc(sens, 2000)
        ids = [p["id"] for p in out["picks"]]
        self.assertIn("c:Q8_0", ids)
        self.assertNotIn("c:100", ids)

    def test_empty_budget_pins_base(self):
        out, rules = run_qalloc(sens2(), 0)
        self.assertEqual(out["picks"], [])
        self.assertAlmostEqual(out["predicted_kl"], 0.11)
        self.assertIn("a.weight$ Q4_0_ROCMFP4_FAST", rules)
        self.assertIn("b.weight$ Q4_0_ROCMFP4_FAST", rules)


if __name__ == "__main__":
    unittest.main()
