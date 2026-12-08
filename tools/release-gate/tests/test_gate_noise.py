"""Unit tests for gate_noise.py median, A/A band, and verdict arithmetic."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gate_noise import aa_band_pct, extract_rates, median_finite, pct_delta, rate_verdict


class GateNoiseTest(unittest.TestCase):
    def test_median_finite_filters_invalid(self):
        self.assertEqual(median_finite([10.0, 20.0, 30.0]), 20.0)
        self.assertEqual(median_finite([10.0, float("nan"), 0.0, -5.0, 30.0]), 20.0)
        self.assertIsNone(median_finite([0.0, -1.0, float("inf")]))

    def test_pct_delta_sign_and_errors(self):
        self.assertAlmostEqual(pct_delta(100.0, 110.0), 10.0)
        self.assertAlmostEqual(pct_delta(100.0, 90.0), -10.0)
        with self.assertRaises(ValueError):
            pct_delta(0.0, 10.0)

    def test_aa_band_uses_max_of_between_and_within(self):
        # Between-median diff is 2.0%, within MAD is 0.0% -> 2.0%
        self.assertAlmostEqual(aa_band_pct([100.0, 100.0], [102.0, 102.0]), 2.0)
        # Between-median diff is 0.0%, within MAD is 5.0% -> 5.0%
        self.assertAlmostEqual(aa_band_pct([95.0, 100.0, 105.0], [100.0, 100.0, 100.0]), 5.0)
        with self.assertRaises(ValueError):
            aa_band_pct([], [100.0])

    def test_rate_verdict_same_faster_slower(self):
        same = rate_verdict(100.0, 98.5, band_pct=2.0, max_slower_pct=5.0)
        self.assertEqual(same["verdict"], "same")
        self.assertFalse(same["failed"])

        faster = rate_verdict(100.0, 105.0, band_pct=2.0, max_slower_pct=5.0)
        self.assertEqual(faster["verdict"], "faster")
        self.assertAlmostEqual(faster["beyond_band_pct"], 3.0)
        self.assertFalse(faster["failed"])

        slower_ok = rate_verdict(100.0, 93.0, band_pct=2.0, max_slower_pct=5.0)
        self.assertEqual(slower_ok["verdict"], "slower")
        self.assertAlmostEqual(slower_ok["beyond_band_pct"], 5.0)
        self.assertFalse(slower_ok["failed"])

        slower_fail = rate_verdict(100.0, 92.9, band_pct=2.0, max_slower_pct=5.0)
        self.assertEqual(slower_fail["verdict"], "slower")
        self.assertTrue(slower_fail["failed"])

    def test_extract_rates_server_timings_and_fallback(self):
        rec = {
            "wall_ms": 500.0,
            "timings": {"prompt_n": 100, "prompt_ms": 200.0},
            "usage": {"prompt_tokens": 100, "completion_tokens": 30},
        }
        pr, gr, src = extract_rates(rec)
        self.assertAlmostEqual(pr, 500.0)
        self.assertAlmostEqual(gr, 100.0)
        self.assertEqual(src, "prompt:server_timings,gen:client_wall")

        fallback = {
            "wall_ms": 400.0,
            "server_timing": {"ttft": 100.0},
            "usage": {"prompt_tokens": 50, "completion_tokens": 20},
        }
        pr2, gr2, src2 = extract_rates(fallback)
        self.assertAlmostEqual(pr2, 500.0)
        self.assertAlmostEqual(gr2, 50.0)
        self.assertEqual(src2, "prompt:client_wall,gen:client_wall")
        self.assertTrue(math.isfinite(pr2) and math.isfinite(gr2))


if __name__ == "__main__":
    unittest.main()
