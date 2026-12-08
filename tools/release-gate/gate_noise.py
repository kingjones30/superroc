"""Medians, A/A noise band construction, and speed verdict arithmetic."""

from __future__ import annotations

import math
import statistics
from typing import Iterable


def median_finite(values: Iterable[float]) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v)) and float(v) > 0.0]
    if not clean:
        return None
    return float(statistics.median(clean))


def pct_delta(baseline: float, candidate: float) -> float:
    """Signed percentage change of candidate relative to baseline (higher is faster)."""
    if baseline <= 0.0 or not math.isfinite(baseline) or not math.isfinite(candidate):
        raise ValueError(f"invalid rates: baseline={baseline}, candidate={candidate}")
    # Scale before dividing: (d/b)*100 rounds twice and can push an exact
    # boundary value (e.g. -7.0%) past a strict threshold; (d*100)/b is exact
    # whenever d*100 is representable, which holds for ordinary tok/s rates.
    return ((candidate - baseline) * 100.0) / baseline


def aa_band_pct(a1_samples: list[float], a2_samples: list[float]) -> float:
    """Compute symmetric A/A noise band half-width (%) from two A-side runs.

    Uses the absolute percentage difference between the medians of the two A runs,
    combined with the max relative MAD/IQR spread observed within each A run so
    single-round jitter is captured conservatively.
    """
    m1 = median_finite(a1_samples)
    m2 = median_finite(a2_samples)
    if m1 is None or m2 is None:
        raise ValueError("A/A band requires positive finite samples on both halves")
    between = abs(pct_delta(m1, m2))
    within = 0.0
    for samples, med in ((a1_samples, m1), (a2_samples, m2)):
        clean = [float(v) for v in samples if v is not None and math.isfinite(float(v)) and float(v) > 0.0]
        if len(clean) >= 2:
            mad = float(statistics.median(abs(v - med) for v in clean))
            within = max(within, (mad / med) * 100.0)
    return round(max(between, within), 4)


def rate_verdict(
    median_a: float,
    median_b: float,
    band_pct: float,
    max_slower_pct: float,
) -> dict[str, float | str | bool]:
    """Classify B vs A (higher rate = faster) against the A/A noise band.

    Verdicts:
      - 'same':   |delta_pct| <= band_pct
      - 'faster': delta_pct > band_pct
      - 'slower': delta_pct < -band_pct

    Fails only when verdict is 'slower' and the slowdown beyond the band
    ((-delta_pct) - band_pct) strictly exceeds max_slower_pct.
    """
    if band_pct < 0.0 or not math.isfinite(band_pct):
        raise ValueError(f"band_pct must be non-negative finite: {band_pct}")
    if max_slower_pct < 0.0 or not math.isfinite(max_slower_pct):
        raise ValueError(f"max_slower_pct must be non-negative finite: {max_slower_pct}")

    delta = pct_delta(median_a, median_b)
    if abs(delta) <= band_pct:
        verdict = "same"
        beyond_band = 0.0
    elif delta > band_pct:
        verdict = "faster"
        beyond_band = delta - band_pct
    else:
        verdict = "slower"
        beyond_band = (-delta) - band_pct

    failed = verdict == "slower" and beyond_band > max_slower_pct
    return {
        "median_a": round(median_a, 4),
        "median_b": round(median_b, 4),
        "delta_pct": round(delta, 4),
        "band_pct": round(band_pct, 4),
        "beyond_band_pct": round(beyond_band, 4),
        "verdict": verdict,
        "failed": failed,
    }


def extract_rates(rec: dict) -> tuple[float | None, float | None, str]:
    """Return (prompt_tok_per_s, gen_tok_per_s, timing_source).

    Uses documented `timings.prompt_n` and `timings.prompt_ms` when present for
    prompt rate. Because docs/SERVER.md does not name a decode-duration field,
    generation rate degrades to client wall time (wall_ms minus prompt_ms or
    client_ttft_ms when available, else total wall_ms).
    """
    timings = rec.get("timings") or {}
    usage = rec.get("usage") or {}
    wall_ms = float(rec.get("wall_ms") or 0.0)
    ttft_ms = rec.get("client_ttft_ms")
    srv_ttft = (rec.get("server_timing") or {}).get("ttft")

    prompt_n = timings.get("prompt_n")
    if prompt_n is None:
        prompt_n = usage.get("prompt_tokens")
    prompt_ms = timings.get("prompt_ms")

    prompt_rate: float | None = None
    prompt_src = "client_wall"
    if (
        isinstance(prompt_n, (int, float))
        and prompt_n > 0
        and isinstance(prompt_ms, (int, float))
        and prompt_ms > 0
    ):
        prompt_rate = (float(prompt_n) / float(prompt_ms)) * 1000.0
        prompt_src = "server_timings"
    elif isinstance(prompt_n, (int, float)) and prompt_n > 0:
        ref_ms = srv_ttft if (srv_ttft and srv_ttft > 0) else (ttft_ms if (ttft_ms and ttft_ms > 0) else wall_ms)
        if ref_ms and ref_ms > 0:
            prompt_rate = (float(prompt_n) / float(ref_ms)) * 1000.0

    comp_n = usage.get("completion_tokens")
    gen_rate: float | None = None
    if isinstance(comp_n, (int, float)) and comp_n > 0 and wall_ms > 0:
        if isinstance(prompt_ms, (int, float)) and 0 < prompt_ms < wall_ms:
            decode_ms = wall_ms - float(prompt_ms)
        elif isinstance(ttft_ms, (int, float)) and 0 < ttft_ms < wall_ms:
            decode_ms = wall_ms - float(ttft_ms)
        else:
            decode_ms = wall_ms
        if decode_ms > 0:
            gen_rate = (float(comp_n) / decode_ms) * 1000.0

    source = f"prompt:{prompt_src},gen:client_wall"
    return prompt_rate, gen_rate, source
