"""All nine release-gate verification stages."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from gate_http import clip, first_diff_index, is_valid_nonempty, post_json, reply_signature
from gate_noise import aa_band_pct, extract_rates, median_finite, rate_verdict


def build_request(
    item: dict[str, Any],
    model: str,
    *,
    temperature: float = 0.0,
    seed: int | None = 42,
    max_tokens: int | None = None,
    stream: bool = False,
    cache_prompt: bool | None = None,
    extra_user_turn: str | None = None,
) -> tuple[str, dict[str, Any]]:
    if "messages" in item:
        path = "/v1/chat/completions"
        msgs = [dict(m) for m in item["messages"]]
        if extra_user_turn is not None:
            msgs.append({"role": "user", "content": extra_user_turn})
        body: dict[str, Any] = {"model": model, "messages": msgs, "temperature": temperature}
    elif "prompt" in item:
        path = "/v1/completions"
        prompt = str(item["prompt"])
        if extra_user_turn is not None:
            prompt = f"{prompt}\n{extra_user_turn}"
        body = {"model": model, "prompt": prompt, "temperature": temperature}
    else:
        raise ValueError(f"prompt item {item.get('id')!r} needs 'messages' or 'prompt'")

    if seed is not None:
        body["seed"] = seed
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if stream:
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
    if cache_prompt is not None:
        body["cache_prompt"] = cache_prompt
    return path, body


def _rec_summary(stage: str, pid: str, side: str, label: str, rec: dict[str, Any]) -> dict[str, Any]:
    return {
        "stage": stage,
        "id": pid,
        "side": side,
        "label": label,
        "status": rec.get("status"),
        "ok": rec.get("ok"),
        "request_id": rec.get("request_id"),
        "wall_ms": rec.get("wall_ms"),
        "finish_reason": rec.get("finish_reason"),
        "usage": rec.get("usage"),
        "timings": rec.get("timings"),
        "server_timing": rec.get("server_timing"),
        "content_len": len(rec.get("content") or ""),
        "reasoning_len": len(rec.get("reasoning") or ""),
        "tool_calls_count": len(rec.get("tool_calls") or []),
    }


def stage_repeat(cfg: dict[str, Any], prompts: list[dict[str, Any]]) -> dict[str, Any]:
    records, compared, different = [], 0, 0
    n = cfg["repeat"]
    item = prompts[0]
    pid = str(item["id"])
    path, body = build_request(item, cfg["model_a"], temperature=0.0, max_tokens=cfg["max_tokens"])
    base = post_json(cfg["url_a"], path, body, timeout=cfg["timeout"], api_key=cfg["api_key"])
    records.append(_rec_summary("repeat", pid, "A", "run_0", base))
    for i in range(1, n):
        cur = post_json(cfg["url_a"], path, body, timeout=cfg["timeout"], api_key=cfg["api_key"])
        records.append(_rec_summary("repeat", pid, "A", f"run_{i}", cur))
        if is_valid_nonempty(base) and is_valid_nonempty(cur):
            compared += 1
            if reply_signature(base) != reply_signature(cur):
                different += 1
    passed = compared > 0 and compared == max(0, n - 1) and different == 0
    return {"name": "repeat", "passed": passed, "compared": compared, "different": different,
            "detail": f"runs={n} prompt={pid}", "records": records}


def stage_ab(cfg: dict[str, Any], prompts: list[dict[str, Any]]) -> dict[str, Any]:
    records, compared, different = [], 0, 0
    first_diff: dict[str, Any] | None = None
    for item in prompts:
        pid = str(item["id"])
        pa, ba = build_request(item, cfg["model_a"], temperature=0.0, max_tokens=cfg["max_tokens"])
        pb, bb = build_request(item, cfg["model_b"], temperature=0.0, max_tokens=cfg["max_tokens"])
        ra = post_json(cfg["url_a"], pa, ba, timeout=cfg["timeout"], api_key=cfg["api_key"])
        rb = post_json(cfg["url_b"], pb, bb, timeout=cfg["timeout"], api_key=cfg["api_key"])
        records.append(_rec_summary("ab", pid, "A", "greedy", ra))
        records.append(_rec_summary("ab", pid, "B", "greedy", rb))
        if is_valid_nonempty(ra) and is_valid_nonempty(rb):
            compared += 1
            if reply_signature(ra) != reply_signature(rb):
                different += 1
                if first_diff is None:
                    ta, tb = ra.get("content") or "", rb.get("content") or ""
                    first_diff = {"id": pid, "index": first_diff_index(ta, tb),
                                  "a": clip(ta), "b": clip(tb)}
    detail = "all_identical"
    if first_diff:
        detail = f"first_diff={first_diff['id']}@{first_diff['index']} a={first_diff['a']!r} b={first_diff['b']!r}"
    passed = compared > 0 and compared == len(prompts) and different == 0
    return {"name": "ab", "passed": passed, "compared": compared, "different": different,
            "detail": detail, "first_diff": first_diff, "records": records}


def _cached_share(
    rec: dict[str, Any], prefix: dict[str, Any] | None = None
) -> tuple[float | None, str]:
    """Reused-token share; `prefix` is the earlier request whose prompt is the
    reusable prefix, so an extended prompt is not penalized for its own new
    suffix (the server documents that the suffix is processed, not reused)."""
    timings = rec.get("timings") or {}
    usage = rec.get("usage") or {}
    if "cache_n" in timings and "prompt_n" in timings:
        reused, total = float(timings["cache_n"]), float(timings["cache_n"]) + float(timings["prompt_n"])
    elif "cached_tokens" in usage and "prompt_tokens" in usage:
        reused, total = float(usage["cached_tokens"]), float(usage["prompt_tokens"])
    else:
        return None, "unavailable"
    kind, limit = "whole_prompt", total
    if prefix is not None:
        pt = (prefix.get("usage") or {}).get("prompt_tokens")
        if isinstance(pt, (int, float)) and 0 < float(pt) <= total:
            kind, limit = "reusable_prefix", float(pt)
    return (reused / limit, kind) if limit > 0 else (None, "unavailable")


def stage_cache(cfg: dict[str, Any], prompts: list[dict[str, Any]]) -> dict[str, Any]:
    records, compared, different, low_cache = [], 0, 0, 0
    min_cached = cfg["min_cached"]
    for item in prompts:
        pid = str(item["id"])
        p1, b_cold = build_request(item, cfg["model_a"], temperature=0.0, max_tokens=cfg["max_tokens"], cache_prompt=False)
        p2, b_warm = build_request(item, cfg["model_a"], temperature=0.0, max_tokens=cfg["max_tokens"], cache_prompt=True)
        p3, b_ext_warm = build_request(item, cfg["model_a"], temperature=0.0, max_tokens=cfg["max_tokens"], cache_prompt=True, extra_user_turn="Continue briefly.")
        p4, b_ext_cold = build_request(item, cfg["model_a"], temperature=0.0, max_tokens=cfg["max_tokens"], cache_prompt=False, extra_user_turn="Continue briefly.")
        r_cold = post_json(cfg["url_a"], p1, b_cold, timeout=cfg["timeout"], api_key=cfg["api_key"])
        r_warm = post_json(cfg["url_a"], p2, b_warm, timeout=cfg["timeout"], api_key=cfg["api_key"])
        r_ext_w = post_json(cfg["url_a"], p3, b_ext_warm, timeout=cfg["timeout"], api_key=cfg["api_key"])
        r_ext_c = post_json(cfg["url_a"], p4, b_ext_cold, timeout=cfg["timeout"], api_key=cfg["api_key"])
        for lbl, rec in (("cold", r_cold), ("warm", r_warm), ("ext_warm", r_ext_w), ("ext_cold", r_ext_c)):
            records.append(_rec_summary("cache", pid, "A", lbl, rec))
        for left, right in ((r_cold, r_warm), (r_ext_c, r_ext_w)):
            if is_valid_nonempty(left) and is_valid_nonempty(right):
                compared += 1
                if reply_signature(left) != reply_signature(right):
                    different += 1
        share_kinds: set[str] = set()
        for rec, src in ((r_warm, r_cold), (r_ext_w, r_warm)):
            share, kind = _cached_share(rec, src)
            share_kinds.add(kind)
            if share is None or share < min_cached:
                low_cache += 1
    passed = compared > 0 and compared == 2 * len(prompts) and different == 0 and low_cache == 0
    return {"name": "cache", "passed": passed, "compared": compared, "different": different,
            "detail": f"low_cache={low_cache} min_cached={min_cached} share_of={sorted(share_kinds)}", "records": records}


def stage_stream(cfg: dict[str, Any], prompts: list[dict[str, Any]]) -> dict[str, Any]:
    records, compared, different, proto_err = [], 0, 0, 0
    for item in prompts:
        pid = str(item["id"])
        p1, b_buf = build_request(item, cfg["model_a"], temperature=0.0, max_tokens=cfg["max_tokens"], stream=False)
        p2, b_str = build_request(item, cfg["model_a"], temperature=0.0, max_tokens=cfg["max_tokens"], stream=True)
        rb = post_json(cfg["url_a"], p1, b_buf, timeout=cfg["timeout"], api_key=cfg["api_key"], stream=False)
        rs = post_json(cfg["url_a"], p2, b_str, timeout=cfg["timeout"], api_key=cfg["api_key"], stream=True)
        records.append(_rec_summary("stream", pid, "A", "buffered", rb))
        records.append(_rec_summary("stream", pid, "A", "stream", rs))
        if not rs.get("saw_done") or rs.get("events_after_done", 0) != 0:
            proto_err += 1
        if is_valid_nonempty(rb) and is_valid_nonempty(rs):
            compared += 1
            if reply_signature(rb) != reply_signature(rs):
                different += 1
    passed = compared > 0 and compared == len(prompts) and different == 0 and proto_err == 0
    return {"name": "stream", "passed": passed, "compared": compared, "different": different,
            "detail": f"proto_err={proto_err}", "records": records}


def stage_concurrency(cfg: dict[str, Any], prompts: list[dict[str, Any]]) -> dict[str, Any]:
    records, compared, different = [], 0, 0
    k = cfg["concurrency"]
    selected = [prompts[i % len(prompts)] for i in range(k)]
    solo: dict[str, dict[str, Any]] = {}
    for item in prompts[:k]:
        pid = str(item["id"])
        p, b = build_request(item, cfg["model_a"], temperature=0.0, max_tokens=cfg["max_tokens"])
        r = post_json(cfg["url_a"], p, b, timeout=cfg["timeout"], api_key=cfg["api_key"])
        solo[pid] = r
        records.append(_rec_summary("concurrency", pid, "A", "solo", r))

    def send_one(item: dict[str, Any]) -> dict[str, Any]:
        p, b = build_request(item, cfg["model_a"], temperature=0.0, max_tokens=cfg["max_tokens"])
        return post_json(cfg["url_a"], p, b, timeout=cfg["timeout"], api_key=cfg["api_key"])

    for mode, batch in (("identical", [prompts[0]] * k), ("different", selected)):
        with ThreadPoolExecutor(max_workers=k) as pool:
            results = list(pool.map(send_one, batch))
        for idx, (item, rec) in enumerate(zip(batch, results)):
            pid = str(item["id"])
            records.append(_rec_summary("concurrency", pid, "A", f"{mode}_{idx}", rec))
            ref = solo[pid]
            if is_valid_nonempty(ref) and is_valid_nonempty(rec):
                compared += 1
                if reply_signature(ref) != reply_signature(rec):
                    different += 1
    passed = compared > 0 and compared == 2 * k and different == 0
    return {"name": "concurrency", "passed": passed, "compared": compared, "different": different,
            "detail": f"k={k}", "records": records}


def stage_sampled(cfg: dict[str, Any], prompts: list[dict[str, Any]]) -> dict[str, Any]:
    records, compared, different, seed_diffs = [], 0, 0, 0
    temp = cfg["temperature"]
    for item in prompts:
        pid = str(item["id"])
        p1, b1 = build_request(item, cfg["model_a"], temperature=temp, seed=101, max_tokens=cfg["max_tokens"])
        p2, b2 = build_request(item, cfg["model_a"], temperature=temp, seed=202, max_tokens=cfg["max_tokens"])
        r1a = post_json(cfg["url_a"], p1, b1, timeout=cfg["timeout"], api_key=cfg["api_key"])
        r1b = post_json(cfg["url_a"], p1, b1, timeout=cfg["timeout"], api_key=cfg["api_key"])
        r2 = post_json(cfg["url_a"], p2, b2, timeout=cfg["timeout"], api_key=cfg["api_key"])
        for lbl, rec in (("seed101_a", r1a), ("seed101_b", r1b), ("seed202", r2)):
            records.append(_rec_summary("sampled", pid, "A", lbl, rec))
        if is_valid_nonempty(r1a) and is_valid_nonempty(r1b) and is_valid_nonempty(r2):
            compared += 1
            if reply_signature(r1a) != reply_signature(r1b):
                different += 1
            if reply_signature(r1a) != reply_signature(r2):
                seed_diffs += 1
    passed = compared > 0 and compared == len(prompts) and different == 0 and seed_diffs > 0
    return {"name": "sampled", "passed": passed, "compared": compared, "different": different,
            "detail": f"temp={temp} seed_diffs={seed_diffs}", "records": records}


def _ends_inside_tag(text: str, tags: list[str]) -> bool:
    for tag in tags:
        for i in range(1, len(tag)):
            if text.endswith(tag[:i]):
                return True
    return False


def stage_cut(cfg: dict[str, Any], prompts: list[dict[str, Any]], tags: list[str]) -> dict[str, Any]:
    records, compared, different = [], 0, 0
    lengths = cfg["cut_lengths"]
    for item in prompts:
        pid = str(item["id"])
        for m in lengths:
            p, b = build_request(item, cfg["model_a"], temperature=0.0, max_tokens=m)
            rec = post_json(cfg["url_a"], p, b, timeout=cfg["timeout"], api_key=cfg["api_key"])
            records.append(_rec_summary("cut", pid, "A", f"len_{m}", rec))
            if is_valid_nonempty(rec):
                compared += 1
                combined = (rec.get("reasoning") or "") + (rec.get("content") or "")
                if rec.get("finish_reason") != "length" or _ends_inside_tag(combined, tags):
                    different += 1
    passed = compared > 0 and compared == len(prompts) * len(lengths) and different == 0
    return {"name": "cut", "passed": passed, "compared": compared, "different": different,
            "detail": f"lengths={lengths} tags={len(tags)}", "records": records}


def stage_errors(cfg: dict[str, Any], bad_cases: list[dict[str, Any]]) -> dict[str, Any]:
    records, compared, different = [], 0, 0
    for idx, case in enumerate(bad_cases):
        cid = str(case.get("id", f"bad_{idx}"))
        path = str(case.get("path", "/v1/chat/completions"))
        if "expected_status" not in case:
            raise SystemExit(f"errors case {cid!r} has no expected_status")
        expected = int(case["expected_status"])
        body = case.get("raw_body") if "raw_body" in case else case.get("body", {})
        rec = post_json(cfg["url_a"], path, body, timeout=cfg["timeout"], api_key=cfg["api_key"])
        records.append(_rec_summary("errors", cid, "A", f"expect_{expected}", rec))
        if rec.get("status", 0) > 0:
            compared += 1
            err_obj = rec.get("error_body")
            is_err_json = isinstance(err_obj, dict) and isinstance(err_obj.get("error"), dict)
            if rec.get("status") != expected or not is_err_json:
                different += 1
    passed = compared > 0 and compared == len(bad_cases) and different == 0
    return {"name": "errors", "passed": passed, "compared": compared, "different": different,
            "detail": f"cases={len(bad_cases)}", "records": records}


def stage_speed(cfg: dict[str, Any], prompts: list[dict[str, Any]]) -> dict[str, Any]:
    records, compared, different = [], 0, 0
    rounds = cfg["rounds"]
    max_slower = cfg["max_slower"]
    timing_sources: set[str] = set()
    verdicts: list[dict[str, Any]] = []

    def run_side(side: str, item: dict[str, Any], tag: str) -> dict[str, Any]:
        url = cfg["url_a"] if side == "A" else cfg["url_b"]
        model = cfg["model_a"] if side == "A" else cfg["model_b"]
        p, b = build_request(item, model, temperature=0.0, max_tokens=cfg["max_tokens"], cache_prompt=False)
        rec = post_json(url, p, b, timeout=cfg["timeout"], api_key=cfg["api_key"])
        records.append(_rec_summary("speed", str(item["id"]), side, tag, rec))
        return rec

    for item in prompts:
        pid = str(item["id"])
        aa_p1, aa_p2, aa_g1, aa_g2 = [], [], [], []
        for r in range(rounds):
            for idx_half, half in enumerate((0, 1, 1, 0)):
                rec = run_side("A", item, f"aa_r{r}_{idx_half}")
                pr, gr, src = extract_rates(rec)
                timing_sources.add(src)
                if pr:
                    (aa_p1 if half == 0 else aa_p2).append(pr)
                if gr:
                    (aa_g1 if half == 0 else aa_g2).append(gr)

        ab_pa, ab_pb, ab_ga, ab_gb = [], [], [], []
        for r in range(rounds):
            for step, side in enumerate(("A", "B", "B", "A")):
                rec = run_side(side, item, f"ab_r{r}_{step}_{side}")
                pr, gr, src = extract_rates(rec)
                timing_sources.add(src)
                if pr:
                    (ab_pa if side == "A" else ab_pb).append(pr)
                if gr:
                    (ab_ga if side == "A" else ab_gb).append(gr)

        for metric, a1, a2, sa, sb in (
            ("prompt_tps", aa_p1, aa_p2, ab_pa, ab_pb),
            ("gen_tps", aa_g1, aa_g2, ab_ga, ab_gb),
        ):
            ma, mb = median_finite(sa), median_finite(sb)
            if ma is None or mb is None or not a1 or not a2:
                continue
            band = aa_band_pct(a1, a2)
            v = rate_verdict(ma, mb, band, max_slower)
            compared += 1
            if v["failed"]:
                different += 1
            verdicts.append({"id": pid, "metric": metric, **v})

    # Both rates of every prompt must have produced a verdict: a prompt whose
    # replies carried no usable counts is a failed measurement, not a pass.
    passed = compared == 2 * len(prompts) and compared > 0 and different == 0
    return {"name": "speed", "passed": passed, "compared": compared, "different": different,
            "detail": f"rounds={rounds} sources={sorted(timing_sources)} slower_fail={different}",
            "timing_sources": sorted(timing_sources), "verdicts": verdicts, "records": records}
