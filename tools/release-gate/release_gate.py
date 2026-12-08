#!/usr/bin/env python3
"""Release gate: HTTP conformance and speed checks against one or two running servers."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from gate_stages import (
    stage_ab,
    stage_cache,
    stage_concurrency,
    stage_cut,
    stage_errors,
    stage_repeat,
    stage_sampled,
    stage_speed,
    stage_stream,
)

ALL_STAGES = (
    "repeat",
    "ab",
    "cache",
    "stream",
    "concurrency",
    "sampled",
    "cut",
    "errors",
    "speed",
)


def load_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{lineno}: invalid JSON: {exc}")
            if not isinstance(obj, dict):
                raise SystemExit(f"{path}:{lineno}: expected JSON object")
            rows.append(obj)
    return rows


def load_tags(path: str) -> list[str]:
    tags: list[str] = []
    with open(path, "r", encoding="utf-8") as fh:
        for raw in fh:
            tag = raw.rstrip("\r\n")
            if tag:
                tags.append(tag)
    return tags


def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Super Roc release gate")
    ap.add_argument("--a", required=True, dest="url_a", help="Base URL for server A")
    ap.add_argument("--b", dest="url_b", help="Base URL for server B (required for ab, speed)")
    ap.add_argument("--model", help="Default model name for both A and B")
    ap.add_argument("--model-a", help="Model name for server A")
    ap.add_argument("--model-b", help="Model name for server B")
    ap.add_argument("--api-key", default=None, help="Bearer token (defaults to OPENAI_API_KEY)")
    ap.add_argument("--prompts", help="Path to prompts JSONL file")
    ap.add_argument("--tags", help="Path to control tags file (one tag per line, for cut)")
    ap.add_argument("--bad", help="Path to malformed requests JSONL file (for errors)")
    ap.add_argument("--stages", default=",".join(ALL_STAGES), help="Comma-separated stages")
    ap.add_argument("--report", required=True, help="Output JSON report path")
    ap.add_argument("--repeat", type=int, default=3, help="Repetitions for repeat stage")
    ap.add_argument("--concurrency", type=int, default=4, help="K for concurrency stage")
    ap.add_argument("--min-cached", type=float, default=0.9, help="Min cached token share")
    ap.add_argument("--temperature", type=float, default=0.7, help="Temp for sampled stage")
    ap.add_argument("--max-tokens", type=int, default=64, help="Default max_tokens")
    ap.add_argument("--cut-lengths", default="4,16,32", help="Comma-separated M lengths for cut")
    ap.add_argument("--rounds", type=int, default=3, help="ABBA rounds for speed stage")
    ap.add_argument("--max-slower", type=float, default=5.0, help="Max % slower beyond A/A band")
    ap.add_argument("--timeout", type=float, default=120.0, help="Per-request HTTP timeout (s)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    selected = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = [s for s in selected if s not in ALL_STAGES]
    if unknown:
        raise SystemExit(f"unknown stage(s): {', '.join(unknown)}")
    if not selected:
        raise SystemExit("no stages selected")

    model_a = args.model_a or args.model
    model_b = args.model_b or args.model
    if not model_a:
        raise SystemExit("--model or --model-a is required")
    if any(s in selected for s in ("ab", "speed")):
        if not args.url_b:
            raise SystemExit("--b is required for ab and speed stages")
        if not model_b:
            raise SystemExit("--model or --model-b is required for ab and speed stages")

    needs_prompts = any(s != "errors" for s in selected)
    prompts = load_jsonl(args.prompts) if (needs_prompts and args.prompts) else []
    if needs_prompts and not prompts:
        raise SystemExit("--prompts with at least one entry is required")

    tags = load_tags(args.tags) if ("cut" in selected and args.tags) else []
    if "cut" in selected and not tags:
        raise SystemExit("--tags with at least one tag is required for cut stage")

    bad_cases = load_jsonl(args.bad) if ("errors" in selected and args.bad) else []
    if "errors" in selected and not bad_cases:
        raise SystemExit("--bad with at least one case is required for errors stage")

    cut_lengths = [int(x.strip()) for x in args.cut_lengths.split(",") if x.strip()]
    cfg: dict[str, Any] = {
        "url_a": args.url_a.rstrip("/"),
        "url_b": args.url_b.rstrip("/") if args.url_b else None,
        "model_a": model_a,
        "model_b": model_b,
        "api_key": args.api_key,
        "repeat": args.repeat,
        "concurrency": args.concurrency,
        "min_cached": args.min_cached,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "cut_lengths": cut_lengths,
        "rounds": args.rounds,
        "max_slower": args.max_slower,
        "timeout": args.timeout,
    }

    stage_results: list[dict[str, Any]] = []
    all_records: list[dict[str, Any]] = []
    all_passed = True

    for name in selected:
        if name == "repeat":
            res = stage_repeat(cfg, prompts)
        elif name == "ab":
            res = stage_ab(cfg, prompts)
        elif name == "cache":
            res = stage_cache(cfg, prompts)
        elif name == "stream":
            res = stage_stream(cfg, prompts)
        elif name == "concurrency":
            res = stage_concurrency(cfg, prompts)
        elif name == "sampled":
            res = stage_sampled(cfg, prompts)
        elif name == "cut":
            res = stage_cut(cfg, prompts, tags)
        elif name == "errors":
            res = stage_errors(cfg, bad_cases)
        elif name == "speed":
            res = stage_speed(cfg, prompts)
        else:
            raise AssertionError(name)

        status_str = "PASS" if res["passed"] else "FAIL"
        print(
            f"STAGE {name}: {status_str} "
            f"compared={res['compared']} different={res['different']} {res['detail']}"
        )
        if not res["passed"]:
            all_passed = False
        all_records.extend(res.pop("records", []))
        stage_results.append(res)

    report = {
        "passed": all_passed,
        "config": {k: v for k, v in cfg.items() if k != "api_key"},
        "stages": stage_results,
        "records": all_records,
    }
    out_path = Path(args.report)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
