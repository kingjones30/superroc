"""HTTP/1.1 client, SSE streaming reassembly, timeouts, and error parsing."""

from __future__ import annotations

import http.client
import json
import os
import ssl
import time
from typing import Any
from urllib.parse import urlsplit

MAX_SNIPPET = 200
DONE_SENTINEL = "[DONE]"


def clip(text: str, limit: int = MAX_SNIPPET) -> str:
    if len(text) <= limit:
        return text
    return text[:limit]


def first_diff_index(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    for i in range(limit):
        if a[i] != b[i]:
            return i
    return limit if len(a) != len(b) else -1


def parse_server_timing(header_val: str | None) -> dict[str, float]:
    out: dict[str, float] = {}
    if not header_val:
        return out
    for part in header_val.split(","):
        segs = [s.strip() for s in part.split(";") if s.strip()]
        if not segs:
            continue
        name = segs[0]
        for seg in segs[1:]:
            if seg.startswith("dur="):
                try:
                    out[name] = float(seg[4:])
                except ValueError:
                    pass
    return out


def _open_conn(base_url: str, timeout: float) -> tuple[http.client.HTTPConnection, str]:
    parts = urlsplit(base_url)
    host = parts.hostname or "127.0.0.1"
    port = parts.port or (443 if parts.scheme == "https" else 80)
    prefix = parts.path.rstrip("/")
    if parts.scheme == "https":
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(
            host, port, timeout=timeout, context=ssl.create_default_context()
        )
    else:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
    return conn, prefix


def _headers(api_key: str | None) -> dict[str, str]:
    hdrs = {"Content-Type": "application/json", "Accept": "application/json"}
    token = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
    if token:
        hdrs["Authorization"] = f"Bearer {token}"
    return hdrs


def _merge_tool_deltas(
    acc: dict[int, dict[str, Any]], deltas: list[dict[str, Any]]
) -> None:
    for d in deltas:
        idx = int(d.get("index", 0))
        call = acc.setdefault(
            idx,
            {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
        )
        if d.get("id"):
            call["id"] = str(d["id"])
        if d.get("type"):
            call["type"] = str(d["type"])
        fn = d.get("function") or {}
        if fn.get("name"):
            call["function"]["name"] += str(fn["name"])
        if fn.get("arguments"):
            call["function"]["arguments"] += str(fn["arguments"])


def _normalize_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not tools:
        return []
    norm = []
    for t in tools:
        fn = t.get("function") or {}
        norm.append(
            {
                "type": t.get("type", "function"),
                "function": {
                    "name": fn.get("name", ""),
                    "arguments": fn.get("arguments", ""),
                },
            }
        )
    return norm


def _parse_buffered(data: dict[str, Any], is_chat: bool) -> dict[str, Any]:
    choices = data.get("choices") or []
    choice = choices[0] if choices else {}
    if is_chat:
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        tools = _normalize_tools(msg.get("tool_calls"))
    else:
        content = choice.get("text") or ""
        reasoning = ""
        tools = []
    return {
        "content": content,
        "reasoning": reasoning,
        "tool_calls": tools,
        "finish_reason": choice.get("finish_reason"),
        "usage": data.get("usage") or {},
        "timings": data.get("timings") or {},
    }


def _read_sse(resp: http.client.HTTPResponse, is_chat: bool, t0: float) -> dict[str, Any]:
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_acc: dict[int, dict[str, Any]] = {}
    finish_reason: str | None = None
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    saw_done = False
    events_after_done = 0
    first_token_ms: float | None = None
    parse_error: str | None = None

    while True:
        raw_line = resp.readline()
        if not raw_line:
            break
        line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if saw_done:
            events_after_done += 1
            continue
        if payload == DONE_SENTINEL:
            saw_done = True
            continue
        try:
            chunk = json.loads(payload)
        except json.JSONDecodeError as exc:
            parse_error = f"invalid SSE JSON: {exc}"
            continue
        if isinstance(chunk.get("usage"), dict):
            usage = chunk["usage"]
        if isinstance(chunk.get("timings"), dict):
            timings = chunk["timings"]
        for choice in chunk.get("choices") or []:
            if is_chat:
                delta = choice.get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or ""
                tc = delta.get("tool_calls") or []
                if (c or r or tc) and first_token_ms is None:
                    first_token_ms = (time.monotonic() - t0) * 1000.0
                if c:
                    content_parts.append(c)
                if r:
                    reasoning_parts.append(r)
                if tc:
                    _merge_tool_deltas(tool_acc, tc)
            else:
                txt = choice.get("text") or ""
                if txt and first_token_ms is None:
                    first_token_ms = (time.monotonic() - t0) * 1000.0
                if txt:
                    content_parts.append(txt)
            if choice.get("finish_reason") is not None:
                finish_reason = choice["finish_reason"]

    ordered_tools = _normalize_tools([tool_acc[k] for k in sorted(tool_acc)])
    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": ordered_tools,
        "finish_reason": finish_reason,
        "usage": usage,
        "timings": timings,
        "saw_done": saw_done,
        "events_after_done": events_after_done,
        "client_ttft_ms": first_token_ms,
        "parse_error": parse_error,
    }


def post_json(
    base_url: str,
    path: str,
    body: dict[str, Any] | bytes | str,
    *,
    timeout: float = 120.0,
    api_key: str | None = None,
    stream: bool = False,
    retries: int = 0,
) -> dict[str, Any]:
    """Send a POST request. Retries only on transport error when retries > 0."""
    is_chat = path.endswith("/chat/completions")
    if isinstance(body, bytes):
        raw_body = body
    elif isinstance(body, str):
        raw_body = body.encode("utf-8")
    else:
        raw_body = json.dumps(body, ensure_ascii=False).encode("utf-8")

    last_err: str | None = None
    for attempt in range(retries + 1):
        t0 = time.monotonic()
        conn, prefix = _open_conn(base_url, timeout)
        full_path = f"{prefix}{path}" if path.startswith("/") else f"{prefix}/{path}"
        try:
            conn.request("POST", full_path, body=raw_body, headers=_headers(api_key))
            resp = conn.getresponse()
            status = resp.status
            req_id = resp.getheader("X-Request-ID")
            srv_timing = parse_server_timing(resp.getheader("Server-Timing"))
            if stream and status == 200:
                parsed = _read_sse(resp, is_chat, t0)
                wall_ms = (time.monotonic() - t0) * 1000.0
                return {
                    "ok": status == 200 and parsed.get("parse_error") is None,
                    "status": status,
                    "request_id": req_id,
                    "wall_ms": round(wall_ms, 3),
                    "server_timing": srv_timing,
                    **parsed,
                }
            raw_resp = resp.read()
            wall_ms = (time.monotonic() - t0) * 1000.0
            try:
                data = json.loads(raw_resp.decode("utf-8", errors="replace"))
            except json.JSONDecodeError as exc:
                return {
                    "ok": False,
                    "status": status,
                    "request_id": req_id,
                    "wall_ms": round(wall_ms, 3),
                    "server_timing": srv_timing,
                    "raw_error": clip(raw_resp.decode("utf-8", errors="replace")),
                    "parse_error": f"invalid JSON: {exc}",
                    "content": "",
                    "reasoning": "",
                    "tool_calls": [],
                    "finish_reason": None,
                    "usage": {},
                    "timings": {},
                }
            if status != 200:
                return {
                    "ok": False,
                    "status": status,
                    "request_id": req_id,
                    "wall_ms": round(wall_ms, 3),
                    "server_timing": srv_timing,
                    "error_body": data,
                    "content": "",
                    "reasoning": "",
                    "tool_calls": [],
                    "finish_reason": None,
                    "usage": {},
                    "timings": {},
                }
            parsed = _parse_buffered(data, is_chat)
            return {
                "ok": True,
                "status": status,
                "request_id": req_id,
                "wall_ms": round(wall_ms, 3),
                "server_timing": srv_timing,
                **parsed,
            }
        except (OSError, http.client.HTTPException) as exc:
            last_err = str(exc)
            if attempt < retries:
                time.sleep(0.25 * (attempt + 1))
                continue
            wall_ms = (time.monotonic() - t0) * 1000.0
            return {
                "ok": False,
                "status": 0,
                "request_id": None,
                "wall_ms": round(wall_ms, 3),
                "server_timing": {},
                "transport_error": last_err,
                "content": "",
                "reasoning": "",
                "tool_calls": [],
                "finish_reason": None,
                "usage": {},
                "timings": {},
            }
        finally:
            conn.close()
    raise RuntimeError(f"unreachable: {last_err}")


def reply_signature(rec: dict[str, Any]) -> tuple[str, str, str]:
    """Byte-exact comparison tuple for content, reasoning, and tool calls."""
    tools_json = json.dumps(rec.get("tool_calls") or [], sort_keys=True, ensure_ascii=False)
    return (rec.get("content") or "", rec.get("reasoning") or "", tools_json)


def is_valid_nonempty(rec: dict[str, Any]) -> bool:
    if rec.get("status") != 200 or not rec.get("ok"):
        return False
    return bool(rec.get("content") or rec.get("reasoning") or rec.get("tool_calls"))
