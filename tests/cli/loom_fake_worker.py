#!/usr/bin/env python3
"""Local Unix socket protocol fixture. Does not load a model or contact the network."""
import json
import os
from pathlib import Path
import socketserver
import sys
import time
from http.server import BaseHTTPRequestHandler

args = dict(a.split("=", 1) for a in sys.argv[1:])
model = Path(args["--model"])
socket_path = Path(args["--listen"].removeprefix("unix:"))
assert args["--model_capacity"] == "1"
assert args["--preset"] == "chat"
assert "HF_TOKEN" not in os.environ
assert socket_path.parent.stat().st_mode & 0o777 == 0o700
(model.parent / "socket").write_text(str(socket_path))
version = json.loads(model.read_text())["services"]["chat"]["version"]
assert args["--device"] == ("amdgpu" if version == 1 else "task")
if version == 2:
    assert args["--pool_backing"] == "fixed" and args["--workers"] == "1"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args):
        pass

    def reply(self, obj, status=200):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/v1/models":
            self.reply({"object": "list", "data": [{
                "id": "local/text", "context_length": 2048,
                "loom": {"kind": "text", "endpoint": "/v1/chat/completions",
                         "tokenize": True, "input_tokens": version == 2}}]})
        else:
            assert self.path in ("/health", "/ready")
            self.reply({"status": "ready"})

    def do_POST(self):
        assert "Authorization" not in self.headers and "Cookie" not in self.headers
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            return self.reply({"tokens": [123]})
        if self.path == "/detokenize":
            return self.reply({"content": "ok"})
        if self.path == "/v1/chat/completions/input_tokens":
            return self.reply({"input_tokens": 9})
        assert self.path == "/v1/chat/completions" and req["model"] == "local/text"
        if req.get("max_tokens") == 9999:
            return self.reply({"error": {"code": "context_length_exceeded"}}, 400)
        if not req.get("stream"):
            return self.reply({"choices": [{"message": {"content": "ok"}}]})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        chunks = [b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n']
        if req.get("max_tokens") != 33:
            chunks += [b'data: [DO', b'NE]\n\n']
        try:
            for data in chunks:
                self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
                self.wfile.flush()
                time.sleep(.03)
            self.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass


with socketserver.UnixStreamServer(str(socket_path), Handler) as worker:
    worker.serve_forever()
