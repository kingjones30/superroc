#!/usr/bin/env python3
"""Tests for tools/factory/build_model.py against a local HTTP server."""
import hashlib
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(ROOT, "tools", "factory", "build_model.py")
FAIL = 0

def check(ok, what):
    global FAIL
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAIL += 1

TYPES = {"F32": 0, "F16": 1, "Q4_0": 2, "Q8_0": 8, "Q5_K": 13, "Q6_K": 14, "BF16": 30,
         "Q4_0_ROCMFP4": 100, "Q4_0_ROCMFP4_FAST": 101}
BYTES = {"F32": 4, "F16": 2, "BF16": 2, "Q4_0": 18, "Q8_0": 34, "Q5_K": 176, "Q6_K": 210,
         "Q4_0_ROCMFP4": 18, "Q4_0_ROCMFP4_FAST": 17}
ELEMS = {"Q4_0": 32, "Q8_0": 32, "Q5_K": 256, "Q6_K": 256, "Q4_0_ROCMFP4": 32, "Q4_0_ROCMFP4_FAST": 32}

def tsize(ty, dims):
    if ty in ELEMS:
        return (dims[0] // ELEMS[ty]) * BYTES[ty] * (len(dims) == 1 and 1 or dims[1])
    n = 1
    for d in dims:
        n *= d
    return n * BYTES[ty]

def w_str(b, s):
    e = s.encode()
    b += struct.pack("<Q", len(e)) + e

def w_val(b, vt, v):
    b += struct.pack("<I", vt)
    if vt == 8:
        w_str(b, v)
    elif vt == 4:
        b += struct.pack("<I", v)
    elif vt == 6:
        b += struct.pack("<f", v)
    elif vt == 10:
        b += struct.pack("<Q", v)
    elif vt == 9:
        b += struct.pack("<I", 8)
        b += struct.pack("<Q", len(v))
        for s in v:
            w_str(b, s)
    else:
        raise ValueError(vt)

def write_gguf(path, arch, hp, tensors, ftype=0, chat="chat-template", extra=()):
    kv = [("general.architecture", 8, arch), ("general.file_type", 4, ftype),
          ("general.chat_template", 8, chat)]
    for k, v in hp.items():
        kv.append(("general.%s.%s" % (arch, k), 4, v))
    kv.append(("tokenizer.ggml.tokens", 9, ["tok%d" % i for i in range(hp.get("vocab_size", 8))]))
    kv += list(extra)
    h = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)))
    for k, vt, v in kv:
        w_str(h, k)
        w_val(h, vt, v)
    off = 0
    for (name, dims, ty) in tensors:
        w_str(h, name)
        h += struct.pack("<I", len(dims))
        for d in dims:
            h += struct.pack("<Q", d)
        h += struct.pack("<IQ", TYPES[ty], off)
        off += tsize(ty, dims)
    while len(h) % 32:
        h += b"\x00"
    for (name, dims, ty) in tensors:
        h += b"\x07" * tsize(ty, dims)
    with open(path, "wb") as f:
        f.write(bytes(h))

STUB = r'''#!/usr/bin/env python3
import hashlib, json, os, struct, sys
TN = {"F32": 0, "F16": 1, "Q4_0": 2, "Q8_0": 8, "Q5_K": 13, "Q6_K": 14, "BF16": 30, "Q4_0_ROCMFP4": 100, "Q4_0_ROCMFP4_FAST": 101, "G4_Q4": 120, "G4_Q4_FAST": 121}
BB = {"F32": 4, "F16": 2, "BF16": 2, "Q4_0": 18, "Q8_0": 34, "Q5_K": 176, "Q6_K": 210, "Q4_0_ROCMFP4": 18, "Q4_0_ROCMFP4_FAST": 17, "G4_Q4": 18, "G4_Q4_FAST": 17}
BE = {"Q4_0": 32, "Q8_0": 32, "Q5_K": 256, "Q6_K": 256, "Q4_0_ROCMFP4": 32, "Q4_0_ROCMFP4_FAST": 32, "G4_Q4": 32, "G4_Q4_FAST": 32}
def rd(path):
    d = open(path, "rb").read()
    assert d[:4] == b"GGUF"
    ver, nt, nkv = struct.unpack_from("<IQQ", d, 4)
    o = 24
    def gs():
        nonlocal o
        n = struct.unpack_from("<Q", d, o)[0]; o += 8
        s = d[o:o+n].decode(); o += n
        return s
    def gv(vt):
        nonlocal o
        if vt == 8: return gs()
        if vt == 9:
            et = struct.unpack_from("<I", d, o)[0]; o += 4
            cn = struct.unpack_from("<Q", d, o)[0]; o += 8
            out = []
            for _ in range(cn):
                n = struct.unpack_from("<Q", d, o)[0]; o += 8
                out.append(d[o:o+n].decode()); o += n
            return out
        f = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}[vt]
        v = struct.unpack_from("<"+f, d, o)[0]; o += struct.calcsize("<"+f)
        return v
    kv = []
    for _ in range(nkv):
        k = gs(); vt = struct.unpack_from("<I", d, o)[0]; o += 4
        kv.append((k, vt, gv(vt)))
    ts = []
    for _ in range(nt):
        nm = gs(); nd = struct.unpack_from("<I", d, o)[0]; o += 4
        dims = [struct.unpack_from("<Q", d, o+i*8)[0] for i in range(nd)]; o += 8*nd
        ty = struct.unpack_from("<I", d, o)[0]; o += 4
        off = struct.unpack_from("<Q", d, o)[0]; o += 8
        ts.append((nm, dims, ty))
    return kv, ts, o
def norm(n):
    import re
    n = re.sub(r"blk\.\d+\.", "blk.N.", n)
    return re.sub(r"\.\d+\.", ".#.", n)
def tsz(ty, dims):
    tn = [k for k, v in TN.items() if v == ty][0]
    if tn in BE:
        return (dims[0] // BE[tn]) * BB[tn] * (dims[1] if len(dims) > 1 else 1)
    n = 1
    for x in dims: n *= x
    return n * BB.get(tn, 2)
a = sys.argv[1:]
if "--dry-run" in a:
    inp = next(x for x in a if x.endswith(".gguf") and "/rehearsal/" in x)
    if os.environ.get("STUB_DRY_LOG"):
        open(os.environ["STUB_DRY_LOG"], "a").write(json.dumps({"argv": a, "size": os.path.getsize(inp), "tensors": len(rd(inp)[1])}) + "\n")
    if os.environ.get("STUB_DRY_FAIL"):
        sys.stderr.write("unknown recipe: Nope\n"); sys.exit(2)
    sys.exit(0)
part = None
if "--input-part" in a:  # the source still arrives: wait for the word that it is whole
    part = a[a.index("--input-part") + 1]; del a[a.index("--input-part"):a.index("--input-part") + 2]
    said = sys.stdin.read().split("\n")
    steps = [int(x) for x in said if x.isdigit()]
    if os.environ.get("STUB_PART_LOG"):
        open(os.environ["STUB_PART_LOG"], "a").write(json.dumps({"part": part, "steps": steps, "ok": "ok" in said}) + "\n")
    if "ok" not in said or os.environ.get("STUB_FAIL_PART"):
        sys.exit(2)
if os.environ.get("STUB_ARGV_LOG"):
    open(os.environ["STUB_ARGV_LOG"], "a").write(json.dumps(a) + "\n")
if os.environ.get("STUB_FAIL_QUANT") and "--like" in a:
    sys.exit(3)
if a[:1] == ["types"]:
    kv, ts, _ = rd(a[1])
    inv = {v: k for k, v in TN.items()}
    for nm, dims, ty in ts: print("%s\t%s" % (nm, inv.get(ty, ty)))
    sys.exit(0)
if a[:1] == ["census"] and a[2:] == ["--json"]:
    kv, ts, _ = rd(a[1])
    inv = {v: k for k, v in TN.items()}
    print(json.dumps({"tensors": {nm: inv.get(ty, str(ty)) for nm, _, ty in ts}, "n_tensors": len(ts)}))
    sys.exit(0)
like = None; reuse = None; rules = []; insha = None; im = None; prov = []; samp = []
i = 0
while i < len(a) and a[i].startswith("--"):
    if a[i] == "--like": like = a[i+1]; i += 2
    elif a[i] == "--reuse": reuse = a[i+1]; i += 2
    elif a[i] == "--input-sha256": insha = a[i+1]; i += 2
    elif a[i] == "--imatrix": im = a[i+1]; i += 2
    elif a[i] == "--provenance": prov.append(a[i+1]); i += 2
    elif a[i] == "--sampling": samp.append(a[i+1]); i += 2
    elif a[i] in ("--lora",): i += 2
    elif a[i] in ("--lora-scale",): i += 2
    elif a[i] == "--tensor-type": rules.append(a[i+1]); i += 2
    else: i += 1
inp, outp = a[i], a[i+1]
kv, ts, hlen = rd(inp)
for n in range(1, dict((k, v) for k, _, v in kv).get("split.count", 1)):  # the parts beside the first one
    ts += rd(inp.replace("-00001-of-", "-%05d-of-" % (n + 1)))[1]
kv = [x for x in kv if not x[0].startswith("split.")]
tab = {}
if like:
    for ln in open(like):
        ln = ln.rstrip("\n")
        if not ln or ln.startswith("#file_type"): continue
        p = ln.split("\t")
        if len(p) >= 2: tab[p[0].strip()] = p[1].strip()
def want(nm):
    for r in rules:
        if "=" in r:
            pat, ty = r.rsplit("=", 1)
            if pat in ("", nm) or nm.startswith(pat.lstrip("^")) or nm.endswith(pat.rstrip("$")) or pat in nm: return ty
    if nm in tab: return tab[nm]
    if norm(nm) in tab: return tab[norm(nm)]
    return None
wrong = os.environ.get("STUB_WRONG")
nts = []
for nm, dims, ty in ts:
    w = want(nm)
    if wrong and nm == wrong.split("=")[0]: w = wrong.split("=")[1]
    nid = TN.get(w, TN.get((w or "").upper(), ty)) if w else ty
    nts.append((nm, dims, nid))
for _kv in prov:
    _k, _, _v = _kv.partition("=")
    kv.append(("superroc.quant." + _k, 8, _v))
for _kv in samp:
    _k, _, _v = _kv.partition("=")
    if "general.sampling." + _k not in [x[0] for x in kv]:
        kv.append(("general.sampling." + _k,) + ((5, int(_v)) if _k == "top_k" else (6, float(_v))))
h = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(nts), len(kv)))
def ws(b, s):
    e = s.encode(); b += struct.pack("<Q", len(e)) + e
def wv(b, vt, v):
    b += struct.pack("<I", vt)
    if vt == 8: ws(b, v)
    elif vt == 4: b += struct.pack("<I", v)
    elif vt == 5: b += struct.pack("<i", v)
    elif vt == 6: b += struct.pack("<f", v)
    elif vt == 10: b += struct.pack("<Q", v)
    elif vt == 9:
        b += struct.pack("<I", 8) + struct.pack("<Q", len(v))
        for s in v: ws(b, s)
    else: raise ValueError(vt)
for k, vt, v in kv:
    ws(h, k); wv(h, vt, v)
off = 0
for nm, dims, ty in nts:
    ws(h, nm); h += struct.pack("<I", len(dims))
    for d in dims: h += struct.pack("<Q", d)
    h += struct.pack("<IQ", ty, off); off += tsz(ty, dims)
while len(h) % 32: h += b"\x00"
for nm, dims, ty in nts: h += b"\x05" * tsz(ty, dims)
open(outp, "wb").write(bytes(h))
open(outp + ".manifest.json", "w").write(json.dumps({"inputs": [inp], "output": outp}))
'''

FAKE = r'''#!/usr/bin/env python3
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
args = sys.argv
port = int(args[args.index("-p") + 1]) if "-p" in args else 18790
bad = os.environ.get("SMOKE_BAD") == "1"
class H(BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def do_GET(self):
        if self.path == "/v1/ready":
            self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
        else:
            self.send_response(404); self.end_headers()
    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n).decode())
        except Exception:
            body = {}
        msgs = body.get("messages") or []
        mx = body.get("max_tokens") or 32
        last = (msgs[-1].get("content") or "") if msgs else ""
        pt = sum(len(m.get("content") or "") for m in msgs) // 4
        if "17*23" in last:
            content = "42" if bad else "391"
        else:
            content = ("word " * max(1, mx // 5)).strip()
        usage = {"prompt_tokens": pt, "completion_tokens": mx,
                 "prompt_tokens_details": {"cached_tokens": pt}}
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        half = max(1, len(content) // 2)
        for part in (content[:half], content[half:]):
            self.wfile.write(("data: %s\n\n" % json.dumps({"choices": [{"delta": {"content": part}}]})).encode())
            self.wfile.flush()
            time.sleep(0.02)
        self.wfile.write(("data: %s\n\n" % json.dumps({"usage": usage, "choices": [{"delta": {}}]})).encode())
        self.wfile.write(b"data: [DONE]\n\n")
HTTPServer(("127.0.0.1", port), H).serve_forever()
'''

class Srv:
    META = {}
    FILES = {}
    LOG = []
    DELAY = 0
    FAIL_NEXT = 0
    def __init__(self):
        self.httpd = None
    def start(self):
        outer = self
        class H(BaseHTTPRequestHandler):
            def log_message(self, *x): pass
            def do_GET(self):
                Srv.LOG.append(self.path + "|" + (self.headers.get("Range") or ""))
                if time.sleep(0) is None: pass
                if Srv.DELAY:
                    time.sleep(Srv.DELAY)
                u = urllib.parse.urlparse(self.path)
                if u.path.startswith("/api/models/"):
                    rest = u.path[len("/api/models/"):]
                    parts = rest.split("/revision/")
                    repo = parts[0]
                    m = Srv.META.get(repo)
                    if m is None:
                        self.send_response(404); self.end_headers(); return
                    if isinstance(m, tuple):
                        self.send_response(m[0]); self.end_headers()
                        self.wfile.write(m[1])
                        return
                    data = json.dumps(m).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers(); self.wfile.write(data); return
                if u.path.startswith("/dl/") and Srv.FAIL_NEXT > 0:
                    Srv.FAIL_NEXT -= 1
                    self.send_response(503); self.end_headers(); return
                if u.path.startswith("/dl/"):
                    fn = urllib.parse.unquote(u.path[len("/dl/"):])
                    blob = Srv.FILES.get(fn)
                    if blob is None:
                        self.send_response(404); self.end_headers(); return
                    rg = self.headers.get("Range")
                    if rg:
                        s, e = rg.split("=")[1].split("-")
                        s = int(s); e = int(e) if e else len(blob) - 1
                        e = min(e, len(blob) - 1)
                        if s >= len(blob):
                            self.send_response(416); self.end_headers(); return
                        part = blob[s:e + 1]
                        self.send_response(206)
                        self.send_header("Content-Range", "bytes %d-%d/%d" % (s, e, len(blob)))
                        self.send_header("Content-Length", str(len(part)))
                        self.end_headers(); self.wfile.write(part); return
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(blob)))
                    self.end_headers(); self.wfile.write(blob); return
                self.send_response(404); self.end_headers()
        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]
        self.t = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.t.start()
        return self
    def stop(self):
        if self.httpd:
            self.httpd.shutdown()

def kv_dict_of(path):
    sys.path.insert(0, os.path.dirname(TOOL))
    import build_model as _bm
    return _bm.kv_dict(_bm.parse_gguf_header(open(path, "rb").read()))


def run_tool(args, env=None, **kw):
    e = dict(os.environ)
    if env:
        e.update(env)
    return subprocess.run([sys.executable, TOOL] + args, capture_output=True, text=True, env=e, **kw)

def bm_tensors(path):
    sys.path.insert(0, os.path.dirname(TOOL))
    import build_model
    return sorted((t["name"], t["type_name"], tuple(t["dims"])) for t in build_model.read_local_header(path)[0]["tensors"])


def stub_bin(tmp):
    p = os.path.join(tmp, "stub-quant")
    with open(p, "w") as f:
        f.write(STUB)
    os.chmod(p, 0o755)
    return p

def mkfam(fdir, name, arch, hp, tmap, **kw):
    os.makedirs(fdir, exist_ok=True)
    with open(os.path.join(fdir, name + ".types.tsv"), "w") as f:
        f.write("#file_type\t100\n")
        for k, v in tmap.items():
            f.write("%s\t%s\n" % (k, v))
    fam = {"schema": "superroc-family/1", "name": name, "arch": arch,
           "match": {"arch": arch, "hparams": dict(hp)}, "types": name + ".types.tsv",
           "reference": {"repo": "x/y", "rev": "r", "file": "f", "sha256": None},
           "imatrix": {"policy": "none"}, "mtp": {"policy": "none"},
           "drafter": {"ship": False}, "mmproj": {"ship": False},
           "file_pattern": "{title}-Q4_0-ROCmFP4.gguf",
           "serve": {"recipe": "auto", "context": kw.get("context"), "effort": kw.get("effort")},
           "notes": "t"}
    with open(os.path.join(fdir, name + ".json"), "w") as f:
        json.dump(fam, f)
    return fam

ARCH = "testarch"
HP = {"block_count": 2, "embedding_length": 256, "expert_count": 0, "expert_used_count": 0,
      "feed_forward_length": 512, "head_count": 4, "vocab_size": 8}
TENS = [("blk.0.attn.weight", [256, 256], "BF16"), ("blk.0.ffn.weight", [512, 256], "BF16"),
        ("blk.1.attn.weight", [256, 256], "BF16"), ("blk.1.ffn.weight", [512, 256], "BF16"),
        ("output.weight", [256, 256], "BF16")]
TMAP = {"blk.N.attn.weight": "Q4_0_ROCMFP4", "blk.N.ffn.weight": "Q4_0_ROCMFP4", "output.weight": "Q6_K"}

def main():
    tmp = tempfile.mkdtemp(prefix="bmtest")
    srv = Srv().start()
    api = "http://127.0.0.1:%d/api/models" % srv.port
    dl = "http://127.0.0.1:%d/dl" % srv.port
    env0 = {"BUILD_MODEL_API_BASE": api, "BUILD_MODEL_DL_BASE": dl, "BUILD_MODEL_SEG_BYTES": "4096"}
    stb = os.environ.get("SUPERROC_QUANT_BIN") or stub_bin(tmp)
    fdir = os.path.join(tmp, "fam")
    mkfam(fdir, "t1", ARCH, HP, TMAP, context=2048, effort="fast")
    # build source gguf bytes
    src = os.path.join(tmp, "src.gguf")
    write_gguf(src, ARCH, HP, TENS)
    blob = open(src, "rb").read()
    sha = hashlib.sha256(blob).hexdigest()
    Srv.META["o/m"] = {"sha": "abc123", "siblings": [{"rfilename": "model.gguf", "size": len(blob), "lfs": {"sha256": sha}}],
                       "tags": [], "cardData": {"license": "mit"}}
    Srv.FILES["model.gguf"] = blob
    env = dict(env0, BUILD_MODEL_FAMILIES=fdir, BUILD_MODEL_RATES=os.path.join(tmp, "rates.json"))
    # same-shape plan
    p1 = os.path.join(tmp, "p1.json")
    r = run_tool(["plan", "o/m", "-o", p1], env=env)
    check(r.returncode == 0 and os.path.exists(p1), "plan same-shape rc=0")
    j = json.load(open(p1))
    check(j.get("relation") == "same shape" and j.get("family") == "t1", "plan same-shape family")
    check("sibling" not in (r.stdout + r.stderr).lower() or "needs the full" not in (r.stdout + r.stderr), "plan same-shape no sibling line")
    # sibling (different block_count)
    HP2 = dict(HP, block_count=3)
    src2 = os.path.join(tmp, "src2.gguf")
    write_gguf(src2, ARCH, HP2, [("blk.0.attn.weight", [256, 256], "BF16"), ("blk.0.ffn.weight", [512, 256], "BF16"),
                                 ("blk.1.attn.weight", [256, 256], "BF16"), ("blk.1.ffn.weight", [512, 256], "BF16"),
                                 ("blk.2.attn.weight", [256, 256], "BF16"), ("blk.2.ffn.weight", [512, 256], "BF16"),
                                 ("output.weight", [256, 256], "BF16")])
    blob2 = open(src2, "rb").read()
    Srv.META["o/sib"] = {"sha": "s2", "siblings": [{"rfilename": "m.gguf", "size": len(blob2), "lfs": {"sha256": hashlib.sha256(blob2).hexdigest()}}],
                         "tags": [], "cardData": {"license": "mit"}}
    Srv.FILES["m.gguf"] = blob2
    p2 = os.path.join(tmp, "p2.json")
    r = run_tool(["plan", "o/sib", "-o", p2], env=env)
    check(r.returncode == 0 and "sibling: needs the full quality check" in (r.stdout + r.stderr), "plan sibling warns")
    # unknown arch
    src3 = os.path.join(tmp, "src3.gguf")
    write_gguf(src3, "nope", HP, TENS)
    blob3 = open(src3, "rb").read()
    Srv.META["o/unk"] = {"sha": "u", "siblings": [{"rfilename": "u.gguf", "size": len(blob3), "lfs": {"sha256": hashlib.sha256(blob3).hexdigest()}}],
                         "tags": [], "cardData": {"license": "mit"}}
    Srv.FILES["u.gguf"] = blob3
    r = run_tool(["plan", "o/unk", "-o", os.path.join(tmp, "pu.json")], env=env)
    check(r.returncode == 3 and "new family: needs an engine port" in (r.stdout + r.stderr), "plan unknown arch refused")
    # gated
    Srv.META["o/gated"] = (401, b"{}")
    r = run_tool(["plan", "o/gated", "-o", os.path.join(tmp, "pg.json")], env=env)
    check(r.returncode == 3 and "gated" in (r.stdout + r.stderr).lower(), "plan gated refused")
    # missing license
    Srv.META["o/nolic"] = {"sha": "n", "siblings": [{"rfilename": "model.gguf", "size": len(blob), "lfs": {"sha256": sha}}],
                           "tags": [], "cardData": {}}
    r = run_tool(["plan", "o/nolic", "-o", os.path.join(tmp, "pn.json")], env=env)
    check(r.returncode == 3 and "missing license" in (r.stdout + r.stderr).lower(), "plan missing license refused")
    # a conversion without a license of its own is under its base model's; a base without one changes nothing
    Srv.META["o/conv"] = dict(Srv.META["o/nolic"], tags=["base_model:quantized:o/base", "base_model:o/base"])
    Srv.META["o/base"] = {"sha": "b", "siblings": [], "tags": ["license:apache-2.0"], "cardData": {}}
    r = run_tool(["plan", "o/conv", "-o", os.path.join(tmp, "pc.json")], env=env)
    check(r.returncode == 0 and "apache-2.0, from the base model o/base" in r.stdout and json.load(open(os.path.join(tmp, "pc.json")))["license"] == "apache-2.0",
          "the base model's license is used and named: rc %s %s" % (r.returncode, (r.stdout + r.stderr)[-200:]))
    Srv.META["o/base"] = {"sha": "b", "siblings": [], "tags": [], "cardData": {}}
    r = run_tool(["plan", "o/conv", "-o", os.path.join(tmp, "pc2.json")], env=env)
    check(r.returncode == 3 and "missing license" in (r.stdout + r.stderr).lower(), "no license anywhere is still refused")
    # short disk
    envd = dict(env, BUILD_MODEL_DISK_FREE="1")
    r = run_tool(["plan", "o/m", "--work", tmp, "-o", os.path.join(tmp, "pd.json")], env=envd)
    check(r.returncode == 3 and "disk short" in (r.stdout + r.stderr).lower(), "plan short disk refused")
    # run to the end
    w1 = os.path.join(tmp, "w1")
    r = run_tool(["run", p1, "--work", w1, "--quant-bin", stb], env=env)
    check(r.returncode == 0, "run to end rc=0: %s" % (r.stderr[-500:] if r.stderr else ""))
    check(os.path.exists(os.path.join(w1, "upload")) and os.path.exists(os.path.join(w1, "intake.json")), "run writes upload+intake")
    check(os.path.exists(os.path.join(w1, "stages", "01-fetch.json")), "run receipt fetch")
    ij = json.load(open(os.path.join(w1, "intake.json")))
    check(ij.get("schema") == "superroc-intake/1" and ij["models"][0].get("context") == 2048, "intake schema+context")
    m0 = ij["models"][0]
    check(m0["model"].startswith("upload/") and m0["model"].endswith(".gguf") and list(m0["sha256"]) == [os.path.basename(m0["model"])],
          "intake names the packaged file and pins GGUF inputs only")
    check(m0["source"].startswith("https://") and "provenance" in m0.get("metadata", {}) and "native_reference" not in m0, "intake: https source, extras under metadata")
    sums = open(os.path.join(w1, "upload", "SHA256SUMS")).read()
    check("README.md" in sums and "SHA256SUMS" not in sums, "checksum file lists the card")
    check(os.path.exists(os.path.join(w1, "REVIEW.md")) and os.path.isdir(os.path.join(w1, "registry")), "run writes the review page and a registry record")
    r = run_tool(["handoff", w1], env=env)
    check(r.returncode == 4 and "NOT READY" in r.stdout and "smoke" in r.stdout, "handoff: no smoke test, not ready: %s" % r.stdout[-200:])
    # report
    r = run_tool(["report", w1], env=env)
    check(r.returncode == 0 and "total:" in r.stdout, "report prints total")
    # kill during fetch and resume
    Srv.DELAY = 0.05
    Srv.LOG = []
    wk = os.path.join(tmp, "wk")
    pk = os.path.join(tmp, "pk.json")
    shutil.copy(p1, pk)
    proc = subprocess.Popen([sys.executable, TOOL, "run", pk, "--work", wk, "--quant-bin", stb],
                            env={**os.environ, **env}, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    segs = os.path.join(wk, "fetch-segs", "model.gguf")
    # Kill once the first FINISHED segment is on disk, however slow the machine is (a fixed
    # wait killed before the fetch had started on a busy box).
    waited = time.time()
    while time.time() - waited < 60 and proc.poll() is None:
        if os.path.isdir(segs) and any(not n.endswith(".tmp") for n in os.listdir(segs)):
            break  # one finished segment (a .tmp is still being written)
        time.sleep(0.01)
    proc.kill()
    try:
        proc.wait(timeout=10)
    except Exception:
        pass
    check(os.path.isdir(segs) and len(os.listdir(segs)) >= 1, "kill leaves segs")
    mtimes = {n: os.path.getmtime(os.path.join(segs, n)) for n in os.listdir(segs)}
    nreq = len(Srv.LOG)
    Srv.DELAY = 0
    r = run_tool(["run", pk, "--work", wk, "--quant-bin", stb], env=env)
    check(r.returncode == 0, "resume after kill rc=0")
    mtimes2 = {n: os.path.getmtime(os.path.join(segs, n)) for n in os.listdir(segs)}
    same = [n for n in mtimes if n in mtimes2 and mtimes2[n] == mtimes[n]]
    check(len(same) >= 1, "resume keeps finished segments (%d kept)" % len(same))
    # the quantizer works while the source arrives; the plain command is what the receipt names
    plog = os.path.join(tmp, "part.log")
    def ahead_run(name, plan=p1, **extra):
        w = os.path.join(tmp, name)
        if os.path.exists(plog):
            os.remove(plog)
        r = run_tool(["run", plan, "--work", w, "--quant-bin", stb, "--until", "verify"], env=dict(env, STUB_PART_LOG=plog, **extra))
        said = [json.loads(ln) for ln in open(plog)] if os.path.exists(plog) else []
        rec = os.path.join(w, "stages", "03-quantize.json")
        return r, w, said, json.load(open(rec)) if os.path.exists(rec) else {}
    r, wa, said, rec = ahead_run("wa")
    check(r.returncode == 0 and rec.get("during_download") is True and "--input-part" not in rec["argv"], "the build is made during the download: %s %s" % (rec, r.stderr[-300:]))
    check(len(said) == 1 and said[0]["ok"] and said[0]["part"].endswith(".part") and said[0]["steps"] == sorted(said[0]["steps"]) and said[0]["steps"][-1] == len(blob),
          "the quantizer hears how far the download is, then that it is whole: %s" % said)
    r2 = run_tool(["run", p1, "--work", wa, "--quant-bin", stb, "--until", "verify"], env=env)
    check(r2.returncode == 0 and "quantize: cached" in r2.stdout, "a second run keeps that build: %s" % r2.stdout[-200:])
    r, wb2, said, rec = ahead_run("wa2", STUB_FAIL_PART="1")
    check(r.returncode == 0 and rec.get("during_download") is False and "not used (exit 2)" in r.stderr, "a quantizer that stops early runs again after the download: %s %s" % (rec, r.stderr[-300:]))
    check(open(os.path.join(wa, "quantized.gguf"), "rb").read() == open(os.path.join(wb2, "quantized.gguf"), "rb").read(), "both ways make the same file")
    # a source its publisher cut into parts is one source: every part is fetched, the quantizer gets the first
    def split_kv(i, n, total):
        return [("split.no", 4, i), ("split.count", 4, n), ("split.tensors.count", 4, total)]
    sibs = []
    for i, some in enumerate((TENS[:2], TENS[2:])):
        n = "BF16/cut-BF16-%05d-of-00002.gguf" % (i + 1)
        write_gguf(os.path.join(tmp, "part.gguf"), ARCH, HP, some, extra=split_kv(i, 2, len(TENS)))
        Srv.FILES[n] = open(os.path.join(tmp, "part.gguf"), "rb").read()
        sibs.append({"rfilename": n, "size": len(Srv.FILES[n]), "lfs": {"sha256": hashlib.sha256(Srv.FILES[n]).hexdigest()}})
    Srv.META["o/cut"] = {"sha": "cut1", "siblings": sibs, "tags": [], "cardData": {"license": "mit"}}
    pcut, cutlog = os.path.join(tmp, "pcut.json"), os.path.join(tmp, "cut-dry.log")
    r = run_tool(["plan", "o/cut", "-o", pcut], env=env)
    jc = json.load(open(pcut)) if r.returncode == 0 else {}
    check(r.returncode == 0 and jc.get("n_tensors") == len(TENS) and [f["file"] for f in jc.get("files", [])] == [x["rfilename"] for x in sibs]
          and jc.get("src_bytes") == sum(x["size"] for x in sibs), "plan of a split source: rc %s %s" % (r.returncode, (r.stdout + r.stderr)[-300:]))
    wcut = os.path.join(tmp, "wcut")
    r = run_tool(["run", pcut, "--work", wcut, "--quant-bin", stb, "--until", "verify"], env=dict(env, STUB_DRY_LOG=cutlog))
    rec = json.load(open(os.path.join(wcut, "stages", "03-quantize.json"))) if r.returncode == 0 else {}
    check(r.returncode == 0 and sum("cut-BF16" in x["path"] for x in rec["inputs"]) == 2 and any(a.endswith("cut-BF16-00001-of-00002.gguf") for a in rec["argv"]),
          "a split source is built: rc %s %s" % (r.returncode, (r.stdout + r.stderr)[-400:]))
    check(os.path.exists(cutlog), "the command is rehearsed on the parts' headers")
    check(bm_tensors(os.path.join(wcut, "quantized.gguf")) == bm_tensors(os.path.join(wa, "quantized.gguf")), "the build has every tensor of the whole file")
    r = run_tool(["plan", os.path.join(wcut, "source", "cut-BF16-00001-of-00002.gguf"), "-o", pcut], env=env)
    check(r.returncode == 0 and json.load(open(pcut))["n_tensors"] == len(TENS), "the first part on this disk stands for all: %s" % (r.stdout + r.stderr)[-200:])
    Srv.META["o/cut"]["siblings"] = sibs[:1]
    r = run_tool(["plan", "o/cut", "-o", pcut], env=env)
    check(r.returncode == 3 and "one of 2 parts" in r.stderr + r.stdout, "one part alone is refused: rc %s %s" % (r.returncode, (r.stdout + r.stderr)[-200:]))
    # wrong hash
    Srv.META["o/bad"] = {"sha": "b", "siblings": [{"rfilename": "bad.gguf", "size": len(blob), "lfs": {"sha256": "0" * 64}}],
                         "tags": [], "cardData": {"license": "mit"}}
    Srv.FILES["bad.gguf"] = blob
    pb = os.path.join(tmp, "pb.json")
    r = run_tool(["plan", "o/bad", "-o", pb], env=env)
    check(r.returncode == 0, "plan bad-hash ok")
    r = run_tool(["run", pb, "--work", os.path.join(tmp, "wb"), "--quant-bin", stb], env=env)
    check(r.returncode == 4, "wrong hash exit 4")
    r, wh, said, rec = ahead_run("wh", plan=pb)
    check(r.returncode == 4 and not said[0]["ok"] and not rec and sorted(n for n in os.listdir(wh) if "quantized" in n or "SHA256" in n) == [],
          "a source with another hash leaves no model: rc %s %s %s" % (r.returncode, said, os.listdir(wh)))
    # verify catches wrong type
    envw = dict(env, STUB_WRONG="blk.0.attn.weight=Q6_K")
    ww = os.path.join(tmp, "ww")
    r = run_tool(["run", p1, "--work", ww, "--quant-bin", stb], env=envw)
    check(r.returncode == 4, "verify wrong type exit 4")
    # package missing number: family without context/effort
    fdir2 = os.path.join(tmp, "fam2")
    mkfam(fdir2, "t1", ARCH, HP, TMAP)
    env2 = dict(env, BUILD_MODEL_FAMILIES=fdir2)
    p3 = os.path.join(tmp, "p3.json")
    r = run_tool(["plan", "o/m", "-o", p3], env=env2)
    check(r.returncode == 0, "plan no-numbers ok")
    w3 = os.path.join(tmp, "w3")
    r = run_tool(["run", p3, "--work", w3, "--quant-bin", stb], env=env2)
    check(r.returncode == 0, "run no-numbers ok")
    check(os.path.exists(os.path.join(w3, "MISSING.txt")), "package writes MISSING.txt")
    miss = open(os.path.join(w3, "MISSING.txt")).read() if os.path.exists(os.path.join(w3, "MISSING.txt")) else ""
    check("context" in miss and "effort" not in miss, "MISSING lists the context; an unset effort is not an open item")
    ij3 = json.load(open(os.path.join(w3, "intake.json")))
    check("context" not in ij3["models"][0], "package leaves missing number out")
    # companions: a projector published beside the model, and a draft head that only the checks need
    fdir4 = os.path.join(tmp, "fam4")
    mm, mtp = b"GGUF" + b"projector" * 300, b"GGUF" + b"drafthead" * 500
    fam4 = mkfam(fdir4, "tc", ARCH, HP, TMAP, context=32768)
    fam4["mmproj"] = {"repo": "o/comp", "file": "mmproj-x.gguf", "rev": "r1", "ship": True,
                      "sha256": hashlib.sha256(mm).hexdigest(), "size": len(mm)}
    fam4["mtp"] = {"repo": "o/comp", "file": "sub/mtp-x.gguf", "rev": "r1", "ship": False, "policy": "sidecar",
                   "sha256": hashlib.sha256(mtp).hexdigest(), "size": len(mtp), "tokens": 2}
    json.dump(fam4, open(os.path.join(fdir4, "tc.json"), "w"))
    Srv.FILES["mmproj-x.gguf"] = mm
    Srv.FILES["sub/mtp-x.gguf"] = mtp
    env4 = dict(env, BUILD_MODEL_FAMILIES=fdir4)
    p4, w4 = os.path.join(tmp, "p4.json"), os.path.join(tmp, "w4")
    r = run_tool(["plan", "o/m", "-o", p4], env=env4)
    check("companions" in r.stdout and "mmproj mmproj-x.gguf (published with the model)" in r.stdout and "mtp mtp-x.gguf (for the checks)" in r.stdout,
          "the plan lists the companions it will bring: %s" % r.stdout[-300:])
    base4 = 2 * 1024**3 + len(blob) + int(json.load(open(p4)).get("out_bytes") or 0)
    r = run_tool(["plan", "o/m", "--work", tmp, "-o", os.path.join(tmp, "p4d.json")], env=dict(env4, BUILD_MODEL_DISK_FREE=str(base4 + len(mm) + len(mtp) - 1)))
    r2 = run_tool(["plan", "o/m", "--work", tmp, "-o", os.path.join(tmp, "p4e.json")], env=dict(env4, BUILD_MODEL_DISK_FREE=str(base4 + len(mm) + len(mtp))))
    check(r.returncode == 3 and "disk short" in (r.stdout + r.stderr).lower() and r2.returncode == 0,
          "the disk check counts the companions to the byte: %s / %s" % (r.returncode, r2.returncode))
    r = run_tool(["run", p4, "--work", w4, "--quant-bin", stb], env=env4)
    check(r.returncode == 0, "run with companions ok: %s" % r.stderr[-300:])
    check(open(os.path.join(w4, "upload", "mmproj-x.gguf"), "rb").read() == mm, "a published companion lands in upload")
    check(open(os.path.join(w4, "companions", "mtp-x.gguf"), "rb").read() == mtp and not os.path.exists(os.path.join(w4, "upload", "mtp-x.gguf")),
          "a check-only companion lands beside it, not in upload")
    m4 = json.load(open(os.path.join(w4, "intake.json")))["models"][0]
    check(m4.get("mmproj") == "upload/mmproj-x.gguf" and m4.get("draft") == {"kind": "mtp", "file": "companions/mtp-x.gguf", "tokens": 2}
          and sorted(m4["sha256"]) == sorted([os.path.basename(m4["model"]), "mmproj-x.gguf", "mtp-x.gguf"]),
          "intake names both companions and pins them: %s" % json.dumps(m4)[:300])
    miss4 = open(os.path.join(w4, "MISSING.txt")).read() if os.path.exists(os.path.join(w4, "MISSING.txt")) else ""
    check("mmproj" not in miss4 and "mtp" not in miss4, "fetched companions are not open items: %r" % miss4)
    sys.path.insert(0, os.path.dirname(TOOL))
    import handoff
    check(handoff.intake_problems(json.load(open(os.path.join(w4, "intake.json"))), w4) == [], "record with companions reads cleanly")
    check("mmproj-x.gguf" in open(os.path.join(w4, "upload", "SHA256SUMS")).read(), "checksum file lists the published companion")
    # a companion whose bytes do not match its pin is not kept
    fam4["mtp"]["sha256"] = "0" * 64
    json.dump(fam4, open(os.path.join(fdir4, "tc.json"), "w"))
    w5 = os.path.join(tmp, "w5")
    r = run_tool(["run", p4, "--work", w5, "--quant-bin", stb], env=env4)
    miss5 = open(os.path.join(w5, "MISSING.txt")).read() if os.path.exists(os.path.join(w5, "MISSING.txt")) else ""
    check(not os.path.exists(os.path.join(w5, "companions", "mtp-x.gguf")) and "mtp" in miss5
          and "draft" not in json.load(open(os.path.join(w5, "intake.json")))["models"][0],
          "a companion with the wrong hash is dropped and listed as missing: %r" % miss5)
    # a fine-tune family: its importance matrix is computed from its own full-precision file
    fdir6 = os.path.join(tmp, "fam6")
    fam6 = mkfam(fdir6, "tr", ARCH, HP, TMAP, context=32768)
    fam6["imatrix"] = {"policy": "recompute"}
    json.dump(fam6, open(os.path.join(fdir6, "tr.json"), "w"))
    imtool, calib6 = os.path.join(tmp, "imtool.py"), os.path.join(tmp, "calib6.txt")
    open(imtool, "w").write("import sys\nopen(sys.argv[3], 'wb').write(b'GGUF' + open(sys.argv[2], 'rb').read())\n")
    open(calib6, "w").write("calibration text")
    env6 = dict(env, BUILD_MODEL_FAMILIES=fdir6, SUPERROC_IMATRIX_DIR=os.path.join(tmp, "imstore6"),
                SUPERROC_FACTORY_CONFIG=os.path.join(tmp, "no-config.json"))
    p6, w6 = os.path.join(tmp, "p6.json"), os.path.join(tmp, "w6")
    r = run_tool(["plan", "o/m", "-o", p6], env=env6)
    check(r.returncode == 0 and "NEEDS A TOOL" in r.stdout, "plan of a recompute family says a tool is needed: %s" % r.stdout[-300:])
    r = run_tool(["run", p6, "--work", w6, "--quant-bin", stb], env=env6)
    check(r.returncode == 3 and "SUPERROC_IMATRIX_CMD" in r.stderr, "run without the tool is refused with how to set it: %s" % r.stderr[-200:])
    env6.update(SUPERROC_IMATRIX_CMD="%s %s {model} {calib} {out}" % (sys.executable, imtool), SUPERROC_IMATRIX_CALIB=calib6)
    r = run_tool(["plan", "o/m", "-o", p6], env=env6)
    check("computed at run" in r.stdout, "plan says the matrix is computed at run")
    r = run_tool(["run", p6, "--work", w6, "--quant-bin", stb], env=env6)
    qargv = json.load(open(os.path.join(w6, "stages", "03-quantize.json")))["argv"] if os.path.exists(os.path.join(w6, "stages", "03-quantize.json")) else []
    check(r.returncode == 0 and "--imatrix" in qargv and qargv[qargv.index("--imatrix") + 1] == os.path.join(w6, "imatrix.gguf")
          and open(os.path.join(w6, "imatrix.gguf"), "rb").read() == b"GGUFcalibration text",
          "the computed matrix is what the quantizer gets: %s" % r.stderr[-300:])
    # a family whose record says where its matrix is published: the run fetches it, by hash, into the store
    fdir7 = os.path.join(tmp, "fam7")
    fam7 = mkfam(fdir7, "pm", ARCH, HP, TMAP, context=32768)
    Srv.FILES["im/imatrix.gguf"] = b"GGUF published matrix"
    sha7 = hashlib.sha256(Srv.FILES["im/imatrix.gguf"]).hexdigest()
    fam7["imatrix"] = {"policy": "required", "repo": "pub/im", "rev": "r1", "file": "im/imatrix.gguf", "sha256": sha7}
    json.dump(fam7, open(os.path.join(fdir7, "pm.json"), "w"))
    store7 = os.path.join(tmp, "imstore7")
    env7 = dict(env, BUILD_MODEL_FAMILIES=fdir7, SUPERROC_IMATRIX_DIR=store7, SUPERROC_FACTORY_CONFIG=os.path.join(tmp, "no-config.json"))
    p7, w7 = os.path.join(tmp, "p7.json"), os.path.join(tmp, "w7")
    r = run_tool(["plan", "o/m", "-o", p7], env=env7)
    check(r.returncode == 0 and "fetched at run from pub/im" in r.stdout, "plan says the matrix is fetched at run: %s" % r.stdout[-300:])
    r = run_tool(["run", p7, "--work", w7, "--quant-bin", stb, "--until", "quantize"], env=env7)
    q7 = json.load(open(os.path.join(w7, "stages", "03-quantize.json")))["argv"] if os.path.exists(os.path.join(w7, "stages", "03-quantize.json")) else []
    check(r.returncode == 0 and "--imatrix" in q7 and q7[q7.index("--imatrix") + 1] == os.path.join(store7, sha7 + ".gguf")
          and open(os.path.join(store7, sha7 + ".gguf"), "rb").read() == Srv.FILES["im/imatrix.gguf"] and not os.path.exists(os.path.join(w7, "imatrix-fetched.gguf")),
          "the published matrix is fetched into the store and given to the quantizer: rc %s %s" % (r.returncode, r.stderr[-300:]))
    fam7["imatrix"]["sha256"] = "0" * 64
    json.dump(fam7, open(os.path.join(fdir7, "pm.json"), "w"))
    w7b = os.path.join(tmp, "w7b")
    r = run_tool(["run", p7, "--work", w7b, "--quant-bin", stb, "--until", "quantize"], env=env7)
    check(r.returncode == 3 and "not the recorded one" in r.stderr and sorted(os.listdir(store7)) == [sha7 + ".gguf"],
          "a published matrix with another hash is refused and does not enter the store: rc %s %s" % (r.returncode, r.stderr[-200:]))
    fam7["imatrix"] = {"policy": "required", "repo": "pub/im", "rev": "r0", "file": "im/imatrix.gguf", "sha256": "1" * 64, "upstream": "gone"}
    json.dump(fam7, open(os.path.join(fdir7, "pm.json"), "w"))
    Srv.LOG[:] = []
    r = run_tool(["run", p7, "--work", os.path.join(tmp, "w7c"), "--quant-bin", stb, "--until", "quantize"], env=env7)
    check(r.returncode == 3 and "no longer published" in r.stderr and "imatrix-add" in r.stderr and not [l for l in Srv.LOG if "im/imatrix.gguf" in l],
          "a matrix that is gone upstream is not fetched, and the run says what to do: rc %s %s" % (r.returncode, r.stderr[-200:]))
    r = run_tool(["plan", "o/m", "-o", p7], env=env7)
    check("NO LONGER PUBLISHED" in r.stdout, "the plan says so too: %s" % r.stdout[-200:])
    fam7["source"] = {"repo": "o/m", "file_type": None, "file": None}
    json.dump(fam7, open(os.path.join(fdir7, "pm.json"), "w"))
    r = run_tool(["families-check", "--family", "pm"], env=env7)
    check(r.returncode == 4 and "MATRIX NO LONGER PUBLISHED" in r.stdout, "families-check names a matrix nobody holds: rc %s %s" % (r.returncode, r.stdout[-200:]))
    fam7["imatrix"]["sha256"] = sha7
    json.dump(fam7, open(os.path.join(fdir7, "pm.json"), "w"))
    r = run_tool(["families-check", "--family", "pm"], env=env7)
    check(r.returncode == 0 and "a copy is in this machine's store" in r.stdout, "with a copy in the store the family can be rebuilt here: rc %s %s" % (r.returncode, r.stdout[-200:]))
    # a model above the split size is packaged as real shards, and the record pins every shard
    w7 = os.path.join(tmp, "w7")
    r = run_tool(["run", p1, "--work", w7, "--quant-bin", stb], env=dict(env, BUILD_MODEL_SPLIT_BYTES="600"))
    shards = sorted(n for n in os.listdir(os.path.join(w7, "upload")) if n.endswith(".gguf")) if os.path.isdir(os.path.join(w7, "upload")) else []
    m7 = json.load(open(os.path.join(w7, "intake.json")))["models"][0] if os.path.exists(os.path.join(w7, "intake.json")) else {}
    check(r.returncode == 0 and len(shards) > 1 and all("-of-%05d.gguf" % len(shards) in n for n in shards), "a large model is packaged as shards: %s %s" % (shards, r.stderr[-200:]))
    kv7 = [kv_dict_of(os.path.join(w7, "upload", n)) for n in shards]
    check(all(k.get("split.no") == i and k.get("split.count") == len(shards) for i, k in enumerate(kv7))
          and kv7 and kv7[0].get("general.architecture") == ARCH, "every shard is a GGUF with its split keys")
    check(m7.get("model", "").endswith("-00001-of-%05d.gguf" % len(shards)) and sorted(m7.get("sha256", {})) == shards,
          "the record starts at the first shard and pins all of them")
    sys.path.insert(0, os.path.dirname(TOOL))
    import handoff as _h7
    check(_h7.intake_problems({"schema": "superroc-intake/1", "models": [dict(m7, context=32768)]}, w7) == [], "a split model's record reads cleanly")
    ups1 = os.path.join(w1, "upload")
    one = [n for n in os.listdir(ups1) if n.endswith(".gguf")]
    check(len(one) == 1 and os.path.samefile(os.path.join(ups1, one[0]), os.path.join(w1, "quantized.gguf")),
          "a model below the split size is one file, linked and not copied")
    # a second build in the same folder hands the first one to the quantizer for reuse
    fdir8, w8, p8, alog = os.path.join(tmp, "fam8"), os.path.join(tmp, "w8"), os.path.join(tmp, "p8.json"), os.path.join(tmp, "argv8.log")
    mkfam(fdir8, "t8", ARCH, HP, TMAP, context=32768)
    env8 = dict(env, BUILD_MODEL_FAMILIES=fdir8, STUB_ARGV_LOG=alog)
    run_tool(["plan", "o/m", "-o", p8], env=env8)
    r = run_tool(["run", p8, "--work", w8, "--quant-bin", stb, "--until", "quantize"], env=env8)
    quants = lambda: [json.loads(l) for l in open(alog) if '"--like"' in l]
    check(r.returncode == 0 and len(quants()) == 1 and "--reuse" not in quants()[0], "a first build has nothing to reuse")
    r = run_tool(["run", p8, "--work", w8, "--quant-bin", stb, "--until", "quantize"], env=env8)
    check("quantize: cached" in r.stdout and len(quants()) == 1, "an unchanged second run is cached")
    mkfam(fdir8, "t8", ARCH, HP, dict(TMAP, **{"output.weight": "Q8_0"}), context=32768)
    if not os.path.exists(os.path.join(w8, "quantized.gguf.manifest.json")):
        open(os.path.join(w8, "quantized.gguf.manifest.json"), "w").write("{}")
    r = run_tool(["run", p8, "--work", w8, "--quant-bin", stb, "--until", "quantize"], env=env8)
    q8 = quants()
    check(r.returncode == 0 and len(q8) == 2 and "--reuse" in q8[1] and q8[1][q8[1].index("--reuse") + 1] == os.path.join(w8, "quantized.gguf.prev"),
          "after the family's types change, the last build is handed over for reuse: %s" % (q8[-1][:6] if q8 else r.stderr[-200:]))
    rec8 = json.load(open(os.path.join(w8, "stages", "03-quantize.json")))
    check("--reuse" not in rec8["argv"] and not [n for n in os.listdir(w8) if ".prev" in n] and os.path.exists(os.path.join(w8, "quantized.gguf")),
          "the receipt keeps the plain command; the old build and its manifest are gone after a good run: %s" % [n for n in os.listdir(w8) if ".prev" in n])
    r = run_tool(["run", p8, "--work", w8, "--quant-bin", stb, "--until", "quantize"], env=env8)
    check("quantize: cached" in r.stdout and len(quants()) == 2, "the run after that is cached again")
    # a quantizer that fails keeps the last good build for the next try
    mkfam(fdir8, "t8", ARCH, HP, dict(TMAP, **{"output.weight": "Q5_K"}), context=32768)
    open(os.path.join(w8, "quantized.gguf.manifest.json"), "w").write("{}")
    good8 = open(os.path.join(w8, "quantized.gguf"), "rb").read()
    r = run_tool(["run", p8, "--work", w8, "--quant-bin", stb, "--until", "quantize"], env=dict(env8, STUB_FAIL_QUANT="1"))
    check(r.returncode != 0 and os.path.exists(os.path.join(w8, "quantized.gguf.prev")) and open(os.path.join(w8, "quantized.gguf.prev"), "rb").read() == good8
          and not json.load(open(os.path.join(w8, "stages", "03-quantize.json"))).get("ok"),
          "a failed rebuild keeps the last good build and records the failure: rc %s" % r.returncode)
    r = run_tool(["run", p8, "--work", w8, "--quant-bin", stb, "--until", "quantize"], env=env8)
    q8b = quants()
    check(r.returncode == 0 and "--reuse" in q8b[-1] and not [n for n in os.listdir(w8) if ".prev" in n]
          and json.load(open(os.path.join(w8, "stages", "03-quantize.json"))).get("ok"),
          "the next try reuses it and cleans up: %s" % [n for n in os.listdir(w8) if ".prev" in n])
    # the quantize command is rehearsed on the source's header before the source is fetched
    dlog, wreh = os.path.join(tmp, "dry.log"), os.path.join(tmp, "wreh")
    Srv.LOG[:] = []
    r = run_tool(["run", p1, "--work", wreh, "--quant-bin", stb], env=dict(env, STUB_DRY_FAIL="1", STUB_DRY_LOG=dlog))
    dry = json.loads(open(dlog).read().splitlines()[0])
    check(r.returncode == 3 and "refused before the download" in r.stderr and "unknown recipe: Nope" in r.stderr and not os.path.exists(os.path.join(wreh, "source")),
          "a build the quantizer does not take is refused before the download: rc %s %s" % (r.returncode, r.stderr[-200:]))
    check(dry["size"] == json.load(open(p1))["files"][0]["size"] and dry["tensors"] == json.load(open(p1))["n_tensors"] and "--like" in dry["argv"] and not os.path.exists(os.path.join(wreh, "rehearsal")),
          "the rehearsal has the source's header at the source's size and leaves nothing: %s" % dry)
    r = run_tool(["run", p1, "--work", wreh, "--quant-bin", stb], env=dict(env, STUB_DRY_LOG=dlog))
    check(r.returncode == 0 and "rehearsal: the quantizer takes this build" in r.stdout, "a build it takes goes on: rc %s %s" % (r.returncode, r.stderr[-200:]))
    r = run_tool(["run", p1, "--work", wreh, "--quant-bin", stb], env=dict(env, STUB_DRY_LOG=dlog))
    check(r.returncode == 0 and len(open(dlog).read().splitlines()) == 2, "nothing is rehearsed when the source is already here")
    r = run_tool(["run", p1, "--work", os.path.join(tmp, "wnoq"), "--quant-bin", os.path.join(tmp, "no-such-tool")], env=env)
    check(r.returncode == 3 and "no such quantizer" in r.stderr and not os.path.exists(os.path.join(tmp, "wnoq", "source")), "a missing quantizer is found before the download: %s" % r.stderr[-160:])
    # a file-size limit below what the run writes is refused before anything is fetched
    import resource
    hardl = resource.getrlimit(resource.RLIMIT_FSIZE)[1]
    Srv.LOG[:] = []
    r = run_tool(["run", p1, "--work", os.path.join(tmp, "wlim"), "--quant-bin", stb], env=env, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_FSIZE, (64, hardl)))
    check(r.returncode == 3 and "may not write a file larger" in r.stderr and not [l for l in Srv.LOG if l.startswith("/dl/")],
          "a file-size limit is found before the download, not after it: rc %s %s" % (r.returncode, r.stderr[-200:]))
    # the run checks the disk itself: a plan may be old or made for another disk
    w9 = os.path.join(tmp, "w9")
    r = run_tool(["run", p1, "--work", w9, "--quant-bin", stb], env=dict(env, BUILD_MODEL_DISK_FREE="1"))
    left9 = [n for n in (os.listdir(w9) if os.path.isdir(w9) else []) if n != "stages"]
    check(r.returncode == 3 and "disk short for the rest of this run" in r.stderr and not left9,
          "a run on a full disk is refused before it writes anything: rc %s %s %s" % (r.returncode, r.stderr[-160:], left9))
    r = run_tool(["run", p1, "--work", w1, "--quant-bin", stb], env=dict(env, BUILD_MODEL_DISK_FREE="1"))
    check(r.returncode == 0, "a finished folder needs no room and still runs: rc %s %s" % (r.returncode, r.stderr[-200:]))
    # a download that fails in passing is tried again; one that keeps failing ends the build with the reason
    wr, wf = os.path.join(tmp, "wr"), os.path.join(tmp, "wf")
    Srv.FAIL_NEXT = 2
    r = run_tool(["run", p1, "--work", wr, "--quant-bin", stb, "--until", "fetch"], env=dict(env, BUILD_MODEL_FETCH_BACKOFF="0"))
    check(r.returncode == 0 and r.stderr.count("fetch: HTTP 503") == 2 and Srv.FAIL_NEXT == 0, "two failed requests are retried and the fetch finishes: %s" % r.stderr[-200:])
    Srv.FAIL_NEXT = 99
    r = run_tool(["run", p1, "--work", wf, "--quant-bin", stb, "--until", "fetch"], env=dict(env, BUILD_MODEL_FETCH_BACKOFF="0", BUILD_MODEL_FETCH_TRIES="3"))
    Srv.FAIL_NEXT = 0
    check(r.returncode == 1 and "error: HTTPError: HTTP Error 503" in r.stderr and "Traceback" not in r.stderr,
          "a server that keeps failing ends the fetch with one line of reason: rc %s %s" % (r.returncode, r.stderr[-200:]))
    # batch of three where second fails
    Srv.META["o/good2"] = {"sha": "g2", "siblings": [{"rfilename": "model.gguf", "size": len(blob), "lfs": {"sha256": sha}}],
                           "tags": [], "cardData": {"license": "mit"}}
    lst = os.path.join(tmp, "list.txt")
    with open(lst, "w") as f:
        f.write("o/m\no/unk\no/good2\n")
    broot = os.path.join(tmp, "batch")
    r = run_tool(["batch", lst, "--work", broot, "--quant-bin", stb], env=env)
    check(os.path.exists(os.path.join(broot, "board.json")), "batch writes board.json")
    bj = json.load(open(os.path.join(broot, "board.json"))) if os.path.exists(os.path.join(broot, "board.json")) else {"models": []}
    oks = [m for m in bj["models"] if m["result"] == "ok"]
    bads = [m for m in bj["models"] if m["result"] != "ok"]
    check(len(oks) == 2 and len(bads) == 1, "batch 2 ok 1 failed (got %d ok %d bad)" % (len(oks), len(bads)))
    # drop-source never touches local source
    wloc = os.path.join(tmp, "wloc")
    pl = os.path.join(tmp, "pl.json")
    r = run_tool(["plan", src, "-o", pl], env=env)
    check(r.returncode == 0, "plan local ok")
    r = run_tool(["run", pl, "--work", wloc, "--quant-bin", stb, "--drop-source"], env=env)
    check(r.returncode == 0 and os.path.exists(src), "drop-source keeps local file")
    # family-from round trip
    fout = os.path.join(tmp, "fout")
    r = run_tool(["family-from", src, "--name", "rt"], env=dict(env, BUILD_MODEL_FAMILIES=fout))
    check(r.returncode == 0 and os.path.exists(os.path.join(fout, "rt.types.tsv")), "family-from writes table")
    tab = open(os.path.join(fout, "rt.types.tsv")).read().splitlines()
    check(tab[0].startswith("#file_type"), "family-from first line file_type")
    check(any("blk.0.attn.weight" in l for l in tab), "family-from has tensor")
    # --- FF2: family source preference + --source-file ---
    TENS16 = [(n, d, "F16") for (n, d, _t) in TENS]
    srcF = os.path.join(tmp, "srcF.gguf")
    write_gguf(srcF, ARCH, HP, TENS16)
    blobF = open(srcF, "rb").read()
    shaF = hashlib.sha256(blobF).hexdigest()
    srcB = os.path.join(tmp, "srcB.gguf")
    write_gguf(srcB, ARCH, HP, TENS)
    blobB = open(srcB, "rb").read()
    Srv.FILES["a-bf16.gguf"] = blobB
    Srv.FILES["b-f16.gguf"] = blobF
    Srv.META["o/multi"] = {"sha": "mm", "siblings": [
        {"rfilename": "a-bf16.gguf", "size": len(blobB), "lfs": {"sha256": hashlib.sha256(blobB).hexdigest()}},
        {"rfilename": "b-f16.gguf", "size": len(blobF), "lfs": {"sha256": shaF}}],
        "tags": [], "cardData": {"license": "mit"}}
    pB = os.path.join(tmp, "pB.json")
    r = run_tool(["plan", "o/multi", "--family", "t1", "-o", pB], env=env)
    check(r.returncode == 0 and "a-bf16.gguf (default BF16)" in r.stdout, "plan default picks BF16")
    # a full-precision projector beside the model is smaller, and is never the source
    srcP = os.path.join(tmp, "srcP.gguf")
    write_gguf(srcP, "clip", HP, TENS[:5])
    Srv.FILES["mmproj-a-bf16.gguf"] = open(srcP, "rb").read()
    Srv.META["o/withproj"] = dict(Srv.META["o/multi"], siblings=Srv.META["o/multi"]["siblings"][:1] + [
        {"rfilename": "mmproj-a-bf16.gguf", "size": len(Srv.FILES["mmproj-a-bf16.gguf"]), "lfs": {"sha256": hashlib.sha256(Srv.FILES["mmproj-a-bf16.gguf"]).hexdigest()}}])
    r = run_tool(["plan", "o/withproj", "-o", os.path.join(tmp, "pP.json")], env=env)
    check(r.returncode == 3 and "takes images" in r.stderr and "--text-only" in r.stderr and not os.path.exists(os.path.join(tmp, "pP.json")),
          "a model that takes images is not planned without a projector: rc %s %s" % (r.returncode, r.stderr[-200:]))
    r = run_tool(["plan", "o/withproj", "--text-only", "-o", os.path.join(tmp, "pP.json")], env=env)
    check(r.returncode == 0 and "a-bf16.gguf (default BF16)" in r.stdout and len(Srv.FILES["mmproj-a-bf16.gguf"]) < len(blobB),
          "the model is picked, not the smaller projector: rc %s %s" % (r.returncode, (r.stdout + r.stderr)[-200:]))
    fj = os.path.join(fdir, "t1.json")
    tj = json.load(open(fj))
    tj["source"] = {"repo": "o/multi", "file_type": "F16", "file": None}
    json.dump(tj, open(fj, "w"))
    pF = os.path.join(tmp, "pF.json")
    r = run_tool(["plan", "o/multi", "--family", "t1", "-o", pF], env=env)
    check(r.returncode == 0 and "b-f16.gguf (family source F16)" in r.stdout, "plan honours family source F16")
    # families-check: can each family be rebuilt from its record? (plans from the recorded source, headers only)
    r = run_tool(["families-check", "--family", "t1"], env=env)
    check(r.returncode == 0 and "b-f16.gguf" in r.stdout and "1 of 1 families can be rebuilt" in r.stdout, "a family with a good record checks out: %s" % (r.stdout + r.stderr)[-300:])
    fdirC = os.path.join(tmp, "famC")
    mkfam(fdirC, "nosrc", ARCH, HP, TMAP)
    for nmC, repoC in (("good", "o/multi"), ("gone", "o/none404"), ("other", "o/multi")):
        famC = mkfam(fdirC, nmC, ARCH, dict(HP, block_count=HP["block_count"] + (nmC == "other")), TMAP)
        famC["source"] = {"repo": repoC, "file_type": "F16", "file": None}
        json.dump(famC, open(os.path.join(fdirC, nmC + ".json"), "w"))
    r = run_tool(["families-check", "--families-dir", fdirC], env=env)
    rowsC = {l.split()[0]: l for l in r.stdout.splitlines() if l.strip()}
    check(r.returncode == 4 and "1 of 4 families can be rebuilt" in r.stdout and "b-f16.gguf" in rowsC.get("good", "")
          and "NO SOURCE RECORDED" in rowsC.get("nosrc", "") and "DOES NOT PLAN" in rowsC.get("gone", "") and "NOT THE SAME SHAPE" in rowsC.get("other", ""),
          "families-check names what cannot be rebuilt and why: rc %s %s" % (r.returncode, r.stdout[-500:]))
    pS = os.path.join(tmp, "pS.json")
    r = run_tool(["plan", "o/multi", "--source-file", "b-f16.gguf", "-o", pS], env=env)
    check(r.returncode == 0 and "b-f16.gguf (forced --source-file)" in r.stdout, "plan --source-file forces")
    r = run_tool(["plan", "o/multi", "--source-file", "nope.gguf", "-o", os.path.join(tmp, "pN.json")], env=env)
    check(r.returncode == 3, "plan bad --source-file refused")
    # --- FF2: family-from --source naming ---
    pub = os.path.join(tmp, "pub.gguf")
    write_gguf(pub, ARCH, HP, TENS)
    blobP = open(pub, "rb").read()
    Srv.FILES["PubModel-Q4_0_STIR.gguf"] = blobP
    Srv.META["o/pub"] = {"sha": "pp", "siblings": [{"rfilename": "PubModel-Q4_0_STIR.gguf", "size": len(blobP), "lfs": {"sha256": hashlib.sha256(blobP).hexdigest()}}],
                         "tags": [], "cardData": {"license": "mit"}}
    fout2 = os.path.join(tmp, "fout2")
    r = run_tool(["family-from", "o/pub", "--name", "pubx", "--source", "Someone/PubModel:F16"], env=dict(env, BUILD_MODEL_FAMILIES=fout2))
    jx = json.load(open(os.path.join(fout2, "pubx.json")))
    check(r.returncode == 0 and jx["source"] == {"repo": "Someone/PubModel", "file_type": "F16", "file": None}, "family-from fills source")
    check(jx["file_pattern"] == "{title}-Q4_0_STIR.gguf", "family-from keeps published suffix")
    Srv.FILES["Pub-Model-1.5-35B-Q4_0_STIR.gguf"] = blobP
    Srv.META["o/Pub-Model-1.5-35B-STIR-GGUF"] = dict(Srv.META["o/pub"], siblings=[dict(Srv.META["o/pub"]["siblings"][0], rfilename="Pub-Model-1.5-35B-Q4_0_STIR.gguf")])
    r = run_tool(["family-from", "o/Pub-Model-1.5-35B-STIR-GGUF", "--name", "puby"], env=dict(env, BUILD_MODEL_FAMILIES=fout2))
    jy = json.load(open(os.path.join(fout2, "puby.json")))
    check(jy["file_pattern"] == "{title}-Q4_0_STIR.gguf", "a model's name with hyphens is not cut at the first one: %s" % jy["file_pattern"])
    # --- FF2: LICENSE copy + fallback + missing ---
    Srv.FILES["LICENSE"] = b"TEAPOT-LICENSE-v1"
    wL = os.path.join(tmp, "wL")
    r = run_tool(["run", p1, "--work", wL, "--quant-bin", stb], env=env)
    lic = open(os.path.join(wL, "upload", "LICENSE"), "rb").read() if r.returncode == 0 else b""
    check(lic == b"TEAPOT-LICENSE-v1", "package copies source LICENSE")
    rdme = open(os.path.join(wL, "upload", "README.md")).read()
    check("License: mit" in rdme, "README keeps license id line")
    del Srv.FILES["LICENSE"]
    wL2 = os.path.join(tmp, "wL2")
    r = run_tool(["run", p1, "--work", wL2, "--quant-bin", stb], env=env)
    miss = open(os.path.join(wL2, "MISSING.txt")).read() if os.path.exists(os.path.join(wL2, "MISSING.txt")) else ""
    rdm2 = open(os.path.join(wL2, "upload", "README.md")).read()
    check("license" in miss and "License: mit" in rdm2, "missing LICENSE listed, id line kept")
    sys.path.insert(0, os.path.join(ROOT, "tools", "factory"))
    import build_model as bm
    dlb = os.environ.pop("BUILD_MODEL_DL_BASE", None)
    real_get = bm.http_get
    def fake_get(url, headers=None, timeout=60):
        if "/o-primary/" in url:
            return (404, {}, b"")
        if "/o-base/" in url and url.endswith("LICENSE"):
            return (200, {}, b"BASE-LICENSE")
        return (404, {}, b"")
    bm.http_get = fake_get
    try:
        nm, bd = bm.fetch_text_file("o-primary", "r1", ["LICENSE", "LICENSE.md", "LICENSE.txt"], [("o-base", "main")])
        check(bd == b"BASE-LICENSE", "LICENSE falls back to base model")
        nm2, bd2 = bm.fetch_text_file("o-primary", "r1", ["LICENSE", "LICENSE.md", "LICENSE.txt"])
        check(bd2 is None, "LICENSE missing without base")
    finally:
        bm.http_get = real_get
        if dlb is not None:
            os.environ["BUILD_MODEL_DL_BASE"] = dlb
    # --- FF2: verify reference comparison + provenance ---
    tj = json.load(open(fj))
    tj["source"] = {"repo": "o/m", "file_type": "BF16", "file": None}
    tj["reference"] = {"repo": "x/y", "rev": "r", "file": "f", "sha256": None}
    json.dump(tj, open(fj, "w"))
    w1q = os.path.join(w1, "quantized.gguf")
    wR = os.path.join(tmp, "wR")
    r = run_tool(["run", p1, "--work", wR, "--quant-bin", stb, "--reference-file", w1q], env=env)
    rec = json.load(open(os.path.join(wR, "stages", "04-verify.json"))) if r.returncode == 0 else {}
    check(r.returncode == 0 and rec.get("same_as_reference") is True, "verify same_as_reference true")
    wR2 = os.path.join(tmp, "wR2")
    r = run_tool(["run", p1, "--work", wR2, "--quant-bin", stb, "--reference-file", src], env=env)
    rec2 = json.load(open(os.path.join(wR2, "stages", "04-verify.json"))) if r.returncode == 0 else {}
    check(r.returncode == 0 and rec2.get("same_as_reference") is False and rec2.get("reference_diffs"), "verify lists differing tensors")
    wR3 = os.path.join(tmp, "wR3")
    r = run_tool(["run", p1, "--work", wR3, "--quant-bin", stb, "--reference-file", src, "--require-same"], env=env)
    check(r.returncode == 4, "verify --require-same fails on difference")
    tj = json.load(open(fj))
    tj["source"] = {"repo": "o/m", "file_type": "F16", "file": None}
    json.dump(tj, open(fj, "w"))
    pM = os.path.join(tmp, "pM.json")
    r = run_tool(["plan", "o/m", "--family", "t1", "--source-file", "model.gguf", "-o", pM], env=env)
    wR4 = os.path.join(tmp, "wR4")
    r = run_tool(["run", pM, "--work", wR4, "--quant-bin", stb, "--reference-file", w1q], env=env)
    rec4 = json.load(open(os.path.join(wR4, "stages", "04-verify.json"))) if r.returncode == 0 else {}
    check(r.returncode == 0 and rec4.get("same_as_reference") is None, "verify skips on source-type mismatch")
    tj = json.load(open(fj))
    tj["source"] = {"repo": "o/m", "file_type": "BF16", "file": None}
    json.dump(tj, open(fj, "w"))
    qp = bm.parse_gguf_header(open(os.path.join(wR, "quantized.gguf"), "rb").read(64 << 20))
    qd = bm.kv_dict(qp)
    check(qd.get("superroc.quant.source.repo") == "o/m" and qd.get("superroc.quant.family") == "t1", "quantizer records provenance")
    check(qd.get("superroc.quant.source.file") == "model.gguf" and qd.get("superroc.quant.source.sha256") == sha, "provenance file+sha")
    check(qd.get("superroc.quant.family.sha256") == hashlib.sha256(open(os.path.join(fdir, "t1.types.tsv"), "rb").read()).hexdigest(), "provenance family table sha")
    # --- the maker's recommended sampling goes from generation_config.json into the file ---
    check("sampling" not in json.load(open(p1)) and not [k for k in qd if k.startswith("general.sampling.")], "no recommendation, no keys")
    Srv.FILES["generation_config.json"] = json.dumps({"do_sample": True, "temperature": 0.7, "top_k": 40, "top_p": 0.95, "min_p": 2}).encode()
    pS = os.path.join(tmp, "pS.json")
    r = run_tool(["plan", "o/m", "-o", pS], env=env)
    check(json.load(open(pS)).get("sampling") == {"temp": 0.7, "top_k": 40, "top_p": 0.95} and "temp 0.7, top_k 40, top_p 0.95 (from o/m)" in r.stdout,
          "plan names the maker's sampling")
    wS = os.path.join(tmp, "wS")
    r = run_tool(["run", pS, "--work", wS, "--quant-bin", stb], env=env)
    sd = bm.kv_dict(bm.parse_gguf_header(open(os.path.join(wS, "quantized.gguf"), "rb").read(64 << 20))) if r.returncode == 0 else {}
    check(sd.get("general.sampling.top_k") == 40 and abs((sd.get("general.sampling.temp") or 0) - 0.7) < 1e-6 and
          "general.sampling.min_p" not in sd, "the file carries it, without a number out of range")
    Srv.FILES["generation_config.json"] = json.dumps({"do_sample": False, "temperature": 0.7}).encode()
    r = run_tool(["plan", "o/m", "-o", pS], env=env)
    check("sampling" not in json.load(open(pS)) and "names none" in r.stdout, "a maker that recommends greedy")
    del Srv.FILES["generation_config.json"]
    # --- FF2: smoke.py with a fake server ---
    SMOKE = os.path.join(ROOT, "tools", "factory", "smoke.py")
    fake = os.path.join(tmp, "fake-bin")
    with open(fake, "w") as f:
        f.write(FAKE)
    os.chmod(fake, 0o755)
    ck = os.path.join(tmp, "check.json")
    r = subprocess.run([sys.executable, SMOKE, "--bin", fake, "--model", src, "--out", ck, "--port", "18791"],
                       capture_output=True, text=True, timeout=120)
    cj = json.load(open(ck)) if os.path.exists(ck) else {}
    check(r.returncode == 0 and cj.get("pass") and cj.get("arithmetic"), "smoke passes on fake server")
    check(cj.get("cached_tokens", 0) >= 0.9 * cj.get("prompt_tokens", 1), "smoke cache >= 90 percent")
    check(cj.get("decode_tps_code", 0) > 0 and cj.get("decode_tps_prose", 0) > 0, "smoke reports decode tps")
    ckb = os.path.join(tmp, "check-bad.json")
    be = dict(os.environ, SMOKE_BAD="1")
    r = subprocess.run([sys.executable, SMOKE, "--bin", fake, "--model", src, "--out", ckb, "--port", "18792"],
                       capture_output=True, text=True, timeout=120, env=be)
    cjb = json.load(open(ckb)) if os.path.exists(ckb) else {}
    check(r.returncode == 4 and not cjb.get("pass"), "smoke fails without 391")
    wC = os.path.join(tmp, "wC")
    q = sys.executable
    r = run_tool(["run", p1, "--work", wC, "--quant-bin", stb, "--check-cmd",
                  "%s '%s' --bin '%s' --model '{model}' --out '{out}' --port 18793" % (q, SMOKE, fake)], env=env)
    check(r.returncode == 0 and os.path.exists(os.path.join(wC, "check.json")), "check stage runs smoke placeholders")
    # --- FF2: families-sync + upstream-check against the local server ---
    reg = os.path.join(tmp, "reg")
    os.makedirs(reg)
    def regj(nm, d):
        json.dump(d, open(os.path.join(reg, nm), "w"))
    Srv.META["kingjones777/m"] = {"sha": "abc123", "siblings": [{"rfilename": "model.gguf", "size": len(blob), "lfs": {"sha256": sha}}],
                       "tags": [], "cardData": {"license": "mit"}}
    regj("a.json", {"slug": "syna", "family": "t1", "base_model": {"repo": "o/base"},
                    "files": [{"role": "model", "hf_repo": "kingjones777/m", "name": "model.gguf", "published": "public"}]})
    regj("b.json", {"slug": "synb", "base_model": {"repo": None},
                    "files": [{"role": "model", "hf_repo": "kingjones777/two", "name": "missing.gguf", "published": "public"}]})
    # two models in the repository: the published name cannot be told; one model beside its draft head: it can
    Srv.META["kingjones777/two"] = {"sha": "abc123", "siblings": [{"rfilename": n, "size": len(blob), "lfs": {"sha256": sha}} for n in ("model.gguf", "other.gguf")],
                                    "tags": [], "cardData": {"license": "mit"}}
    Srv.META["kingjones777/one"] = {"sha": "abc123", "siblings": [{"rfilename": n, "size": len(blob), "lfs": {"sha256": sha}} for n in ("model.gguf", "mtp-model.gguf")],
                                    "tags": [], "cardData": {"license": "mit"}}
    regj("e.json", {"slug": "syne", "base_model": {"repo": None},
                    "files": [{"role": "model", "hf_repo": "kingjones777/one", "name": "seat-name.gguf", "published": "public"}]})
    regj("c.json", {"slug": "sync", "base_model": {"repo": None},
                    "files": [{"role": "model", "hf_repo": "kingjones777/m", "name": "m-00002-of-00003.gguf", "published": "public"}]})
    regj("d.json", {"slug": "synd", "base_model": {"repo": None},
                    "files": [{"role": "model", "hf_repo": "other/x", "name": "m.gguf", "published": "public"}]})
    fams = os.path.join(tmp, "fams")
    r = run_tool(["families-sync", "--registry", reg, "--out-dir", fams], env=env)
    sj = json.load(open(os.path.join(fams, "syna.json"))) if os.path.exists(os.path.join(fams, "syna.json")) else {}
    check(r.returncode == 0 and "wrote 2 of 3" in (r.stdout + r.stderr) and "syne: seat-name.gguf is published as model.gguf" in r.stdout, "families-sync writes 2 of 3: %s" % (r.stdout + r.stderr)[-300:])
    Srv.FILES.setdefault("other.gguf", blob)
    r2 = run_tool(["family-from", "kingjones777/two", "--file", "other.gguf", "--name", "named", "--out-dir", fams], env=env)
    check(r2.returncode == 0 and json.load(open(os.path.join(fams, "named.json")))["reference"]["file"] == "other.gguf", "family-from takes the named file: %s" % (r2.stdout + r2.stderr)[-200:])
    check(sj.get("source", {}).get("repo") == "o/base" and os.path.exists(os.path.join(fams, "INDEX.md")), "families-sync source+INDEX")
    check("SKIP synb" in (r.stdout + r.stderr) and "SKIP sync" in (r.stdout + r.stderr), "families-sync lists unreadable files")
    fdu = os.path.join(tmp, "fdu")
    os.makedirs(fdu)
    uj = json.load(open(fj))
    uj["source"] = {"repo": "o/m", "file_type": "BF16", "file": None}
    uj["reference"] = {"repo": "o/m", "rev": "0" * 40, "file": "model.gguf", "sha256": sha}
    json.dump(uj, open(os.path.join(fdu, "u1.json"), "w"))
    uj["source"] = {"repo": "o/nope", "file_type": "BF16", "file": None}
    uj["reference"] = {"repo": "o/m", "rev": "abc123", "file": "model.gguf", "sha256": sha}
    json.dump(uj, open(os.path.join(fdu, "u2.json"), "w"))
    r = run_tool(["upstream-check", "--families-dir", fdu], env=env)
    check(r.returncode == 0 and "newer upstream" in r.stdout, "upstream-check spots moved head")
    check("source-unresolved" in r.stdout, "upstream-check spots missing source")
    # drafter-check: the recorded drafter against what its repository holds now
    fdd = os.path.join(tmp, "famd")
    def famd(name, **blocks):
        f = mkfam(fdd, name, ARCH, dict(HP, block_count=len(os.listdir(fdd)) + 2 if os.path.isdir(fdd) else 2), TMAP)
        f.update(blocks)
        json.dump(f, open(os.path.join(fdd, name + ".json"), "w"))
    Srv.META["d/heads"] = {"sha": "headsha00001", "siblings": [
        {"rfilename": "draft-v1.gguf", "size": 10, "lfs": {"sha256": "a" * 64}},
        {"rfilename": "draft-v2-dflash.gguf", "size": 10, "lfs": {"sha256": "c" * 64}},
        {"rfilename": "mmproj-x.gguf", "size": 10, "lfs": {"sha256": "b" * 64}},
        {"rfilename": "README.md", "size": 3}]}
    famd("cur", drafter={"repo": "d/heads", "file": "draft-v1.gguf", "rev": "headsha00001", "sha256": "a" * 64, "kind": "dflash"})
    famd("old", drafter={"repo": "d/heads", "file": "draft-v1.gguf", "rev": "oldsha", "sha256": "9" * 64, "kind": "dflash"},
         mmproj={"repo": "d/heads", "file": "mmproj-x.gguf", "rev": "oldsha", "sha256": None})
    famd("lost", mtp={"repo": "d/heads", "file": "mtp-gone.gguf", "rev": "oldsha", "sha256": "1" * 64, "policy": "sidecar"})
    famd("nohub", drafter={"repo": "d/missing", "file": "d.gguf", "rev": "x", "sha256": "2" * 64})
    famd("local", drafter={"repo": "d/heads", "file": "old-folder/Draft_V2_DFlash.gguf", "rev": "headsha00001", "sha256": "c" * 64, "kind": "dflash"})
    famd("plain")
    r = run_tool(["drafter-check", "--families-dir", fdd], env=env)
    line = {l.split("|")[1].strip() + "/" + l.split("|")[2].strip(): l for l in r.stdout.splitlines() if l.startswith("| ") and "family" not in l}
    check(r.returncode == 4, "drafter-check exits 4 when a recorded file changed or is gone")
    check("| current |" in line.get("cur/drafter", "") and "draft-v2-dflash.gguf" in line.get("cur/drafter", ""),
          "an unchanged drafter is current, and another drafter file in the repository is named: %s" % line.get("cur/drafter"))
    check("NEWER FILE upstream" in line.get("old/drafter", ""), "a drafter whose bytes changed upstream is flagged")
    check("no hash recorded; head moved" in line.get("old/mmproj", ""), "a part without a recorded hash says so")
    check("FILE GONE at head" in line.get("lost/mtp", ""), "a file that left the repository is flagged")
    check("unresolved" in line.get("nohub/drafter", "") and not any(k.startswith("plain/") for k in line), "an unreachable repository is unresolved; a family without parts is not listed")
    check("| current (upstream name: draft-v2-dflash.gguf) |" in line.get("local/drafter", ""),
          "a record with a local spelling of the name is matched to the upstream file: %s" % line.get("local/drafter"))
    check("checked 6 parts in 2 repositories: newer 1, gone 1, unresolved 1" in r.stdout, "drafter-check totals: %s" % r.stdout.splitlines()[-1])
    # families-enrich --registry: which companion a family records when the registry lists several
    fde, rge = os.path.join(tmp, "fame"), os.path.join(tmp, "rege")
    os.makedirs(rge)
    for nm in ("te", "tg"):
        f = mkfam(fde, nm, ARCH, dict(HP, block_count=7 if nm == "te" else 8), TMAP)
        f["reference"] = {"repo": "kingjones777/own", "rev": "r", "file": "none.gguf", "sha256": None}
        json.dump(f, open(os.path.join(fde, nm + ".json"), "w"))
    Srv.META["kingjones777/own"] = {"sha": "ownhead00001", "siblings": [
        {"rfilename": "mtp-head-q8.gguf", "size": 77, "lfs": {"sha256": "d" * 64}}], "tags": [], "cardData": {"license": "mit"}}
    Srv.META["up/first"] = {"sha": "upfirst00001", "siblings": [{"rfilename": "other.gguf", "size": 5, "lfs": {"sha256": "e" * 64}}]}
    json.dump({"files": [
        {"role": "mtp-head", "name": "first.gguf", "hf_repo": "up/first", "published": "public", "note": "SHA256 " + "f" * 64 + ". Keep for rollback."},
        {"role": "mtp-head", "name": "MTP_Head-Q8.gguf", "hf_repo": "kingjones777/own", "published": "public", "note": ""},
        {"role": "drafter", "name": "draft-v1.gguf", "hf_repo": "d/heads", "published": "no", "note": ""},
        {"role": "mmproj", "name": "mm.gguf", "hf_repo": "kingjones777/own", "published": "no", "note": ""}]},
        open(os.path.join(rge, "te.json"), "w"))
    json.dump({"files": [{"role": "mtp-head", "name": "first.gguf", "hf_repo": "up/first", "published": "public",
                          "note": "SHA256 " + "f" * 64 + ". Original upload."}]}, open(os.path.join(rge, "tg.json"), "w"))
    r = run_tool(["families-enrich", "--families-dir", fde, "--registry", rge], env=env)
    te, tg = json.load(open(os.path.join(fde, "te.json"))), json.load(open(os.path.join(fde, "tg.json")))
    check(te["mtp"].get("repo") == "kingjones777/own" and te["mtp"].get("file") == "mtp-head-q8.gguf" and te["mtp"].get("sha256") == "d" * 64
          and te["mtp"].get("ship") is True and te["mtp"].get("rev") == "ownhead00001",
          "the head we publish wins over an older record, under its upstream name: %s" % json.dumps(te.get("mtp")))
    check(te["drafter"].get("repo") == "d/heads" and te["drafter"].get("sha256") == "a" * 64 and te["drafter"].get("ship") is False,
          "a drafter in somebody else's repository is recorded: %s" % json.dumps(te.get("drafter")))
    check(not (te.get("mmproj") or {}).get("file"), "a file of ours that is not published is not recorded")
    check(tg["mtp"].get("sha256") == "f" * 64 and tg["mtp"].get("rev") is None and tg["mtp"].get("upstream") == "gone",
          "a file that left its repository keeps the hash the registry wrote down: %s" % json.dumps(tg.get("mtp")))
    # a record whose hash was checked once keeps pointing at that file, whatever the registry calls it
    tg["mtp"].update(sha256="e" * 64)
    json.dump(tg, open(os.path.join(fde, "tg.json"), "w"))
    run_tool(["families-enrich", "--families-dir", fde, "--registry", rge], env=env)
    tg2 = json.load(open(os.path.join(fde, "tg.json")))
    check(tg2["mtp"].get("file") == "other.gguf" and tg2["mtp"].get("sha256") == "e" * 64 and tg2["mtp"].get("rev") == "upfirst00001",
          "a hash the family already holds finds the upstream file under its own name: %s" % json.dumps(tg2.get("mtp")))
    check(sum(1 for _ in open(TOOL)) < 1900, "build_model.py under 1900 lines")
    srv.stop()
    print("FAILURES %d" % FAIL)
    return 1 if FAIL else 0

if __name__ == "__main__":
    raise SystemExit(main())
