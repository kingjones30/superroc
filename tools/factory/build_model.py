#!/usr/bin/env python3
"""From a model link to a checked, ready-to-review folder with one command.
Subcommands: plan, run, batch, status, family-from, report (plus package).
Standard library only.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
TOOL_DIR = os.path.dirname(os.path.abspath(__file__))
if TOOL_DIR not in sys.path:
    sys.path.insert(0, TOOL_DIR)
import ahead  # noqa: E402  (beside this file)
import sources  # noqa: E402
import handoff  # noqa: E402
import ggufsplit  # noqa: E402
import preflight  # noqa: E402
import vision_check  # noqa: E402
import quantize_stage  # noqa: E402
import splitsource  # noqa: E402
from fetch import fetch_range, fetch_one  # noqa: E402,F401  (downloads live in fetch.py)
from filesha import sha_file, remember_sha  # noqa: E402
DEFAULT_FAMILIES_DIR = os.path.join(TOOL_DIR, "families")
DEFAULT_RATES_PATH = os.path.join(TOOL_DIR, "rates.json")
DEFAULT_CARD_TMPL = os.path.join(TOOL_DIR, "card.md.tmpl")
SCHEMA_INTAKE = "superroc-intake/1"
# A batch runs its models side by side, one of them in each of these at a time.
FETCH_LOCK = threading.Lock()  # the network
BUILD_LOCK = threading.Lock()  # the converter and the quantizer, which use every core
CHECK_LOCK = threading.Lock()  # the GPU
RATES_LOCK = threading.Lock()
SCHEMA_FAMILY = "superroc-family/1"
SPLIT_BYTES = 45 * 1024 * 1024 * 1024
HPARAM_KEYS = ["block_count", "embedding_length", "expert_count", "expert_used_count", "feed_forward_length", "head_count", "vocab_size"]
FAMILY_TOP_KEYS = {"schema", "name", "arch", "match", "types", "reference", "imatrix", "mtp", "drafter", "mmproj", "file_pattern", "serve", "notes", "source", "quant"}
SOURCE_TYPES = ("BF16", "F16", "F32", "safetensors", "Q8_0")
TYPE_NAME = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 5: "Q5_0", 7: "Q5_1", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 30: "BF16", 100: "Q4_0_ROCMFP4", 101: "Q4_0_ROCMFP4_FAST", 120: "G4_Q4", 121: "G4_Q4_FAST"}
NAME_TYPE = {v: k for k, v in TYPE_NAME.items()}
NAME_TYPE.update({v.lower(): k for k, v in TYPE_NAME.items()})
BLOCK_BYTES = {0: 4, 1: 2, 30: 2, 2: 18, 3: 20, 5: 22, 7: 24, 8: 34, 10: 84, 11: 110, 12: 144, 13: 176, 14: 210, 15: 292, 100: 18, 101: 17, 120: 18, 121: 17}
BLOCK_ELEMS = {2: 32, 3: 32, 5: 32, 7: 32, 8: 32, 10: 256, 11: 256, 12: 256, 13: 256, 14: 256, 15: 256, 100: 32, 101: 32, 120: 32, 121: 32}
FLOAT_TYPES = {"F32", "F16", "BF16"}

def title_of_repo(repo):
    """Upstream title: the repository's name without the word GGUF."""
    return re.sub(r"(?i)-gguf(?=-|$)", "", (repo or "").split("/")[-1])

def parse_family_source_arg(s):
    """OWNER/NAME[:FILETYPE] -> {repo, file_type, file}."""
    if not s:
        return None
    repo, _, ft = s.partition(":")
    ft = (ft or "").strip().upper() or None
    if ft and ft not in SOURCE_TYPES:
        raise SystemExit("error: bad --source file type %r (want %s)" % (ft, "|".join(SOURCE_TYPES)))
    return {"repo": repo, "file_type": ft, "file": None}

def candidate_source_type(c):
    if (c.get("kind") or "") in ("safetensors-set", "safetensors"):
        return "safetensors"
    h = c.get("header")
    return main_type(h) if h else None

def fetch_text_file(repo, rev, names, extra=()):
    """Fetch the first existing small text file from a repo, then each extra (repo, rev)."""
    dl_base = os.environ.get("BUILD_MODEL_DL_BASE")
    for rr, rv in [(repo, rev)] + list(extra or []):
        for nm in names:
            if dl_base:
                url = dl_base.rstrip("/") + "/" + urllib.parse.quote(nm, safe="/")
            else:
                url = remote_file_url(rr, rv or "main", nm)
            try:
                st, _, body = http_get(url, timeout=60)
            except Exception:
                continue
            if st == 200 and body:
                return nm, body
    return None, None

def tensor_payload_hashes(path):
    """Map tensor name -> (type_id, dims tuple, payload sha256)."""
    p = read_local_header(path)[0]
    with open(path, "rb") as f:
        hlen = p["header_len"]
        align = 32
        for k, _, v in p["kv"]:
            if k == "general.alignment":
                try:
                    align = int(v)
                except Exception:
                    pass
        infos = [(t["name"], t["type"], tuple(t["dims"]), t["offset"]) for t in p["tensors"]]
        f.seek(0, 2)
        total = f.tell()
        end = total - ((hlen + align - 1) // align * align)
        offs = sorted(t[3] for t in infos) + [end]
        out = {}
        base = (hlen + align - 1) // align * align
        for nm, ty, dims, off in infos:
            nxt = offs[offs.index(off) + 1]
            f.seek(base + off)
            h = hashlib.sha256()
            left = nxt - off
            while left > 0:
                chunk = f.read(min(left, 1 << 20))
                if not chunk:
                    break
                h.update(chunk)
                left -= len(chunk)
            out[nm] = (ty, dims, h.hexdigest())
        return out

def types_2d(header):
    """Element count per storage type over the matrices (2-D and up) of a parsed header."""
    out = {}
    for t in header["tensors"]:
        if len(t["dims"]) >= 2:
            n = 1
            for d in t["dims"]:
                n *= d
            out[t["type_name"]] = out.get(t["type_name"], 0) + n
    return out

def main_type(header):
    """The type holding the most matrix elements, or None."""
    ty = types_2d(header)
    return max(ty, key=ty.get) if ty else None

def is_float_source(header):
    """Full precision: every matrix is F32, F16 or BF16 (real BF16 files keep a few F32 matrices)."""
    ty = types_2d(header)
    return bool(ty) and set(ty) <= FLOAT_TYPES

def eprint(*a):
    print(*a, file=sys.stderr, flush=True)

def short_gb(n):
    return "%.1f GB" % (n / 1e9)

def parse_args(argv):
    p = argparse.ArgumentParser(prog="build_model.py")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("plan", help="plan a build")
    a.add_argument("source"); a.add_argument("--rev", default=None); a.add_argument("--family", default=None)
    a.add_argument("--families-dir", default=None); a.add_argument("--rates", default=None); a.add_argument("--work", default=None)
    a.add_argument("--also", action="append", default=[]); a.add_argument("--base", default=None)
    a.add_argument("--converter", default=None); a.add_argument("--source-file", default=None); a.add_argument("-o", required=True)
    a.add_argument("--imatrix", default=None); a.add_argument("--outtype", default=None, choices=list(sources.OUTTYPES))
    a.add_argument("--text-only", action="store_true", help="build a model that takes images without its image input; the package and the review say so")
    b = sub.add_parser("run", help="run a plan")
    b.add_argument("plan"); b.add_argument("--work", required=True); b.add_argument("--quant-bin", required=True)
    b.add_argument("--converter", default=None); b.add_argument("--until", default=None)
    b.add_argument("--drop-source", action="store_true"); b.add_argument("--check-cmd", default=None)
    b.add_argument("--also", action="append", default=[]); b.add_argument("--families-dir", default=None); b.add_argument("--rates", default=None)
    b.add_argument("--reference-file", default=None); b.add_argument("--require-same", action="store_true")
    b.add_argument("--reference-dir", default=None, help="folder of published files: a build is compared with the file of its own name")
    b.add_argument("--imatrix", default=None)
    c = sub.add_parser("package", help="package a finished work dir")
    c.add_argument("--work", required=True); c.add_argument("--plan", required=True); c.add_argument("--families-dir", default=None)
    d = sub.add_parser("batch", help="plan and run several models")
    d.add_argument("list"); d.add_argument("--work", required=True); d.add_argument("--quant-bin", required=True)
    d.add_argument("--converter", default=None); d.add_argument("--check-cmd", default=None)
    d.add_argument("--families-dir", default=None); d.add_argument("--rates", default=None); d.add_argument("--reference-dir", default=None)
    e = sub.add_parser("status", help="show batch status"); e.add_argument("root")
    f = sub.add_parser("family-from", help="skeleton family from a GGUF")
    f.add_argument("source"); f.add_argument("--name", required=True); f.add_argument("--parent", default=None)
    f.add_argument("--out-dir", default=None); f.add_argument("--rev", default=None)
    f.add_argument("--source", dest="up_source", default=None); f.add_argument("--file", default=None, help="the reference's file name, when its repository holds more than one GGUF")
    g = sub.add_parser("report", help="timing report for a work dir"); g.add_argument("dir")
    ho = sub.add_parser("handoff", help="write the review page (and a batch record) for finished work"); ho.add_argument("dir")
    s = sub.add_parser("families-sync", help="rebuild families from a registry dir")
    s.add_argument("--registry", required=True); s.add_argument("--out-dir", default=None)
    s.add_argument("--rev", default=None)
    en = sub.add_parser("families-enrich", help="read each family's reference header and source config: how it was built, what it matches")
    en.add_argument("--families-dir", default=None); en.add_argument("--only", default=None)
    en.add_argument("--registry", default=None, help="registry data/models folder: companion files are taken from it")
    fp = sub.add_parser("family-pin", help="find which full-precision form of the source reproduces the reference, and record it")
    fp.add_argument("--family", required=True); fp.add_argument("--reference-file", required=True); fp.add_argument("--work", required=True)
    fp.add_argument("--quant-bin", required=True); fp.add_argument("--source", default=None); fp.add_argument("--converter", default=None)
    fp.add_argument("--imatrix", default=None); fp.add_argument("--families-dir", default=None)
    ia = sub.add_parser("imatrix-add", help="put an importance matrix into this machine's store under its hash")
    ia.add_argument("file")
    u = sub.add_parser("upstream-check", help="check pinned source/reference repos")
    u.add_argument("--families-dir", default=None)
    dc = sub.add_parser("drafter-check", help="is a newer drafter, draft head or projector upstream?"); dc.add_argument("--families-dir", default=None)
    fc = sub.add_parser("families-check", help="can every family be rebuilt from its record? (headers only)"); fc.add_argument("--families-dir", default=None); fc.add_argument("--family", default=None)
    return p.parse_args(argv)

def families_dir_of(args):
    return getattr(args, "families_dir", None) or os.environ.get("BUILD_MODEL_FAMILIES") or DEFAULT_FAMILIES_DIR

def rates_path_of(args):
    return getattr(args, "rates", None) or os.environ.get("BUILD_MODEL_RATES") or DEFAULT_RATES_PATH
_VALUE_FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
class _R:
    def __init__(self, buf, off=0, version=3):
        self.b = buf
        self.o = off
        self.v = version
    def take(self, fmt):
        n = struct.calcsize("<" + fmt)
        if self.o + n > len(self.b): raise ValueError("short header")
        v = struct.unpack_from("<" + fmt, self.b, self.o)[0]; self.o += n; return v
    def string(self):
        n = self.take("Q" if self.v != 1 else "I")
        if self.o + n > len(self.b):
            raise ValueError("short header")
        s = bytes(self.b[self.o:self.o + n]).decode("utf-8", "replace")
        self.o += n
        return s
    def value(self, vt):
        if vt == 8:
            return self.string()
        if vt == 9:
            et = self.take("I")
            cn = self.take("Q" if self.v != 1 else "I")
            if et == 8:
                out = [self.string() for _ in range(min(cn, 8))]
                for _ in range(cn - 8):
                    n = self.take("Q" if self.v != 1 else "I")
                    if self.o + n > len(self.b):
                        raise ValueError("short header")
                    self.o += n
                return out + ["..."] if cn > 8 else out
            items = [self.value(et) for _ in range(min(cn, 8))]
            if cn > 8:
                if et == 9:
                    for _ in range(cn - 8):
                        self.value(et)
                else:
                    self.o += (cn - 8) * struct.calcsize("<" + _VALUE_FMT[et])
                    if self.o > len(self.b):
                        raise ValueError("short header")
                items.append("...")
            return items
        fmt = _VALUE_FMT.get(vt)
        if fmt is None:
            raise ValueError("bad value type %d" % vt)
        return self.take(fmt)

def parse_gguf_header(buf):
    if len(buf) < 12 or bytes(buf[0:4]) != b"GGUF":
        raise ValueError("not a GGUF file")
    ver = struct.unpack_from("<I", buf, 4)[0]
    r = _R(buf, 8, ver)
    nt = r.take("Q" if ver != 1 else "I")
    nkv = r.take("Q" if ver != 1 else "I")
    kv, whole, view = [], {}, memoryview(buf)
    for _ in range(nkv):
        k = r.string()
        vt = r.take("I")
        at = r.o
        v = r.value(vt)
        kv.append((k, vt, v))  # a long array is cut to its first 8 values here, `whole` covers all of them
        n = struct.unpack_from("<Q" if ver != 1 else "<I", buf, at + 4)[0] if vt == 9 else None
        whole[k] = (hashlib.sha256(view[at:r.o]).hexdigest()[:16], n)
    tensors = []
    for _ in range(nt):
        name = r.string()
        nd = r.take("I")
        dims = [r.take("Q") for _ in range(nd)]
        ty = r.take("I")
        off = r.take("Q")
        tensors.append({"name": name, "dims": dims, "type": ty,
                        "type_name": TYPE_NAME.get(ty, "UNKNOWN%d" % ty),
                        "offset": off})
    return {"version": ver, "kv": kv, "whole": whole, "tensors": tensors,
            "header_len": r.o}

def kv_dict(parsed):
    return {k: v for (k, _, v) in parsed["kv"]}

def gguf_arch(parsed):
    a = kv_dict(parsed).get("general.architecture")
    if isinstance(a, list): a = a[0] if a else None
    return a

def split_count(parsed):
    n = kv_dict(parsed).get("split.count")
    return n if isinstance(n, int) else 1

def split_source_text(name, n):
    return ("the source %s is one of %d parts and the others are not all there with it: put them together, or name "
            "a repository with the original safetensors" % (name, n))

def gguf_hparams(parsed):
    d = kv_dict(parsed)
    arch = gguf_arch(parsed)
    out = {}
    for k in HPARAM_KEYS:
        if k == "vocab_size":
            cks = ([arch + ".vocab_size", "general." + arch + ".vocab_size"] if arch else []) + ["general.vocab_size"]
            for ck in cks:
                if ck in d:
                    try:
                        out[k] = int(d[ck])
                    except Exception:
                        pass
                    break
            if k not in out and isinstance(d.get("tokenizer.ggml.tokens"), list):
                out[k] = parsed["whole"]["tokenizer.ggml.tokens"][1]
            continue
        if k == "head_count" and arch:
            for ck in ("general." + arch + ".attention.head_count", arch + ".attention.head_count"):
                if ck in d:
                    try:
                        out[k] = int(d[ck])
                    except Exception:
                        out[k] = d[ck]
                    break
            if k in out: continue
        for cand in ((("general." + arch + "." + k, arch + "." + k)) if arch else (None, None)) + ("general." + k, k):
            if cand and cand in d:
                try:
                    out[k] = int(d[cand])
                except Exception:
                    out[k] = d[cand]
                break
    return out

def tensor_bytes(ty, dims):
    be = BLOCK_ELEMS.get(ty, 1)
    bb = BLOCK_BYTES.get(ty)
    if bb is None:
        return None
    if be == 1:
        n = 1
        for x in dims:
            n *= x
        return n * bb
    if not dims:
        return 0
    if dims[0] % be != 0:
        return None
    nrows = 1
    for x in dims[1:]:
        nrows *= x
    return (dims[0] // be) * bb * nrows

def normalize_pat(name):
    s = re.sub(r"blk\.\d+\.", "blk.N.", name)
    s = re.sub(r"\.\d+\.", ".#.", s)
    return s

def load_types_table(path):
    mp = {}
    ftype = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            if line.startswith("#file_type"):
                parts = line.split("\t")
                if len(parts) >= 2:
                    try:
                        ftype = int(parts[1].strip())
                    except Exception:
                        ftype = parts[1].strip()
                continue
            if line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                parts = line.split()
            if len(parts) < 2:
                continue
            mp[parts[0].strip()] = parts[1].strip()
    return mp, ftype

def map_output_type(tname, table):
    if tname in table: return table[tname]
    n1 = normalize_pat(tname)
    return table.get(n1)

def file_type_of(parsed):
    v = kv_dict(parsed).get("general.file_type")
    try: return int(v)
    except Exception: return v

def http_get(url, headers=None, timeout=60):
    req = urllib.request.Request(url, headers=headers or {})
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok and "huggingface.co" in url:
        req.add_header("Authorization", "Bearer " + tok)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        try:
            body = e.read()
        except Exception:
            body = b""
        return e.code, dict(e.headers or {}), body
    except Exception as e:
        raise

def http_get_json(url, timeout=60):
    st, _, body = http_get(url, {"Accept": "application/json"}, timeout)
    if st in (401, 403):
        return st, None
    if st != 200:
        raise RuntimeError("GET %s -> HTTP %s" % (url, st))
    return st, json.loads(body.decode("utf-8", "replace"))

def load_family(fdir, name):
    path = os.path.join(fdir, name + ".json")
    with open(path, encoding="utf-8") as f:
        fam = json.load(f)
    bad = [k for k in fam if k not in FAMILY_TOP_KEYS]
    if bad:
        raise SystemExit("error: family %s has unknown keys: %s" % (name, ", ".join(sorted(bad))))
    if fam.get("schema") != SCHEMA_FAMILY:
        raise SystemExit("error: family %s has bad schema" % name)
    return fam

def family_table(fdir, fam):
    tp = fam.get("types")
    if not tp:
        return {}, None
    return load_types_table(os.path.join(fdir, tp))

def _safe_family(fdir, name):
    try:
        return load_family(fdir, name)
    except (SystemExit, OSError, ValueError):
        return {}

def match_family(fam, arch, hparams):
    if fam.get("arch") != arch:
        return None
    want = ((fam.get("match") or {}).get("hparams")) or {}
    if not want:
        return "sibling"
    for k, v in want.items():
        if hparams.get(k) != v:
            return "sibling"
    return "same shape"

def parse_source_spec(src):
    if os.path.exists(src):
        return ("local", src)
    m = re.match(r"^https?://huggingface\.co/([^/]+/[^/]+?)(?:/.*)?$", src)
    if m:
        rest = src.split(m.group(1), 1)[1]
        rev = None
        mm = re.search(r"(?:/blob/|/resolve/|/raw/)([^/]+)/", rest + "/")
        if mm:
            rev = mm.group(1)
        return ("repo", m.group(1), rev)
    m = re.match(r"^([^/:\s]+/[^/@:\s]+)(?:@([^:\s]+))?$", src)
    if m:
        return ("repo", m.group(1), m.group(2))
    raise SystemExit("error: cannot parse SOURCE %r" % src)

def hf_meta(owner_name, rev=None):
    base = os.environ.get("BUILD_MODEL_API_BASE", "https://huggingface.co/api/models").rstrip("/") + "/" + owner_name
    revp = rev or "main"
    urls = [base + "/revision/%s?blobs=true" % urllib.parse.quote(revp, safe=""),
            base + "?blobs=true"]
    last = None
    for u in urls:
        try:
            st, j = http_get_json(u)
        except RuntimeError as e:
            last = e
            continue
        if st in (401, 403):
            return {"gated": True, "http": st}
        if j is None:
            last = RuntimeError("GET %s -> HTTP %s" % (u, st))
            continue
        return normalize_hf_meta(j, owner_name, rev)
    raise last

def normalize_hf_meta(j, owner_name, rev):
    sha = j.get("sha") or j.get("commit") or j.get("revision")
    sibs = j.get("siblings") or j.get("files") or j.get("blobs") or []
    files = []
    for s in sibs:
        if not isinstance(s, dict):
            continue
        fn = s.get("rfilename") or s.get("filename") or s.get("path") or s.get("name")
        if not fn:
            continue
        lfs = s.get("lfs") or {}
        files.append({"file": fn,
                      "size": s.get("size") or lfs.get("size"),
                      "sha256": (lfs.get("sha256") or lfs.get("oid") or s.get("sha256")),
                      "lfs_oid": lfs.get("oid")})
    tags = list(j.get("tags") or []) + [j.get("pipeline_tag") or ""]
    card = j.get("cardData") or j.get("card_data") or {}
    lic = card.get("license") or j.get("license")
    if not lic:
        for t in tags:
            if isinstance(t, str) and t.startswith("license:"):
                lic = t.split(":", 1)[1]
    gated = j.get("gated") or j.get("gating") or j.get("private")
    base_models = [t.split(":", 1)[1] for t in tags
                   if isinstance(t, str) and t.startswith("base_model:")]
    return {"sha": sha, "files": files, "tags": tags, "license": lic,
            "gated": bool(gated) if isinstance(gated, bool) else gated,
            "base_models": base_models, "repo": owner_name,
            "rev": rev or sha or "main", "raw": None}

def list_local_source(path):
    if os.path.isfile(path):
        files = splitsource.beside(path)
        root = os.path.dirname(os.path.abspath(path))
    else:
        root = os.path.abspath(path)
        files = [os.path.join(r, n) for r, _, ns in os.walk(root) for n in ns]
    ggufs = sorted([f for f in files if f.endswith(".gguf")])
    sfs = sorted([f for f in files if f.endswith(".safetensors")])
    cfg = None
    for f in files:
        if os.path.basename(f) == "config.json":
            cfg = f
            break
    return root, ggufs, sfs, cfg

def read_local_header(path):
    size, n = os.path.getsize(path), 8 << 20
    with open(path, "rb") as f:
        while True:
            f.seek(0)
            try:
                return parse_gguf_header(f.read(n)), size
            except ValueError:
                if n >= min(size, 1 << 30):
                    raise
            n *= 4

def maker_sampling(spec, repo, rev, base_models, local_root):
    """(values, where from): what the maker recommends for replies, from generation_config.json beside the source, or
    from the model that this repository is only another format of. ({}, None) when neither says anything."""
    name = "generation_config.json"
    if spec[0] == "local":
        path = os.path.join(local_root or "", name)
        try:
            with open(path, encoding="utf-8") as f:
                return sources.maker_sampling(json.load(f)), path
        except (OSError, ValueError):
            return {}, None
    for place, at in [(repo, rev)] + [(m.split(":", 1)[1], "main") for m in base_models if m.startswith("quantized:")]:
        try:
            st, _, body = http_get(file_url(place, at, name))
            if st == 200:
                return sources.maker_sampling(json.loads(body.decode("utf-8", "replace"))), place
        except Exception:  # a recommendation, not a part of the model: the plan says when there is none
            continue
    return {}, None

def remote_file_url(repo, rev, fn):
    return "https://huggingface.co/%s/resolve/%s/%s" % (
        repo, urllib.parse.quote(rev, safe=""), urllib.parse.quote(fn, safe="/"))

def file_url(repo, rev, fn):
    """A file's address, or its address on the server named by BUILD_MODEL_DL_BASE (tests, mirrors)."""
    dl_base = os.environ.get("BUILD_MODEL_DL_BASE")
    return dl_base.rstrip("/") + "/" + urllib.parse.quote(fn, safe="/") if dl_base else remote_file_url(repo, rev, fn)

def default_rates():
    return {"download_Bps": 63e9 / 190.0, "convert_Bps": 55e9 / 95.0, "encode_Bps": 25e9 / 210.0, "check_Bps": 60e9 / 540.0}

def load_rates(path):
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                r = json.load(f)
            d = default_rates()
            d.update(r)
            return d
        except Exception:
            pass
    return default_rates()

def header_via_ranges(base_url, max_bytes=64 * 1024 * 1024):
    size = 8 << 20  # most headers are 5 to 15 MB, almost all of it the vocabulary
    data = b""
    while True:
        end = len(data) + max(1 << 20, size - len(data)) - 1
        st, chunk = fetch_range(base_url, len(data), end)
        if st == 416:
            break
        if st not in (200, 206):
            raise RuntimeError("range request -> HTTP %s" % st)
        data += chunk
        try:
            p = parse_gguf_header(data)
            return p, len(data)
        except ValueError:
            pass
        if len(data) >= max_bytes or len(chunk) == 0:
            p = parse_gguf_header(data)
            return p, len(data)
        size = min(max_bytes, size * 2)

def refuse(msg):
    eprint("refused: " + msg); return 3

def cmd_plan(args):
    fdir = families_dir_of(args)
    rates = load_rates(rates_path_of(args))
    spec = parse_source_spec(args.source)
    also = args.also or []
    repo = rev = None
    meta = None
    local_root = None
    if spec[0] == "local":
        local_root, ggufs, sfs, cfg = list_local_source(spec[1])
        cand = []
        for g in ggufs:
            try:
                p, sz = read_local_header(g)
            except Exception as e:
                return refuse("cannot read %s: %s" % (g, e))
            cand.append({"kind": "gguf", "path": g, "file": os.path.basename(g),
                         "size": sz, "sha256": None, "header": p})
        for s in sfs:
            cand.append({"kind": "safetensors", "path": s, "file": os.path.basename(s),
                         "size": os.path.getsize(s), "sha256": None, "header": None})
        base_label = os.path.basename(os.path.abspath(spec[1]))
        repo_label = "local:" + os.path.abspath(spec[1])
        pin = "local"
        lic = "local"
        gated = False
        base_models = []
    else:
        _, repo, rrev = spec
        if args.rev:
            rrev = args.rev
        api_base = os.environ.get("BUILD_MODEL_API_BASE", "https://huggingface.co/api/models")
        if api_base.endswith("/"):
            api_base = api_base[:-1]
        revp = rrev or "main"
        meta = None
        last = None
        for u in (api_base + "/%s/revision/%s?blobs=true" % (repo, urllib.parse.quote(revp, safe="")),
                  api_base + "/%s?blobs=true" % repo):
            try:
                st, _, body = http_get(u, {"Accept": "application/json"})
            except Exception as e:
                last = e
                continue
            if st in (401, 403):
                return refuse("gated repository without access")
            if st != 200:
                last = RuntimeError("metadata GET -> HTTP %s" % st)
                continue
            try:
                j = json.loads(body.decode("utf-8", "replace"))
            except Exception as e:
                last = e
                continue
            meta = normalize_hf_meta(j, repo, rrev)
            break
        if meta is None:
            return refuse("cannot read metadata: %s" % last)
        if meta.get("gated"):
            return refuse("gated repository without access")
        lic_from = None
        if not meta.get("license"):  # a conversion without a license of its own is under its base model's
            meta["license"], lic_from = sources.inherited_license(meta.get("base_models"), lambda r: hf_meta(r, None))
        if not meta.get("license"):
            return refuse("missing license")
        pin = meta.get("sha") or meta.get("rev") or (rrev or "main")
        repo_label = repo
        base_label = repo.split("/")[-1]
        lic = meta.get("license")
        gated = False
        base_models = meta.get("base_models") or []
        cand = []
        for f in meta.get("files") or []:
            fn = f["file"]
            if fn.endswith(".gguf"):
                cand.append({"kind": "gguf", "file": fn, "size": f.get("size"),
                             "sha256": f.get("sha256"), "url": None, "header": None})
            elif fn.endswith(".safetensors"):
                cand.append({"kind": "safetensors", "file": fn, "size": f.get("size"),
                             "sha256": f.get("sha256"), "url": None, "header": None})
        cfg = next((c for c in cand if c["file"] == "config.json"), None)
    def _rank(c):
        n = c["file"].lower()
        for i, k in enumerate(("bf16", "f16", "f32", "q8_0")):
            if k in n:
                return i
        return 9
    cand.sort(key=lambda c: (_rank(c), c["file"]))
    def read_header(c):
        c["url"] = file_url(repo, meta.get("sha") if meta.get("sha") and not rrev else pin, c["file"])
        try:
            c["header"], _ = header_via_ranges(c["url"])
        except Exception as e:
            return "cannot read header of %s: %s" % (c["file"], e)
    if spec[0] != "local":  # full precision first; the others only when there is none
        for wanted in (lambda c: _rank(c) <= 2, lambda c: _rank(c) > 2):
            todo = [c for c in cand if c["kind"] == "gguf" and c.get("size") is not None and wanted(c)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                bad = [w for w in ex.map(read_header, todo) if w]
            if bad:
                return refuse(bad[0])
            if any(is_float_source(c["header"]) and not sources.is_side_file(c["file"], gguf_arch(c["header"]), kv_dict(c["header"]), [t["name"] for t in c["header"]["tensors"][:4]]) for c in todo):
                break
    cand = splitsource.join(cand)
    gg = [c for c in cand if c["kind"] == "gguf" and c.get("header") is not None]
    adapter = None
    dense_gg, parts = [], 0
    for c in gg:
        n = len(c["header"]["tensors"])
        names = " ".join(t["name"] for t in c["header"]["tensors"][:20])
        if split_count(c["header"]) > 1:
            parts = split_count(c["header"])  # one part of a split file is not the model
        elif n <= 4 or "lora" in (c["file"].lower() + names.lower()):
            adapter = c
        elif sources.is_side_file(c["file"], gguf_arch(c["header"]), kv_dict(c["header"]), [t["name"] for t in c["header"]["tensors"][:4]]):
            continue  # a projector or a draft head beside the model is a companion, never the source
        else:
            dense_gg.append(c)
    if adapter is not None and not args.base:
        if not dense_gg and not [c for c in cand if c["kind"] == "safetensors"]:
            return refuse("low-rank adapter needs --base SOURCE2")
    picked = None
    note = ""
    why = ""
    pref_types = ["BF16", "F16", "F32"]
    pref_pat = None
    fam_pref = False
    if getattr(args, "family", None):
        try:
            _ps = (load_family(fdir, args.family).get("source") or {})
            if _ps.get("file_type") and str(_ps["file_type"]).upper() in ("BF16", "F16", "F32", "SAFETENSORS", "Q8_0"):
                _ft = str(_ps["file_type"]).upper()
                _ft = "safetensors" if _ft == "SAFETENSORS" else _ft
                pref_types = [_ft] + [t for t in pref_types if t != _ft]
                fam_pref = True
            if _ps.get("file"):
                pref_pat = str(_ps["file"])
                fam_pref = True
        except SystemExit:
            raise
        except Exception:
            pass
    if getattr(args, "source_file", None):
        want = args.source_file
        hit = [c for c in cand if os.path.basename(want) in [os.path.basename(x.get("file") or "") for x in c.get("parts") or [c]]]
        if not hit:
            return refuse("no such source file %s" % want)
        picked = hit[0]
        if picked.get("kind") == "safetensors":
            _all = [c for c in cand if c["kind"] == "safetensors"]
            picked = {"kind": "safetensors-set", "files": _all, "header": None,
                      "file": _all[0]["file"], "size": sum((c.get("size") or 0) for c in _all)}
        if picked.get("kind") == "gguf" and picked.get("header") is None and spec[0] != "local":
            dl_base = os.environ.get("BUILD_MODEL_DL_BASE")
            url = (dl_base.rstrip("/") + "/" + urllib.parse.quote(picked["file"], safe="/")) if dl_base else remote_file_url(repo, pin, picked["file"])
            picked["url"] = url
            try:
                p, _ = header_via_ranges(url)
            except Exception as e:
                return refuse("cannot read header of %s: %s" % (picked["file"], e))
            picked["header"] = p
        why = "forced --source-file"
        if picked.get("kind") == "gguf" and picked.get("header") is not None and split_count(picked["header"]) > 1:
            return refuse(split_source_text(picked["file"], split_count(picked["header"])))
        if picked.get("kind") == "gguf" and picked.get("header") is not None and not is_float_source(picked["header"]):
            mt = main_type(picked["header"])
            if mt != "Q8_0":
                return refuse("low-bit requantize refused: %s is %s" % (picked["file"], mt))
            note = "requantized from Q8_0"
    sf_list = [c for c in cand if c["kind"] == "safetensors"]
    q8 = [c for c in dense_gg if main_type(c["header"]) == "Q8_0" and
          set(types_2d(c["header"])) <= (FLOAT_TYPES | {"Q8_0"})]
    # An 8-bit file may hold a few tensors below 8 bits (a draft head's experts, say). It is a source only for a
    # family whose table stores each of those at 8 bits or more: widened, never squeezed a second time (checked below).
    q8 += [dict(c, low2d=True) for c in dense_gg if main_type(c["header"]) == "Q8_0" and c not in q8]
    if picked is None:
        if pref_types[0] == "safetensors" and sf_list:
            picked = {"kind": "safetensors-set", "files": sf_list, "header": None,
                      "file": sf_list[0]["file"], "size": sum((c.get("size") or 0) for c in sf_list)}
            why = "family source safetensors"
        if picked is None and pref_types[0] == "Q8_0" and q8:
            picked = sorted(q8, key=lambda c: (bool(c.get("low2d")), c.get("size") or 0))[0]
            why, note = "family source Q8_0", "requantized from Q8_0"
    if picked is None:
        floats = [c for c in dense_gg if is_float_source(c["header"])]
        for w in pref_types:
            if w in ("safetensors", "Q8_0"):
                continue
            hit = [c for c in floats if main_type(c["header"]) == w]
            if pref_pat:
                pat_hit = [c for c in hit if pref_pat in c["file"]]
                if pat_hit:
                    hit = pat_hit
            if hit:  # the whole model has the most tensors; a head or a part beside it has fewer
                picked = sorted(hit, key=lambda c: (-len(c["header"]["tensors"]), c.get("size") or 0))[0]
                why = ("family source %s" % w) if w == pref_types[0] and pref_pat is None and fam_pref else (
                    "family source file pattern" if pref_pat and pref_pat in picked["file"] else "default %s" % w)
                break
    if picked is None and sf_list:
        picked = {"kind": "safetensors-set", "files": sf_list, "header": None,
                  "file": sf_list[0]["file"], "size": sum((c.get("size") or 0) for c in sf_list)}
    if picked is None and q8:
        picked = sorted(q8, key=lambda c: (bool(c.get("low2d")), c.get("size") or 0))[0]
        note = "requantized from Q8_0"
    if picked is None and dense_gg:
        best = sorted(dense_gg, key=lambda c: -(c.get("size") or 0))[0]
        return refuse("no full-precision source (BF16/F16/F32 GGUF, safetensors or Q8_0 GGUF); "
                      "the largest file is %s (%s): requantizing from it would lose quality" %
                      (best["file"], main_type(best["header"])))
    if picked is None and parts:
        return refuse(split_source_text(next(c["file"] for c in gg if split_count(c["header"]) > 1), parts))
    if picked is None:
        return refuse("no usable source file (need BF16/F16/F32 GGUF, safetensors, or Q8_0 GGUF)")
    cfgsig = None
    if picked.get("kind") == "safetensors-set":
        # Original weights: the family is read from config.json (model type and every size in it).
        hparams = {}
        cfgj = None
        try:
            if spec[0] == "local":
                _cp = cfg if (cfg and os.path.isfile(str(cfg))) else os.path.join(local_root or "", "config.json")
                if os.path.isfile(_cp):
                    with open(_cp, encoding="utf-8") as f:
                        cfgj = json.load(f)
            else:
                dl_base = os.environ.get("BUILD_MODEL_DL_BASE")
                curl = (dl_base.rstrip("/") + "/config.json") if dl_base else remote_file_url(repo, pin, "config.json")
                st, _, body = http_get(curl)
                if st == 200:
                    cfgj = json.loads(body.decode("utf-8", "replace"))
        except Exception:
            cfgj = None
        if not isinstance(cfgj, dict) or not cfgj.get("model_type"):
            return refuse("original-weights repository without a readable config.json (model_type): cannot tell its family")
        cfgsig = sources.config_signature(cfgj)
        arch = cfgsig["model_type"]
    else:
        arch = gguf_arch(picked["header"])
        hparams = gguf_hparams(picked["header"])
    try:
        avail = sorted(n[:-5] for n in os.listdir(fdir) if n.endswith(".json"))
    except FileNotFoundError:
        avail = []
    fam = None
    fname = args.family
    rel = "same shape"
    if fname:
        try:
            fam = load_family(fdir, fname)
        except FileNotFoundError:
            return refuse("unknown family %s" % fname)
        fam_why = "--family"
        if cfgsig is not None:
            m = sources.match_config(fam, cfgsig)
            fcfg = ((fam.get("match") or {}).get("config")) or {}
            if m is None and fcfg:
                return refuse("family %s is for model type %s; this repository is %s" %
                              (fname, fcfg.get("model_type"), cfgsig.get("model_type")))
            if m is None and fam.get("arch") != arch:
                return refuse("family %s has no config signature (run families-enrich) and its architecture %s is not "
                              "this repository's model type %s" % (fname, fam.get("arch"), arch))
            rel = m or "sibling"
        else:
            if arch and fam.get("arch") != arch:
                return refuse("new family: needs an engine port")
            if arch:
                rel = match_family(fam, arch, hparams) or "same shape"
    else:
        same = []
        sib = []
        for n in avail:
            try:
                f = load_family(fdir, n)
            except SystemExit:
                continue
            m = sources.match_config(f, cfgsig) if cfgsig is not None else None
            if m is None and cfgsig is None:
                m = match_family(f, arch, hparams) if arch else None
            if m == "same shape":
                same.append((n, f))
            elif m == "sibling":
                sib.append((n, f))
        fam_why = None
        if same:
            fname, fam, fam_why = sources.pick_family(same, repo, base_models)
            rel = "same shape"
        elif sib:
            fname, fam, fam_why = sources.pick_family(sib, repo, base_models)
            rel = "sibling"
        elif cfgsig is not None:
            return refuse("new family: needs an engine port (no family file for model type %s; %d family files know a "
                          "config signature)" % (cfgsig.get("model_type"),
                                                 sum(1 for n in avail if ((_safe_family(fdir, n).get("match") or {}).get("config")))))
        else:
            return refuse("new family: needs an engine port")
        if not getattr(args, "source_file", None) and not getattr(args, "family", None):
            _fs = (fam.get("source") or {})
            _ft = str(_fs.get("file_type") or "").upper()
            _ft = "safetensors" if _ft == "SAFETENSORS" else _ft
            _cur = candidate_source_type(picked) if picked.get("kind") != "safetensors-set" else "safetensors"
            if _ft in ("BF16", "F16", "F32") and _cur != _ft:
                _alt = [c for c in dense_gg if is_float_source(c["header"]) and main_type(c["header"]) == _ft]
                if _fs.get("file"):
                    _ph = [c for c in _alt if _fs["file"] in c["file"]]
                    if _ph:
                        _alt = _ph
                if _alt:
                    picked = sorted(_alt, key=lambda c: (-len(c["header"]["tensors"]), c.get("size") or 0))[0]
                    why = "family source %s" % _ft
                    arch = gguf_arch(picked["header"])
                    hparams = gguf_hparams(picked["header"])
    table, ftype = family_table(fdir, fam)
    conv_tmpl = conv_from = None
    support, widened = [], []
    if picked.get("kind") == "safetensors-set":
        # The tensor list exists only after conversion; a same-shape family's reference gives the output size.
        out_bytes = (fam.get("reference") or {}).get("size") if rel == "same shape" else None
        unknown = []
        n_tensors = (fam.get("reference") or {}).get("tensors") if rel == "same shape" else None
        conv_tmpl, conv_from = sources.resolve_converter(getattr(args, "converter", None))
        if spec[0] != "local":
            support = sources.support_files(meta.get("files") or [])
    else:
        unknown = []
        out_bytes = 0
        for t in picked["header"]["tensors"]:
            want = map_output_type(t["name"], table)
            if want is None:
                unknown.append("%s (%s)" % (t["name"], t["type_name"]))
                continue
            tid = NAME_TYPE.get(want, NAME_TYPE.get(want.upper(), None))
            if tid is None or tensor_bytes(tid, t["dims"]) is None:
                unknown.append("%s (->%s)" % (t["name"], want))
                continue
            if len(t["dims"]) >= 2 and t["type_name"] not in (FLOAT_TYPES | {"Q8_0"}):
                if want.upper() not in (FLOAT_TYPES | {"Q8_0"}):
                    return refuse("low-bit requantize refused: %s is %s in the source and would be squeezed again to %s" % (t["name"], t["type_name"], want))
                widened.append("%s %s" % (t["name"], t["type_name"]))
            out_bytes += tensor_bytes(tid, t["dims"])
        n_tensors = len(picked["header"]["tensors"])
        if out_bytes is not None:
            out_bytes += 1024 + n_tensors * 128
    im_need = sources.imatrix_requirement(fam)
    im_path = getattr(args, "imatrix", None) or sources.find_imatrix(fam)
    if im_need is not None or im_path:
        ok_im, why_im = sources.check_imatrix(fam, im_path)
        if not ok_im and im_path:
            return refuse(why_im)
    if unknown:
        return refuse("tensors the family table does not know: %s" % ", ".join(sorted(unknown)[:8]))
    if widened:  # said in the plan and on the card: these were below 8 bits upstream, and storing them wider adds nothing back
        note = (note + "; " if note else "") + "%d tensors are below 8 bits in the source and are stored wider, not better: %s" % (len(widened), ", ".join(widened[:4]))
    census, packed = {}, []
    if picked.get("kind") == "safetensors-set":
        src_bytes = sum((c.get("size") or 0) for c in sf_list)
        conv_bytes = src_bytes
        try:  # the headers say what the converted file will weigh: F32 halves, a packed 4-bit or 8-bit source grows
            rds = []
            for c in sf_list:
                u = None if c.get("path") else file_url(repo, pin if pin != "main" else (meta.get("sha") or "main"), c["file"])
                rds.append((lambda a, b, c=c: sources.read_span(c["path"], a, b)) if c.get("path") else (lambda a, b, u=u: fetch_range(u, a, b)[1]))
            census = sources.census_of(rds)
            conv_bytes, packed = sources.converted_estimate(census, getattr(args, "outtype", None) or sources.outtype_of(fam))
        except Exception as e:
            census, packed, note = {}, [], (note + "; " if note else "") + "source headers not read (%s): converted size taken as the source size" % type(e).__name__
    else:
        src_bytes = picked.get("size") or 0
        conv_bytes = 0
    tags = list((meta or {}).get("tags") or []) + list(kv_dict(picked["header"]).get("general.tags") or [] if picked.get("header") else [])
    images = {"family": fname, "text_only": getattr(args, "text_only", False),
              "takes_images": vision_check.takes_images(tags, [c["file"] for c in cand], cfgj if cfgsig else None, fam, arch)}
    no_images = vision_check.refusal(dict(images, text_only=images["text_only"] is True), fam)
    if images["text_only"] == "auto":  # a caller that only asks whether the record builds
        images["text_only"] = no_images is not None
    elif no_images:
        return refuse(no_images)
    images["requires_vision"] = bool(images["takes_images"]) and not images["text_only"]
    built = vision_check.for_build(fam, images)
    n_also = len(also)
    q_bytes = (out_bytes or 0) * (1 + n_also)
    comp_bytes, comp_text = sources.companion_plan(built)  # shards are a second copy of the output; one file is linked
    peak = src_bytes + conv_bytes + (out_bytes or 0) * (1 + n_also + ((out_bytes or 0) > SPLIT_BYTES)) + comp_bytes + 2 * 1024**3
    t_dl = src_bytes / rates["download_Bps"] if rates["download_Bps"] else 0
    t_conv = (src_bytes / rates["convert_Bps"]) if picked.get("kind") == "safetensors-set" else 0
    t_enc = ((out_bytes or 0) / rates["encode_Bps"]) if rates.get("encode_Bps") else 0
    t_chk = ((out_bytes or 0) / rates["check_Bps"]) if rates.get("check_Bps") else 0
    if args.work:
        try:
            free = shutil.disk_usage(os.path.abspath(args.work) if os.path.exists(os.path.abspath(args.work)) else os.getcwd()).free
        except Exception:
            free = shutil.disk_usage(os.getcwd()).free
        free = int(os.environ.get("BUILD_MODEL_DISK_FREE", str(free)))
        if peak > free:
            return refuse("disk short (needs %s, has %s)" % (short_gb(peak), short_gb(free)))
    need_conv = picked.get("kind") == "safetensors-set"
    sampling, sampling_from = maker_sampling(spec, repo_label, pin, base_models, local_root)
    plan = {**images, "source": args.source, "repo": repo_label, "rev": pin,
            "license": lic, "base_models": base_models,
            "relation": rel, "arch": arch, "hparams": hparams,
            "note": note, "also": also,
            "source_type": candidate_source_type(picked) if picked.get("kind") != "safetensors-set" else "safetensors",
            "source_why": why,
            "picked": {k: picked.get(k) for k in ("kind", "file", "size", "sha256")},
            "files": ([{"file": c["file"], "size": c.get("size"), "sha256": c.get("sha256"),
                        "url": c.get("url"), "kind": c["kind"]} for c in
                       (sf_list if picked.get("kind") == "safetensors-set" else picked.get("parts") or [picked])]
                      + [{"file": c["file"], "size": c.get("size"), "sha256": c.get("sha256"), "url": None,
                          "kind": "support"} for c in support]
                      + ([{"file": adapter["file"], "size": adapter.get("size"),
                           "sha256": adapter.get("sha256"), "url": adapter.get("url"),
                           "kind": "adapter"}] if adapter is not None and picked.get("kind") != "safetensors-set" and adapter is not picked else [])),
            "n_tensors": n_tensors, "out_bytes": out_bytes,
            "src_bytes": src_bytes, "peak_bytes": peak, "conv_bytes": conv_bytes, "source_census": census, "packed_source": packed,
            "seconds": {"fetch": t_dl, "convert": t_conv, "quantize": t_enc,
                        "verify": 60.0, "package": 30.0, "check": t_chk},
            "rates_used": rates, "need_converter": need_conv,
            "converter": conv_tmpl, "converter_from": conv_from,
            "outtype": (getattr(args, "outtype", None) or sources.outtype_of(fam)) if need_conv else None,
            "config": ({"model_type": cfgsig["model_type"], "sig": cfgsig["sig"]} if cfgsig else None),
            "family_why": fam_why,
            "imatrix": ({"required": im_need, "path": os.path.abspath(im_path) if im_path else None}
                        if (im_need is not None or im_path) else None),
            "quant": fam.get("quant") or None,
            "base": args.base}
    if sampling:
        plan["sampling"], plan["sampling_from"] = sampling, sampling_from
    if spec[0] == "local":
        plan["local_root"] = local_root
        plan["picked"]["path"] = picked.get("path", spec[1] if os.path.isfile(spec[1]) else None)
        if picked.get("kind") == "safetensors-set":
            plan["local_files"] = sf_list
    with open(args.o, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)
    rows = [("source", "%s @ %s" % (repo_label, pin)),
            ("source file", "%s (%s)" % (picked.get("file"), why or "default")),
            ("family", "%s (%s%s)" % (fname, rel, ("; " + fam_why) if fam_why and fam_why != "--family" else "")),
            ("tensors", str(n_tensors) if n_tensors else "known after conversion"),
            ("output", short_gb(out_bytes) if out_bytes else "unknown"),
            ("disk peak", short_gb(peak)),
            ("fetch", "%.1f min" % (t_dl / 60)),
            ("encode", "%.1f min" % (t_enc / 60)),
            ("check", "%.1f min" % (t_chk / 60))]
    if need_conv:
        rows.append(("convert", ("to %s with the converter from %s" % (getattr(args, "outtype", None) or sources.outtype_of(fam), conv_from)) if conv_tmpl
                     else "NEEDS A CONVERTER: pass --converter 'CMD {srcdir} {out} {outtype}' or set SUPERROC_CONVERTER"))
    rows += [("source form", sources.source_form_row(census, conv_bytes, packed))] if packed else []
    own = sorted(k for k in kv_dict(picked["header"]) if k.startswith("general.sampling.")) if picked.get("header") else []
    rows.append(("sampling", "in the source file: " + ", ".join(k.split(".", 2)[2] for k in own) if own else
                 "%s (from %s)" % (", ".join("%s %s" % kv for kv in sampling.items()), sampling_from) if sampling else
                 "the maker names none: replies are greedy unless the recipe says otherwise"))
    rows += [("license", "%s, from the base model %s" % (lic, lic_from))] if spec[0] != "local" and lic_from else []
    if im_need is not None:
        rows.append(("imatrix", sources.imatrix_plan_row(fam, im_path)))
    if (fam.get("quant") or {}).get("post_pass"):
        rows.append(("post-pass", str(fam["quant"]["post_pass"])))
    rows += [("companions", comp_text)] if comp_text else []
    if images["takes_images"] or images["text_only"]:
        rows.append(("images", ("TEXT ONLY: no image input in this build" if images["text_only"] else
                                "ships %s, and is ready only after the image check" % os.path.basename(built["mmproj"]["file"]))
                     + (" (the source takes images: %s)" % images["takes_images"] if images["takes_images"] else "")))
    if cfgsig is not None and rel == "sibling":
        for d in sources.config_diff(fam, cfgsig):
            rows.append(("differs", d))
    if note:
        rows.append(("note", note))
    if rel == "sibling":
        print("sibling: needs the full quality check")
    w = max(len(k) for k, _ in rows)
    for k, v in rows:
        print("%-*s  %s" % (w, k, v))
    return 0

def stage_path(work, num, name):
    return os.path.join(work, "stages", "%02d-%s.json" % (num, name))

def write_receipt(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)

def file_id(path):
    if not os.path.exists(path): return {"path": path, "bytes": None, "sha256": None}
    return {"path": path, "bytes": os.path.getsize(path), "sha256": sha_file(path)}

def receipt_ok(path, inputs, argv=None):
    """A stage is done when its receipt says ok, its inputs are unchanged, its outputs exist and,
    where argv is given, it ran this very command (another converter type or quantizer option is another build)."""
    if not os.path.exists(path):
        return False
    try:
        with open(path, encoding="utf-8") as f:
            r = json.load(f)
    except Exception:
        return False
    if not r.get("ok"):
        return False
    if argv is not None and r.get("argv") != list(argv):
        return False
    old = {i.get("path"): i.get("sha256") for i in r.get("inputs") or []}
    for i in inputs:
        p = i.get("path")
        want = old.get(p)
        if want is None:
            if i.get("sha256") is None:
                continue
            return False
        cur = i.get("sha256")
        if cur is None:
            if not os.path.exists(p):
                return False
            cur = sha_file(p)
        if cur != want:
            return False
    for o in r.get("outputs") or []:
        if not os.path.exists(o.get("path")):
            return False
    return True

def converter_files(cmd):
    """The programs a converter command names, so that a changed one runs again."""
    try:
        words = shlex.split(cmd)
    except ValueError:
        return []
    return [p for p in (shutil.which(words[0]) if words else None, *words[1:]) if p and "{" not in p and os.path.isfile(p)]

def do_fetch(plan, work, follow=None):
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as hashing:  # a file is hashed while it arrives
        return fetch_files(plan, work, hashing, follow)

def fetch_files(plan, work, hashing, follow=None):
    """FOLLOW(arriving) is told of each file whose download starts."""
    srcd = os.path.join(work, "source")
    os.makedirs(srcd, exist_ok=True)
    t0 = time.time()
    got, shas, arrived = [], {}, []  # a 50 GB source is hashed once, not once per use
    for f in plan.get("files") or []:
        if f.get("kind") == "adapter":
            continue
        keep_tree = (plan.get("picked") or {}).get("kind") == "safetensors-set"
        dest = os.path.join(srcd, f["file"] if keep_tree else os.path.basename(f["file"]))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if plan.get("local_root"):
            src = f.get("path") or os.path.join(plan["local_root"], f["file"])
            if not src or not os.path.exists(src):
                src = plan.get("picked", {}).get("path") or plan.get("local_root")
                if os.path.isfile(src):
                    dest = src
                    got.append(dest)
                    continue
            got.append(src)
            continue
        url = f.get("url")
        if not url:
            dl_base = os.environ.get("BUILD_MODEL_DL_BASE")
            if dl_base:
                url = dl_base.rstrip("/") + "/" + urllib.parse.quote(f["file"], safe="/")
            else:
                url = remote_file_url(plan["repo"], plan["rev"], f["file"])
        segs = os.path.join(work, "fetch-segs", f["file"].replace("/", "__") if keep_tree else os.path.basename(f["file"]))
        if os.path.exists(dest) and f.get("size") and os.path.getsize(dest) == f["size"]:
            if f.get("sha256"):
                shas[dest] = sha_file(dest)
                if shas[dest] == f["sha256"]:
                    got.append(dest)
                    continue
            else:
                got.append(dest)
                continue
        arriving = ahead.Arriving(dest + ".part") if f.get("size") and f.get("sha256") else None
        if arriving:
            arrived.append((f, dest, hashing.submit(arriving.sha256)))
            if follow:
                follow(arriving)
        try:
            fetch_one(url, dest, f.get("size"), f.get("sha256"), segs, arriving=arriving)
        finally:
            if arriving:
                arriving.end()
        got.append(dest)
        if any(h.done() and h.result() != a["sha256"] for a, _, h in arrived):
            break  # no point in the rest
    bad = False
    for f, dest, h in arrived:
        shas[dest] = remember_sha(dest, h.result())
        if shas[dest] != f["sha256"]:
            os.remove(dest)
            eprint("fetch: sha256 mismatch for %s" % f["file"])
            bad = True
    if bad:
        return None, 4
    sums = os.path.join(work, "SHA256SUMS.source")
    with open(sums, "w", encoding="utf-8") as out:
        for f, dest in zip([x for x in plan.get("files") or [] if x.get("kind") != "adapter"], got):
            if os.path.isfile(dest):
                out.write("%s  %s\n" % (shas.get(dest) or sha_file(dest), os.path.basename(dest)))
    return got, 0

def census_of(qbin, path):
    try:
        r = subprocess.run([qbin, "census", path, "--json"], capture_output=True, text=True, timeout=120)
        if r.returncode == 0 and r.stdout.strip():
            return json.loads(r.stdout.strip().split("\n")[-1]), ""
    except Exception:
        pass
    try:
        r = subprocess.run([qbin, "types", path], capture_output=True, text=True, timeout=120)
        if r.returncode == 0:
            mp = {}
            for line in r.stdout.splitlines():
                if line.startswith("#") or not line.strip():
                    continue
                p = line.split()
                if len(p) >= 2:
                    mp[p[0]] = p[1]
            return {"tensors": mp}, ""
    except Exception as e:
        return None, str(e)
    try:
        with open(path, "rb") as f:
            parsed = parse_gguf_header(f.read(64 << 20))
        mp = {t["name"]: t["type_name"] for t in parsed["tensors"]}
        return {"tensors": mp, "n_tensors": len(mp)}, ""
    except Exception as e:
        return None, str(e)

def unknown_tensors(parsed, table):
    """Tensors the family's table has no type for. The quantizer would pick one by itself."""
    return ["%s (%s)" % (t["name"], t["type_name"]) for t in parsed["tensors"] if map_output_type(t["name"], table) is None]

def kv_diffs(src, out):
    """What a build must carry over from its source: the tokenizer, the chat template and the architecture's values."""
    arch = str(gguf_arch(src))
    diffs = []
    for k, (sha, _) in src["whole"].items():
        if not k.startswith(("tokenizer.", arch + ".")) and k not in ("general.chat_template", "general.architecture"):
            continue
        got = out["whole"].get(k)
        if got is None:
            diffs.append("kv %s is missing" % k)
        elif got[0] != sha:
            diffs.append("kv %s changed %s -> %s" % (k, sha, got[0]))
    return diffs

def preflight_run(args, plan, fam, fdir, work, stop_at):
    """Why this run would fail after its download, or None (see preflight.py)."""
    why = preflight.missing_part(plan, fam, args.quant_bin, args.converter, stop_at >= 1, stop_at >= 2)
    if why or stop_at < 2:
        return why
    given = getattr(args, "imatrix", None) or (plan.get("imatrix") or {}).get("path")
    imp, why = preflight.matrix_problem(fam, given, work, lambda r, v, f, d: fetch_one(file_url(r, v, f), d, None, None, os.path.join(work, "fetch-segs")))
    files = [f for f in plan.get("files") or [] if f.get("kind") != "adapter"]
    if why or (plan.get("picked") or {}).get("kind") != "gguf":
        return why
    like, recipe = os.path.join(fdir, fam["types"]) if fam.get("types") else None, (fam.get("serve") or {}).get("recipe")
    ok, said = preflight.rehearse(
        work, [(f.get("url") or file_url(plan["repo"], plan["rev"], f["file"]), f.get("size")) for f in files], lambda u: header_via_ranges(u)[0], fetch_range,
        lambda i, o: quantize_stage.quant_argv(args.quant_bin, like, imp, None, None, None, None, [], i, o, None if recipe == "auto" else recipe,
                                str(os.cpu_count() or 4), [], (fam.get("quant") or {}).get("post_pass")))
    if not ok:
        return "the quantizer does not take this build: %s" % said
    print("rehearsal: the quantizer takes this build")
    return None

def cmd_run(args):
    with open(args.plan, encoding="utf-8") as f:
        plan = json.load(f)
    work = os.path.abspath(args.work)
    os.makedirs(os.path.join(work, "stages"), exist_ok=True)
    fdir = families_dir_of(args)
    fam = load_family(fdir, plan["family"])
    no_images = vision_check.refusal(plan, fam)
    if no_images:  # a plan made before this was asked, or edited since
        eprint("refused: " + no_images)
        return 3
    table, ftype = family_table(fdir, fam)
    until = args.until
    order = ["fetch", "convert", "quantize", "verify", "package", "check"]
    if until and until not in order:
        eprint("error: unknown stage %s" % until)
        return 2
    stop_at = order.index(until) if until else len(order) - 1
    lim = sources.file_limit_short(plan)
    if lim:
        eprint("refused: this process may not write a file larger than %s (ulimit -f) and the run writes one of %s: "
               "raise the limit, or run the build where none is set" % (short_gb(lim[0]), short_gb(lim[1])))
        return 3
    short = sources.disk_shortfall(work, plan)  # the plan's check may be old, or made for another disk
    if short:
        eprint("refused: disk short for the rest of this run (still to write %s plus a 2 GB margin, free %s)" % (short_gb(short[0]), short_gb(short[1])))
        return 3
    handoff.keep_plan(work, args.plan, plan)
    rc = 0
    fetched, early = [], None
    quant_out = os.path.join(work, "quantized.gguf")
    conv_out = os.path.join(work, "converted.gguf")
    if 0 <= stop_at:
        rp = stage_path(work, 1, "fetch")
        t0 = time.time()
        if plan.get("local_root"):
            fetched, frc = do_fetch(plan, work)
            rec = {"stage": "fetch", "argv": ["fetch", plan["source"]], "inputs": [],
                   "outputs": [file_id(p) for p in fetched], "seconds": round(time.time() - t0, 2),
                   "started": t0, "ended": time.time(), "ok": frc == 0}
            write_receipt(rp, rec)
            if frc:
                return frc
        else:
            inps = [{"path": f.get("url") or f["file"], "bytes": f.get("size"), "sha256": f.get("sha256")}
                    for f in plan.get("files") or [] if f.get("kind") != "adapter"]
            if receipt_ok(rp, inps):
                with open(rp, encoding="utf-8") as f:
                    r = json.load(f)
                fetched = [o["path"] for o in r.get("outputs") or []]
                print("fetch: cached")
            else:
                why = preflight_run(args, plan, fam, fdir, work, stop_at)
                if why:
                    eprint("refused before the download: " + why)
                    return 3
                try:
                    with FETCH_LOCK:
                        t0 = time.time()
                        short = sources.disk_shortfall(work, plan)  # models before this one in a batch have used some
                        if short:
                            eprint("refused: disk short (still to write %s plus a 2 GB margin, free %s)" % (short_gb(short[0]), short_gb(short[1])))
                            return 3
                        early = quantize_stage.bind(sys.modules[__name__]).start_early(args, plan, fam, fdir, work, quant_out) if stop_at >= 2 else None
                        frc = 1
                        try:
                            fetched, frc = do_fetch(plan, work, early and early.follow)
                        finally:
                            if early:
                                early.close(frc == 0)
                except KeyboardInterrupt:
                    write_receipt(rp, {"stage": "fetch", "argv": sys.argv, "inputs": inps,
                                       "outputs": [], "seconds": round(time.time() - t0, 2),
                                       "started": t0, "ended": time.time(), "ok": False})
                    raise
                if frc:
                    write_receipt(rp, {"stage": "fetch", "argv": sys.argv, "inputs": inps,
                                       "outputs": [], "seconds": round(time.time() - t0, 2),
                                       "started": t0, "ended": time.time(), "ok": False})
                    return frc
                rec = {"stage": "fetch", "argv": ["fetch", plan["source"]], "inputs": inps,
                       "outputs": [file_id(p) for p in fetched], "seconds": round(time.time() - t0, 2),
                       "started": t0, "ended": time.time(), "ok": True}
                write_receipt(rp, rec)
    if 1 <= stop_at:
        rp = stage_path(work, 2, "convert")
        t0 = time.time()
        if plan.get("picked", {}).get("kind") == "safetensors-set":
            conv, _conv_from = sources.resolve_converter(args.converter)
            conv = conv or plan.get("converter")
            if not conv:
                eprint("refused: original-weights source needs a converter: pass --converter "
                       "'CMD {srcdir} {out} {outtype}' or set SUPERROC_CONVERTER")
                return 3
            inps = [file_id(p) for p in fetched + converter_files(conv) if os.path.isfile(p)]
            weights = [p for p in fetched if p.endswith(".safetensors")]
            srcdir = plan.get("local_root") or os.path.join(work, "source")
            cmd = sources.render_converter(conv, srcdir, weights, conv_out + ".part", plan.get("outtype") or "bf16")
            if receipt_ok(rp, inps, [cmd]) and os.path.exists(conv_out):
                print("convert: cached")
            else:
                with BUILD_LOCK:
                    t0 = time.time()
                    r = subprocess.run(cmd, shell=True)
                if r.returncode == 0 and os.path.exists(conv_out + ".part"):
                    os.replace(conv_out + ".part", conv_out)
                elif r.returncode == 0:
                    eprint("convert: the converter wrote no file at %s" % (conv_out + ".part"))
                    r = subprocess.CompletedProcess(cmd, 1)
                if r.returncode != 0:
                    write_receipt(rp, {"stage": "convert", "argv": [cmd], "inputs": inps,
                                       "outputs": [], "seconds": round(time.time() - t0, 2),
                                       "started": t0, "ended": time.time(), "ok": False})
                    return r.returncode or 1
                write_receipt(rp, {"stage": "convert", "argv": [cmd], "inputs": inps,
                                   "outputs": [file_id(conv_out)], "seconds": round(time.time() - t0, 2),
                                   "started": t0, "ended": time.time(), "ok": True})
        else:
            write_receipt(rp, {"stage": "convert", "argv": ["convert", "skip"],
                               "inputs": [], "outputs": [],
                               "seconds": 0.0, "started": t0, "ended": time.time(), "ok": True})
            conv_out = None
    if plan.get("picked", {}).get("kind") == "safetensors-set":
        qin = conv_out
    else:
        qin = fetched[0] if fetched else None
        if qin is None:
            with open(stage_path(work, 1, "fetch"), encoding="utf-8") as f:
                r = json.load(f)
            outs = r.get("outputs") or []
            qin = outs[0]["path"] if outs else None
    also = list(plan.get("also") or []) + list(args.also or [])
    if 2 <= stop_at and conv_out:  # the plan checked a GGUF source; a converted one has its tensor list only now
        unknown = unknown_tensors(read_local_header(conv_out)[0], table)
        if unknown:
            eprint("refused: tensors the family table does not know: %s" % ", ".join(sorted(unknown)[:8]))
            return 3
    if 2 <= stop_at:
        rp = stage_path(work, 3, "quantize")
        t0 = time.time()
        command, why_im = quantize_stage.bind(sys.modules[__name__]).quant_settings(args, plan, fam, fdir, work, qin)
        if why_im:
            eprint("refused: " + why_im)
            return 3
        like, imp = command.like, command.imp
        # The quantizer and the importance matrix too: another file at the same path makes another model.
        inps = [file_id(p) for p in (*(splitsource.beside(qin) if qin else ()), like, imp, shutil.which(args.quant_bin or "")) if p and os.path.isfile(p)]
        outs = [quant_out] + [os.path.join(work, "quantized-%s.gguf" % a) for a in also]
        cur_in = [{"path": (i["path"] if isinstance(i, dict) else i), "sha256": (i.get("sha256") if isinstance(i, dict) else None)} for i in inps]
        argv = command(quant_out)
        if receipt_ok(rp, cur_in, argv) and all(os.path.exists(o) for o in outs):
            print("quantize: cached")
        else:
            with BUILD_LOCK:
                r = early.result(argv, inps) if early else None  # made while the source arrived
            made_early = r is not None
            # A build that is already here is handed to the quantizer: what did not change is copied from it
            # (byte-identical to encoding it again), only the rest is encoded. The receipt keeps the plain command.
            prev, man = quant_out + ".prev", ".manifest.json"  # the quantizer proves reuse from the old build's manifest
            if not made_early:
                if os.path.exists(quant_out) and os.path.exists(quant_out + man):
                    os.replace(quant_out, prev)
                    os.replace(quant_out + man, prev + man)
                with BUILD_LOCK:
                    t0 = time.time()
                    r = subprocess.run(argv[:1] + ["--reuse", prev] + argv[1:] if os.path.exists(prev) else argv)
            for old in ((prev, prev + man) if r.returncode == 0 else ()):
                if os.path.exists(old):
                    os.remove(old)
            if r.returncode != 0:
                write_receipt(rp, {"stage": "quantize", "argv": argv, "inputs": inps,
                                   "outputs": [], "seconds": round(time.time() - t0, 2),
                                   "started": t0, "ended": time.time(), "ok": False})
                return r.returncode or 1
            for j, a in enumerate(also):
                prev = quant_out if j == 0 else os.path.join(work, "quantized-%s.gguf" % also[j - 1])
                outp = os.path.join(work, "quantized-%s.gguf" % a)
                argv2 = command(outp, quant_out, a)
                with BUILD_LOCK:
                    r2 = subprocess.run(argv2)
                if r2.returncode != 0:
                    write_receipt(rp, {"stage": "quantize", "argv": argv2, "inputs": inps,
                                       "outputs": [], "seconds": round(time.time() - t0, 2),
                                       "started": t0, "ended": time.time(), "ok": False})
                    return r2.returncode or 1
            write_receipt(rp, {"stage": "quantize", "argv": argv, "inputs": inps, "during_download": made_early,
                               "outputs": [file_id(o) for o in outs],
                               "seconds": round(time.time() - t0, 2),
                               "started": t0, "ended": time.time(), "ok": True})
    if 3 <= stop_at:
        rp = stage_path(work, 4, "verify")
        t0 = time.time()
        census, cerr = census_of(args.quant_bin, quant_out)
        diffs = []
        if census is None:
            diffs.append("census failed: %s" % cerr)
        else:
            tm = census.get("tensors") if isinstance(census, dict) else None
            if isinstance(tm, dict):
                try:
                    if qin and os.path.exists(qin):
                        srcp = splitsource.local_header(qin, read_local_header)[0]
                        for t in srcp["tensors"]:
                            want = map_output_type(t["name"], table)
                            got = tm.get(t["name"])
                            if want is None:
                                diffs.append("%s: not in the family table, stored as %s" % (t["name"], got))
                            elif got != want:
                                diffs.append("%s: want %s got %s" % (t["name"], want, got))
                        if census.get("n_tensors") and census["n_tensors"] != len(srcp["tensors"]):
                            diffs.append("tensor count: want %d got %s" % (len(srcp["tensors"]), census["n_tensors"]))
                        elif len(tm) != len(srcp["tensors"]):
                            diffs.append("tensor count: want %d got %d" % (len(srcp["tensors"]), len(tm)))
                        if plan.get("out_bytes") and os.path.exists(quant_out):
                            if abs(os.path.getsize(quant_out) - plan["out_bytes"]) > max(1 << 20, plan["out_bytes"] * 0.05):
                                diffs.append("size: want %d got %d" % (plan["out_bytes"], os.path.getsize(quant_out)))
                        diffs += kv_diffs(srcp, read_local_header(quant_out)[0])
                except Exception as e:
                    diffs.append("verify read failed: %s" % e)
            else:
                diffs.append("census has no tensor table")
        try:
            _qkv = kv_dict(read_local_header(quant_out)[0])
            _exp = {"source.repo": str(plan.get("repo")), "source.rev": str(plan.get("rev")),
                    "source.file": str((plan.get("picked") or {}).get("file")),
                    "family": str(plan.get("family"))}
            for _k, _v in _exp.items():
                if _qkv.get("superroc.quant." + _k) != _v:
                    diffs.append("provenance superroc.quant.%s: want %r got %r" % (_k, _v, _qkv.get("superroc.quant." + _k)))
            if not _qkv.get("superroc.quant.source.sha256"):
                diffs.append("provenance superroc.quant.source.sha256 missing")
            if not _qkv.get("superroc.quant.family.sha256"):
                diffs.append("provenance superroc.quant.family.sha256 missing")
        except Exception as e:
            diffs.append("provenance read failed: %s" % e)
        same_as_reference = None
        ref_diffs = []
        _ref = fam.get("reference") or {}
        _rfile = getattr(args, "reference_file", None) or (
            os.path.join(args.reference_dir, dest_name_of(plan, fam)[1]) if getattr(args, "reference_dir", None) else None)
        if _ref.get("repo") and _rfile:
            _cur_t = str(plan.get("source_type") or "")
            _fam_t = str(((fam.get("source") or {}).get("file_type")) or "")
            if _fam_t and _cur_t and _cur_t.upper() == _fam_t.upper() and os.path.exists(_rfile):
                try:
                    _qa = tensor_payload_hashes(quant_out)
                    _qb = tensor_payload_hashes(_rfile)
                    for _n in sorted(set(_qa) | set(_qb)):
                        if _n not in _qa:
                            ref_diffs.append("%s: missing in output" % _n)
                        elif _n not in _qb:
                            ref_diffs.append("%s: missing in reference" % _n)
                        elif _qa[_n] != _qb[_n]:
                            ref_diffs.append("%s: differs output %s reference %s" % (_n, _qa[_n][:2], _qb[_n][:2]))
                    same_as_reference = not ref_diffs
                except Exception as e:
                    ref_diffs.append("reference read failed: %s" % e)
                    same_as_reference = False
                for _d in ref_diffs[:20]:
                    print("reference diff: " + _d)
                print("same_as_reference: %s" % same_as_reference)
                if getattr(args, "require_same", False) and not same_as_reference:
                    diffs.append("reference differs: %d tensor(s)" % len(ref_diffs))
            elif getattr(args, "require_same", False) and _fam_t and _cur_t and _cur_t.upper() != _fam_t.upper():
                diffs.append("reference skipped: source %s != family source %s" % (_cur_t, _fam_t))
        if getattr(args, "require_same", False) and same_as_reference is None and not any(d.startswith("reference ") for d in diffs):
            diffs.append("reference not compared: the family names %s, the file is %s" % (
                _ref.get("repo") or "no reference", _rfile if _rfile and os.path.exists(_rfile) else "not here (%s)" % _rfile))
        for d in diffs:
            print("verify diff: " + d)
        ok = not diffs
        write_receipt(rp, {"stage": "verify", "argv": ["verify", quant_out], "inputs": [file_id(quant_out)],
                           "outputs": [file_id(quant_out)], "seconds": round(time.time() - t0, 2),
                           "started": t0, "ended": time.time(), "ok": ok, "diffs": diffs,
                           "same_as_reference": same_as_reference, "reference_diffs": ref_diffs,
                           "reference_file": _rfile})
        if not ok:
            return 4
        if args.drop_source and plan.get("local_root") is None:
            for p in fetched:
                if p.startswith(os.path.join(work, "source") + os.sep) and os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass
    if 4 <= stop_at:
        prc = cmd_package(work, args.plan, fdir)
        if prc:
            return prc
    if 5 <= stop_at:
        rp = stage_path(work, 6, "check")
        t0 = time.time()
        batchf = os.path.join(work, "intake.json")
        smoke, checkf = os.path.join(TOOL_DIR, "smoke.py"), os.path.join(work, "check.json")
        tested = handoff.packaged_model(work) or quant_out  # what ships, not the file it was made from
        if args.check_cmd:
            if os.path.exists(checkf):  # the result of an earlier check is not the result of this one
                os.remove(checkf)
            cmd = args.check_cmd.replace("{batch}", batchf).replace("{model}", tested).replace("{out}", checkf).replace("{smoke}", smoke).replace("{tune}", os.path.join(TOOL_DIR, "tune.py")).replace("{work}", work)
            with CHECK_LOCK:
                t0 = time.time()
                r = subprocess.run(cmd, shell=True)
            write_receipt(rp, {"stage": "check", "argv": [cmd], "inputs": [file_id(batchf)],
                               "outputs": [], "seconds": round(time.time() - t0, 2),
                               "started": t0, "ended": time.time(), "ok": r.returncode == 0})
            if re.search(r"\{(model|work|batch)\}", args.check_cmd):
                handoff.name_tested_model(work)
            handoff.write_review(work)
            return r.returncode
        print("check: %s --bin SUPERROC --model %s --out %s" % (smoke, tested, checkf))
        write_receipt(rp, {"stage": "check", "argv": ["check", "printed"], "inputs": [file_id(batchf)] if os.path.exists(batchf) else [],
                           "outputs": [], "seconds": round(time.time() - t0, 2),
                           "started": t0, "ended": time.time(), "ok": True})
    try:
        with RATES_LOCK:
            update_rates(rates_path_of(args), work)
    except Exception:
        pass
    return rc

def render_title(pat, title):
    return pat.replace("{title}", title)

def dest_name_of(plan, fam):
    """The model's title and the published file name its family gives it. The family's own source names the model only
    when this is that model (its repository, a conversion of it, a local copy): a fine-tune keeps its own name."""
    repo, known = plan["repo"], str((fam.get("source") or {}).get("repo") or "")
    title = title_of_repo(known)
    same = [title_of_repo(r).lower() for r in (known, known.replace("/", "_"))]  # some conversions have the owner in their name
    if repo.startswith("local:"):
        title = title or repo.split("/")[-1].replace(":", "-")
    elif not title or title_of_repo(repo).lower() not in same:
        title = title_of_repo(repo)
    title = title.replace(":", "-")
    return title, render_title(fam.get("file_pattern") or "{title}-Q4_0-ROCmFP4.gguf", title)

def cmd_package(work, plan_path, fdir):
    import packaging
    return packaging.bind(sys.modules[__name__]).cmd_package(work, plan_path, fdir)

def update_rates(rpath, work):
    try:
        rates = load_rates(rpath)
    except Exception:
        return
    upd = dict(rates)
    mp = {"fetch": "download_Bps", "convert": "convert_Bps", "quantize": "encode_Bps", "check": "check_Bps"}
    for i, name in ((1, "fetch"), (2, "convert"), (3, "quantize"), (6, "check")):
        rp = stage_path(work, i, name)
        if not os.path.exists(rp):
            continue
        with open(rp, encoding="utf-8") as f:
            r = json.load(f)
        sec = r.get("seconds") or 0
        if sec <= 0 or r.get("during_download"):
            continue
        n = sum((o.get("bytes") or 0) for o in r.get("outputs") or []) or sum((x.get("bytes") or 0) for x in r.get("inputs") or [])
        if n <= 0:
            continue
        obs = n / sec
        key = mp[name]
        upd[key] = 0.7 * rates.get(key, obs) + 0.3 * obs
    os.makedirs(os.path.dirname(rpath) or ".", exist_ok=True)
    with open(rpath + ".new", "w", encoding="utf-8") as f:
        json.dump(upd, f, indent=2)
    os.replace(rpath + ".new", rpath)

def cmd_batch(args):
    root = os.path.abspath(args.work)
    os.makedirs(root, exist_ok=True)
    with open(args.list, encoding="utf-8") as f:
        lines = list(dict.fromkeys(l.strip() for l in f if l.strip() and not l.strip().startswith("#")))
    planning = threading.Lock()
    results = {}
    clean = lambda x: re.sub(r"[^A-Za-z0-9_.-]+-*", "-", x).strip("-")
    short = [clean(l.split("@")[0].split("/")[-1].split(":")[-1]) or "m%d" % i for i, l in enumerate(lines)]
    folders = [s if short.count(s) == 1 else clean(l) for s, l in zip(short, lines)]  # two models of one name: the owner too
    def one(line, slug):
        src = re.sub(r"\s+--text-only$", "", line)
        w = os.path.join(root, slug)
        os.makedirs(w, exist_ok=True)
        st = {"model": line, "stage": "plan", "result": "running", "minutes": {}}
        results[line] = st
        try:
            pa = argparse.Namespace(source=src, text_only=src != line, rev=None, family=None, families_dir=args.families_dir,
                                    rates=args.rates, work=w, also=[], base=None, converter=args.converter, o=os.path.join(w, "plan.json"))
            with planning:
                rc = cmd_plan(pa)
            if rc:
                st.update(stage="plan", result="plan-failed")
                return
            plan = json.load(open(pa.o, encoding="utf-8"))
            ra = argparse.Namespace(plan=pa.o, work=w, quant_bin=args.quant_bin, converter=args.converter,
                                    until=None, drop_source=False, check_cmd=args.check_cmd, also=[],
                                    families_dir=args.families_dir, rates=args.rates, reference_dir=args.reference_dir)
            st["stage"] = "run"
            rc = cmd_run(ra)
            try:
                tot = {}
                for i, nm in ((1, "fetch"), (2, "convert"), (3, "quantize"), (4, "verify"), (5, "package"), (6, "check")):
                    p = stage_path(w, i, nm)
                    if os.path.exists(p):
                        tot[nm] = round(json.load(open(p, encoding="utf-8")).get("seconds", 0) / 60.0, 3)
                st["minutes"] = tot
            except Exception:
                pass
            st.update(stage="done", result="ok" if rc == 0 else "failed(%d)" % rc)
        except Exception as e:
            import traceback
            st.update(stage="error", result="failed: %s: %s" % (type(e).__name__, e), trace=traceback.format_exc())
        # Why a build did not finish stays in its folder, for `status` and for whoever looks later.
        fail = os.path.join(w, "FAILED.txt")
        if st["result"] == "ok":
            if os.path.exists(fail):
                os.remove(fail)
        else:
            with open(fail, "w", encoding="utf-8") as f:
                f.write("%s\n%s" % (st["result"], st.pop("trace", "")))
            eprint("batch: %s: %s" % (line, st["result"]))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(lines))) as ex:
        list(ex.map(one, lines, folders))
    cmd_status(argparse.Namespace(root=root))
    bad = sum(1 for v in results.values() if v["result"] != "ok")
    verdict = handoff.run(root)  # the review pages and the batch record; without a check command no build can be ready yet
    return 1 if bad or (args.check_cmd and verdict) else 0

def cmd_status(args):
    root = os.path.abspath(args.root)
    rows = []
    for name in sorted(os.listdir(root) if os.path.exists(root) else []):
        w = os.path.join(root, name)
        if not os.path.isdir(w):
            continue
        mins = {}
        stage = "plan"
        res = "unknown"
        if os.path.exists(os.path.join(w, "plan.json")):
            stage = "planned"
            res = "planned"
        for i, nm in ((1, "fetch"), (2, "convert"), (3, "quantize"), (4, "verify"), (5, "package"), (6, "check")):
            p = stage_path(w, i, nm)
            if os.path.exists(p):
                try:
                    r = json.load(open(p, encoding="utf-8"))
                    mins[nm] = round(r.get("seconds", 0) / 60.0, 3)
                    stage = nm
                    res = "ok" if r.get("ok") else "failed"
                except Exception:
                    pass
        if os.path.exists(os.path.join(w, "FAILED.txt")):
            res = open(os.path.join(w, "FAILED.txt"), encoding="utf-8").readline().strip()[:160] or "failed"
        rows.append({"model": name, "stage": stage, "minutes": mins, "result": res})
    print("%-24s %-10s %-40s %s" % ("model", "stage", "minutes", "result"))
    for r in rows:
        print("%-24s %-10s %-40s %s" % (r["model"][:24], r["stage"], json.dumps(r["minutes"]), r["result"]))
    with open(os.path.join(root, "board.json"), "w", encoding="utf-8") as f:
        json.dump({"models": rows}, f, indent=2)
    return 0

def write_family_files(outd, name, parent, srcinfo, repo, rev, fn, sha, p):
    arch = gguf_arch(p)
    hp = gguf_hparams(p)
    ft = file_type_of(p)
    os.makedirs(outd, exist_ok=True)
    with open(os.path.join(outd, name + ".types.tsv"), "w", encoding="utf-8") as f:
        f.write("#file_type\t%s\n" % ft)
        for t in p["tensors"]:
            f.write("%s\t%s\n" % (t["name"], t["type_name"]))
    own = [n for n in (title_of_repo(repo), title_of_repo((srcinfo or {}).get("repo"))) if n and n in fn]
    if own:
        file_pattern = fn.replace(own[0], "{title}", 1)
    else:  # the name ends where the storage type or the recipe begins: a model's own name has hyphens too
        file_pattern = "{title}" + (re.search(r"(?i)-(q\d|rocmfp4|bf16|f16|g4_).*$", fn) or ["-Q4_0-ROCmFP4.gguf"])[0]
    file_pattern = re.sub(r"-\d{5}-of-\d{5}(?=\.gguf$)", "", file_pattern)
    skel = {"schema": SCHEMA_FAMILY, "name": name, "arch": arch,
            "match": {"arch": arch, "hparams": {k: hp.get(k) for k in HPARAM_KEYS if k in hp}},
            "types": name + ".types.tsv",
            "reference": {"repo": repo, "rev": rev, "file": fn, "sha256": sha},
            "source": {"repo": (srcinfo["repo"] if srcinfo else None),
                       "file_type": ((srcinfo or {}).get("file_type")),
                       "file": ((srcinfo or {}).get("file"))},
            "imatrix": {"policy": "reuse-parent" if parent else "none", "repo": parent, "rev": None, "file": None, "sha256": None},
            "mtp": {"policy": "none"}, "drafter": {"ship": False},
            "mmproj": {"ship": False}, "file_pattern": file_pattern,
            "serve": {"recipe": "auto", "context": None, "effort": None}, "notes": "skeleton from family-from"}
    with open(os.path.join(outd, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(skel, f, indent=2)
    return skel

def family_from_exact(repo, rev_hint, filename, outd, name, parent, srcinfo):
    api_base = os.environ.get("BUILD_MODEL_API_BASE", "https://huggingface.co/api/models").rstrip("/")
    dl_base = os.environ.get("BUILD_MODEL_DL_BASE")
    revp = rev_hint or "main"
    st, _, body = http_get(api_base + "/%s/revision/%s?blobs=true" % (repo, urllib.parse.quote(revp, safe="")))
    if st != 200:
        st, _, body = http_get(api_base + "/%s?blobs=true" % repo)
    if st != 200:
        raise RuntimeError("metadata HTTP %s" % st)
    meta = normalize_hf_meta(json.loads(body.decode("utf-8", "replace")), repo, rev_hint)
    rev = meta.get("sha") or revp
    ggs = [f for f in meta["files"] if f["file"].endswith(".gguf")]
    if filename:
        hit = [f for f in ggs if f["file"] == filename]
        if not hit:
            raise RuntimeError("file %s not in repo" % filename)
        ent = hit[0]
    else:
        if not ggs:
            raise RuntimeError("no GGUF in repo")
        ggs.sort(key=lambda c: c.get("size") or 0)
        ent = ggs[0]
    fn = ent["file"]
    sha = ent.get("sha256")
    size = ent.get("size")
    url = (dl_base.rstrip("/") + "/" + urllib.parse.quote(fn, safe="/")) if dl_base else remote_file_url(repo, rev, fn)
    p, _ = header_via_ranges(url)
    skel = write_family_files(outd, name, parent, srcinfo, repo, rev, fn, sha, p)
    return skel, p, size

def cmd_family_from(args):
    outd = os.path.abspath(args.out_dir or families_dir_of(args))
    os.makedirs(outd, exist_ok=True)
    srcinfo = parse_family_source_arg(getattr(args, "up_source", None))
    spec = parse_source_spec(args.source)
    if spec[0] == "local":
        gp = spec[1] if os.path.isfile(spec[1]) else sorted(
            [os.path.join(r, n) for r, _, ns in os.walk(spec[1]) for n in ns if n.endswith(".gguf")])[0]
        p, _ = read_local_header(gp)
        write_family_files(outd, args.name, args.parent, srcinfo, "local", "local",
                           os.path.basename(spec[1]), None, p)
    else:
        _, repo, rrev = spec
        try:
            family_from_exact(repo, args.rev or rrev, args.file, outd, args.name, args.parent, srcinfo)
        except RuntimeError as e:
            eprint("error: %s" % e)
            return 1
    print("wrote %s and %s" % (args.name + ".types.tsv", args.name + ".json"))
    return 0

def cmd_families_enrich(args):
    import enrich
    return enrich.run(sys.modules[__name__], args)

def cmd_families_sync(args):
    import family_cmds
    return family_cmds.bind(sys.modules[__name__]).cmd_families_sync(args)

def cmd_upstream_check(args):
    import family_cmds
    return family_cmds.bind(sys.modules[__name__]).cmd_upstream_check(args)

def cmd_family_pin(args):
    import family_cmds
    return family_cmds.bind(sys.modules[__name__]).cmd_family_pin(args)

def cmd_report(args):
    import family_cmds
    return family_cmds.bind(sys.modules[__name__]).cmd_report(args)

def main(argv=None):
    args = parse_args(argv or sys.argv[1:])
    if args.cmd == "plan":
        return cmd_plan(args)
    if args.cmd == "run":
        return cmd_run(args)
    if args.cmd == "package":
        return cmd_package(os.path.abspath(args.work), os.path.abspath(args.plan), families_dir_of(args))
    if args.cmd == "batch":
        return cmd_batch(args)
    if args.cmd == "status":
        return cmd_status(args)
    if args.cmd == "family-from":
        return cmd_family_from(args)
    if args.cmd == "families-sync":
        return cmd_families_sync(args)
    if args.cmd == "upstream-check":
        return cmd_upstream_check(args)
    if args.cmd == "drafter-check":
        return __import__("family_cmds").bind(sys.modules[__name__]).cmd_drafter_check(args)
    if args.cmd == "families-check":
        return __import__("family_cmds").bind(sys.modules[__name__]).cmd_families_check(args)
    if args.cmd == "families-enrich":
        return cmd_families_enrich(args)
    if args.cmd == "family-pin":
        return cmd_family_pin(args)
    if args.cmd == "imatrix-add":
        print("%s  %s" % tuple(reversed(sources.add_imatrix(args.file))))
        return 0
    if args.cmd == "handoff":
        return handoff.run(args.dir)
    if args.cmd == "report":
        return cmd_report(args)
    return 2
if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (urllib.error.URLError, OSError) as e:  # the network or the disk: one line, not a stack (BUILD_MODEL_TRACE=1 shows it)
        if os.environ.get("BUILD_MODEL_TRACE"):
            raise
        eprint("error: %s: %s" % (type(e).__name__, e))
        raise SystemExit(1)
