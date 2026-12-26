#!/usr/bin/env python3
"""Source resolution for the model builder.

Three questions the builder must answer before it downloads anything:
  1. An original-weights repository (safetensors + config.json): which family is it?
     Answered from config.json alone: the model type and every size in it.
  2. How does it become a full-precision GGUF? A converter command, given once per machine.
  3. How was the family's reference file built? Read from the reference file's own header
     (recipe, post-pass, importance matrix), so a rebuild uses the same settings.

Standard library only. No network code here: callers pass in what they fetched.
"""
import hashlib
import json
import os
import re

# Keys of a config.json that are not sizes of the network.
_SKIP_KEYS = {
    "transformers_version", "torch_dtype", "dtype", "use_cache", "max_length", "seed",
    "max_new_tokens", "num_beams", "top_k", "min_length", "no_repeat_ngram_size",
    "num_return_sequences", "early_stopping", "diversity_penalty", "length_penalty",
}
WEIGHT_EXT = (".safetensors", ".gguf", ".bin", ".pt", ".pth", ".onnx", ".h5", ".msgpack",
              ".ot", ".npz", ".npy", ".tflite", ".mlmodel")
SKIP_EXT = (".md", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".mp4", ".pdf", ".ipynb")
SUPPORT_MAX_BYTES = 64 << 20
CONVERTER_ENV = ("SUPERROC_CONVERTER", "BUILD_MODEL_CONVERTER")
OUTTYPES = ("bf16", "f16", "f32")


def _sizes(prefix, obj, out, depth):
    for k, v in obj.items():
        if k in _SKIP_KEYS or k.endswith("_token_id") or k.endswith("_token_ids") or k.startswith("_"):
            continue
        key = prefix + k
        if isinstance(v, bool):
            continue
        if isinstance(v, int):
            out[key] = v
        elif isinstance(v, list) and 0 < len(v) <= 128 and all(isinstance(x, int) and not isinstance(x, bool) for x in v):
            out[key] = list(v)
        elif isinstance(v, dict) and depth < 2:
            _sizes(key + ".", v, out, depth + 1)


def config_signature(cfg):
    """The shape of a model as its config.json states it: model type plus every integer size.

    Two repositories with the same signature have the same tensors with the same shapes,
    so one family's type table applies to both as it is.
    """
    keys = {}
    _sizes("", cfg, keys, 0)
    mt = cfg.get("model_type")
    arch = cfg.get("architectures")
    arch = arch[0] if isinstance(arch, list) and arch else None
    blob = json.dumps({"model_type": mt, "keys": keys}, sort_keys=True).encode("utf-8")
    return {"model_type": mt, "architecture": arch, "keys": keys,
            "sig": hashlib.sha256(blob).hexdigest()[:16]}


def match_config(fam, sig):
    """"same shape", "sibling" (same model type, other sizes) or None."""
    want = ((fam.get("match") or {}).get("config")) or {}
    if not want or not sig or not sig.get("model_type"):
        return None
    if want.get("model_type") != sig.get("model_type"):
        return None
    return "same shape" if want.get("sig") == sig.get("sig") else "sibling"


def config_diff(fam, sig, limit=6):
    """Human-readable size differences between a family and a repository."""
    want = (((fam.get("match") or {}).get("config")) or {}).get("keys") or {}
    have = (sig or {}).get("keys") or {}
    out = []
    for k in sorted(set(want) | set(have)):
        if want.get(k) != have.get(k):
            out.append("%s: family %s, this %s" % (k, want.get(k), have.get(k)))
    return out[:limit]


def pick_family(candidates, repo, base_models):
    """Several families share one shape (a model and its fine-tunes). Pick the parent.

    candidates: [(name, family)]. Order of preference: the family built from this very
    repository, then one built from a repository this one names as its base model,
    then the one whose name has the most words of these repositories' names, the shortest
    among equals (the base model's own family). Returns (name, family, why).
    """
    if not candidates:
        return None, None, None
    plain = lambda r: re.sub("-gguf$", "", str(r or "").lower())  # a model and its conversion are one source
    names = {plain(x) for x in ([repo] + list(base_models or [])) if x}
    words = {w for n in names for w in re.split(r"[^a-z0-9.]+", n.split("/")[-1])}

    def src(f):
        return plain((f.get("source") or {}).get("repo"))

    for n, f in candidates:
        if repo and src(f) == plain(repo):
            return n, f, "built from this repository before"
    for n, f in candidates:
        if src(f) and src(f) in names:
            return n, f, "family of its base model"
    n, f = sorted(candidates, key=lambda c: (-len(words & set(c[0].lower().split("-"))), len(c[0]), c[0]))[0]
    why = "only family with this shape" if len(candidates) == 1 else (
        "nearest name, then shortest of %d families with this shape, none of them made from it or its base (--family picks another): %s"
        % (len(candidates), ", ".join(sorted(c[0] for c in candidates))))
    return n, f, why


def support_files(files):
    """The small files a converter needs beside the weights: config, tokenizer, templates."""
    out = []
    for f in files or []:
        fn = f.get("file") or ""
        low = fn.lower()
        if not fn or low.startswith(".") or "/." in low:
            continue
        if low.endswith(WEIGHT_EXT) or low.endswith(SKIP_EXT):
            continue
        if os.path.basename(low) in ("license", "license.txt", "notice", "use_policy"):
            continue
        size = f.get("size")
        if size is None or size > SUPPORT_MAX_BYTES:
            continue
        out.append(f)
    return out


def factory_config_path():
    return os.environ.get("SUPERROC_FACTORY_CONFIG") or os.path.join(
        os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config"),
        "superroc", "factory.json")


def resolve_converter(arg, env=None):
    """(template, where it came from) or (None, None). Order: the flag, the environment, the machine's config file."""
    env = os.environ if env is None else env
    if arg:
        return arg, "--converter"
    for k in CONVERTER_ENV:
        if env.get(k):
            return env[k], k
    p = factory_config_path()
    try:
        with open(p, encoding="utf-8") as f:
            j = json.load(f)
        if isinstance(j, dict) and j.get("converter"):
            return str(j["converter"]), p
    except (OSError, ValueError):
        pass
    return None, None


def outtype_of(fam):
    t = str(((fam.get("source") or {}).get("outtype")) or "bf16").lower()
    return t if t in OUTTYPES else "bf16"


def render_converter(tmpl, srcdir, srcs, out, outtype):
    """Fill a converter template. {srcdir} the folder with config and weights, {src} the weight files,
    {out} the GGUF to write, {outtype} bf16 | f16 | f32."""
    def q(s):
        return "'" + str(s).replace("'", "'\\''") + "'"
    return (tmpl.replace("{srcdir}", q(srcdir)).replace("{src}", " ".join(q(s) for s in srcs))
            .replace("{out}", q(out)).replace("{outtype}", outtype))


def converter_uses_dir(tmpl):
    return "{srcdir}" in (tmpl or "")


def reference_build_facts(kv):
    """How a reference file was built, from its own header. Only what the header states."""
    def s(key):
        v = kv.get(key)
        if isinstance(v, (bytes, bytearray)):
            v = v.decode("utf-8", "replace")
        return v if isinstance(v, str) and v != "" else None
    facts = {"tool": s("superroc.quant.tool"), "recipe": s("superroc.quant.recipe"),
             "post_pass": s("superroc.quant.post_pass"),
             "imatrix_sha256": s("superroc.quant.imatrix.sha256"),
             "imatrix_source": s("superroc.quant.imatrix.source"),
             "output_tensor_type": s("superroc.quant.output_tensor_type"),
             "token_embedding_type": s("superroc.quant.token_embedding_type")}
    return {k: v for k, v in facts.items() if v is not None}


def imatrix_requirement(fam):
    """None, or {"sha256", "source"} when the family's reference was built with an importance matrix."""
    im = fam.get("imatrix") or {}
    if not isinstance(im, dict) or im.get("policy") in (None, "none"):
        return None
    return {"policy": im.get("policy"), "sha256": im.get("sha256"), "source": im.get("file") or im.get("source")}


STORED_BITS = {"F64": 64, "F32": 32, "F16": 16, "BF16": 16, "I64": 64, "I32": 32, "I16": 16,
               "I8": 8, "U8": 8, "BOOL": 8, "F8_E4M3": 8, "F8_E5M2": 8, "F8_E8M0": 8}
SCALE_TYPES = ("F8_E8M0",)  # exponent only: the block scales of a 4-bit format, never weights themselves
HEADER_CAP = 256 << 20
HEADER_FIRST = 1 << 20


def safetensors_census(read):
    """Elements per stored type of one .safetensors file: {type: [all elements, elements in tensors of 2+ dims]}.
    `read(start, end)` returns those bytes (a range request or a local read), so only the header is read."""
    import struct
    first = read(0, HEADER_FIRST - 1)  # one request holds most headers whole
    n = struct.unpack("<Q", first[:8])[0] if len(first) >= 8 else 0
    if not 2 <= n <= HEADER_CAP:
        raise ValueError("not a safetensors header (length %d)" % n)
    body = first[8:8 + n] if len(first) >= 8 + n else first[8:] + read(len(first), 8 + n - 1)
    out = {}
    for name, t in json.loads(body).items():
        if name == "__metadata__" or not isinstance(t, dict):
            continue
        c = 1
        for d in t.get("shape") or []:
            c *= int(d)
        e = out.setdefault(str(t.get("dtype")), [0, 0])
        e[0] += c
        e[1] += c if len(t.get("shape") or []) >= 2 else 0
    return out


def read_span(path, start, end):
    with open(path, "rb") as f:
        f.seek(start)
        return f.read(end - start + 1)


def census_of(readers, workers=8):
    """The summed census of several files, their headers read side by side."""
    import concurrent.futures
    total = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(workers, len(readers) or 1))) as ex:
        for one in ex.map(safetensors_census, readers):
            add_census(total, one)
    return total


def add_census(total, one):
    for k, (a, w) in one.items():
        e = total.setdefault(k, [0, 0])
        e[0] += a
        e[1] += w
    return total


def converted_estimate(census, outtype):
    """(bytes the converted file needs, [stored types below 16 bits that hold weights]).
    A weight stored in 8 bits or fewer still becomes one 16-bit (or 32-bit) value; a byte type may pack two
    4-bit weights, so it counts twice: for a packed source the figure is an upper bound."""
    wide = 4 if str(outtype).lower() == "f32" else 2
    total, packed = 0, []
    for k, (allc, w) in sorted(census.items()):
        bits = STORED_BITS.get(k, 32)
        if k in SCALE_TYPES:
            continue
        if bits <= 8 and w:
            packed.append(k)
            total += w * (1 if k.startswith("F8") else 2) * wide + (allc - w) * 4
        else:
            total += w * wide + (allc - w) * 4
    return total, packed


def source_form_row(census, conv_bytes, packed):
    """The plan's line about a source that is stored below 16 bits, or None."""
    if not packed:
        return None
    parts = ", ".join("%s %.2f B" % (k, census[k][1] / 1e9) for k in packed)
    return ("stored below 16 bits (%s): converts to up to %.1f GB, and the converter must read this form"
            % (parts, conv_bytes / 1e9))


SIDE_ARCHS = ("clip",)
SIDE_TYPES = ("mmproj", "projector", "clip-vision", "adapter", "imatrix")
SIDE_PREFIXES = ("mmproj", "projector", "dspark", "dflash", "mtp-", "drafter", "draft-")  # a model may carry "-MTP-" in its name


def is_side_file(name, arch, kv, tensor_names=()):
    """True for a GGUF that rides beside a model (vision projector, draft head, importance matrix) and can never
    be its source. A model whose name merely mentions its matrix ("...-imatrix-...") is still a model."""
    base = os.path.basename(str(name)).lower()
    if base.startswith("imatrix") or base.endswith((".imatrix.gguf", ".imatrix")) or any(
            str(t).endswith((".in_sum2", ".counts")) for t in tensor_names):
        return True
    return arch in SIDE_ARCHS or str((kv or {}).get("general.type") or "").lower() in SIDE_TYPES or base.startswith(SIDE_PREFIXES)


def license_text(name):
    """The full text of a license whose text is the same for everyone (Apache 2.0), or None. A license that names
    its owner (MIT, BSD) or has terms of its own must come from the model's repository."""
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "licenses", os.path.basename(str(name or "").lower()) + ".txt")
    if not os.path.isfile(p):
        return None
    with open(p, "rb") as f:
        return f.read()


def inherited_license(base_models, meta_of):
    """(license, repository) from the first base model that states one; (None, None) when none does.
    A conversion that carries no license of its own is under its base model's. `meta_of(repo)` reads a repository."""
    for b in base_models or []:
        repo = str(b).split(":")[-1]  # "quantized:owner/name" and "owner/name" both name the base
        if repo.count("/") != 1:
            continue
        try:
            lic = (meta_of(repo) or {}).get("license")
        except Exception:
            continue
        if lic:
            return lic, repo
    return None, None


DISK_MARGIN = 2 * 1024**3


def disk_shortfall(work, plan, env=None):
    """None, or (bytes still to write, bytes free) when the work folder's disk cannot hold the rest of a run.
    What is already in the folder counts as written (a file with two names once); a finished run needs nothing."""
    import shutil
    env = os.environ if env is None else env
    peak = int(plan.get("peak_bytes") or 0)
    if peak <= 0:
        return None
    seen, present = set(), 0
    for root, _dirs, files in os.walk(work):
        for n in files:
            try:
                st = os.stat(os.path.join(root, n))
            except OSError:
                continue
            if (st.st_dev, st.st_ino) not in seen:
                seen.add((st.st_dev, st.st_ino))
                present += min(st.st_size, st.st_blocks * 512)  # a download in progress has its full size from the start
    need = max(0, peak - DISK_MARGIN - present)
    if need == 0:
        return None
    try:
        free = shutil.disk_usage(work if os.path.isdir(work) else os.path.dirname(work) or ".").free
    except OSError:
        return None
    free = int(env.get("BUILD_MODEL_DISK_FREE", free))
    return (need, free) if need + DISK_MARGIN > free else None


def file_limit_short(plan):
    """None, or (limit in bytes, largest file this run writes) when the process's file-size limit is below it."""
    try:
        import resource
        soft = resource.getrlimit(resource.RLIMIT_FSIZE)[0]
        if soft == resource.RLIM_INFINITY:
            return None
    except Exception:
        return None
    need = max([int(f.get("size") or 0) for f in plan.get("files") or []] + [int(plan.get("conv_bytes") or 0), int(plan.get("out_bytes") or 0)])
    return (soft, need) if need > soft else None


def companion_plan(fam):
    """(bytes to fetch, text for the plan) for the projector, drafter and draft head a build brings along."""
    parts, total = [], 0
    for key in ("mmproj", "drafter", "mtp"):
        blk = fam.get(key) or {}
        if blk.get("file") and blk.get("policy") != "none" and (blk.get("ship") or blk.get("sha256")):
            total += int(blk.get("size") or 0)
            parts.append("%s %s (%s%s)" % (key, os.path.basename(blk["file"]), "published with the model" if blk.get("ship") else "for the checks",
                                           "" if blk.get("sha256") else ", NO HASH RECORDED: not fetched"))
    return total, "; ".join(parts)


IMATRIX_CMD_ENV, IMATRIX_CALIB_ENV = "SUPERROC_IMATRIX_CMD", "SUPERROC_IMATRIX_CALIB"


def resolve_imatrix_tool(env=None):
    """({"cmd", "calib"}, where from) for computing an importance matrix: the environment
    (SUPERROC_IMATRIX_CMD, SUPERROC_IMATRIX_CALIB), then the machine's config file (imatrix_cmd,
    imatrix_calib). A missing part is None."""
    env = os.environ if env is None else env
    tool, where = {"cmd": env.get(IMATRIX_CMD_ENV) or None, "calib": env.get(IMATRIX_CALIB_ENV) or None}, "the environment"
    if not (tool["cmd"] and tool["calib"]):
        p = factory_config_path()
        try:
            with open(p, encoding="utf-8") as f:
                j = json.load(f)
        except (OSError, ValueError):
            j = {}
        if isinstance(j, dict):
            if not tool["cmd"] and j.get("imatrix_cmd"):
                tool["cmd"], where = str(j["imatrix_cmd"]), p
            if not tool["calib"] and j.get("imatrix_calib"):
                tool["calib"] = str(j["imatrix_calib"])
    return tool, where


def render_imatrix_cmd(tmpl, model, out, calib):
    """Fill the template: {model} the full-precision file, {calib} the calibration text, {out} the matrix to write."""
    def q(s):
        return "'" + str(s).replace("'", "'\\''") + "'"
    return tmpl.replace("{model}", q(model)).replace("{calib}", q(calib)).replace("{out}", q(out))


def wants_computed_imatrix(fam, given):
    """True when the family's matrix is recomputed per model (policy "recompute") and none was given."""
    need = imatrix_requirement(fam)
    return need is not None and need.get("policy") == "recompute" and not given


def imatrix_plan_row(fam, given, env=None):
    """What the plan says about the importance matrix."""
    need = imatrix_requirement(fam) or {}
    if given:
        return "given: %s" % given
    if need.get("policy") == "recompute":
        tool, where = resolve_imatrix_tool(env)
        if tool["cmd"] and tool["calib"]:
            return "computed at run from the full-precision file (tool from %s, text %s)" % (where, os.path.basename(tool["calib"]))
        return ("NEEDS A TOOL: a fine-tune gets its own matrix: set SUPERROC_IMATRIX_CMD 'CMD {model} {calib} {out}' and "
                "SUPERROC_IMATRIX_CALIB, or pass --imatrix FILE")
    im = fam.get("imatrix") or {}
    if im.get("repo") and im.get("file") and im.get("sha256") and im.get("upstream") == "gone":
        return "NEEDED at run and NO LONGER PUBLISHED (it was %s in %s): imatrix-add your copy, sha256 %s" % (im["file"], im["repo"], im["sha256"][:16])
    if im.get("repo") and im.get("file") and im.get("sha256"):
        return "fetched at run from %s (%s, sha256 %s)" % (im["repo"], im["file"], im["sha256"][:16])
    return "NEEDED at run: the reference was built with one (%s, sha256 %s)" % (
        need.get("source") or "file not named", (need.get("sha256") or "not recorded")[:16])


def compute_imatrix(model, work, env=None, run=None):
    """Compute the importance matrix of `model` with the configured tool. The result is kept as
    WORK/imatrix.gguf with a record of what made it, and added to the store under its hash; an
    unchanged model, text and command reuse it. Returns (path, None) or (None, why)."""
    import subprocess
    tool, where = resolve_imatrix_tool(env)
    if not (tool["cmd"] and tool["calib"]):
        return None, ("this family computes an importance matrix per model and no tool is set: set SUPERROC_IMATRIX_CMD "
                      "'CMD {model} {calib} {out}' and SUPERROC_IMATRIX_CALIB (or imatrix_cmd / imatrix_calib in %s), "
                      "or pass --imatrix FILE" % factory_config_path())
    if not os.path.isfile(tool["calib"]):
        return None, "no such calibration text: %s" % tool["calib"]
    if not model or not os.path.isfile(model):
        return None, "no full-precision file to compute the importance matrix from"
    out, rec_path = os.path.join(work, "imatrix.gguf"), os.path.join(work, "imatrix.json")
    cmd = render_imatrix_cmd(tool["cmd"], model, out, tool["calib"])
    st = os.stat(model)
    key = {"cmd": cmd, "model_bytes": st.st_size, "model_mtime_ns": st.st_mtime_ns, "calib_sha256": sha256_file(tool["calib"])}
    try:
        with open(rec_path, encoding="utf-8") as f:
            old = json.load(f)
    except (OSError, ValueError):
        old = {}
    if os.path.isfile(out) and all(old.get(k) == v for k, v in key.items()) and old.get("sha256") == sha256_file(out):
        return out, None
    import time
    part, t0 = out + ".part", time.time()
    if os.path.exists(part):
        os.remove(part)
    r = (run or subprocess.run)(render_imatrix_cmd(tool["cmd"], model, part, tool["calib"]), shell=True)
    if r.returncode != 0 or not os.path.isfile(part) or os.path.getsize(part) == 0:
        return None, "the importance matrix tool failed (exit %s) or wrote nothing: %s" % (r.returncode, cmd)
    with open(part, "rb") as f:
        if f.read(4) != b"GGUF":
            return None, "the importance matrix tool did not write a GGUF file: %s" % cmd
    os.replace(part, out)
    key.update(sha256=sha256_file(out), seconds=round(time.time() - t0, 2), tool_from=where, calib=os.path.basename(tool["calib"]))
    with open(rec_path, "w", encoding="utf-8") as f:
        json.dump(key, f, indent=2)
    try:
        add_imatrix(out)
    except OSError:
        pass
    return out, None


def fetch_named_imatrix(fam, work, fetch):
    """(path in the store, None) for a matrix fetched from where the family record says it is published;
    (None, why) when the fetched file is not the recorded one; (None, None) when the record names no place.
    `fetch(repo, rev, file, dest)` downloads one file. Only a file with the recorded hash enters the store."""
    im = fam.get("imatrix") or {}
    if im.get("policy") in (None, "none", "recompute") or not (im.get("repo") and im.get("file") and im.get("sha256")):
        return None, None
    if im.get("upstream") == "gone":
        return None, ("the matrix is no longer published (it was %s in %s): put your copy in the store with imatrix-add, sha256 %s"
                      % (im["file"], im["repo"], im["sha256"]))
    tmp = os.path.join(work, "imatrix-fetched.gguf")
    os.makedirs(work, exist_ok=True)
    fetch(im["repo"], im.get("rev") or "main", im["file"], tmp)
    ok, why = check_imatrix(fam, tmp)
    dest = add_imatrix(tmp)[0] if ok else None
    os.remove(tmp)
    return dest, (None if ok else "the matrix at %s/%s is not the recorded one: %s" % (im["repo"], im["file"], why))


def imatrix_store():
    return os.environ.get("SUPERROC_IMATRIX_DIR") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "superroc", "imatrix")


def find_imatrix(fam, store=None):
    """The family's importance matrix from the machine's store, by content hash: STORE/<sha256>.gguf.
    None when the family needs none, records no hash, or the file is not there."""
    need = imatrix_requirement(fam)
    if need is None or not need.get("sha256"):
        return None
    path = os.path.join(store or imatrix_store(), need["sha256"] + ".gguf")
    return path if os.path.isfile(path) else None


def add_imatrix(path, store=None):
    """Put a file into the store under its hash (hard link when possible). Returns (stored path, sha256)."""
    import shutil
    store = store or imatrix_store()
    os.makedirs(store, exist_ok=True)
    digest = sha256_file(path)
    dest = os.path.join(store, digest + ".gguf")
    if not os.path.exists(dest):
        try:
            os.link(path, dest)
        except OSError:
            shutil.copyfile(path, dest)
    return dest, digest


def sha256_file(path, chunk=4 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def check_imatrix(fam, path):
    """(ok, message). A given importance matrix must be the one the reference was built with,
    unless the family allows a recomputed one (policy "recompute")."""
    need = imatrix_requirement(fam)
    if need is None:
        return (path is None, None if path is None else "family was built without an importance matrix: do not pass one")
    if not path:
        return False, ("family reference was built with an importance matrix (%s, sha256 %s): pass --imatrix FILE, "
                       "or add it once with `imatrix-add FILE`" %
                       (need.get("source") or "file not named", (need.get("sha256") or "not recorded")[:16]))
    if not os.path.isfile(path):
        return False, "no such importance matrix file: %s" % path
    if need.get("policy") == "recompute" or not need.get("sha256"):
        return True, None
    got = sha256_file(path)
    if got != need["sha256"]:
        return False, ("importance matrix differs from the family's (sha256 %s, family %s): a fine-tune needs its own "
                       "family entry with policy \"recompute\", or pass the family's file" % (got[:16], need["sha256"][:16]))
    return True, None


SAMPLING_KEYS = (("temperature", "temp", False, 0.0, 5.0), ("top_k", "top_k", True, 0, 1 << 20), ("top_p", "top_p", False, 0.01, 1.0),
                 ("min_p", "min_p", False, 0.0, 0.99), ("repetition_penalty", "penalty_repeat", False, 0.1, 10.0))


def maker_sampling(config):
    """The quantizer's --sampling values from the maker's generation_config.json; {} when it recommends none.
    A maker whose file says do_sample: false recommends the most likely token: nothing to write then either."""
    if not isinstance(config, dict) or config.get("do_sample") is False:
        return {}
    out = {}
    for theirs, ours, whole, low, high in SAMPLING_KEYS:
        v = config.get(theirs)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not low <= v <= high or (whole and v != int(v)):
            continue
        out[ours] = int(v) if whole else v
    return out
