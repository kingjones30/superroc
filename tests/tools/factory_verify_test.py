#!/usr/bin/env python3
"""What the verify stage of tools/factory/build_model.py must notice, and what a batch runs one at a time."""
import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "tools", "factory"))
import build_model as bm  # noqa: E402
import build_model_test as t  # noqa: E402  (the small GGUF writer and the stand-in quantizer)
import filesha  # noqa: E402

check = t.check
HP = dict(t.HP, vocab_size=1000)
HP.pop("vocab_size")


def write(path, tokens=1000, edit=None, tensors=None, drop=(), extra=()):
    """A GGUF with `tokens` tokens; `edit` maps a token's index to another word."""
    kv = [("general.architecture", 8, t.ARCH), ("general.file_type", 4, 0), ("tokenizer.chat_template", 8, "{{ messages }}")]
    kv += [("%s.%s" % (t.ARCH, k), 4, v) for k, v in HP.items()] + [("%s.rope.freq_base" % t.ARCH, 6, 10000.0)]
    kv += [("tokenizer.ggml.tokens", 9, [(edit or {}).get(i, "tok%d" % i) for i in range(tokens)])] + list(extra)
    kv = [e for e in kv if e[0] not in drop]
    tensors = tensors or t.TENS
    h = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)))
    for k, vt, v in kv:
        t.w_str(h, k)
        t.w_val(h, vt, v)
    off = 0
    for name, dims, ty in tensors:
        t.w_str(h, name)
        h += struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", t.TYPES[ty], off)
        off += t.tsize(ty, dims)
    h += b"\0" * (-len(h) % 32)
    with open(path, "wb") as f:
        f.write(bytes(h) + b"\7" * off)
    return path


def header(path):
    return bm.read_local_header(path)[0]


def test_whole_values(tmp):
    src = header(write(os.path.join(tmp, "a.gguf")))
    check(bm.gguf_hparams(src).get("vocab_size") == 1000, "the vocabulary size is read from a long token list")
    check(bm.kv_dict(src)["tokenizer.ggml.tokens"][8] == "...", "the values kept for display stay short")
    check(bm.kv_diffs(src, header(write(os.path.join(tmp, "b.gguf")))) == [], "an equal header has no difference")
    for what, kw, word in (("token 500", {"edit": {500: "other"}}, "tokenizer.ggml.tokens changed"),
                           ("one token less", {"tokens": 999}, "tokenizer.ggml.tokens changed"),
                           ("no chat template", {"drop": ("tokenizer.chat_template",)}, "tokenizer.chat_template is missing"),
                           ("no rope base", {"drop": (t.ARCH + ".rope.freq_base",)}, "rope.freq_base is missing")):
        got = bm.kv_diffs(src, header(write(os.path.join(tmp, "c.gguf"), **kw)))
        check(len(got) == 1 and word in got[0], "%s is noticed: %s" % (what, got))
    more = header(write(os.path.join(tmp, "d.gguf"), extra=[("superroc.quant.family", 8, "f")]))
    check(bm.kv_diffs(src, more) == [], "a key the quantizer adds is not a difference")
    big = write(os.path.join(tmp, "big.gguf"), tokens=700000)
    check(os.path.getsize(big) > 9 << 20 and bm.gguf_hparams(header(big)).get("vocab_size") == 700000, "a header above 8 MiB is read whole")


def test_arrays_of_numbers(tmp):
    body = struct.pack("<I", 4) + struct.pack("<Q", 20) + struct.pack("<20I", *range(20))
    r = bm._R(body + b"\x2a")
    check(r.value(9) == list(range(8)) + ["..."] and r.o == len(body), "a long number array is skipped to its end")
    try:
        bm._R(body[:-1]).value(9)
        check(False, "a cut array is refused")
    except ValueError:
        check(True, "a cut array is refused")


def test_file_hash_is_kept(tmp):
    p = os.path.join(tmp, "h.bin")
    with open(p, "wb") as f:
        f.write(b"one")
    a, reads = bm.sha_file(p), []
    keep, filesha._sha_file = filesha._sha_file, lambda *x: reads.append(1) or keep(*x)
    try:
        check(bm.sha_file(p) == a and not reads, "an unchanged file is read once")
        with open(p, "wb") as f:
            f.write(b"two")
        os.utime(p, ns=(1, 1))
        check(bm.sha_file(p) == hashlib.sha256(b"two").hexdigest() and reads == [1], "a changed file is read again")
    finally:
        filesha._sha_file = keep


def test_files_are_hashed_while_they_arrive(tmp):
    data = {"%d.safetensors" % i: b"%d" % i * 1000 for i in range(4)}
    plan = {"repo": "o/m", "rev": "r", "picked": {"kind": "safetensors-set"},
            "files": [{"file": n, "size": len(d), "sha256": hashlib.sha256(d).hexdigest(), "url": "http://x/" + n} for n, d in data.items()]}
    again, keep, spoiled = [], (bm.fetch_one, filesha._sha_file), None

    def arrive(url, dest, size, sha, segs, arriving=None):
        body = data[os.path.basename(dest)] if os.path.basename(dest) != spoiled else b"other" * (size // 5)
        with open(dest + ".part", "wb") as f:
            f.truncate(size)
            arriving.opened()
            for at in range(0, size, 300):  # what is not there yet reads as zeros
                f.seek(at)
                f.write(body[at:at + 300])
                f.flush()
                arriving.advance(min(size, at + 300))
        os.replace(dest + ".part", dest)
    try:
        bm.fetch_one, filesha._sha_file = arrive, lambda p, c: again.append(p) or keep[1](p, c)
        got, rc = bm.do_fetch(plan, os.path.join(tmp, "a"))
        check(rc == 0 and [os.path.basename(p) for p in got] == list(data), "the files arrive: rc %s %s" % (rc, got))
        with open(os.path.join(tmp, "a", "SHA256SUMS.source")) as f:
            sums = dict(reversed(ln.split()) for ln in f)
        check(sums == {n: hashlib.sha256(d).hexdigest() for n, d in data.items()}, "every file's hash is written down")
        check([bm.sha_file(p) for p in got] == list(sums.values()) and not again, "no file is read a second time for its hash: %s" % again)
        spoiled = "2.safetensors"
        got, rc = bm.do_fetch(plan, os.path.join(tmp, "b"))
        left = sorted(os.listdir(os.path.join(tmp, "b", "source")))
        check(rc == 4 and got is None and spoiled not in left and "1.safetensors" in left, "a file with another hash is removed and stops the build: rc %s, kept %s" % (rc, left))
    finally:
        bm.fetch_one, filesha._sha_file = keep


def run(args, env):
    r = t.run_tool(args, env=env)
    return r.returncode, r.stdout + r.stderr


def test_command(tmp):
    fdir = os.path.join(tmp, "fam")
    t.mkfam(fdir, "t1", t.ARCH, HP, t.TMAP, context=2048, effort="fast")
    env = {"BUILD_MODEL_FAMILIES": fdir, "BUILD_MODEL_RATES": os.path.join(tmp, "rates.json")}
    stub = t.stub_bin(tmp)
    src = write(os.path.join(tmp, "m.gguf"))
    plan = os.path.join(tmp, "plan.json")
    rc, out = run(["plan", src, "-o", plan], env)
    check(rc == 0, "plan: %s" % out[-200:])
    base = ["run", plan, "--quant-bin", stub, "--until", "verify"]
    rc, out = run(base + ["--work", os.path.join(tmp, "w1")], env)
    check(rc == 0, "a faithful build passes: %s" % out[-200:])
    # the same quantizer, but it damages one token far into the vocabulary
    bad = os.path.join(tmp, "bad-quant")
    with open(stub) as f:
        text = f.read()
    with open(bad, "w") as f:
        f.write(text.replace("for _kv in prov:", 'kv = [(k, v, ["x" if s == "tok500" else s for s in x] if v == 9 else x) for k, v, x in kv]\nfor _kv in prov:', 1))
    os.chmod(bad, 0o755)
    rc, out = run(["run", plan, "--quant-bin", bad, "--until", "verify", "--work", os.path.join(tmp, "w2")], env)
    check(rc == 4 and "tokenizer.ggml.tokens changed" in out, "a damaged vocabulary stops the build: rc %s %s" % (rc, out[-200:]))
    rc, out = run(base + ["--work", os.path.join(tmp, "w3"), "--require-same"], env)
    check(rc == 4 and "reference not compared" in out, "--require-same without a reference file fails: rc %s %s" % (rc, out[-200:]))
    rc, out = run(["plan", write(os.path.join(tmp, "part.gguf"), extra=[("split.count", 4, 3), ("split.no", 4, 0)]), "-o", plan + "2"], env)
    check(rc == 3 and "one of 3 parts" in out, "one part of a split source is refused: rc %s %s" % (rc, out[-200:]))


def test_changed_tools_run_again(tmp):
    """The same command with another importance matrix or quantizer behind it is another build."""
    fdir = os.path.join(tmp, "fam")
    fam = t.mkfam(fdir, "t1", t.ARCH, HP, t.TMAP, context=2048, effort="fast")
    with open(os.path.join(fdir, "t1.json"), "w") as f:
        json.dump(dict(fam, imatrix={"policy": "recompute"}), f)
    env = {"BUILD_MODEL_FAMILIES": fdir, "BUILD_MODEL_RATES": os.path.join(tmp, "rates.json")}
    stub, im, plan = t.stub_bin(tmp), os.path.join(tmp, "imatrix.gguf"), os.path.join(tmp, "plan.json")
    with open(im, "wb") as f:
        f.write(b"first")
    rc, out = run(["plan", write(os.path.join(tmp, "m.gguf")), "-o", plan, "--imatrix", im], env)
    check(rc == 0, "plan with a matrix: %s" % out[-200:])
    cmd = ["run", plan, "--quant-bin", stub, "--until", "verify", "--work", os.path.join(tmp, "w")]
    run(cmd, env)
    rc, out = run(cmd, env)
    check(rc == 0 and "quantize: cached" in out, "nothing changed: the build is kept: %s" % out[-200:])
    for what, path, mode in (("matrix", im, "wb"), ("quantizer", stub, "ab")):
        with open(path, mode) as f:
            f.write(b"\n# other\n")
        rc, out = run(cmd, env)
        check(rc == 0 and "quantize: cached" not in out, "another %s at the same path builds again: %s" % (what, out[-200:]))
    words = "%s '%s' --in {srcdir} --out {out}" % (sys.executable, stub)
    check(bm.converter_files(words) == [shutil.which(sys.executable), stub], "the converter's own files are named: %s" % bm.converter_files(words))


def test_converted_tensor_without_a_type(tmp):
    """The tensor list of original weights is known only after the conversion."""
    fdir = os.path.join(tmp, "fam2")
    t.mkfam(fdir, "t1", t.ARCH, HP, t.TMAP, context=2048, effort="fast")
    conv = write(os.path.join(tmp, "conv.gguf"), tensors=t.TENS + [("blk.0.new_gate.weight", [256, 256], "BF16")])
    work = os.path.join(tmp, "w4")
    weights = os.path.join(tmp, "st")
    os.makedirs(weights)
    with open(os.path.join(weights, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", 2) + b"{}")
    plan = {"family": "t1", "source": weights, "local_root": weights, "repo": "local:st", "rev": "local", "outtype": "bf16",
            "picked": {"kind": "safetensors-set", "file": "model.safetensors"},
            "files": [{"file": "model.safetensors", "kind": "safetensors"}]}
    with open(os.path.join(tmp, "p4.json"), "w") as f:
        json.dump(plan, f)
    log = os.path.join(tmp, "argv.log")
    rc, out = run(["run", os.path.join(tmp, "p4.json"), "--work", work, "--quant-bin", t.stub_bin(tmp), "--converter", "cp '%s' {out}" % conv],
                  {"BUILD_MODEL_FAMILIES": fdir, "BUILD_MODEL_RATES": os.path.join(tmp, "rates.json"), "STUB_ARGV_LOG": log})
    check(rc == 3 and "blk.0.new_gate.weight" in out and not os.path.exists(log),
          "a tensor without a type stops the build before the encoding: rc %s %s" % (rc, out[-300:]))


def test_batch_takes_turns(tmp):
    """Four models at once: never two quantizers, and the checks still overlap with them."""
    log, lock = [], threading.Lock()
    real = subprocess.run

    def slow(cmd, *a, **kw):
        kind = "check" if kw.get("shell") else "build"
        if not kw.get("shell") and (len(cmd) < 2 or "census" in cmd or "--like" not in cmd):
            return real(cmd, *a, **kw)
        with lock:
            log.append((time.monotonic(), kind, 1))
        time.sleep(0.15)
        r = real(cmd, *a, **kw)
        with lock:
            log.append((time.monotonic(), kind, -1))
        return r

    fdir = os.path.join(tmp, "fam3")
    t.mkfam(fdir, "t1", t.ARCH, HP, t.TMAP, context=2048, effort="fast")
    names = [write(os.path.join(tmp, "b%d.gguf" % i), edit={999: "m%d" % i}) for i in range(4)]
    lst = os.path.join(tmp, "list.txt")
    with open(lst, "w") as f:
        f.write("\n".join(names))
    bm.subprocess.run = slow
    try:
        bm.cmd_batch(argparse.Namespace(list=lst, work=os.path.join(tmp, "batch"), families_dir=fdir, rates=os.path.join(tmp, "r.json"),
                                        converter=None, quant_bin=t.stub_bin(tmp), check_cmd="true", reference_dir=None))
    finally:
        bm.subprocess.run = real
    most = {}
    for kind in ("build", "check"):
        now = most[kind] = 0
        for _, k, d in sorted(log):
            now += d if k == kind else 0
            most[kind] = max(most[kind], now)
    n = {k: sum(1 for e in log if e[1] == k and e[2] == 1) for k in ("build", "check")}
    check(n == {"build": 4, "check": 4} and most == {"build": 1, "check": 1}, "one quantizer and one check at a time: %s, most at once %s" % (n, most))


def main():
    for fn in (test_whole_values, test_arrays_of_numbers, test_file_hash_is_kept,
               test_files_are_hashed_while_they_arrive, test_command, test_changed_tools_run_again, test_converted_tensor_without_a_type,
               test_batch_takes_turns):
        tmp = tempfile.mkdtemp(prefix="factory-verify-")
        try:
            fn(tmp)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    print("FAILURES %d" % t.FAIL)
    return 1 if t.FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
