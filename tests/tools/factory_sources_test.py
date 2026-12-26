#!/usr/bin/env python3
"""Checks of tools/factory/sources.py: family matching from config.json, the converter command,
what a reference header says about its build, and the importance-matrix store."""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "factory"))
import sources  # noqa: E402

FAILS = 0


def check(ok, what):
    global FAILS
    if not ok:
        FAILS += 1
        print("FAIL " + what)


def family_file_names():
    """What the family files call a build: their own file's name for their own source, no part of the name twice."""
    import build_model as bm
    fdir = os.path.join(os.path.dirname(os.path.abspath(sources.__file__)), "families")
    fams = {n[:-5]: bm.load_family(fdir, n[:-5]) for n in sorted(os.listdir(fdir)) if n.endswith(".json")}
    twice, shape = {}, {"arch": "qwen35moe", "block_count": 41}
    for n, f in fams.items():
        title = bm.title_of_repo((f.get("source") or {}).get("repo") or "x/" + n)
        rest = f["file_pattern"].split("{title}", 1)[1].lower().split("-")
        if set(title.lower().split("-")) & {w for w in rest if any(c.isdigit() for c in w) and not w.startswith("q4")}:
            twice[n] = f["file_pattern"]
    check(not twice, "no family repeats the model's name in the file name: %s" % twice)
    for n in ("ornith-1.5-35b", "ornith-1.5-9b"):
        ref, src = fams[n]["reference"]["file"], fams[n]["source"]
        check(bm.dest_name_of({"repo": src["repo"]}, fams[n])[1] == ref and src["file_type"] == "BF16", "%s: a rebuild has the published file's name" % n)
    same = [(n, f) for n, f in fams.items() if f["arch"] == shape["arch"] and f["match"]["hparams"].get("block_count") == shape["block_count"]]
    n, f, why = sources.pick_family(same, "someone/Qwen3.6-35B-A3B-Finetune-GGUF", ["Qwen/Qwen3.6-35B-A3B"])
    check(len(same) > 1 and not n.startswith("ornith"), "another model of Ornith's shape is not built as Ornith: %s (%s)" % (n, why))
    # a fine-tune is published under its own name, a conversion or a local copy under the model's
    gemma = fams["gemma-4-26b-a4b"]
    for repo, title in (("google/gemma-4-26B-A4B-it", "gemma-4-26B-A4B-it"), ("someone/gemma-4-26B-A4B-it-GGUF", "gemma-4-26B-A4B-it"),
                        ("someone/google_gemma-4-26B-A4B-it-GGUF", "gemma-4-26B-A4B-it"), ("local:/data/m.gguf", "gemma-4-26B-A4B-it"),
                        ("someone/gemma-4-26B-A4B-it-abliterated", "gemma-4-26B-A4B-it-abliterated"), ("bob/Pirate-Tune", "Pirate-Tune")):
        got = bm.dest_name_of({"repo": repo}, gemma)
        check(got == (title, title + "-Q4_0_ROCMFP4_COHERENT.gguf"), "%s is named %s" % (repo, got))


def main():
    cfg = {"model_type": "m1", "architectures": ["M1ForCausalLM"], "hidden_size": 64, "num_hidden_layers": 4,
           "vocab_size": 1000, "bos_token_id": 1, "eos_token_id": 2, "use_cache": True, "torch_dtype": "bfloat16",
           "transformers_version": "9.9", "layers": [1, 2, 3], "vision_config": {"hidden_size": 32}}
    sig = sources.config_signature(cfg)
    check(sig["model_type"] == "m1" and sig["keys"] == {"hidden_size": 64, "num_hidden_layers": 4, "vocab_size": 1000,
                                                        "layers": [1, 2, 3], "vision_config.hidden_size": 32},
          "signature holds sizes only (no token ids, flags or versions)")
    same = dict(cfg, bos_token_id=7, transformers_version="1.0")
    check(sources.config_signature(same)["sig"] == sig["sig"], "a fine-tune's config gives the same signature")
    other = dict(cfg, hidden_size=128)
    fam = {"match": {"config": {"model_type": sig["model_type"], "sig": sig["sig"], "keys": sig["keys"]}}, "source": {"repo": "org/base"}}
    check(sources.match_config(fam, sig) == "same shape", "same shape")
    check(sources.match_config(fam, sources.config_signature(other)) == "sibling", "other sizes are a sibling")
    check(sources.match_config(fam, sources.config_signature(dict(cfg, model_type="m2"))) is None, "another model type does not match")
    check(sources.match_config({}, sig) is None, "a family without a signature does not match")
    check(any("hidden_size" in d for d in sources.config_diff(fam, sources.config_signature(other))), "the difference is named")
    # several families with one shape: the parent wins
    tune = {"source": {"repo": "someone/tune"}}
    n, _, why = sources.pick_family([("base-abliterated", tune), ("base", fam)], "new/model", ["org/base"])
    check(n == "base" and "base model" in why, "family of the base model is picked")
    n, _, _ = sources.pick_family([("base-abliterated", tune), ("base", fam)], "someone/tune", [])
    check(n == "base-abliterated", "a repository built before keeps its own family")
    n, _, why = sources.pick_family([("base-abliterated", tune), ("base", fam)], "x/y", [])
    check(n == "base" and "shortest" in why, "otherwise the shortest name, and the choice is explained")
    n, _, why = sources.pick_family([("base-abliterated", tune), ("base", {"source": {"repo": "org/base-GGUF"}})], "new/model", ["org/base"])
    check(n == "base" and "base model" in why, "a family made from the base model's own conversion is its family too")
    n, _, why = sources.pick_family([("wren-35b", {}), ("heron-coder-35b-a3b", {}), ("kite", {})], "x/Heron-9-35B-A3B-Tune", [])
    check(n == "heron-coder-35b-a3b" and "none of them made from it" in why and "--family" in why, "a shorter name of another model does not win over a nearer one: %s %s" % (n, why))
    family_file_names()
    files = [{"file": "config.json", "size": 10}, {"file": "tokenizer.json", "size": 5 << 20}, {"file": "model.safetensors", "size": 9 << 30},
             {"file": "README.md", "size": 100}, {"file": "big.json", "size": 100 << 20}, {"file": ".gitattributes", "size": 1},
             {"file": "sub/preprocessor_config.json", "size": 20}, {"file": "LICENSE", "size": 50}]
    check(sorted(f["file"] for f in sources.support_files(files)) == ["config.json", "sub/preprocessor_config.json", "tokenizer.json"],
          "support files are the small non-weight files")
    # a license whose text is the same for everyone goes with the files; one that names its owner must come from upstream
    import hashlib
    check(hashlib.sha256(sources.license_text("Apache-2.0") or b"").hexdigest() == "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30", "the official Apache 2.0 text")
    check(sources.license_text("mit") is None and sources.license_text("other") is None and sources.license_text(None) is None and sources.license_text("../families/x") is None, "no text is made up for others")
    # a download in progress has its full size from the start: only what is on the disk counts as present
    with tempfile.TemporaryDirectory() as td:
        with open(os.path.join(td, "s.gguf.part"), "wb") as f:
            f.write(b"x" * 4096)
            f.truncate(40 << 30)
        short = sources.disk_shortfall(td, {"peak_bytes": 60 << 30}, env={"BUILD_MODEL_DISK_FREE": str(30 << 30)})
        check(short is not None and short[0] > 57 << 30, "a started download does not count as finished: %s" % (short,))
    # a projector or a draft head beside the model is never the source
    side = [("mmproj-Model-BF16.gguf", "clip", {}), ("x.gguf", "clip", {}), ("y.gguf", "llama", {"general.type": "mmproj"}),
            ("dspark-Model-Q8_0.gguf", "m", {}), ("mtp-Model-Q8_0.gguf", "m", {}), ("sub/dflash2-x.gguf", "m", {})]
    main = [("Model-BF16.gguf", "m", {}), ("Model-F16.gguf", "m", {"general.type": "model"}), ("Draftsman-7B-F16.gguf", "m", {}), ("Emtp-F16.gguf", "m", {}),
            ("Model-35B-A3B-MTP-UD-Q8_K_XL.gguf", "m", {})]  # a model with a draft block inside says so in its name
    side += [("Model.imatrix.gguf", "m", {}), ("imatrix.gguf", "m", {}), ("z.gguf", "m", {"general.type": "imatrix"}), ("q.gguf", "m", {}, ["blk.0.attn_q.weight.in_sum2"])]
    main += [("Model-Q4_0-STRIX_LEAN-imatrix-hcq8.gguf", "m", {}, ["token_embd.weight"])]
    check(all(sources.is_side_file(*s) for s in side), "side files are recognised: %s" % [s[0] for s in side if not sources.is_side_file(*s)])
    check(not any(sources.is_side_file(*m) for m in main), "model files are not: %s" % [m[0] for m in main if sources.is_side_file(*m)])
    # the header of the original weights says what the converted file will weigh
    import struct as _st
    def sft(tensors):
        h = json.dumps(dict({"__metadata__": {"format": "pt"}}, **{n: {"dtype": d, "shape": sh, "data_offsets": [0, 0]} for n, d, sh in tensors})).encode()
        blob = _st.pack("<Q", len(h)) + h + b"\0" * 64
        return lambda a, b: blob[a:b + 1]
    plain = sources.safetensors_census(sft([("w", "F32", [1000, 100]), ("b", "F32", [100]), ("e", "BF16", [500, 10])]))
    check(plain == {"F32": [100100, 100000], "BF16": [5000, 5000]}, "census counts elements per stored type: %s" % plain)
    check(sources.converted_estimate(plain, "bf16") == (100000 * 2 + 100 * 4 + 5000 * 2, []), "32-bit weights halve, small vectors stay 32-bit")
    check(sources.converted_estimate(plain, "f32")[0] == 100000 * 4 + 100 * 4 + 5000 * 4, "a 32-bit output is counted as such")
    pk = sources.safetensors_census(sft([("e", "BF16", [200, 10]), ("x8", "F8_E4M3", [4, 50, 10]), ("x4", "U8", [300, 10]), ("s", "U8", [7])]))
    cb, packed = sources.converted_estimate(pk, "bf16")
    check(packed == ["F8_E4M3", "U8"] and cb == 2000 * 2 + 2000 * 2 + 3000 * 2 * 2 + 7 * 4,
          "an 8-bit weight becomes one 16-bit value, a byte type may hold two: %s %s" % (cb, packed))
    mx = sources.safetensors_census(sft([("w", "I8", [100, 16]), ("w_scale", "F8_E8M0", [100, 1])]))
    check(sources.converted_estimate(mx, "bf16") == (1600 * 2 * 2, ["I8"]), "block scales of a 4-bit format are not counted as weights")
    row = sources.source_form_row(pk, cb, packed)
    check(row and "stored below 16 bits" in row and "U8" in row and sources.source_form_row(plain, 1, []) is None, "a packed source gets a line in the plan: %s" % row)
    calls = []
    def counted(tensors, first=None):
        rd = sft(tensors)
        def read(a, b):
            calls.append((a, b))
            return rd(a, b if first is None or a else min(b, first - 1))  # only the first read comes back short
        return read
    many = [("t%d" % i, "F32", [10, 10]) for i in range(40)]
    check(sources.safetensors_census(counted(many)) == {"F32": [4000, 4000]} and len(calls) == 1, "a header comes in one request: %s" % calls)
    del calls[:]
    check(sources.safetensors_census(counted(many, first=100)) == {"F32": [4000, 4000]} and len(calls) == 2 and calls[1][0] == 100,
          "a header longer than the first read is finished with one more: %s" % calls)
    check(sources.census_of([sft([("w", "F32", [10, 10])]), sft([("w", "BF16", [5, 2]), ("b", "F32", [3])])]) == {"F32": [103, 100], "BF16": [10, 10]},
          "several files are read side by side and added")
    both = sources.add_census(dict((k, list(v)) for k, v in plain.items()), pk)
    check(both["BF16"] == [7000, 7000] and both["U8"] == [3007, 3000], "shards add up")
    try:
        sources.safetensors_census(lambda a, b: b"\xff" * (b - a + 1))
        check(False, "a file that is not safetensors is refused")
    except ValueError:
        check(True, "")
    with tempfile.TemporaryDirectory() as td:
        tf = os.path.join(td, "span.bin")
        open(tf, "wb").write(bytes(range(64)))
        check(sources.read_span(tf, 8, 11) == bytes([8, 9, 10, 11]), "a local header is read by span, not whole")
    cmd = sources.render_converter("conv {srcdir} --outfile {out} --outtype {outtype}", "/a b/src", ["/a b/src/w.safetensors"], "/o/x.gguf", "f16")
    check(cmd == "conv '/a b/src' --outfile '/o/x.gguf' --outtype f16", "converter command is quoted: " + cmd)
    check(sources.outtype_of({"source": {"outtype": "F16"}}) == "f16" and sources.outtype_of({}) == "bf16", "conversion type from the family, bf16 otherwise")
    tmpl, origin = sources.resolve_converter(None, env={"SUPERROC_CONVERTER": "x {srcdir}"})
    check(tmpl == "x {srcdir}" and origin == "SUPERROC_CONVERTER", "converter from the environment")
    check(sources.resolve_converter("y", env={"SUPERROC_CONVERTER": "x"})[0] == "y", "the flag wins")
    facts = sources.reference_build_facts({"superroc.quant.recipe": "STRIX", "superroc.quant.post_pass": "off",
                                           "superroc.quant.imatrix.sha256": "ab" * 32, "general.name": "n"})
    check(facts == {"recipe": "STRIX", "post_pass": "off", "imatrix_sha256": "ab" * 32}, "build facts are read from the header only")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "m.gguf")
        with open(path, "wb") as f:
            f.write(b"matrix-bytes")
        store = os.path.join(tmp, "store")
        dest, digest = sources.add_imatrix(path, store)
        need = {"imatrix": {"policy": "required", "sha256": digest, "file": "m.gguf"}}
        check(os.path.basename(dest) == digest + ".gguf" and sources.find_imatrix(need, store) == dest, "the store finds a matrix by its hash")
        check(sources.find_imatrix({"imatrix": {"policy": "required", "sha256": "0" * 64}}, store) is None, "an unknown hash is not found")
        check(sources.find_imatrix({"imatrix": {"policy": "none"}}, store) is None, "a family without a matrix needs none")
        ok, why = sources.check_imatrix(need, None)
        check(not ok and "imatrix-add" in why, "a needed matrix that is missing refuses, and says how to add it")
        check(sources.check_imatrix(need, dest)[0], "the family's own matrix is accepted")
        wrong = os.path.join(tmp, "w.gguf")
        with open(wrong, "wb") as f:
            f.write(b"other")
        check(not sources.check_imatrix(need, wrong)[0], "another matrix is refused")
        check(sources.check_imatrix({"imatrix": {"policy": "recompute", "sha256": digest}}, wrong)[0], "policy recompute accepts a new matrix")
        check(not sources.check_imatrix({"imatrix": {"policy": "none"}}, wrong)[0], "a family built without a matrix refuses one")
    # computing a fine-tune's own importance matrix with the configured tool
    with tempfile.TemporaryDirectory() as tmp:
        tool = os.path.join(tmp, "tool.py")
        with open(tool, "w") as f:
            f.write("import sys\nm, c, o = sys.argv[1:4]\nopen(sys.argv[4], 'a').write('ran\\n')\n"
                    "open(o, 'wb').write(b'GGUF' + open(m, 'rb').read()[:8] + open(c, 'rb').read())\n")
        model, calib, runs = os.path.join(tmp, "m f16.gguf"), os.path.join(tmp, "calib.txt"), os.path.join(tmp, "runs.log")
        open(model, "wb").write(b"GGUFmodelbytes")
        open(calib, "w").write("some text")
        work, store = os.path.join(tmp, "w"), os.path.join(tmp, "store")
        os.makedirs(work)
        env = {"SUPERROC_IMATRIX_CMD": "%s %s {model} {calib} {out} %s" % (sys.executable, tool, runs),
               "SUPERROC_IMATRIX_CALIB": calib, "SUPERROC_FACTORY_CONFIG": os.path.join(tmp, "none.json")}
        os.environ["SUPERROC_IMATRIX_DIR"] = store
        fam = {"imatrix": {"policy": "recompute"}}
        check(sources.wants_computed_imatrix(fam, None) and not sources.wants_computed_imatrix(fam, "x.gguf")
              and not sources.wants_computed_imatrix({"imatrix": {"policy": "required", "sha256": "a"}}, None)
              and not sources.wants_computed_imatrix({"imatrix": {"policy": "none"}}, None),
              "only a recompute family without a given matrix computes one")
        check("computed at run" in sources.imatrix_plan_row(fam, None, env) and "calib.txt" in sources.imatrix_plan_row(fam, None, env),
              "the plan says the matrix is computed and with which text")
        check("NEEDS A TOOL" in sources.imatrix_plan_row(fam, None, {"SUPERROC_FACTORY_CONFIG": os.path.join(tmp, "none.json")}),
              "the plan says when no tool is set")
        check(sources.imatrix_plan_row(fam, "/x/i.gguf", env) == "given: /x/i.gguf", "a given matrix is named")
        out, why = sources.compute_imatrix(model, work, env)
        check(out == os.path.join(work, "imatrix.gguf") and why is None and open(out, "rb").read() == b"GGUFGGUFmodesome text",
              "the tool runs with the model (a path with a space), the text and the output: %s" % why)
        digest = sources.sha256_file(out)
        check(os.path.isfile(os.path.join(store, digest + ".gguf")), "the computed matrix is stored under its hash")
        import json as _json
        rec = _json.load(open(os.path.join(work, "imatrix.json")))
        check(rec["sha256"] == digest and rec["calib"] == "calib.txt" and rec["calib_sha256"] == sources.sha256_file(calib),
              "what made the matrix is recorded")
        out2, _ = sources.compute_imatrix(model, work, env)
        check(out2 == out and open(runs).read() == "ran\n", "an unchanged model, text and command reuse the matrix")
        open(calib, "w").write("other text")
        out3, _ = sources.compute_imatrix(model, work, env)
        check(open(runs).read() == "ran\nran\n" and sources.sha256_file(out3) != digest, "a changed text computes it again")
        none, why = sources.compute_imatrix(model, work, {"SUPERROC_FACTORY_CONFIG": os.path.join(tmp, "none.json")})
        check(none is None and "SUPERROC_IMATRIX_CMD" in why, "no tool: refused with how to set one")
        none, why = sources.compute_imatrix(model, os.path.join(tmp, "w"), dict(env, SUPERROC_IMATRIX_CMD="false {model} {calib} {out}"))
        check(none is None and "failed" in why, "a failing tool is refused: %s" % why)
        work2 = os.path.join(tmp, "w2")
        os.makedirs(work2)
        none, why = sources.compute_imatrix(model, work2, dict(env, SUPERROC_IMATRIX_CMD="cp {calib} {out}; true {model}"))
        check(none is None and "did not write a GGUF" in why and not os.path.exists(os.path.join(work2, "imatrix.gguf")),
              "output that is not a GGUF is refused and not kept: %s" % why)
        none, why = sources.compute_imatrix(os.path.join(tmp, "missing.gguf"), work2, env)
        check(none is None and "no full-precision file" in why, "no model file: refused")
        del os.environ["SUPERROC_IMATRIX_DIR"]
    print("FAILURES %d" % FAILS)
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
