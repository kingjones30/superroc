#!/usr/bin/env python3
"""The builder's hand-off: the batch record must read cleanly under the release runner's manifest rules,
and every way of breaking those rules must be named. Standard library only."""
import hashlib
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools", "factory"))
import handoff  # noqa: E402

FAILS = 0


def check(ok, what):
    global FAILS
    print(("PASS " if ok else "FAIL ") + what)
    FAILS += 0 if ok else 1


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def put(path, data=b"GGUFdata"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def main():
    check(handoff.slug_of("LFM2.5-1.2B_Instruct (v2)") == "lfm2.5-1.2b-instruct-v2", "slug keeps letters, digits, dot, hyphen")
    check(handoff.source_url({"source": "Org/Model", "repo": "Org/Model"}) == "https://huggingface.co/Org/Model", "repo id becomes an https address")
    check(handoff.source_url({"source": "https://huggingface.co/Org/M/resolve/main/a.gguf?download=true", "repo": "Org/M"})
          == "https://huggingface.co/Org/M/resolve/main/a.gguf", "query is dropped from a link")
    check(handoff.source_url({"source": "/data/m.gguf", "repo": "local:m"}) is None, "a local source has no address")
    check(handoff.native_context({"general.architecture": "lfm2", "lfm2.context_length": 128000}) == 128000, "native context from the header")
    check(handoff.native_context({"general.architecture": "x"}) is None, "no context key gives none")

    tmp = tempfile.mkdtemp(prefix="handoff-test-")
    work = os.path.join(tmp, "w")
    up = os.path.join(work, "upload")
    put(os.path.join(up, "M-Q4_0.gguf"), b"GGUFmain")
    put(os.path.join(up, "README.md"), b"card")
    put(os.path.join(up, "mmproj-M.gguf"), b"GGUFproj")
    put(os.path.join(work, "companions", "mtp-M.gguf"), b"GGUFmtp")
    plan = {"source": "Org/M", "repo": "Org/M", "rev": "a" * 40, "family": "fam", "relation": "same shape",
            "picked": {"file": "M-F16.gguf"}, "arch": "lfm2", "license": "mit"}
    fam = {"serve": {"context": None, "effort": None}, "drafter": {"ship": False},
           "mtp": {"repo": "Org/M", "file": "sub/mtp-M.gguf", "policy": "sidecar", "tokens": 2},
           "mmproj": {"repo": "Org/M", "file": "mmproj-M.gguf", "ship": True}}
    kv = {"general.architecture": "lfm2", "lfm2.context_length": 131072}
    model, missing = handoff.intake_model(work, up, plan, fam, "M", "M-Q4_0.gguf", kv, sha_file)
    check(missing == [], "complete model has nothing missing: %s" % missing)
    check(model["model"] == "upload/M-Q4_0.gguf" and model["mmproj"] == "upload/mmproj-M.gguf", "paths are relative to the work folder")
    check(model["draft"] == {"kind": "mtp", "file": "companions/mtp-M.gguf", "tokens": 2}, "check-only drafter comes from companions")
    check(sorted(model["sha256"]) == ["M-Q4_0.gguf", "mmproj-M.gguf", "mtp-M.gguf"], "hashes cover GGUF inputs only")
    check(model["context"] == 131072 and model["metadata"]["context_from"] == "header" and "effort" not in model, "native context, no invented effort")
    check(set(model) <= set(handoff.MODEL_KEYS) and model["metadata"]["provenance"]["family"] == "fam", "only fields the runner knows; provenance under metadata")
    doc = {"schema": handoff.SCHEMA_INTAKE, "models": [model]}
    check(handoff.intake_problems(doc, work) == [], "builder record reads cleanly: %s" % handoff.intake_problems(doc, work))

    def broken(change, word, what):
        d = json.loads(json.dumps(doc))
        change(d["models"][0], d)
        pr = handoff.intake_problems(d, work)
        check(any(word in x for x in pr), "%s is named: %s" % (what, pr))

    broken(lambda m, d: m.update(native_reference={}), "unknown fields", "an unknown field")
    broken(lambda m, d: m.update(source="Org/M"), "plain https", "a source that is not an address")
    broken(lambda m, d: m.update(source="https://u@h/x"), "plain https", "a source with a user")
    broken(lambda m, d: m.update(model="M-Q4_0.gguf"), "not a GGUF file in this folder", "a wrong model path")
    broken(lambda m, d: m["sha256"].update({"README.md": "0" * 64}), "not one of this model's GGUF files", "a hash for a non-model file")
    broken(lambda m, d: m["sha256"].update({"M-Q4_0.gguf": "XYZ"}), "64 lowercase hex", "a malformed hash")
    broken(lambda m, d: m.update(context=4096), "long-prompt check", "a context too short to qualify")
    broken(lambda m, d: m.update(effort="max"), "effort must be", "an effort the runner does not know")
    broken(lambda m, d: m["draft"].update(kind="dflash"), "draft kind", "an unknown drafter kind")
    broken(lambda m, d: m["draft"].update(tokens=None), "draft depths", "an empty draft depth")
    broken(lambda m, d: m.update(draft={"kind": "dspark"}), "needs its file", "a drafter without its file")
    broken(lambda m, d: d["models"].append(dict(m)), "used twice", "a repeated slug")
    broken(lambda m, d: m.update(upload={"repo": "someone/else", "files": ["M-Q4_0.gguf"]}), "kingjones777", "an upload to another account")
    broken(lambda m, d: m.update(upload={"repo": "kingjones777/M-GGUF", "files": ["x.gguf"]}), "shard order", "upload files that are not the model")
    broken(lambda m, d: d.update(extra=1), "exactly the keys", "an extra top-level key")
    d4 = json.loads(json.dumps(doc)); d4["models"][0]["context"] = 4096
    check(handoff.intake_problems(d4, work, qualify=False) == [], "a short context is fine when no long-prompt check runs")

    # a model whose drafter is not in the folder, and a local source
    fam2 = dict(fam, drafter={"kind": "dflash", "file": "d.gguf", "ship": False})
    m2, miss2 = handoff.intake_model(work, up, dict(plan, source="/x/m.gguf", repo="local:m"), fam2, "M", "M-Q4_0.gguf", {}, sha_file)
    check(sorted(miss2) == ["context", "drafter", "source"] and "draft" not in m2 and "source" not in m2, "what is absent is listed, not guessed: %s" % miss2)

    # split model
    up3 = os.path.join(tmp, "w3", "upload")
    for k in (1, 2):
        put(os.path.join(up3, "B-Q4_0-%05d-of-00002.gguf" % k), b"GGUFpart%d" % k)
    m3, miss3 = handoff.intake_model(os.path.join(tmp, "w3"), up3, plan, {"serve": {"context": 32768}}, "B", "B-Q4_0.gguf", {}, sha_file)
    d3 = {"schema": handoff.SCHEMA_INTAKE, "models": [m3]}
    check(m3["model"].endswith("-00001-of-00002.gguf") and len(m3["sha256"]) == 2 and handoff.intake_problems(d3, os.path.join(tmp, "w3")) == [],
          "a split model starts at its first shard and pins every shard")

    # batch record
    with open(os.path.join(work, "intake.json"), "w") as f:
        json.dump(doc, f)
    with open(os.path.join(tmp, "w3", "intake.json"), "w") as f:
        json.dump(d3, f)
    out, pr = handoff.write_batch(tmp, [work, os.path.join(tmp, "w3")])
    b = json.load(open(out))
    check(pr == [] and [m["model"] for m in b["models"]] == ["w/upload/M-Q4_0.gguf", "w3/upload/B-Q4_0-00001-of-00002.gguf"]
          and b["models"][0]["draft"]["file"] == "w/companions/mtp-M.gguf", "batch record re-bases every path: %s" % pr)

    # registry record
    rec = handoff.registry_record(plan, fam, model, "M", {"recipe": "LEAN"}, "mit")
    check(rec["status"] == "building" and rec["routes"] == [] and rec["measurements"] == [] and rec["facts"] == []
          and [f["role"] for f in rec["files"]] == ["model", "mtp-head", "mmproj"], "registry record: no numbers, files by role")
    check(rec["recipe"] == "ROCmFP4 LEAN; the header records no importance matrix.", "recipe line says nothing the header does not: %s" % rec["recipe"])
    rec2 = handoff.registry_record(plan, fam, model, "M", {"recipe": "STRIX", "post_pass": "off", "imatrix_source": "calib-v3.gguf",
                                                           "imatrix_sha256": "ab" * 32}, "mit")
    check(rec2["recipe"] == "ROCmFP4 STRIX; scale post-pass: off; importance matrix calib-v3.gguf (sha256 abababababab).",
          "recipe line repeats the header's own words: %s" % rec2["recipe"])

    # the command that serves what was packaged
    check(handoff.serve_command(model) == "superroc serve -i 127.0.0.1 -p 8080 llm -m upload/M-Q4_0.gguf --mmproj upload/mmproj-M.gguf "
          "--speculative mtp --mtp-model companions/mtp-M.gguf --context 131072 --served-model-name m --strict-warmup", "serve command: %s" % handoff.serve_command(model))
    check(handoff.serve_command({"slug": "x"}) is None and "--dflash-model 'my d.gguf'" in handoff.serve_command(
        {"slug": "x", "model": "upload/x.gguf", "draft": {"kind": "dflash2", "file": "my d.gguf"}}), "no model, no command; a path with a space is quoted")
    # the recipe the engine reads beside the model: its schema, names without folders, nothing that is not shipped
    beside = dict(model, draft={"kind": "mtp", "file": "upload/mtp-M.gguf"})
    check(handoff.recipe_doc(model) == {"schema": "superroc-recipe/1", "model": "M-Q4_0.gguf", "file_args": {"--mmproj": "mmproj-M.gguf"}, "context": 131072},
          "a drafter that stays outside the package is not named: %s" % handoff.recipe_doc(model))
    tuned = {"choice": {"name": "--draft-tokens 3", "args": ["--draft-tokens", "3"], "env": {"SUPERROC_MTP_PMIN": "0.3"}}}
    r = handoff.recipe_doc(beside, tuned)
    check(r["file_args"] == {"--mmproj": "mmproj-M.gguf", "--mtp-model": "mtp-M.gguf"} and r["args"] == ["--speculative", "mtp", "--draft-tokens", "3"]
          and r["env"] == {"SUPERROC_MTP_PMIN": "0.3"}, "a measured drafter setting goes into the recipe: %s" % r)
    r = handoff.recipe_doc(beside, {"choice": {"name": "no drafter", "args": [], "env": {}}})
    check(r["args"] == ["--speculative", "off"] and "--mtp-model" not in r["file_args"], "a drafter that does not pay is left out: %s" % r)
    own = {"model": "upload/x.gguf", "metadata": {"embedded_mtp": True}}
    check(handoff.recipe_doc(own)["args"] == ["--speculative", "mtp"], "a draft head inside the model file is used")
    m5, _ = handoff.intake_model(work, up, plan, {"serve": {"context": 32768}}, "M", "M-Q4_0.gguf",
                                 {"general.architecture": "qwen35moe", "qwen35moe.nextn_predict_layers": 1}, sha_file)
    check(m5["metadata"].get("embedded_mtp") is True and "embedded_mtp" not in model["metadata"], "and is read from the header of the built file")
    # review page
    os.makedirs(os.path.join(work, "stages"))
    for i, nm in enumerate(("fetch", "convert", "quantize", "verify", "package", "check"), 1):
        r = {"stage": nm, "seconds": 2.0, "ok": True}
        if nm == "verify":
            r.update(same_as_reference=True, reference_diffs=[])
        json.dump(r, open(os.path.join(work, "stages", "%02d-%s.json" % (i, nm)), "w"))
    with open(os.path.join(up, "SHA256SUMS"), "w") as f:
        f.write("%s  M-Q4_0.gguf\n" % sha_file(os.path.join(up, "M-Q4_0.gguf")))
    def review(plan_doc=None, **changes):
        """The review after check.json (and plan.json) got these fields; a value of None takes a field away."""
        if plan_doc is not None:
            json.dump(plan_doc, open(os.path.join(work, "plan.json"), "w"))
        if changes:
            path = os.path.join(work, "check.json")
            d = dict(json.load(open(path)) if os.path.exists(path) else {}, **changes)
            json.dump({k: v for k, v in d.items() if v is not None}, open(path, "w"))
        return handoff.write_review(work) + (open(os.path.join(work, "REVIEW.md")).read(),)

    ready, pr, ms, text = review()
    check(not ready and "no plan.json in this folder" in pr, "without its plan nobody knows what the build needs: %s" % pr)
    ready, pr, ms, text = review(dict(plan, requires_vision=True))
    check(not ready and "Smoke test | not run |" in text and "NOT READY" in text and pr == ["image input requires a passing red/blue/red API check"],
          "no smoke test means not ready: %s" % pr)
    shas = {n: sha_file(os.path.join(up, n)) for n in ("M-Q4_0.gguf", "mmproj-M.gguf")}
    ready, pr, ms, text = review(**{"pass": True, "failures": [], "prefill_tps": 3000.0, "prompt_tokens": 2766, "cached_tokens": 2762,
                                    "decode_tps_code": 100.0, "decode_tps_prose": 99.0})
    check(not ready and "not run on this file: check.json does not say which file it is about" in text, "a result that names no file counts for none")
    ready, pr, ms, text = review(model_sha256=["0" * 64])
    check(not ready and "not run on this file: check.json is about another file" in text, "the result of an earlier build does not count for this one")
    ready, pr, ms, text = review(model_sha256=[shas["M-Q4_0.gguf"]])
    check(not ready and "image input requires a passing red/blue/red API check" in text and "| Images | NOT PROVEN" in text,
          "a package with an image projector is not ready before images were checked")
    ready, pr, ms, text = review(vision={"advertised": True, "passed": True, "answers": ["red", "blue", "red"]})
    check(not ready and pr == ["the image check did not run with the packaged projector"], "the right colors alone do not name the projector: %s" % pr)
    ready, pr, ms, text = review(mmproj_sha256=shas["mmproj-M.gguf"])
    check(ready and "| Images | tested through the image API with the packaged mmproj-M.gguf |" in text, "the packaged pair passed: %s %s" % (pr, ms))
    for name, data in (("mmproj-M.gguf", b"GGUFproj"), ("M-Q4_0.gguf", b"GGUFmain")):
        put(os.path.join(up, name), data + b"2")
        ready, pr, ms, text = review()
        check(not ready and "%s is not the file the record was written for" % name in pr, "a file changed after the test is noticed: %s" % pr)
        put(os.path.join(up, name), data)
    put(os.path.join(up, "Old-Q4_0.gguf"))
    ready, pr, ms, text = review()
    check(not ready and "upload/Old-Q4_0.gguf belongs to no part of this build" in pr, "a model file that nobody checked is not published: %s" % pr)
    os.remove(os.path.join(up, "Old-Q4_0.gguf"))
    vp = os.path.join(work, "stages", "04-verify.json")
    keep = json.load(open(vp))
    json.dump(dict(keep, outputs=[{"path": "quantized.gguf", "sha256": "1" * 64}]), open(vp, "w"))
    check("the verify stage checked another file than the packaged one" in review()[1], "the types of an earlier build prove nothing about this one")
    os.remove(vp)
    ready, pr, ms, text = review()
    check(not ready and "no receipt of the verify stage" in pr, "a stage that never ran is named: %s" % pr)
    json.dump(keep, open(vp, "w"))
    ready, pr, ms, text = review(dict(plan, requires_vision=True, rev="b" * 40))
    check(not ready and "plan.json is not the plan of this package: run it again" in pr, "a plan made after the build is not its plan: %s" % pr)
    ready, pr, ms, text = review(dict(plan, requires_vision=True))
    check("## Try it" in text and "superroc serve -i 127.0.0.1 -p 8080 llm -m upload/M-Q4_0.gguf" in text, "the review page gives the serve command")
    rp = os.path.join(up, "superroc-recipe.json")
    check(json.load(open(rp)) == handoff.recipe_doc(model) and "%s  superroc-recipe.json" % sha_file(rp) in open(os.path.join(up, "SHA256SUMS")).read(),
          "the package holds the recipe and its hash")
    check("not measured: the engine's own choice" in text, "an unmeasured drafter setting is said as such")
    check(ready and "READY FOR REVIEW" in text and "identical, every tensor" in text and "2762 of 2766" in text and "12 s" in text,
          "a finished, checked build is ready and the page says why: %s" % pr)
    measured = dict(tuned, verdict="--draft-tokens 3: 120.0 tok/s", drafter_sha256=sha_file(os.path.join(work, "companions", "mtp-M.gguf")))
    json.dump(dict(measured, model_sha256=["2" * 64]), open(os.path.join(work, "tune.json"), "w"))
    text = review()[3]
    check("not measured on this file (tune.json is about another file)" in text and "SUPERROC_MTP_PMIN" not in text + open(rp).read(),
          "a drafter setting measured on an earlier build is not used")
    json.dump(dict(measured, model_sha256=[shas["M-Q4_0.gguf"]]), open(os.path.join(work, "tune.json"), "w"))
    text = review()[3]
    check("| Drafter setting | --draft-tokens 3: 120.0 tok/s |" in text and "SUPERROC_MTP_PMIN=0.3 superroc serve" in text
          and "--mtp-model companions/mtp-M.gguf --draft-tokens 3 " in text, "the measured setting is on the page and in the command")
    with open(os.path.join(work, "MISSING.txt"), "w") as f:
        f.write("license\n")
    ready, pr, ms = handoff.write_review(work)
    check(not ready and ms == ["license"] and "missing: license" in open(os.path.join(work, "REVIEW.md")).read(), "an open item blocks the verdict")
    os.remove(os.path.join(work, "MISSING.txt"))
    ready, pr, ms, text = review(**{"pass": False, "failures": ["arithmetic"]})
    check(not ready and "FAIL: arithmetic" in text, "a failed smoke test blocks the verdict")

    # the batch record holds the builds that are ready, and no record is left from a run whose files are gone
    batch = os.path.join(tmp, "batch.json")
    check(handoff.run(tmp) == 4 and not os.path.exists(batch) and os.path.exists(batch + ".not-ready"), "with no build ready the earlier batch record is set aside")
    review(**{"pass": True, "failures": []})
    rc = handoff.run(tmp)
    check(rc == 4 and [m["slug"] for m in json.load(open(batch))["models"]] == ["m"], "one build that is not ready keeps the others out of nothing: rc %s" % rc)

    # a text-only build of a model that takes images: ready, and never in the words of a build with working images
    json.dump({"schema": handoff.SCHEMA_INTAKE, "models": [m3]}, open(os.path.join(tmp, "w3", "intake.json"), "w"))
    work = os.path.join(tmp, "wt")
    up = os.path.join(work, "upload")
    put(os.path.join(up, "M-Q4_0.gguf"), b"GGUFmain")
    os.makedirs(os.path.join(work, "stages"))
    for i, nm in ((4, "verify"), (5, "package")):
        json.dump({"stage": nm, "seconds": 1.0, "ok": True}, open(os.path.join(work, "stages", "%02d-%s.json" % (i, nm)), "w"))
    tplan = dict(plan, takes_images="its repository is tagged image-text-to-text", text_only=True, requires_vision=False)
    mt, _ = handoff.intake_model(work, up, tplan, {"serve": {"context": 32768}}, "M", "M-Q4_0.gguf", {}, sha_file)
    json.dump({"schema": handoff.SCHEMA_INTAKE, "models": [mt]}, open(os.path.join(work, "intake.json"), "w"))
    ready, pr, ms, text = review(tplan, model_sha256=[sha_file(os.path.join(up, "M-Q4_0.gguf"))], **{"pass": True})
    last = [ln for ln in text.splitlines() if ln][-1]
    check(ready and last == "TEXT ONLY, READY FOR REVIEW WITHOUT IMAGE INPUT" and "**TEXT ONLY.** Text only: this build has no image input" in text,
          "a text-only build says so in the verdict: %s %s" % (pr, last))
    rec = handoff.registry_record(tplan, {}, mt, "M", {}, "mit")
    check(mt["metadata"]["text_only"] is True and "text-only Super ROC build" in rec["summary"] and any("no image input" in n for n in rec["notes"]),
          "and in the records that leave the folder")
    ready, pr, ms, text = review(dict(tplan, text_only=False, requires_vision=True))
    check(not ready and "missing packaged image projector" not in pr and "plan.json is not the plan of this package: run it again" in pr,
          "the plan cannot be turned after the build: %s" % pr)
    check(handoff.text_only_words({}) == "Text only: this build has no image input and ships no image projector.", "nothing is claimed about a source that is not known to take images")
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    print("FAILURES %d" % FAILS)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
