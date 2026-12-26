#!/usr/bin/env python3
"""The package stage of build_model.py: the upload folder (model or shards, companions, licence, card,
checksums), the batch record, the registry record and the review page. It uses the builder's own helpers:
bind() makes those names visible here, so the body reads as it would inside the builder.
Standard library only."""
import sys


def bind(bm):
    g = globals()
    for k, v in vars(bm).items():
        if not k.startswith("__") and k not in ("bind", "cmd_package"):
            g[k] = v
    return sys.modules[__name__]


def cmd_package(work, plan_path, fdir):
    t0 = time.time()
    with open(plan_path, encoding="utf-8") as f:
        plan = json.load(f)
    fam = vision_check.for_build(load_family(fdir, plan["family"]), plan)
    handoff.keep_plan(work, plan_path, plan)
    up = os.path.join(work, "upload")
    os.makedirs(up, exist_ok=True)
    earlier = handoff.recorded_files(work)
    missing = []
    q = os.path.join(work, "quantized.gguf")
    title, dest_name = dest_name_of(plan, fam)
    dest = os.path.join(up, dest_name)
    if os.path.exists(q):
        made = [dest]
        if os.path.getsize(q) > int(os.environ.get("BUILD_MODEL_SPLIT_BYTES", SPLIT_BYTES)):
            # Real shards (each a GGUF with split keys), copied in pieces: the engine loads them as one model.
            made = ggufsplit.split_gguf(q, dest[:-5], int(os.environ.get("BUILD_MODEL_SPLIT_BYTES", SPLIT_BYTES)))
        elif not (os.path.exists(dest) and os.path.samefile(q, dest)):
            if os.path.exists(dest):
                os.remove(dest)
            try:
                os.link(q, dest)  # the same bytes under the published name, no second copy on the disk
            except OSError:
                shutil.copyfile(q, dest)
        ours = {os.path.basename(p) for p in made} | {os.path.basename((fam.get(k) or {}).get("file") or "") for k in ("mmproj", "drafter", "mtp")}
        for n in set(earlier) - ours:  # an earlier package of this folder had another name, other parts or a projector
            os.remove(os.path.join(up, n))
    else:
        missing.append("model")
    for key in ("mmproj", "drafter", "mtp"):
        blk = fam.get(key) or {}
        if blk.get("ship") or (blk.get("file") and blk.get("sha256") and blk.get("policy") != "none"):
            fn = os.path.basename(blk.get("file") or key)
            p = os.path.join(up if blk.get("ship") else os.path.join(work, "companions"), fn)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            if os.path.exists(p) and blk.get("sha256") and sha_file(p) != blk["sha256"]:
                os.remove(p)  # left by an earlier record of this family
            if not os.path.exists(p) and blk.get("repo") and blk.get("file") and blk.get("sha256") and not os.environ.get("BUILD_MODEL_NO_COMPANIONS"):
                # A companion we publish beside the model: fetched at its pinned revision, hash checked.
                try:
                    fetch_one(file_url(blk["repo"], blk.get("rev") or "main", blk["file"]), p, blk.get("size"), blk["sha256"],
                              os.path.join(work, "fetch-segs", "companion-" + fn))
                    if sha_file(p) != blk["sha256"]:
                        os.remove(p); eprint("package: sha256 mismatch for companion %s" % fn)
                except Exception as e:
                    eprint("package: companion %s not fetched: %s" % (fn, e))
            if not os.path.exists(p):
                missing.append(key)
    if plan.get("license") and plan["license"] != "local" and not str(plan.get("repo") or "").startswith("local:"):
        _extra = [(_bm, "main") for _bm in (plan.get("base_models") or [])[:1]]
        _ln, _lb = fetch_text_file(plan["repo"], plan.get("rev"), ["LICENSE", "LICENSE.md", "LICENSE.txt"], _extra)
        if _lb is not None:
            with open(os.path.join(up, "LICENSE"), "wb") as f:
                f.write(_lb)
        elif sources.license_text(plan["license"]):  # stated upstream by name only: the license's own text goes with the files
            with open(os.path.join(up, "LICENSE"), "wb") as f:
                f.write(sources.license_text(plan["license"]))
        else:
            missing.append("license")
    else:
        missing.append("license")
    tmpl = DEFAULT_CARD_TMPL
    vars = {"model": title, "source": plan.get("source"), "revision": plan.get("rev"),
            "family": plan.get("family"), "license": plan.get("license"),
            "size": str(os.path.getsize(q) if os.path.exists(q) else "")}  # the plan's size is an estimate, or unknown before a conversion
    if os.path.exists(tmpl):
        with open(tmpl, encoding="utf-8") as f:
            lines = f.read().splitlines()
        kept = []
        for ln in lines:
            def sub(m):
                v = vars.get(m.group(1), "")
                return v
            nl = re.sub(r"\{\{(\w+)\}\}", sub, ln)
            if "{{" in nl and "}}" in nl:
                for m in re.findall(r"\{\{(\w+)\}\}", nl):
                    if m not in missing:
                        missing.append(m)
                continue
            if re.search(r"\{\{\w+\}\}", ln) and not vars.get(re.findall(r"\{\{(\w+)\}\}", ln)[0]):
                if ln.strip():
                    missing.append(re.findall(r"\{\{(\w+)\}\}", ln)[0])
                continue
            kept.append(nl)
        if plan.get("text_only"):
            kept[1:1] = ["", "**%s**" % handoff.text_only_words(plan)]
        with open(os.path.join(up, "README.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(kept) + "\n")
    else:
        with open(os.path.join(up, "README.md"), "w", encoding="utf-8") as f:
            f.write("# %s\n\n%sSource: %s\n" % (title, "**%s**\n\n" % handoff.text_only_words(plan) if plan.get("text_only") else "", plan.get("source")))
    sums = os.path.join(up, "SHA256SUMS")
    with open(sums, "w", encoding="utf-8") as out:
        for n in sorted(os.listdir(up)):
            if n in ("SHA256SUMS",):
                continue
            pp = os.path.join(up, n)
            if os.path.isfile(pp):
                out.write("%s  %s\n" % (sha_file(pp), n))
    try:
        _kv = kv_dict(read_local_header(q)[0]) if os.path.exists(q) else {}
    except Exception:
        _kv = {}
    model, _miss = handoff.intake_model(work, up, plan, fam, title, dest_name, _kv, sha_file)
    missing += _miss
    with open(os.path.join(work, "intake.json"), "w", encoding="utf-8") as f:
        json.dump({"schema": SCHEMA_INTAKE, "models": [model]}, f, indent=2)
    handoff.write_recipe(work, model)
    # A registry record to start from: what the file's own header says about how it was built.
    os.makedirs(os.path.join(work, "registry"), exist_ok=True)
    with open(os.path.join(work, "registry", model["slug"] + ".json"), "w", encoding="utf-8") as f:
        json.dump(handoff.registry_record(plan, fam, model, title, sources.reference_build_facts(_kv), plan.get("license")), f, indent=2)
    if missing:
        with open(os.path.join(work, "MISSING.txt"), "w", encoding="utf-8") as f:
            for m in sorted(set(missing)):
                f.write(m + "\n")
    elif os.path.exists(os.path.join(work, "MISSING.txt")):
        os.remove(os.path.join(work, "MISSING.txt"))
    write_receipt(stage_path(work, 5, "package"),
                  {"stage": "package", "argv": ["package", work], "inputs": [file_id(q)] if os.path.exists(q) else [],
                   "outputs": [file_id(os.path.join(up, n)) for n in sorted(os.listdir(up)) if os.path.isfile(os.path.join(up, n))],
                   "seconds": round(time.time() - t0, 2), "started": t0, "ended": time.time(), "ok": True})
    handoff.write_review(work)
    print("review: %s" % os.path.join(work, "REVIEW.md"))
    return 0
