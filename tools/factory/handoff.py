#!/usr/bin/env python3
"""The builder's hand-off. Three things leave a finished work folder:

  intake.json    the batch record the release standard's runner reads (superroc-intake/1)
  registry/      a model record to start the registry entry from (no numbers: those come from runs)
  REVIEW.md      one page for the person who signs off, built only from files the stages saved

`intake_problems` holds the runner's manifest rules, so a record that would be turned away is
caught here, before a GPU is booked. Standard library only."""
import hashlib
import json
import os
import re
import time
from urllib.parse import urlsplit

import splitsource
import vision_check
from filesha import sha_file as sha_of

SCHEMA_INTAKE = "superroc-intake/1"
MODEL_KEYS = ("slug model source revision architecture context effort draft mmproj "
              "published metadata sha256 reuse_from upload").split()
EFFORTS = ("minimal", "low", "medium", "high", "xhigh")
DRAFT_KINDS = {"mtp": "mtp", "dspark": "dspark", "dflash": "dflash2", "dflash2": "dflash2"}
ROLE_OF = {"drafter": "drafter", "mtp": "mtp-head", "mmproj": "mmproj"}
QUALIFY_CONTEXT = 16384


def slug_of(name):
    s = re.sub(r"[^a-z0-9.-]+", "-", str(name).lower()).strip("-.")
    return (s or "model")[:128]


def source_url(plan):
    """A plain https address of the source: no user, query or fragment. None for a local source."""
    src = str(plan.get("source") or "")
    repo = str(plan.get("repo") or "")
    if src.startswith("https://"):
        u = urlsplit(src)
        if u.hostname and u.username is None:
            return "https://%s%s" % (u.hostname, u.path.rstrip("/"))
    if re.fullmatch(r"[A-Za-z0-9][\w.-]*/[\w.-]+", repo):
        return "https://huggingface.co/" + repo
    return None


def main_files(up, dest_name):
    """The model's file names in the upload folder, shards in order."""
    if os.path.isfile(os.path.join(up, dest_name)):
        return [dest_name]
    stem = re.escape(dest_name[:-5]) if dest_name.endswith(".gguf") else re.escape(dest_name)
    names = os.listdir(up) if os.path.isdir(up) else []
    return sorted(n for n in names if re.fullmatch(stem + r"-\d{5}-of-\d{5}\.gguf", n))


def native_context(kv):
    """The context length the file's own header states, or None."""
    arch = kv.get("general.architecture")
    arch = arch[0] if isinstance(arch, list) and arch else arch
    for key in ([str(arch) + ".context_length"] if arch else []) + sorted(k for k in kv if k.endswith(".context_length")):
        v = kv.get(key)
        if type(v) is int and v > 0:
            return v
    return None


def find_companion(work, up, name):
    for d in (up, os.path.join(work, "companions")):
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return p
    return None


def missing_draft(missing):
    return any(m in ("drafter", "mtp", "drafter kind") for m in missing)


def has_own_mtp(kv):
    """Whether the built file's header says it holds draft blocks after its last layer."""
    n = kv.get("%s.nextn_predict_layers" % kv.get("general.architecture"))
    return type(n) is int and n > 0


def intake_model(work, up, plan, fam, title, dest_name, kv, sha_file):
    """One model of the batch record. Returns (model, what is missing)."""
    missing = []
    rel = lambda p: os.path.relpath(p, work).replace(os.sep, "/")
    mains = main_files(up, dest_name)
    model = {"slug": slug_of(title)}
    inputs = [os.path.join(up, n) for n in mains]
    if mains:
        model["model"] = rel(inputs[0])
    else:
        missing.append("model")
    src = source_url(plan)
    if src:
        model["source"] = src
    else:
        missing.append("source")
    if plan.get("rev"):
        model["revision"] = str(plan["rev"])
    serve = fam.get("serve") or {}
    ctx, ctx_from = serve.get("context"), "family"
    if type(ctx) is not int:
        ctx, ctx_from = native_context(kv or {}), "header"
    if type(ctx) is int and 512 <= ctx <= 2097152:
        model["context"] = ctx
    else:
        missing.append("context")
        ctx_from = None
    if serve.get("effort") in EFFORTS:
        model["effort"] = serve["effort"]
    elif serve.get("effort") is not None:
        missing.append("effort")
    dr, mtp = fam.get("drafter") or {}, fam.get("mtp") or {}
    draft = None
    if dr.get("file"):
        draft = (DRAFT_KINDS.get(str(dr.get("kind") or "").lower()), dr, "drafter")
    elif mtp.get("file") and mtp.get("policy") != "none":
        draft = ("mtp", mtp, "mtp")
    if draft:
        kind, blk, key = draft
        p = find_companion(work, up, os.path.basename(blk["file"]))
        if kind and p:
            model["draft"] = {"kind": kind, "file": rel(p)}
            if type(blk.get("tokens")) is int and 1 <= blk["tokens"] <= 16:
                model["draft"]["tokens"] = blk["tokens"]
            inputs.append(p)
        else:
            missing.append(key if kind else "drafter kind")
    mm = fam.get("mmproj") or {}
    if mm.get("file"):
        p = find_companion(work, up, os.path.basename(mm["file"]))
        if p:
            model["mmproj"] = rel(p)
            inputs.append(p)
        else:
            missing.append("mmproj")
    model["sha256"] = {os.path.basename(p): sha_file(p) for p in inputs}
    embedded = not model.get("draft") and not missing_draft(missing) and has_own_mtp(kv or {})
    meta = {"provenance": {"repo": plan.get("repo"), "revision": plan.get("rev"), "family": plan.get("family"),
                           "relation": plan.get("relation"), "source_file": (plan.get("picked") or {}).get("file"),
                           "converted_to": plan.get("outtype")},
            "context_from": ctx_from}
    if embedded:
        meta["embedded_mtp"] = True  # the model file holds its own draft head
    if plan.get("text_only"):
        meta["text_only"] = True
    elif plan.get("requires_vision") or mm.get("file"):
        meta["requires_vision"] = True
    # The full-precision file this build was made from: the native reference of the release standard.
    native = os.path.join(work, "converted.gguf")
    if not os.path.exists(native):
        srcd = os.path.join(work, "source")
        cands = sorted(os.path.join(srcd, n) for n in (os.listdir(srcd) if os.path.isdir(srcd) else []) if n.endswith(".gguf"))
        native = cands[0] if cands else (plan.get("picked") or {}).get("path")
    if native and os.path.exists(native):
        meta["native_reference"] = {"path": native, "bytes": os.path.getsize(native),
                                    "type": plan.get("outtype") or plan.get("source_type"),
                                    "sha256": (plan.get("picked") or {}).get("sha256") if not plan.get("need_converter") else None}
    model["metadata"] = meta
    return model, missing


def _is_sha(x):
    return isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x) is not None


def intake_problems(doc, base, qualify=True):
    """Why the standard's runner would turn this record away. An empty list means it reads cleanly."""
    out = []
    if not isinstance(doc, dict) or sorted(doc) != ["models", "schema"]:
        return ["the record must have exactly the keys schema and models"]
    models = doc.get("models")
    if doc.get("schema") != SCHEMA_INTAKE or not isinstance(models, list) or not models:
        return ["expected %s and a non-empty models list" % SCHEMA_INTAKE]
    seen = set()
    for i, m in enumerate(models):
        if not isinstance(m, dict):
            out.append("models[%d] is not an object" % i)
            continue
        slug = m.get("slug")
        tag = str(slug or "models[%d]" % i)
        bad = lambda why: out.append("%s: %s" % (tag, why))
        if not isinstance(slug, str) or not re.fullmatch("[a-z0-9][a-z0-9.-]{0,127}", slug):
            bad("slug must be lowercase letters, digits, dot and hyphen")
        elif slug in seen:
            bad("slug is used twice")
        seen.add(slug)
        extra = sorted(set(m) - set(MODEL_KEYS))
        if extra:
            bad("unknown fields %s" % extra)
        u = urlsplit(m["source"]) if isinstance(m.get("source"), str) else None
        if not u or u.scheme != "https" or not u.hostname or u.username is not None or u.query or u.fragment:
            bad("source must be a plain https address without user, query or fragment")
        if "revision" in m and (not isinstance(m["revision"], str) or not m["revision"].strip()):
            bad("revision must be text")
        files = {}

        def local(x, what):
            p = os.path.abspath(os.path.join(base, x)) if isinstance(x, str) and x.strip() else None
            if not p or not p.lower().endswith(".gguf") or ":" in p or not os.path.isfile(p) or not os.path.getsize(p):
                bad("%s is not a GGUF file in this folder: %s" % (what, x))
                return None
            if os.path.basename(p) in files:
                bad("%s repeats the file name %s" % (what, os.path.basename(p)))
            files[os.path.basename(p)] = p
            return p

        main = local(m.get("model"), "model")
        if main and re.search(r"-\d{5}-of-\d{5}\.gguf$", main):
            if "-00001-of-" not in os.path.basename(main):
                bad("a split model starts with its first shard")
            else:
                n = int(re.search(r"-of-(\d{5})\.gguf$", main).group(1))
                for k in range(2, n + 1):
                    local(os.path.relpath(re.sub(r"-\d{5}-of-", "-%05d-of-" % k, main), base), "shard %d" % k)
        mains = list(files)
        ctx = m.get("context", 32768)
        if type(ctx) is not int or not 512 <= ctx <= 2097152:
            bad("context must be a whole number from 512 to 2097152")
        elif qualify and ctx < QUALIFY_CONTEXT:
            bad("context below %d cannot run the long-prompt check" % QUALIFY_CONTEXT)
        if m.get("effort") is not None and m["effort"] not in EFFORTS:
            bad("effort must be one of %s" % ", ".join(EFFORTS))
        if "mmproj" in m:
            local(m["mmproj"], "mmproj")
        d = m.get("draft")
        if d is not None:
            if not isinstance(d, dict) or set(d) - {"kind", "file", "tokens", "try_tokens"}:
                bad("draft takes kind, file, tokens and try_tokens only")
            elif d.get("kind") == "none":
                if len(d) != 1:
                    bad("draft none takes no other field")
            elif d.get("kind") not in ("mtp", "dspark", "dflash2"):
                bad("draft kind must be mtp, dspark, dflash2 or none")
            else:
                if "file" in d:
                    local(d["file"], "drafter")
                elif d["kind"] != "mtp":
                    bad("a %s drafter needs its file" % d["kind"])
                extra_d = d.get("try_tokens", [])
                depths = [d.get("tokens", 2)] + (extra_d if isinstance(extra_d, list) else [None])
                if not isinstance(extra_d, list) or len(extra_d) > 2 or any(type(n) is not int or not 1 <= n <= 16 for n in depths):
                    bad("draft depths are whole numbers from 1 to 16, at most two extra")
                elif len(set(depths)) != len(depths):
                    bad("a draft depth is listed twice")
        pub = m.get("published", {})
        if not isinstance(pub, dict) or set(pub) - {"prompt_tokens", "prefill_tps", "decode_tps"} or \
                any(type(v) not in (int, float) or v != v or v <= 0 for v in pub.values()):
            bad("published takes positive prompt_tokens, prefill_tps and decode_tps only")
        pins = m.get("sha256", {})
        if not isinstance(pins, dict) or set(pins) - set(files):
            bad("sha256 lists a name that is not one of this model's GGUF files: %s"
                % sorted(set(pins) - set(files) if isinstance(pins, dict) else []))
        elif any(not _is_sha(v) for v in pins.values()):
            bad("sha256 values are 64 lowercase hex digits")
        up = m.get("upload")
        if up is not None:
            repo = up.get("repo") if isinstance(up, dict) else None
            if not isinstance(up, dict) or set(up) - {"repo", "files"} or not isinstance(repo, str) or \
                    not re.fullmatch(r"kingjones777/[A-Za-z0-9][A-Za-z0-9._-]{0,95}", repo) or \
                    repo.endswith((".", "-", ".git")) or "--" in repo or ".." in repo:
                bad("upload.repo must name one kingjones777 model repository")
            elif up.get("files") != mains:
                bad("upload.files must be the model's file names in shard order")
            elif not re.fullmatch("[0-9a-f]{40}", str(m.get("revision") or "")) or set(pins) != set(files):
                bad("an upload needs a 40-digit source revision and a sha256 for every input file")
    return out


def write_batch(root, works):
    """(path, problems): one record for several builds that are ready, paths made relative to the batch root. A record
    that would not read cleanly is not written, and the one of an earlier run is set aside: it names files that changed."""
    models = []
    for w in works:
        p = os.path.join(w, "intake.json")
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            doc = json.load(f)
        for m in doc.get("models", []):
            m = json.loads(json.dumps(m))
            for holder, key in ((m, "model"), (m, "mmproj"), (m.get("draft") or {}, "file")):
                if isinstance(holder.get(key), str):
                    holder[key] = os.path.relpath(os.path.join(w, holder[key]), root).replace(os.sep, "/")
            models.append(m)
    out, doc = os.path.join(root, "batch.json"), {"schema": SCHEMA_INTAKE, "models": models}
    problems = intake_problems(doc, root) if models else ["no build of this batch is ready"]
    if problems:
        if os.path.exists(out):
            os.replace(out, out + ".not-ready")
        return None, problems
    with open(out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    return out, []


def registry_record(plan, fam, model, title, build, license_name):
    """A registry model record to start from. Routes, measurements and cards stay empty until they exist."""
    files = [{"role": "model", "name": os.path.basename(model["model"]), "hf_repo": None, "published": "no", "note": ""}] \
        if model.get("model") else []
    for key in ("drafter", "mtp", "mmproj"):
        blk = fam.get(key) or {}
        if blk.get("file") and blk.get("policy") != "none":
            files.append({"role": ROLE_OF[key], "name": os.path.basename(blk["file"]),
                          "hf_repo": blk.get("repo") if blk.get("ship") and not blk.get("borrowed") else None,
                          "published": "no", "note": "" if blk.get("ship") and not blk.get("borrowed") else "comes from %s" % blk.get("repo")})
    # Only what the built file's own header states (sources.reference_build_facts); nothing is assumed.
    recipe = "ROCmFP4 %s" % build.get("recipe") if build.get("recipe") else "ROCmFP4"
    if build.get("post_pass"):
        recipe += "; scale post-pass: %s" % build["post_pass"]
    if build.get("imatrix_source") or build.get("imatrix_sha256"):
        recipe += "; importance matrix %s" % os.path.basename(build.get("imatrix_source") or "recorded")
        recipe += " (sha256 %s)" % build["imatrix_sha256"][:12] if build.get("imatrix_sha256") else ""
    else:
        recipe += "; the header records no importance matrix"
    recipe += "."
    repo = plan.get("repo")
    return {"slug": model["slug"], "title": title, "status": "building",
            "summary": "%s as a %sSuper ROC build (%s), made by the model factory from %s." % (
                title, "text-only " if plan.get("text_only") else "", recipe.split(";")[0], repo),
            "family": plan.get("arch"), "base_model": {"repo": repo, "license": license_name},
            "routes": [], "files": files, "recipe": recipe, "facts": [], "measurements": [], "history": [],
            "cards": [], "notes": ["Record started by the model factory; routes, measurements and cards are added once they exist."]
            + ([text_only_words(plan)] if plan.get("text_only") else [])}


def text_only_words(plan):
    """What the package, the record and the review say about a build without image input."""
    return "Text only: this build has no image input and ships no image projector%s." % (
        ", although its source model takes images" if plan.get("takes_images") else "")


def keep_plan(work, path, plan):
    """The plan a build was made from stays in its folder: the smoke test and the review read it there."""
    own = os.path.join(work, "plan.json")
    if not (os.path.exists(own) and os.path.samefile(own, path)):
        with open(own, "w", encoding="utf-8") as f:
            json.dump(plan, f, indent=2)


def packaged_model(work):
    """The file to serve: the packaged model, or its first shard. None before the package stage."""
    model = ((_load(os.path.join(work, "intake.json")) or {}).get("models") or [{}])[0]
    path = os.path.join(work, model["model"]) if model.get("model") else None
    return path if path and os.path.isfile(path) else None


def recorded_files(work):
    """The GGUF files in upload/ that the record of this folder names: what an earlier package stage put there."""
    model = ((_load(os.path.join(work, "intake.json")) or {}).get("models") or [{}])[0]
    return [n for n in model.get("sha256") or {} if n.endswith(".gguf") and os.path.isfile(os.path.join(work, "upload", n))]


def model_pins(model):
    """The recorded hashes of the packaged model's own file, or of its shards in order."""
    return [(model.get("sha256") or {}).get(n) for n in splitsource.names_of(os.path.basename(model.get("model") or ""))]


def name_tested_model(work):
    """check.json as a check command of one's own wrote it: the run gave that command the packaged model, so that is
    the file it speaks for. It never vouches for images: only the image check names a projector."""
    path = os.path.join(work, "check.json")
    check, model = _load(path), ((_load(os.path.join(work, "intake.json")) or {}).get("models") or [{}])[0]
    if isinstance(check, dict) and "model_sha256" not in check and model.get("model"):
        check["model_sha256"] = model_pins(model)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(check, f, indent=2)


def result_of(work, name, model):
    """(a saved result, None), or (None, why it does not count): it must be about the very bytes of this package."""
    doc = _load(os.path.join(work, name))
    if not isinstance(doc, dict):
        return None, None
    if not model.get("model") or doc.get("model_sha256") != model_pins(model):
        why = "is about another file" if doc.get("model_sha256") else "does not say which file it is about"
        return None, "%s %s%s" % (name, why, " (%s)" % "; ".join(str(x) for x in doc["failures"]) if doc.get("failures") else "")
    d = (model.get("draft") or {}).get("file")
    if doc.get("drafter_sha256") and d and doc["drafter_sha256"] != (model.get("sha256") or {}).get(os.path.basename(d)):
        return None, "%s is about another drafter" % name
    return doc, None


def package_problems(work, model, names):
    """What differs between the record and the files that would be published."""
    out, pins = [], dict(model.get("sha256") or {})
    folder = os.path.dirname(model.get("model") or "")
    held = {n: os.path.join(work, folder, n) for n in splitsource.names_of(os.path.basename(model.get("model") or "")) if n}
    for rel in (model.get("mmproj"), (model.get("draft") or {}).get("file")):
        if rel:
            held[os.path.basename(rel)] = os.path.join(work, rel)
    for n, p in sorted(held.items()):
        if not os.path.isfile(p):
            continue  # named by intake_problems
        if n not in pins:
            out.append("%s has no recorded hash" % n)
        elif sha_of(p) != pins[n]:
            out.append("%s is not the file the record was written for" % n)
    ours = {os.path.basename(p) for p in held.values() if os.path.dirname(p) == os.path.join(work, "upload")}
    out += ["upload/%s belongs to no part of this build" % n for n in names if n.endswith(".gguf") and n not in ours]
    return out


def image_problems(plan, model, check, names):
    """Why this package is not a build with working image input; [] when it is one, or when none is asked for."""
    mm = model.get("mmproj")
    if vision_check.text_only(plan, model):
        return ["a text-only build must not name an image projector"] if mm else []
    if not vision_check.required(plan, model):
        return []
    out = []
    if not mm or os.path.dirname(mm) != "upload" or os.path.basename(mm) not in names:
        out.append("missing packaged image projector")
    if not vision_check.passed(check):
        out.append("image input requires a passing red/blue/red API check")
    elif mm and check.get("mmproj_sha256") != (model.get("sha256") or {}).get(os.path.basename(mm)):
        out.append("the image check did not run with the packaged projector")
    return out


def stage_problems(plan, model, receipts):
    """Whether the stages that ran are the ones of this package."""
    prov = (model.get("metadata") or {}).get("provenance") or {}
    sha = lambda rows: [x.get("sha256") for x in rows or [] if isinstance(x, dict)]
    out = ["no receipt of the %s stage" % n for n in ("verify", "package") if n not in receipts]
    if not out and sha(receipts["verify"].get("outputs")) != sha(receipts["package"].get("inputs")):
        out.append("the verify stage checked another file than the packaged one")
    if not plan:
        out.append("no plan.json in this folder")
    elif [plan.get(k) for k in ("repo", "rev", "family")] != [prov.get(k) for k in ("repo", "revision", "family")] or \
            bool(plan.get("text_only")) != bool((model.get("metadata") or {}).get("text_only")):
        out.append("plan.json is not the plan of this package: run it again")
    return out


def _load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _size(n):
    return "%.2f GB" % (n / 1e9) if n >= 1e9 else "%.0f MB" % (n / 1e6) if n >= 1e6 else "%.1f KB" % (n / 1e3)


DRAFT_FLAG = {"dspark": "--dspark-model", "dflash2": "--dflash-model", "mtp": "--mtp-model"}


def drafter_args(model, work=""):
    """The engine options that load a packaged model's drafter, or [] when it has none."""
    d = model.get("draft") or {}
    if d.get("file") and d.get("kind") in DRAFT_FLAG:
        return ["--speculative", d["kind"], DRAFT_FLAG[d["kind"]], os.path.join(work, d["file"])]
    return ["--speculative", "mtp"] if (model.get("metadata") or {}).get("embedded_mtp") else []


def recipe_doc(model, tune=None):
    """superroc-recipe.json (docs/recipes.md): what `--recipe auto` applies when the files are served from their folder.
    Only files that ship beside the model are named; a measured drafter setting (tune.json) is added when there is one."""
    beside = lambda p: p and os.path.dirname(p) == os.path.dirname(model["model"])
    doc = {"schema": "superroc-recipe/1", "model": os.path.basename(model["model"])}
    files, args = {}, []
    if beside(model.get("mmproj")):
        files["--mmproj"] = os.path.basename(model["mmproj"])
    draft = drafter_args(model)
    choice = (tune or {}).get("choice") or {}
    if draft and choice.get("name") == "no drafter":
        args = ["--speculative", "off"]
    elif draft and (len(draft) == 2 or beside(draft[3])):
        args = draft[:2] + [str(a) for a in choice.get("args") or []]
        if len(draft) == 4:
            files[draft[2]] = os.path.basename(draft[3])
        if choice.get("env"):
            doc["env"] = dict(choice["env"])
    if files:
        doc["file_args"] = files
    if args:
        doc["args"] = args
    if model.get("context"):
        doc["context"] = model["context"]
    return doc


def write_recipe(work, model):
    """The recipe in the upload folder, and its line in SHA256SUMS, as the record and tune.json now stand."""
    up = os.path.join(work, "upload")
    if not model.get("model") or not os.path.isdir(up):
        return None
    doc = recipe_doc(model, result_of(work, "tune.json", model)[0])
    data = (json.dumps(doc, indent=2) + "\n").encode()
    path = os.path.join(up, "superroc-recipe.json")
    with open(path, "wb") as f:
        f.write(data)
    sums = os.path.join(up, "SHA256SUMS")
    if os.path.exists(sums):
        with open(sums, encoding="utf-8") as f:
            lines = [ln for ln in f.read().splitlines() if ln.split()[1:] != ["superroc-recipe.json"]]
        lines.append("%s  superroc-recipe.json" % hashlib.sha256(data).hexdigest())
        with open(sums, "w", encoding="utf-8") as f:
            f.write("\n".join(sorted(lines, key=lambda ln: ln.split()[1])) + "\n")
    return doc


def serve_command(model, port=8080, tune=None):
    """The command that serves a packaged model as the record describes it (paths relative to the work folder)."""
    if not model.get("model"):
        return None
    cmd = ["superroc", "serve", "-i", "127.0.0.1", "-p", str(port), "llm", "-m", model["model"]]
    if model.get("mmproj"):
        cmd += ["--mmproj", model["mmproj"]]
    cmd += drafter_args(model)
    choice = (tune or {}).get("choice") or {}
    if choice.get("name") == "no drafter":
        cmd = cmd[: len(cmd) - len(drafter_args(model))] + ["--speculative", "off"]
    else:
        cmd += choice.get("args") or []
    if model.get("context"):
        cmd += ["--context", str(model["context"])]
    cmd += ["--served-model-name", model.get("slug") or "model", "--strict-warmup"]
    line = " ".join("'" + c.replace("'", "'\\''") + "'" if (" " in c or "'" in c) else c for c in cmd)
    return " ".join(["%s=%s" % kv for kv in sorted((choice.get("env") or {}).items())] + [line])


def verdict(ready, text_only):
    """The words on the review page and on the command line. A build that leaves out its model's image input never
    gets the plain ones."""
    return ("TEXT ONLY, " if text_only else "") + ("READY FOR REVIEW" if ready else "NOT READY") + (" WITHOUT IMAGE INPUT" if ready and text_only else "")


def write_review(work, stage_names=("fetch", "convert", "quantize", "verify", "package", "check")):
    """REVIEW.md: what was built, from what, how long it took, what the checks said, what is still open."""
    plan = _load(os.path.join(work, "plan.json")) or {}
    doc = _load(os.path.join(work, "intake.json")) or {}
    model = (doc.get("models") or [{}])[0]
    meta = model.get("metadata") or {}
    prov = meta.get("provenance") or {}
    (check, not_check), (tune, not_tune) = result_of(work, "check.json", model), result_of(work, "tune.json", model)
    write_recipe(work, model)
    rows, total = [], 0.0
    receipts = {}
    for i, nm in enumerate(stage_names, 1):
        r = _load(os.path.join(work, "stages", "%02d-%s.json" % (i, nm)))
        if r:
            receipts[nm] = r
            total += r.get("seconds") or 0
            rows.append("%s %.0f s%s" % (nm, r.get("seconds") or 0, "" if r.get("ok") else " (FAILED)"))
    up = os.path.join(work, "upload")
    names = sorted(os.listdir(up)) if os.path.isdir(up) else []
    problems = intake_problems(doc, work) if doc else ["no intake.json in this folder"]
    if doc:
        if len(doc.get("models") or []) != 1:
            problems.append("a work folder holds one model and its own smoke test")
        problems += stage_problems(plan, model, receipts) + package_problems(work, model, names) + image_problems(plan, model, check, names)
    text_only = vision_check.text_only(plan, model)
    missing = []
    mp = os.path.join(work, "MISSING.txt")
    if os.path.exists(mp):
        with open(mp, encoding="utf-8") as f:
            missing = [ln.strip() for ln in f if ln.strip()]
    ver = receipts.get("verify") or {}
    L = ["# %s: build review" % (model.get("slug") or os.path.basename(os.path.abspath(work))), "",
         "Written %s from the files in this folder. Nothing here is typed by hand." % time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "",
         "| | |", "|---|---|",
         "| Source | %s @ %s |" % (model.get("source") or plan.get("source") or "unknown", str(model.get("revision") or "no revision")[:12]),
         "| Source file | %s%s |" % (prov.get("source_file") or "unknown", " (converted to %s)" % prov["converted_to"] if prov.get("converted_to") else ""),
         "| Family | %s (%s) |" % (prov.get("family") or plan.get("family") or "unknown", prov.get("relation") or "relation not recorded"),
         "| Serving context | %s |" % ("%d tokens (from the %s)" % (model["context"], meta.get("context_from") or "record") if model.get("context") else "not known"),
         "| Stages | %s; total %.0f s |" % (", ".join(rows) if rows else "no receipts", total)]
    if "same_as_reference" in ver:
        L.append("| Against the published file | %s |" % ("identical, every tensor" if ver["same_as_reference"] else
                                                      "DIFFERENT in %d tensors" % len(ver.get("reference_diffs") or [])))
    if text_only:
        L.append("| Images | **TEXT ONLY.** %s |" % " ".join([text_only_words(plan)] + (["(%s.)" % plan["takes_images"]] if plan.get("takes_images") else [])))
    elif vision_check.required(plan, model):
        L.append("| Images | %s |" % ("tested through the image API with the packaged %s" % os.path.basename(model["mmproj"])
                                      if not image_problems(plan, model, check, names) else "NOT PROVEN: see the open items"))
    else:
        L.append("| Images | the source takes none |")
    if check is None:
        L.append("| Smoke test | not run%s |" % (" on this file: " + not_check if not_check else ""))
    else:
        L.append("| Smoke test | %s |" % ("pass" if check.get("pass") else "FAIL: " + "; ".join(str(x) for x in check.get("failures") or [])))
        if check.get("prefill_tps") is not None:
            L.append("| Smoke speeds | prompt %.0f tok/s at %s tokens; reply %.1f tok/s (code), %.1f (prose). A smoke reading, not a card number. |"
                     % (check["prefill_tps"], check.get("prompt_tokens"), check.get("decode_tps_code") or 0, check.get("decode_tps_prose") or 0))
        if check.get("cached_tokens") is not None:
            L.append("| Conversation cache | %s of %s prompt tokens reused on the second turn |" % (check["cached_tokens"], check.get("prompt_tokens")))
    if tune:
        L.append("| Drafter setting | %s |" % tune.get("verdict"))
    elif drafter_args(model):
        L.append("| Drafter setting | not measured%s: the engine's own choice (tools/factory/tune.py --work DIR) |" % (" on this file (%s)" % not_tune if not_tune else ""))
    L.append("| Record for the release checks | %s |" % ("reads cleanly" if not problems else "%d problem(s), below" % len(problems)))
    L += ["", "## Files to publish", "", "| File | Size | sha256 |", "|---|---|---|"]
    sums = {}
    sp = os.path.join(up, "SHA256SUMS")
    if os.path.exists(sp):
        with open(sp, encoding="utf-8") as f:
            for ln in f:
                parts = ln.split()
                if len(parts) == 2:
                    sums[parts[1]] = parts[0]
    for n in names:
        if n != "SHA256SUMS":
            L.append("| %s | %s | %s |" % (n, _size(os.path.getsize(os.path.join(up, n))), (sums.get(n) or "")[:16]))
    cmd = serve_command(model, tune=tune)
    if cmd:
        L += ["", "## Try it", "", "From this folder:", "", "```sh", cmd, "```"]
    if problems or missing:
        L += ["", "## Open before this can go on"]
        L += ["- record: %s" % p for p in problems]
        L += ["- missing: %s" % m for m in missing]
    ready = not problems and not missing and bool(check and check.get("pass")) and all(r.get("ok") for r in receipts.values())
    L += ["", "## Verdict", "", verdict(ready, text_only) if ready else verdict(ready, text_only) + ": see the open items above"
          + ("" if check and check.get("pass") else " (smoke test not passed)"), ""]
    with open(os.path.join(work, "REVIEW.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    return ready, problems, missing


def run(dirpath):
    """The hand-off of one work folder, or of every finished folder under a batch root (adds batch.json)."""
    d = os.path.abspath(dirpath)
    works = [d] if os.path.exists(os.path.join(d, "intake.json")) else sorted(
        os.path.join(d, n) for n in os.listdir(d) if os.path.exists(os.path.join(d, n, "intake.json")))
    if not works:
        print("handoff: no finished work folder in %s" % d)
        return 2
    bad, good = 0, []
    for w in works:
        ready, problems, missing = write_review(w)
        bad += 0 if ready else 1
        good += [w] if ready else []
        model = ((_load(os.path.join(w, "intake.json")) or {}).get("models") or [{}])[0]
        smoke, not_smoke = result_of(w, "check.json", model)
        why = "; ".join(problems + ["missing " + m for m in missing] + ([] if smoke and smoke.get("pass") else [
            "smoke test not passed" + (" on this file: " + not_smoke if not_smoke else "")]))
        print("%-34s %s" % (os.path.basename(w)[:34], verdict(ready, vision_check.text_only(_load(os.path.join(w, "plan.json")) or {}, model))
                            + ("" if ready else ": " + why)))
    if works != [d]:
        out, problems = write_batch(d, good)
        print("batch record: %s (%d of %d builds%s)" % (out or "none", len(good), len(works), "; " + "; ".join(problems) if problems else ", reads cleanly"))
        bad += 1 if problems else 0
    return 4 if bad else 0
