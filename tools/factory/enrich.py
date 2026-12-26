#!/usr/bin/env python3
"""families-enrich: what only a family's own files can say (see build_model.py). Standard library only."""
import json
import os
import re

import sources


def run(bm, args):
    """Fill each family file with what only its files can say: how the reference was built
    (from the reference's own header) and which original-weights shape it matches (from the
    source repository's config.json). Headers and small JSON only; nothing is downloaded whole."""
    fdir = bm.families_dir_of(args)
    names = sorted(n[:-5] for n in os.listdir(fdir) if n.endswith(".json"))
    if args.only:
        names = [n for n in names if n == args.only]
    bad = 0
    for name in names:
        path = os.path.join(fdir, name + ".json")
        try:
            fam = bm.load_family(fdir, name)
        except SystemExit as e:
            print("%s | cannot load: %s" % (name, e)); bad += 1; continue
        notes = []
        ref = fam.get("reference") or {}
        if ref.get("repo") and ref.get("file"):
            try:
                p, _ = bm.header_via_ranges(bm.remote_file_url(ref["repo"], ref.get("rev") or "main", ref["file"]))
                facts = sources.reference_build_facts(bm.kv_dict(p))
                q = {k: facts[k] for k in ("tool", "recipe", "post_pass", "output_tensor_type", "token_embedding_type") if k in facts}
                if q:
                    fam["quant"] = q
                if facts.get("imatrix_sha256"):
                    fam["imatrix"] = {"policy": "required", "repo": None, "rev": None,
                                      "file": os.path.basename(facts.get("imatrix_source") or "") or None, "sha256": facts["imatrix_sha256"]}
                else:
                    fam["imatrix"] = {"policy": "none", "repo": None, "rev": None, "file": None, "sha256": None}
                ref["tensors"] = len(p["tensors"])
                try:
                    m = bm.hf_meta(ref["repo"], ref.get("rev"))
                    sz = [f.get("size") for f in (m.get("files") or []) if f.get("file") == ref["file"]]
                    if sz and sz[0]:
                        ref["size"] = int(sz[0])
                except Exception as e:  # size is a planning aid only
                    notes.append("reference size not read: %s" % str(e)[:60])
                fam["reference"] = ref
            except Exception as e:
                notes.append("reference header not read: %s" % str(e)[:80])
        src = fam.get("source") or {}
        if src.get("repo"):
            try:
                m = bm.hf_meta(src["repo"], None)
                if m.get("gated") and not m.get("files"):
                    notes.append("source repository is gated")
                else:
                    fl = [f.get("file") or "" for f in (m.get("files") or [])]
                    has_st = any(f.endswith(".safetensors") for f in fl)
                    has_gg = any(f.endswith(".gguf") for f in fl)
                    if has_st and "config.json" in fl:
                        st, _, body = bm.http_get(bm.remote_file_url(src["repo"], m.get("sha") or "main", "config.json"))
                        if st == 200:
                            sig = sources.config_signature(json.loads(body.decode("utf-8", "replace")))
                            fam.setdefault("match", {})["config"] = {"model_type": sig["model_type"], "sig": sig["sig"], "keys": sig["keys"]}
                    if not src.get("file_type") and has_st and not has_gg:
                        src["file_type"] = "safetensors"
                    fam["source"] = src
            except Exception as e:
                notes.append("source not read: %s" % str(e)[:80])
        reg = getattr(args, "registry", None)
        regp = os.path.join(reg, name + ".json") if reg else None
        if regp and os.path.isfile(regp):
            # Companion files as the registry records them: the projector, the drafter, the MTP head.
            # ship = we publish it in our own repository beside the model; otherwise the user's
            # engine fetches it from where it lives. Hash, size and revision come from the hub.
            try:
                with open(regp, encoding="utf-8") as f:
                    rfiles = json.load(f).get("files") or []
            except (OSError, ValueError):
                rfiles = []
            own = (fam.get("reference") or {}).get("repo")
            for role, key in (("mmproj", "mmproj"), ("drafter", "drafter"), ("mtp-head", "mtp")):
                # A file in somebody else's repository is public by nature; one in ours counts once we published it.
                hit = [x for x in rfiles if x.get("role") == role and x.get("hf_repo")
                       and (x.get("published") == "public" or not str(x["hf_repo"]).startswith(str(own).split("/")[0] + "/"))]
                if not hit:
                    continue
                # Several records of one kind: the one we publish beside the model is the one the build ships with.
                x = sorted(hit, key=lambda r: 0 if r["hf_repo"] == own else 1)[0]
                fn = x.get("hf_name") or x.get("name")
                blk = {"repo": x["hf_repo"], "file": fn, "ship": x["hf_repo"] == own, "rev": None, "sha256": None, "size": None}
                try:
                    m = bm.hf_meta(x["hf_repo"], None)
                    blk["rev"] = m.get("sha")
                    files = {f2.get("file"): f2 for f2 in m.get("files") or []}
                    if fn not in files:
                        # The registry may carry a local spelling of the name (other separators, case, a folder).
                        norm = lambda v: re.sub(r"[-_.]", "", os.path.basename(v).lower())
                        same = sorted(k for k in files if k and norm(k) == norm(fn))
                        # Or the family already names it by content: a hash checked once against the local file.
                        prior = (fam.get(key) or {}).get("sha256")
                        by_sha = sorted(k for k, v in files.items() if prior and v.get("sha256") == prior and "/" not in k)
                        if len(same) != 1 and by_sha:
                            same = by_sha[:1]
                        if len(same) == 1:
                            notes.append("%s recorded as %s is %s upstream" % (role, fn, same[0]))
                            fn = blk["file"] = same[0]
                    if fn in files:
                        blk["sha256"], blk["size"] = files[fn].get("sha256"), files[fn].get("size")
                    else:
                        # Gone upstream: keep the hash the registry wrote down, and no revision to fetch it at.
                        got = re.search(r"\b[Ss][Hh][Aa]-?256[ :=]+([0-9a-f]{64})\b", str(x.get("note") or ""))
                        blk["rev"], blk["sha256"], blk["upstream"] = None, (got.group(1) if got else None), "gone"
                        notes.append("%s %s is not in %s any more" % (role, fn, x["hf_repo"]))
                except Exception as e:
                    notes.append("%s not read: %s" % (role, str(e)[:60]))
                if key == "mtp":
                    blk["policy"] = "sidecar"
                elif key == "drafter":
                    low = fn.lower()
                    blk["kind"] = "dflash" if "dflash" in low else "dspark" if "dspark" in low else "draft"
                fam[key] = blk
        with open(path, "w", encoding="utf-8") as f:
            json.dump(fam, f, indent=2)
            f.write("\n")
        cfgm = ((fam.get("match") or {}).get("config")) or {}
        comp = ",".join(k + ("*" if (fam.get(k) or {}).get("ship") else "") for k in ("mmproj", "drafter", "mtp") if (fam.get(k) or {}).get("file"))
        print("%s | companions %s | recipe %s | post-pass %s | imatrix %s | config %s %s | source %s%s" % (
            name, comp or "-", (fam.get("quant") or {}).get("recipe") or "-", (fam.get("quant") or {}).get("post_pass") or "-",
            "sha " + fam["imatrix"]["sha256"][:12] if (fam.get("imatrix") or {}).get("sha256") else (fam.get("imatrix") or {}).get("policy"),
            cfgm.get("model_type") or "-", cfgm.get("sig") or "-", (fam.get("source") or {}).get("file_type") or "-",
            (" | " + "; ".join(notes)) if notes else ""), flush=True)
    return 1 if bad else 0
