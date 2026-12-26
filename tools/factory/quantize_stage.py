#!/usr/bin/env python3
"""The quantizer's command for build_model.py: which type table, importance matrix, recipe and provenance a build
gets, and the start of the same command while the source is still being downloaded. bind() makes the builder's own
helpers visible here. Standard library only."""
import os
import shutil
import sys

import ahead
import sources

OWN = ("bind", "quant_argv", "quant_settings", "start_early", "ahead", "sources", "OWN")


def bind(bm):
    globals().update((k, v) for k, v in vars(bm).items() if not k.startswith("__") and k not in OWN)
    return sys.modules[__name__]


def quant_argv(qbin, like, imatrix, lora, lora_scale, insha, reuse, rules, inp, outp, recipe, threads, prov=None, post_pass=None, sampling=None):
    a = [qbin]
    if like:
        a += ["--like", like]
    if lora:
        a += ["--lora", lora, "--lora-scale", str(lora_scale or 1.0)]
    if imatrix:
        a += ["--imatrix", imatrix]
    if insha:
        a += ["--input-sha256", insha]
    if reuse:
        a += ["--reuse", reuse]
    for r in rules or []:
        a += ["--tensor-type", r]
    for kv in prov or []:
        a += ["--provenance", kv]
    for k, v in (sampling or {}).items():
        a += ["--sampling", "%s=%s" % (k, v)]
    if post_pass is not None:
        a.append("--no-post-pass" if str(post_pass).lower() in ("off", "false", "0", "no", "none", "") else "--post-pass")
    a += [inp, outp]
    if recipe:
        a.append(recipe)
    if threads:
        a.append(str(threads))
    return a


def quant_settings(args, plan, fam, fdir, work, qin, waiting=False):
    """(command, None) or (None, why not). `command(out, reuse, recipe)` is the quantizer's argument list for QIN.
    WAITING: QIN is still being downloaded, so a matrix cannot be computed from it yet."""
    like = os.path.join(fdir, fam["types"]) if fam.get("types") else None
    imp = getattr(args, "imatrix", None) or ((plan.get("imatrix") or {}).get("path")) or sources.find_imatrix(fam)
    why_f = None
    if not imp:  # not on this machine yet: the family record may say where it is published
        imp, why_f = sources.fetch_named_imatrix(fam, work, lambda r, v, f, d: fetch_one(file_url(r, v, f), d, None, None, os.path.join(work, "fetch-segs")))
    ok_im, why_im = sources.check_imatrix(fam, imp)
    why_im = why_f or why_im
    if sources.wants_computed_imatrix(fam, imp):  # a fine-tune: its own matrix, from its own full-precision file
        if waiting:
            return None, "the importance matrix is computed from the whole source"
        with CHECK_LOCK:
            imp, why_im = sources.compute_imatrix(qin, work)
        ok_im = imp is not None
    if not ok_im:
        return None, why_im
    insha = os.path.join(work, "SHA256SUMS.source")
    own = (fam.get("serve") or {}).get("recipe")
    threads = str(os.cpu_count() or 4)
    _psha = (plan.get("picked") or {}).get("sha256")
    if not _psha and qin and os.path.exists(qin):
        try:
            _psha = sha_file(qin)
        except Exception:
            _psha = None
    _famsha = sha_file(like) if like and os.path.exists(like) else None
    prov = ["source.repo=%s" % plan.get("repo"), "source.rev=%s" % plan.get("rev"),
            "source.file=%s" % (plan.get("picked") or {}).get("file"),
            "source.sha256=%s" % _psha, "family=%s" % plan.get("family"),
            "family.sha256=%s" % _famsha]

    def command(out, reuse=None, recipe=None):
        return quant_argv(args.quant_bin, like, imp, None, None, insha if os.path.exists(insha) else None, reuse, [], qin, out,
                          recipe or (None if own == "auto" else own), threads, prov, (fam.get("quant") or {}).get("post_pass"), plan.get("sampling"))
    command.like, command.imp = like, imp
    return command, None


def start_early(args, plan, fam, fdir, work, quant_out):
    """What follows the download of the one GGUF source of this run: the quantizer, or nothing (ahead.py)."""
    f = ahead.can_quantize_ahead(plan, quant_out)
    if not f:
        return None
    qin, sums = os.path.join(work, "source", os.path.basename(f["file"])), os.path.join(work, "SHA256SUMS.source")
    with open(sums, "w", encoding="utf-8") as out:
        out.write("%s  %s\n" % (f["sha256"], os.path.basename(qin)))
    command, why = quant_settings(args, plan, fam, fdir, work, qin, waiting=True)
    if why:
        os.remove(sums)
        return None
    tools = [file_id(p) for p in (command.imp, shutil.which(args.quant_bin or "")) if p and os.path.isfile(p)]
    return ahead.QuantizeAhead(command(quant_out), sums, tools)
