#!/usr/bin/env python3
"""families-sync and upstream-check for build_model.py. They use the builder's own helpers:
bind() makes those names visible here, so the bodies read as they would inside the builder.
Standard library only."""
import argparse
import json  # noqa: F401
import os  # noqa: F401
import re
import sys


def bind(bm):
    g = globals()
    for k, v in vars(bm).items():
        if not k.startswith("__") and k not in ("bind", "cmd_families_sync", "cmd_upstream_check", "cmd_family_pin", "cmd_report", "cmd_drafter_check", "cmd_families_check"):
            g[k] = v
    return sys.modules[__name__]


def cmd_families_sync(args):
    reg = os.path.abspath(args.registry)
    outd = os.path.abspath(args.out_dir or families_dir_of(args))
    os.makedirs(outd, exist_ok=True)
    total = 0
    written = 0
    problems = []
    rows = []
    for fn in sorted(os.listdir(reg)):
        if not fn.endswith(".json"):
            continue
        with open(os.path.join(reg, fn), encoding="utf-8") as f:
            try:
                j = json.load(f)
            except Exception as e:
                problems.append((fn, "unreadable registry file: %s" % e))
                continue
        slug = j.get("slug") or fn[:-5]
        base = (j.get("base_model") or {}).get("repo")
        cands = [e for e in (j.get("files") or [])
                 if e.get("role") == "model" and (e.get("hf_repo") or "").startswith("kingjones777/")
                 and e.get("published") == "public"]
        if not cands:
            continue
        keep = []
        for e in cands:
            m = re.search(r"-(\d+)-of-(\d+)\.gguf$", e.get("name") or "")
            if m and int(m.group(1)) > 1:
                continue
            keep.append(e)
        if not keep:
            problems.append((slug, "only split later parts"))
            continue
        total += 1
        ent = keep[0]
        srcinfo = {"repo": base, "file_type": None, "file": None} if base else None
        try:
            fname = ent.get("hf_name") or ent["name"]
            try:
                skel, p, size = family_from_exact(ent["hf_repo"], args.rev, fname, outd, slug, None, srcinfo)
            except RuntimeError:  # the registry may know the file by its name on the serving machine
                models = [f["file"] for f in hf_meta(ent["hf_repo"], args.rev)["files"] if f["file"].endswith(".gguf")
                          and not any(w in f["file"].lower() for ws in COMPANION_WORDS.values() for w in ws)]
                if len(models) != 1 or models[0] == fname:
                    raise
                skel, p, size = family_from_exact(ent["hf_repo"], args.rev, models[0], outd, slug, None, srcinfo)
                print("%s: %s is published as %s" % (slug, fname, models[0]))
        except Exception as e:
            problems.append((slug, "%s: %s" % (ent.get("name"), e)))
            continue
        written += 1
        hp = (skel.get("match") or {}).get("hparams") or {}
        shape = "%s %s" % (skel.get("arch"), ",".join("%s=%s" % (k, hp[k]) for k in HPARAM_KEYS if k in hp))
        mt = main_type(p)
        src = ""
        if srcinfo and srcinfo.get("repo"):
            src = srcinfo["repo"] + ((":" + srcinfo["file_type"]) if srcinfo.get("file_type") else "")
        rows.append((slug, skel.get("arch"), shape, skel["reference"]["repo"],
                     str(skel["reference"]["rev"])[:12], str(len(p["tensors"])),
                     str(mt), str(size or ""), src))
    with open(os.path.join(outd, "INDEX.md"), "w", encoding="utf-8") as f:
        f.write("| slug | arch | shape | reference | rev | tensors | main type | size | source |\n")
        f.write("|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write("| %s | %s | %s | %s | %s | %s | %s | %s | %s |\n" % r)
    print("families-sync: wrote %d of %d" % (written, total))
    for slug, why in problems:
        print("SKIP %s: %s" % (slug, why))
    return 0

def cmd_upstream_check(args):
    fdir = families_dir_of(args)
    api_base = os.environ.get("BUILD_MODEL_API_BASE", "https://huggingface.co/api/models").rstrip("/")
    names = sorted(n[:-5] for n in os.listdir(fdir) if n.endswith(".json")) if os.path.isdir(fdir) else []
    print("| family | source | head | reference pinned | reference head | verdict |")
    print("|---|---|---|---|---|---|")
    moved = 0
    for n in names:
        try:
            fam = load_family(fdir, n)
        except SystemExit:
            continue
        src = (fam.get("source") or {}).get("repo")
        ref = fam.get("reference") or {}
        if not src:
            continue
        s_ok, s_head = False, ""
        try:
            st, j = http_get_json(api_base + "/%s?blobs=true" % src)
            if st == 200 and j:
                s_ok, s_head = True, str(j.get("sha") or "")[:12]
        except Exception:
            pass
        r_ok, r_head, verdict = False, "", "source-unresolved" if not s_ok else "ok"
        try:
            st, j = http_get_json(api_base + "/%s/revision/%s?blobs=true" % (ref.get("repo"), urllib.parse.quote(ref.get("rev") or "main", safe="")))
            r_ok = (st == 200)
            st2, j2 = http_get_json(api_base + "/%s?blobs=true" % ref.get("repo"))
            if st2 == 200 and j2:
                r_head = str(j2.get("sha") or "")[:12]
        except Exception:
            pass
        if s_ok and r_ok:
            verdict = "ok" if r_head == str(ref.get("rev") or "")[:12] else "newer upstream"
            if verdict == "newer upstream":
                moved += 1
        elif r_ok:
            verdict = "source-unresolved"
        elif s_ok:
            verdict = "reference-unresolved"
        print("| %s | %s %s | %s | %s @%s | %s | %s |" % (
            n, src, "ok" if s_ok else "FAIL", s_head, ref.get("repo"),
            str(ref.get("rev") or "")[:12], r_head, verdict))
    print("upstream moved: %d" % moved)
    return 0


COMPANION_WORDS = {"drafter": ("dflash", "dspark", "draft"), "mtp": ("mtp",), "mmproj": ("mmproj",)}


def cmd_drafter_check(args):
    """Is there a newer drafter, draft head or projector upstream than the one each family records?
    Compares the recorded SHA-256 with the file's hash at the head of its repository, and lists other
    files there that look like the same kind of part. Exit 4 when a recorded file changed or is gone."""
    fdir = families_dir_of(args)
    api_base = os.environ.get("BUILD_MODEL_API_BASE", "https://huggingface.co/api/models").rstrip("/")
    names = sorted(n[:-5] for n in os.listdir(fdir) if n.endswith(".json")) if os.path.isdir(fdir) else []
    heads, rows, newer, gone, unresolved = {}, [], 0, 0, 0
    for n in names:
        try:
            fam = load_family(fdir, n)
        except SystemExit:
            continue
        for key in ("drafter", "mtp", "mmproj"):
            blk = fam.get(key) or {}
            repo, fn = blk.get("repo"), blk.get("file")
            if not repo or not fn or blk.get("policy") == "none":
                continue
            if repo not in heads:
                try:
                    st, j = http_get_json(api_base + "/%s?blobs=true" % repo)
                    heads[repo] = j if (st == 200 and j) else "HTTP %s" % st
                except Exception as e:
                    heads[repo] = str(e)[:60]
            j = heads[repo]
            pinned = str(blk.get("rev") or "")[:12]
            if not isinstance(j, dict):
                unresolved += 1
                rows.append((n, key, fn, pinned, "", "unresolved (%s)" % j, ""))
                continue
            sib = {x.get("rfilename"): x for x in j.get("siblings") or []}
            cur, named = sib.get(fn), ""
            if cur is None:
                # The record may carry a local name: the same file name written with other separators or case, or in a folder.
                norm = lambda x: re.sub(r"[-_.]", "", os.path.basename(x).lower())
                same = sorted(x for x in sib if x and norm(x) == norm(fn))
                if len(same) == 1:
                    cur, named = sib[same[0]], " (upstream name: %s)" % same[0]
            cur_sha = ((cur or {}).get("lfs") or {}).get("sha256")
            head = str(j.get("sha") or "")[:12]
            if cur is None:
                verdict = "FILE GONE at head"
                gone += 1
            elif not blk.get("sha256"):
                verdict = "no hash recorded" + ("" if head == pinned or not pinned else "; head moved") + named
            elif cur_sha == blk["sha256"]:
                verdict = "current" + named
            else:
                verdict = "NEWER FILE upstream" + named
                newer += 1
            words = COMPANION_WORDS[key]
            also = sorted(x for x in sib if x and x != fn and x.lower().endswith((".gguf", ".safetensors"))
                          and any(w in os.path.basename(x).lower() for w in words))
            rows.append((n, key, fn, pinned, head, verdict, ", ".join(also[:3]) + (" (+%d)" % (len(also) - 3) if len(also) > 3 else "")))
    print("| family | part | recorded file | pinned | head | verdict | other files of this kind in the repository |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print("| %s | %s | %s | %s | %s | %s | %s |" % r)
    print("checked %d parts in %d repositories: newer %d, gone %d, unresolved %d" % (len(rows), len(heads), newer, gone, unresolved))
    return 4 if (newer or gone) else 0


def cmd_families_check(args):
    """Can every published model be rebuilt from its family record today? Plans each family from its recorded
    source with headers only (nothing is downloaded) and lists what each plan says. A family that does not plan,
    plans as another shape, or records no source cannot be rebuilt from a link: exit 4."""
    import contextlib
    import io
    import tempfile
    fdir = families_dir_of(args)
    names = [args.family] if getattr(args, "family", None) else (
        sorted(n[:-5] for n in os.listdir(fdir) if n.endswith(".json")) if os.path.isdir(fdir) else [])
    rows, bad = [], 0
    with tempfile.TemporaryDirectory() as td:
        for n in names:
            try:
                fam = load_family(fdir, n)
            except (SystemExit, FileNotFoundError):
                rows.append((n, "-", "RECORD NOT READ"))
                bad += 1
                continue
            repo = (fam.get("source") or {}).get("repo")
            if not repo:
                rows.append((n, "-", "NO SOURCE RECORDED"))
                bad += 1
                continue
            out, err = io.StringIO(), io.StringIO()
            po = os.path.join(td, n + ".json")
            pa = argparse.Namespace(source=repo, rev=None, family=n, families_dir=getattr(args, "families_dir", None), rates=None,
                                    work=None, also=[], base=None, converter=None, source_file=None, o=po, imatrix=None, outtype=None, text_only="auto")
            try:
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    rc = cmd_plan(pa)
            except SystemExit as e:
                rc, _ = 1, err.write(str(e))
            except Exception as e:  # the network, mostly: say so and go on to the next family
                rc, _ = 1, err.write("%s: %s" % (type(e).__name__, e))
            if rc or not os.path.exists(po):
                why = ([l for l in err.getvalue().splitlines() if l.strip()] or ["no reason given"])[-1]
                rows.append((n, repo, "DOES NOT PLAN: " + re.sub(r"^(refused|error): ", "", why)[:110]))
                bad += 1
                continue
            p = json.load(open(po, encoding="utf-8"))
            notes = []
            if p.get("relation") != "same shape":
                notes.append("NOT THE SAME SHAPE (%s)" % p.get("relation"))
            if p.get("packed_source"):
                notes.append("SOURCE STORED BELOW 16 BITS (%s)" % ", ".join(p["packed_source"]))
            if p.get("need_converter"):
                notes.append("needs the converter")
            if p.get("text_only"):
                notes.append("builds only as text only, its source takes images")
            im = (fam.get("imatrix") or {})
            held = bool(sources.find_imatrix(fam))
            if im.get("policy") == "required" and im.get("upstream") == "gone":
                notes.append("MATRIX NO LONGER PUBLISHED" if not held else "matrix no longer published, a copy is in this machine's store")
            elif im.get("policy") == "required" and not (im.get("repo") and im.get("file")) and not held:
                notes.append("MATRIX NOT PUBLISHED ANYWHERE THE RECORD NAMES")
            bad += 1 if [x for x in notes if x.isupper() or x.split(" (")[0].isupper()] else 0
            rows.append((n, repo, "%s, peak %s%s" % ((p.get("picked") or {}).get("file"), short_gb(p.get("peak_bytes") or 0),
                                                     ("; " + "; ".join(notes)) if notes else "")))
    w0 = max([len(r[0]) for r in rows] + [6])
    w1 = max([len(r[1]) for r in rows] + [6])
    print("%-*s  %-*s  %s" % (w0, "family", w1, "source", "plan"))
    for r in rows:
        print("%-*s  %-*s  %s" % (w0, r[0], w1, r[1], r[2]))
    print("%d of %d families can be rebuilt from their record as it stands" % (len(rows) - bad, len(rows)))
    return 4 if bad else 0


def cmd_family_pin(args):
    """Which full-precision form of the source reproduces the family's reference file?
    Tries each form the source offers (a GGUF repository: its BF16, F16 and F32 files; original
    weights: a conversion to each type), builds with the family's type table, compares every tensor
    with a local copy of the reference, and records the form that matches in the family file.
    The source's float type is part of the recipe: measured, the wrong one changes dozens of tensors."""
    import shutil
    import time
    fdir = families_dir_of(args)
    fam = load_family(fdir, args.family)
    src = args.source or ((fam.get("source") or {}).get("repo"))
    if not src:
        eprint("error: family %s records no source; pass --source OWNER/NAME" % args.family)
        return 2
    if not os.path.isfile(args.reference_file):
        eprint("error: no such reference file %s" % args.reference_file)
        return 2
    work = os.path.abspath(args.work)
    os.makedirs(work, exist_ok=True)
    planp = os.path.join(work, "plan.json")

    def plan(**kw):
        ns = argparse.Namespace(source=src, rev=None, family=args.family, families_dir=fdir, rates=None, work=work,
                                also=[], base=None, converter=args.converter, source_file=None, imatrix=args.imatrix,
                                outtype=None, o=planp, text_only="auto")
        for k, v in kw.items():
            setattr(ns, k, v)
        return cmd_plan(ns)

    rc = plan()
    if rc:
        return rc
    with open(planp, encoding="utf-8") as f:
        first = json.load(f)
    if (first.get("picked") or {}).get("kind") == "safetensors-set":
        forms = [("outtype", t) for t in sources.OUTTYPES]
    else:
        meta = hf_meta(first["repo"], first.get("rev"))
        names = [f["file"] for f in meta.get("files") or [] if f["file"].endswith(".gguf")]
        forms = []
        for t in ("bf16", "f16", "f32"):
            hit = [n for n in names if re.search(r"(^|[-_.])%s([-_.]|$)" % t, n.lower()) and "of-0" not in n.lower()]
            if hit:
                forms.append(("source_file", sorted(hit, key=len)[0]))
    if not forms:
        eprint("refused: the source offers no full-precision form to try")
        return 3
    rows = []
    pinned = None
    for key, val in forms:
        t0 = time.time()
        if plan(**{key: val}):
            rows.append((val, "plan refused", "-", 0.0))
            continue
        ns = argparse.Namespace(plan=planp, work=work, quant_bin=args.quant_bin, converter=args.converter, until="verify",
                                drop_source=False, check_cmd=None, also=[], families_dir=fdir, rates=None,
                                reference_file=args.reference_file, require_same=False, imatrix=args.imatrix)
        rc = cmd_run(ns)
        same, diffs = None, "-"
        try:
            with open(stage_path(work, 4, "verify"), encoding="utf-8") as f:
                v = json.load(f)
            same = v.get("same_as_reference")
            diffs = len(v.get("reference_diffs") or [])
        except (OSError, ValueError):
            pass
        rows.append((val, "run failed (%d)" % rc if rc else ("SAME" if same else "differs"), diffs, time.time() - t0))
        if same and not rc:
            pinned = (key, val)
            break
        if key == "source_file":  # another file is another download: free the space first
            shutil.rmtree(os.path.join(work, "source"), ignore_errors=True)
    print("%-44s %-14s %-8s %s" % ("form", "result", "tensors", "seconds"))
    for val, res, diffs, sec in rows:
        print("%-44s %-14s %-8s %.0f" % (val, res, diffs if res != "SAME" else 0, sec))
    if not pinned:
        print("no form reproduces the reference: the family keeps its source as it was")
        return 5
    key, val = pinned
    with open(os.path.join(fdir, args.family + ".json"), encoding="utf-8") as f:
        raw = json.load(f)
    if key == "outtype":
        raw["source"] = {"repo": first["repo"], "file_type": "safetensors", "file": None, "outtype": val}
        how = "original weights converted to %s" % val.upper()
    else:
        with open(planp, encoding="utf-8") as f:
            st = json.load(f).get("source_type")
        raw["source"] = {"repo": first["repo"], "file_type": st, "file": None}
        how = "the %s file %s" % (st, val)
    raw["notes"] = "source pinned %s: %s reproduces the reference in every tensor (family-pin)" % (time.strftime("%Y-%m-%d", time.gmtime()), how)
    with open(os.path.join(fdir, args.family + ".json"), "w", encoding="utf-8") as f:
        json.dump(raw, f, indent=2)
        f.write("\n")
    print("pinned: " + how)
    return 0


def cmd_report(args):
    d = os.path.abspath(args.dir)
    tot = {}
    tmin = tmax = None
    for i, nm in ((1, "fetch"), (2, "convert"), (3, "quantize"), (4, "verify"), (5, "package"), (6, "check")):
        p = stage_path(d, i, nm)
        if os.path.exists(p):
            r = json.load(open(p, encoding="utf-8"))
            tot[nm] = r.get("seconds", 0)
            if r.get("started") is not None:
                tmin = r["started"] if tmin is None else min(tmin, r["started"])
            if r.get("ended") is not None:
                tmax = r["ended"] if tmax is None else max(tmax, r["ended"])
    wall = (tmax - tmin) if (tmin is not None and tmax is not None) else sum(tot.values())
    print("work: %s" % d)
    print("total: %.2f min (wall %.2f min)" % (sum(tot.values()) / 60.0, wall / 60.0))
    for k, v in tot.items():
        share = (100.0 * v / wall) if wall else 0
        print("  %-10s %7.2f min  %5.1f%%" % (k, v / 60.0, share))
    if wall > sum(tot.values()):
        print("  %-10s %7.2f min  %5.1f%%" % ("waiting", (wall - sum(tot.values())) / 60.0, 100.0 * (wall - sum(tot.values())) / wall))
    return 0
