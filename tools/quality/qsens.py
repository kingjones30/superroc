#!/usr/bin/env python3
"""Damage scan: one variant per class with only that class quantized."""
import argparse
import json
import os
import re
import subprocess
import sys

TYPE_BYTES = {
    "Q8_0": (34, 32),
    "Q5_K": (176, 256),
    "Q6_K": (210, 256),
    "Q4_K": (144, 256),
    "Q4_0_ROCMFP4": (18, 32),
    "Q4_0_ROCMFP4_FAST": (17, 32),
}


def class_of(name):
    n = re.sub(r"blk\.\d+\.", "", name)
    if n.endswith(".weight"):
        n = n[: -len(".weight")]
    elif n.endswith(".bias"):
        n = n[: -len(".bias")]
    return n


def layer_of(name):
    m = re.search(r"blk\.(\d+)\.", name)
    return int(m.group(1)) if m else -1


def encoded_bytes(qtype, elements, ne0):
    if qtype in ("F32",):
        return elements * 4
    if qtype in ("F16", "BF16"):
        return elements * 2
    if qtype not in TYPE_BYTES:
        raise ValueError("unknown bytes for " + qtype)
    blk_b, blk_e = TYPE_BYTES[qtype]
    if ne0 % blk_e != 0:
        raise ValueError("row not aligned for %s ne0=%d" % (qtype, ne0))
    nrows = elements // ne0
    return (ne0 // blk_e) * blk_b * nrows


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p


def parse_trace_output(text):
    # Lines: NAME SRC -> DST SRCBYTES -> DSTBYTES bytes via ...
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("dry-run") or line.startswith("total"):
            continue
        parts = line.split()
        if len(parts) < 6:
            continue
        name = parts[0]
        try:
            arrow = parts.index("->")
        except ValueError:
            continue
        if arrow < 2 or arrow + 1 >= len(parts):
            continue
        src = parts[arrow - 1]
        dst = parts[arrow + 1]
        nums = []
        for tok in parts:
            if tok.isdigit():
                nums.append(int(tok))
        if len(nums) < 2:
            continue
        src_bytes, dst_bytes = nums[0], nums[1]
        rows.append(
            {"name": name, "src": src, "dst": dst,
             "src_bytes": src_bytes, "dst_bytes": dst_bytes}
        )
    return rows


def elements_of(row):
    src = row["src"]
    sb = row["src_bytes"]
    if src == "F32":
        return sb // 4
    if src in ("F16", "BF16"):
        return sb // 2
    return 0


def ne0_of(row, elements):
    # ne0 is not in the trace; recover from name via dims lookup done by
    # caller. Here we keep a placeholder; the caller fills ne0 from census.
    return 0


def q8_bytes(elements):
    if elements % 32 != 0:
        raise ValueError("q8 elements not multiple of 32")
    return elements // 32 * 34


def q6_bytes(elements):
    if elements % 256 != 0:
        raise ValueError("q6 elements not multiple of 256")
    return elements // 256 * 210


def load_score(path):
    with open(path) as f:
        return json.load(f)


def write_protect(path, lines):
    with open(path, "w") as f:
        for rule, typ, why in lines:
            f.write("%s %s  # %s\n" % (rule, typ, why))


def rule_for_class(cls):
    if cls in ("token_embd", "output"):
        return "=" + cls + ".weight"
    return cls + ".weight$"


def damage_one(args, trace_rows, by_class, cls, workdir):
    info = by_class[cls]
    t4 = info["type_4bit"]
    prot = os.path.join(workdir, "protect_%s.txt" % cls.replace("/", "_"))
    lines = []
    lines.append((rule_for_class(cls), t4, "damage " + cls))
    for other, oinfo in sorted(by_class.items()):
        if other == cls:
            continue
        # Keep every other quantized tensor in its source type.
        lines.append((rule_for_class(other), "BF16", "keep " + other))
    write_protect(prot, lines)
    # Verify with a dry run that exactly the tensors of cls change.
    cmd = [args.sq_base, "--dry-run", "--tensor-type-trace",
           "--protect", prot,
           args.real, "/tmp/x.gguf", "STRIX_LEAN", "12"]
    p = run(cmd)
    if p.returncode != 0:
        print("dry-run failed for %s: %s" % (cls, p.stderr[-2000:]))
        return None
    changed = []
    for row in parse_trace_output(p.stdout + p.stderr):
        if row["dst"] != row["src"]:
            changed.append(row["name"])
    want = set(info["tensors"])
    if set(changed) != want:
        print("verify failed for %s: changed %d want %d" % (
            cls, len(changed), len(want)))
        extra = sorted(set(changed) - want)[:5]
        missing = sorted(want - set(changed))[:5]
        print("  extra %s missing %s" % (extra, missing))
        return None
    variant = os.path.join(workdir, "variant_%s.gguf" % cls.replace("/", "_"))
    score = os.path.join(workdir, "score_%s.json" % cls.replace("/", "_"))
    if not os.path.exists(score):
        cmd = [args.sq_base, "--protect", prot,
               args.real, variant, "STRIX_LEAN", "12"]
        p = run(cmd)
        if p.returncode != 0:
            print("quant failed for %s" % cls)
            return None
        cmd = [args.qlab, "score", variant, args.calib_tape, score]
        p = run(cmd)
        try:
            if os.path.exists(variant):
                os.remove(variant)
        except OSError:
            pass
        lock = variant + ".gq-lock"
        try:
            if os.path.exists(lock):
                os.remove(lock)
        except OSError:
            pass
        if p.returncode != 0:
            print("score failed for %s: %s" % (cls, p.stderr[-2000:]))
            return None
    return load_score(score)


def cmd_damage(args):
    os.makedirs(args.workdir, exist_ok=True)
    p = run([args.sq_base, "--dry-run", "--tensor-type-trace",
             args.real, "/tmp/x.gguf", "STRIX_LEAN", "12"])
    if p.returncode != 0:
        print("trace failed", file=sys.stderr)
        return 2
    rows = parse_trace_output(p.stdout + p.stderr)
    quant = [r for r in rows if r["dst"] != r["src"]]
    by_class = {}
    for r in quant:
        cls = class_of(r["name"])
        e = by_class.setdefault(cls, {"tensors": [], "elements": 0,
                                      "bytes_4bit": 0, "dsts": {}})
        e["tensors"].append(r["name"])
        el = elements_of(r)
        e["elements"] += el
        e["bytes_4bit"] += r["dst_bytes"]
        e["dsts"][r["dst"]] = e["dsts"].get(r["dst"], 0) + 1
    for cls, e in list(by_class.items()):
        if len(e["dsts"]) != 1:
            print("class %s has mixed types %s" % (cls, e["dsts"]))
            return 2
        e["type_4bit"] = next(iter(e["dsts"]))
        try:
            e["bytes_q8"] = q8_bytes(e["elements"])
        except ValueError:
            e["bytes_q8"] = 0
        del e["dsts"]
        e["tensors"] = sorted(e["tensors"])
    out = {"classes": {}, "bands": {}}
    for cls in sorted(by_class.keys()):
        print("damage %s (%s)" % (cls, by_class[cls]["type_4bit"]),
              flush=True)
        s = damage_one(args, rows, by_class, cls, args.workdir)
        if s is None:
            print("skip %s" % cls)
            continue
        e = by_class[cls]
        d_ppl = s.get("ppl_model", 0.0) - s.get("ppl_ref", 0.0)
        out["classes"][cls] = {
            "tensors": len(e["tensors"]),
            "elements": e["elements"],
            "bytes_4bit": e["bytes_4bit"],
            "bytes_q8": e["bytes_q8"],
            "type_4bit": e["type_4bit"],
            "kl_mean": s.get("kl_mean", 0.0),
            "kl_p999": s.get("kl_p999", 0.0),
            "top1_agree": s.get("top1_agree", 0.0),
            "d_ppl": d_ppl,
        }
    ranked = sorted(out["classes"].items(),
                    key=lambda kv: kv[1]["kl_mean"], reverse=True)[:3]
    print("top3 %s" % ([k for k, _ in ranked],))
    # Layer bands for the top three layered classes.
    # Model has 25 blocks; bands are layers 0-1, 2-22, 23-24.
    for cls, _ in ranked:
        names = by_class[cls]["tensors"]
        layered = [n for n in names if layer_of(n) >= 0]
        if not layered:
            print("no bands for %s (no layers)" % cls)
            continue
        groups = {
            "layers_0-1": [n for n in layered if layer_of(n) in (0, 1)],
            "layers_2-22": [n for n in layered if 2 <= layer_of(n) <= 22],
            "layers_23-24": [n for n in layered if layer_of(n) in (23, 24)],
        }
        for band, wanted in groups.items():
            if not wanted:
                continue
            print("band %s %s" % (cls, band), flush=True)
            s = band_damage_one(args, by_class, cls, band, wanted,
                                args.workdir)
            if s is None:
                continue
            el = 0
            b4 = 0
            name_to_row = {r["name"]: r for r in quant}
            for n in wanted:
                r = name_to_row[n]
                el += elements_of(r)
                b4 += r["dst_bytes"]
            try:
                bq = q8_bytes(el)
            except ValueError:
                bq = 0
            d_ppl = s.get("ppl_model", 0.0) - s.get("ppl_ref", 0.0)
            out["bands"]["%s:%s" % (cls, band)] = {
                "parent": cls,
                "band": band,
                "tensors": len(wanted),
                "tensor_names": sorted(wanted),
                "elements": el,
                "bytes_4bit": b4,
                "bytes_q8": bq,
                "type_4bit": by_class[cls]["type_4bit"],
                "kl_mean": s.get("kl_mean", 0.0),
                "kl_p999": s.get("kl_p999", 0.0),
                "top1_agree": s.get("top1_agree", 0.0),
                "d_ppl": d_ppl,
            }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    return 0


def band_damage_one(args, by_class, cls, band_name, wanted_names, workdir):
    info = by_class[cls]
    t4 = info["type_4bit"]
    tag = "%s_%s" % (cls, band_name)
    tag = tag.replace("/", "_")
    prot = os.path.join(workdir, "protect_%s.txt" % tag)
    lines = []
    for n in sorted(wanted_names):
        lines.append(("=" + n, t4, "band " + tag))
    for other in sorted(by_class.keys()):
        if other == cls:
            # Keep the rest of this class in source type; band tensors win
            # because exact rules come first.
            lines.append((rule_for_class(other), "BF16", "keep rest " + other))
        else:
            lines.append((rule_for_class(other), "BF16", "keep " + other))
    write_protect(prot, lines)
    cmd = [args.sq_base, "--dry-run", "--tensor-type-trace",
           "--protect", prot,
           args.real, "/tmp/x.gguf", "STRIX_LEAN", "12"]
    p = run(cmd)
    if p.returncode != 0:
        print("band dry-run failed for %s" % tag)
        return None
    changed = []
    for row in parse_trace_output(p.stdout + p.stderr):
        if row["dst"] != row["src"]:
            changed.append(row["name"])
    if set(changed) != set(wanted_names):
        print("band verify failed for %s: changed %d want %d" % (
            tag, len(changed), len(wanted_names)))
        return None
    variant = os.path.join(workdir, "variant_%s.gguf" % tag)
    score = os.path.join(workdir, "score_%s.json" % tag)
    if not os.path.exists(score):
        cmd = [args.sq_base, "--protect", prot,
               args.real, variant, "STRIX_LEAN", "12"]
        p = run(cmd)
        if p.returncode != 0:
            print("band quant failed for %s" % tag)
            return None
        cmd = [args.qlab, "score", variant, args.calib_tape, score]
        p = run(cmd)
        try:
            if os.path.exists(variant):
                os.remove(variant)
        except OSError:
            pass
        if p.returncode != 0:
            print("band score failed for %s" % tag)
            return None
    return load_score(score)


Q2_T101 = "Q4_0_ROCMFP4_FAST"
Q2_T100 = "Q4_0_ROCMFP4"


def q2_progress(path, msg):
    if not path:
        return
    with open(path, "a") as f:
        f.write(msg + "\n")


def q2_group_rows(rows):
    # Per class over ALL rows: source bytes, elements, names; plus the
    # subset the recipe would quantize (dst != src).
    by = {}
    for r in rows:
        cls = class_of(r["name"])
        e = by.setdefault(cls, {"names": [], "src_bytes": 0, "elements": 0,
                                "quant": [], "srcs": set(), "dsts": set()})
        e["names"].append(r["name"])
        e["src_bytes"] += r["src_bytes"]
        e["elements"] += elements_of(r)
        e["srcs"].add(r["src"])
        e["dsts"].add(r["dst"])
        if r["dst"] != r["src"]:
            e["quant"].append(r["name"])
    for cls, e in by.items():
        e["names"] = sorted(e["names"])
        e["quant"] = sorted(e["quant"])
    return by


def q2_variant(args, by, targets, workdir, tag, progress):
    # targets: list of (cls, type). Everything else stays at source type.
    recipe = args.recipe
    prot = os.path.join(workdir, "protect_%s.txt" % tag)
    lines = []
    for cls, typ in targets:
        lines.append((rule_for_class(cls), typ, "q2 " + tag))
    target_names = set()
    for cls, _typ in targets:
        target_names.update(by[cls]["quant"])
    for other in sorted(by.keys()):
        if other in [c for c, _t in targets]:
            continue
        if not by[other]["quant"]:
            continue
        srcs = by[other]["srcs"]
        if len(srcs) != 1:
            print("mixed src for %s: %s" % (other, srcs))
            return None
        lines.append((rule_for_class(other), next(iter(srcs)),
                      "keep " + other))
    write_protect(prot, lines)
    cmd = [args.sq_base, "--dry-run", "--tensor-type-trace",
           "--protect", prot,
           args.real, "/tmp/x.gguf", recipe, "12"]
    p = run(cmd)
    if p.returncode != 0:
        print("dry-run failed for %s: %s" % (tag, p.stderr[-2000:]))
        return None
    changed = []
    class_bytes = 0
    name_to_row = {}
    for row in parse_trace_output(p.stdout + p.stderr):
        name_to_row[row["name"]] = row
        if row["dst"] != row["src"]:
            changed.append(row["name"])
            class_bytes += row["dst_bytes"]
    if set(changed) != target_names:
        print("verify failed for %s: changed %d want %d" % (
            tag, len(changed), len(target_names)))
        extra = sorted(set(changed) - target_names)[:5]
        missing = sorted(target_names - set(changed))[:5]
        print("  extra %s missing %s" % (extra, missing))
        return None
    variant = os.path.join(workdir, "variant_%s.gguf" % tag)
    score = os.path.join(workdir, "score_%s.json" % tag)
    if not os.path.exists(score):
        cmd = [args.sq_base, "--protect", prot,
               args.real, variant, recipe, "12"]
        p = run(cmd)
        if p.returncode != 0:
            print("quant failed for %s: %s" % (tag, p.stderr[-2000:]))
            return None
        try:
            variant_bytes = os.path.getsize(variant)
        except OSError:
            variant_bytes = 0
        cmd = [args.qlab, "score", variant, args.calib_tape, score]
        p = run(cmd)
        try:
            if os.path.exists(variant):
                os.remove(variant)
        except OSError:
            pass
        lock = variant + ".gq-lock"
        try:
            if os.path.exists(lock):
                os.remove(lock)
        except OSError:
            pass
        if p.returncode != 0:
            print("score failed for %s: %s" % (tag, p.stderr[-2000:]))
            return None
    else:
        variant_bytes = 0
    s = load_score(score)
    info = {"kl_mean": s.get("kl_mean", 0.0),
            "kl_p999": s.get("kl_p999", 0.0),
            "top1_agree": s.get("top1_agree", 0.0),
            "seconds": s.get("seconds", 0.0),
            "changed": len(changed),
            "class_bytes": class_bytes,
            "variant_bytes": variant_bytes}
    q2_progress(progress, "done %s kl=%.6g %s" % (tag, info["kl_mean"],
                                                 __import__("datetime").datetime.now(
                                                     __import__("datetime").timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")))
    print("done %s kl=%.6g" % (tag, info["kl_mean"]), flush=True)
    return info


def cmd_q2damage(args):
    os.makedirs(args.workdir, exist_ok=True)
    if args.progress and os.path.exists(args.progress):
        os.remove(args.progress)
    p = run([args.sq_base, "--dry-run", "--tensor-type-trace",
             args.real, "/tmp/x.gguf", args.recipe, "12"])
    if p.returncode != 0:
        print("trace failed", file=sys.stderr)
        return 2
    rows = parse_trace_output(p.stdout + p.stderr)
    by = q2_group_rows(rows)
    total = sum(e["src_bytes"] for e in by.values())
    selected = sorted(
        [c for c, e in by.items()
         if e["src_bytes"] >= args.threshold * total and e["quant"]],
        key=lambda c: -by[c]["src_bytes"])
    print("selected %s" % (selected,), flush=True)
    out = {"recipe": args.recipe, "calib_tape": args.calib_tape,
           "threshold": args.threshold, "classes": {},
           "excluded_below_threshold": sorted(
               [c for c in by if c not in selected])}
    for cls in selected:
        e = by[cls]
        entry = {"tensors": len(e["quant"]),
                 "elements": e["elements"],
                 "src_bytes": e["src_bytes"]}
        for typ, key in ((Q2_T101, "q101"), (Q2_T100, "q100")):
            tag = "%s_%s" % (cls.replace("/", "_"),
                             "101" if typ == Q2_T101 else "100")
            info = q2_variant(args, by, [(cls, typ)], args.workdir, tag,
                              args.progress)
            if info is None:
                q2_progress(args.progress, "FAIL %s" % tag)
                return 2
            entry[key] = info
        out["classes"][cls] = entry
    # token_embd extra types (everything else at source).
    if "token_embd" in out["classes"]:
        for typ, key in (("Q6_K", "q6k"), ("Q8_0", "q8")):
            tag = "token_embd_%s" % key
            info = q2_variant(args, by, [("token_embd", typ)],
                              args.workdir, tag, args.progress)
            if info is None:
                q2_progress(args.progress, "FAIL %s" % tag)
                return 2
            out["classes"]["token_embd"][key] = info
    ranked = sorted(out["classes"].items(),
                    key=lambda kv: kv[1]["q101"]["kl_mean"], reverse=True)
    worst3 = [k for k, _ in ranked[:3]]
    print("worst3 %s" % (worst3,), flush=True)
    together = q2_variant(args, by, [(c, Q2_T101) for c in worst3],
                           args.workdir, "add3_101", args.progress)
    if together is None:
        q2_progress(args.progress, "FAIL add3_101")
        return 2
    s = sum(out["classes"][c]["q101"]["kl_mean"] for c in worst3)
    m = together["kl_mean"]
    out["additivity"] = {"classes": worst3, "kl_sum": s,
                         "kl_together": m,
                         "ratio": (m / s) if s else 0.0}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    q2_progress(args.progress, "DONE")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("damage")
    d.add_argument("--real", required=True)
    d.add_argument("--calib-list", required=True)
    d.add_argument("--calib-tape", required=True)
    d.add_argument("--sq-base", required=True)
    d.add_argument("--qlab", required=True)
    d.add_argument("--workdir", required=True)
    d.add_argument("--out", required=True)
    q = sub.add_parser("q2damage")
    q.add_argument("--real", required=True)
    q.add_argument("--calib-tape", required=True)
    q.add_argument("--sq-base", required=True)
    q.add_argument("--qlab", required=True)
    q.add_argument("--workdir", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--progress", default="")
    q.add_argument("--recipe", default="STRIX_LEAN")
    q.add_argument("--threshold", type=float, default=0.005)
    r = sub.add_parser("recipe-summary")
    r.add_argument("--trace", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "damage":
        return cmd_damage(args)
    if args.cmd == "q2damage":
        return cmd_q2damage(args)
    if args.cmd == "recipe-summary":
        rows = []
        with open(args.trace) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.extend(parse_trace_output(line + "\n"))
        by = q2_group_rows(rows)
        total = sum(e["src_bytes"] for e in by.values())
        print("total_src_bytes %d" % total)
        for cls in sorted(by):
            e = by[cls]
            print("%s src=%s dst=%s names=%d quant=%d src_bytes=%d share=%.4f" % (
                cls, sorted(e["srcs"]), sorted(e["dsts"]), len(e["names"]),
                len(e["quant"]), e["src_bytes"],
                e["src_bytes"] / total if total else 0.0))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
