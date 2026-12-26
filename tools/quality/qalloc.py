#!/usr/bin/env python3
"""Greedy allocator over the Q2 damage ladder.

sens.json comes from qsens.py q2damage: per class, kl_mean at 101 and 100
(plus Q6_K/Q8_0 for token_embd) with the class bytes at each type.
Base file: every measured class at 101, everything else as the recipe left
it. Steps upgrade one class to a higher rung:

  101 -> 100 -> Q8_0            (plain classes)
  101 -> 100 -> Q6_K -> Q8_0    (token_embd)

Q8_0 damage is taken as 0. Candidates are whole (class -> rung) jumps from
base, compared by (damage removed) / (bytes added); taking a rung excludes
the other rungs of the same class.

What counts as damage is the objective:

  kl        mean divergence from the full-precision model (the default)
  ppl       log of the perplexity ratio
  top1      share of positions whose most likely token changed
  standard  the three together, each as a share of its own total at the base,
            so no one of them is bought at the cost of the other two

Every objective but kl is read from the score files of --scores-dir.
"""
import argparse
import json
import math
import os
import sys

OBJECTIVES = ("kl", "ppl", "top1", "standard")
PARTS = {"kl": ("kl",), "ppl": ("ppl",), "top1": ("top1",), "standard": ("kl", "ppl", "top1")}

Q101_TYPE = "Q4_0_ROCMFP4_FAST"
Q100_TYPE = "Q4_0_ROCMFP4"


def q8_bytes(elements):
    if elements % 32 != 0:
        raise ValueError("q8 elements not multiple of 32")
    return elements // 32 * 34


def load_json(path):
    with open(path) as f:
        return json.load(f)


def part_value(d, part):
    """One damage number of a score (a whole file or one of its documents)."""
    if part == "kl":
        return float(d["kl_mean"])
    if part == "top1":
        return 1.0 - float(d["top1_agree"])
    ratio = float(d["ppl_ratio"]) if "ppl_ratio" in d else float(d["ppl_model"]) / float(d["ppl_ref"])
    return math.log(ratio)


def load_scores(scores_dir, sens):
    """{class: {q101|q100|q6k|q8: score}} for every score file that exists."""
    out = {}
    for cls in sens.get("classes", {}):
        for key, name in (("q101", "101"), ("q100", "100"), ("q6k", "q6k"), ("q8", "q8")):
            path = os.path.join(scores_dir, "score_%s_%s.json" % (cls, name))
            if os.path.exists(path):
                out.setdefault(cls, {})[key] = load_json(path)
    return out


def objective_scale(scores, objective):
    """For each part of the objective, the factor that turns its numbers into shares of the base total."""
    parts = PARTS[objective]
    scale = {}
    for part in parts:
        total = sum(part_value(v["q101"], part) for v in scores.values() if "q101" in v)
        scale[part] = (1.0 / total / len(parts)) if (len(parts) > 1 and total > 0) else (0.0 if len(parts) > 1 else 1.0)
    return scale


def damage(d, scale):
    return sum(f * part_value(d, part) for part, f in scale.items())


def levels_for_class(cls, e, dmg=None):
    """(rung, type, gain_from_base, extra_from_base) from the 101 base. dmg gives the damage per rung
    under another objective; without it the divergence in sens.json is used."""
    val = (lambda key: float(dmg[key])) if dmg is not None else (lambda key: float(e[key]["kl_mean"]))
    base_kl = val("q101")
    base_b = int(e["q101"]["class_bytes"])
    out = []
    g100 = base_kl - val("q100")
    c100 = int(e["q100"]["class_bytes"]) - base_b
    out.append(("100", Q100_TYPE, g100, c100))
    if cls == "token_embd":
        if "q6k" not in e or "q8" not in e:
            raise ValueError("token_embd needs q6k and q8 in sens.json")
        g6 = base_kl - val("q6k")
        c6 = int(e["q6k"]["class_bytes"]) - base_b
        out.append(("Q6_K", "Q6_K", g6, c6))
        g8 = base_kl
        c8 = int(e["q8"]["class_bytes"]) - base_b
        out.append(("Q8_0", "Q8_0", g8, c8))
    else:
        try:
            b8 = q8_bytes(int(e["elements"]))
        except ValueError:
            return out
        out.append(("Q8_0", "Q8_0", base_kl, b8 - base_b))
    return out


SCORE_NAME = {"101": "101", "100": "100", "Q6_K": "q6k", "Q8_0": "q8"}


def per_document(scores_dir, cls, rung, scale=None):
    """{document: (positions, damage)} of one measured variant, or None when it was not measured."""
    path = os.path.join(scores_dir, "score_%s_%s.json" % (cls, SCORE_NAME[rung]))
    if not os.path.exists(path):
        return None
    scale = scale or {"kl": 1.0}
    return {d["doc"]: (int(d["positions"]), damage(d, scale))
            for d in load_json(path).get("per_document", [])}


def step_z(base_docs, from_docs, to_docs):
    """How sure a step is: mean per-document damage removed going from one rung to the next,
    over its standard error across documents. A rung that was not measured (Q8_0 of an
    ordinary class, taken as zero damage) counts as zero in every document.
    Returns (gain, se, z); z is None when it cannot be computed."""
    if base_docs is None:
        return None, None, None
    names = sorted(base_docs)
    if from_docs is not None and sorted(from_docs) != names:
        return None, None, None
    if to_docs is not None and sorted(to_docs) != names:
        return None, None, None
    d, w = [], []
    for n in names:
        a = from_docs[n][1] if from_docs is not None else 0.0
        b = to_docs[n][1] if to_docs is not None else 0.0
        d.append(a - b)
        w.append(base_docs[n][0])
    tot = float(sum(w))
    if len(d) < 3 or tot <= 0:
        return None, None, None
    mean = sum(x * y for x, y in zip(d, w)) / tot
    var = sum(y * (x - mean) ** 2 for x, y in zip(d, w)) / tot
    se = (var * len(d) / (len(d) - 1)) ** 0.5 / len(d) ** 0.5
    return mean, se, (mean / se if se > 0 else float("inf") if mean > 0 else 0.0)


def candidates_from_sens(sens, scores_dir=None, objective="kl"):
    cands = []
    scale, scores = None, {}
    if objective != "kl":
        if not scores_dir:
            raise ValueError("objective %s needs --scores-dir" % objective)
        scores = load_scores(scores_dir, sens)
        scale = objective_scale(scores, objective)
    for cls, e in sens.get("classes", {}).items():
        dmg = None
        if scale is not None:
            have = scores.get(cls, {})
            need = ["q101", "q100"] + (["q6k"] if cls == "token_embd" else [])
            if any(k not in have for k in need):
                raise ValueError("objective %s: no score file for %s at %s" % (
                    objective, cls, ", ".join(k for k in need if k not in have)))
            dmg = {k: damage(v, scale) for k, v in have.items()}
        base_docs = per_document(scores_dir, cls, "101", scale) if scores_dir else None
        for rung, typ, gain, extra in levels_for_class(cls, e, dmg):
            docs = None
            if scores_dir and not (rung == "Q8_0" and cls != "token_embd"):
                docs = per_document(scores_dir, cls, rung, scale)
            cands.append({"id": "%s:%s" % (cls, rung), "cls": cls,
                          "base": dmg["q101"] if dmg is not None else float(e["q101"]["kl_mean"]),
                          "rung": rung, "type": typ, "gain": gain,
                          "extra": extra, "tensors": e.get("tensors", 0),
                          "docs": docs, "base_docs": base_docs,
                          "zero": rung == "Q8_0" and cls != "token_embd"})
    return cands


def ratio_of(c):
    if c["extra"] <= 0:
        return float("inf") if c["gain"] > 0 else -1.0
    return c["gain"] / c["extra"]


RUNG_ORDER = {"100": 0, "Q6_K": 1, "Q8_0": 2}


def greedy(cands, budget, min_z=None):
    """Upgrade-aware greedy: each pass takes the affordable move (a new rung
    or a higher rung for an already-taken class) with the best marginal
    (damage removed) / (bytes added). Steps are recorded in take order.
    With min_z, a move is taken only when its gain is at least min_z standard
    errors across the calibration documents: a small gain the measurement
    cannot tell from noise is not bought (a higher rung of the same class stays
    reachable in one move)."""
    by_cls = {}
    for c in cands:
        by_cls.setdefault(c["cls"], []).append(c)
    current = {}
    steps = []
    skipped = {}
    used = 0.0
    greedy.skipped = skipped
    while True:
        moves = []
        for cls, opts in by_cls.items():
            cur = current.get(cls)
            cur_idx = RUNG_ORDER.get(cur["rung"], -1) if cur else -1
            cur_gain = cur["gain"] if cur else 0.0
            cur_extra = cur["extra"] if cur else 0.0
            for c in opts:
                if RUNG_ORDER.get(c["rung"], -1) <= cur_idx:
                    continue
                add_g = c["gain"] - cur_gain
                add_e = c["extra"] - cur_extra
                if add_g <= 0:
                    continue
                if min_z is not None and c.get("base_docs") is not None:
                    frm = (cur.get("docs") if not cur.get("zero") else None) if cur else c["base_docs"]
                    to = None if c.get("zero") else c.get("docs")
                    if cur is not None and cur.get("zero"):
                        continue
                    if (to is None and not c.get("zero")) or (cur is not None and frm is None):
                        continue
                    _g, _se, z = step_z(c["base_docs"], frm, to)
                    if z is None or z < min_z:
                        skipped[c["id"] + (" from " + cur["rung"] if cur else "")] = z
                        continue
                if add_e <= 0:
                    moves.append((True, float("inf"), c, add_g, add_e))
                elif used + add_e <= budget + 1e-9:
                    moves.append((False, add_g / add_e, c, add_g, add_e))
        if not moves:
            break
        moves.sort(key=lambda m: (0 if m[0] else 1, -m[1], m[2]["id"]))
        _free, _ratio, c, add_g, add_e = moves[0]
        current[c["cls"]] = c
        steps.append({"id": c["id"], "cls": c["cls"], "rung": c["rung"],
                      "type": c["type"], "gain": add_g, "extra": add_e,
                      "tensors": c["tensors"]})
        used += add_e
    return steps, used, current


EXACT_LIMIT = 2000000


def admissible_rungs(opts, min_z):
    """The rungs of one class the exact search may choose. Without the noise rule, all with a gain.
    With it, a rung stays only when the step to it (from the base, or from a lower rung that stayed)
    is at least min_z standard errors across the calibration documents."""
    opts = sorted(opts, key=lambda c: RUNG_ORDER.get(c["rung"], -1))
    if min_z is None or not opts or opts[0].get("base_docs") is None:
        return [c for c in opts if c["gain"] > 0]
    kept = []
    for c in opts:
        to = None if c.get("zero") else c.get("docs")
        if to is None and not c.get("zero"):
            continue
        froms = [c["base_docs"]] + [k["docs"] for k in kept if not k.get("zero") and k.get("docs") is not None]
        if any((step_z(c["base_docs"], frm, to)[2] or 0) >= min_z for frm in froms) and c["gain"] > 0:
            kept.append(c)
    return kept


def exact(cands, budget, min_z=None):
    """The best combination under the additive model: one rung (or the base) per class, most damage
    removed within the byte budget. Returns None when there are more than EXACT_LIMIT combinations."""
    by_cls = {}
    for c in cands:
        by_cls.setdefault(c["cls"], []).append(c)
    names = sorted(by_cls)
    choices = [[None] + admissible_rungs(by_cls[n], min_z) for n in names]
    count = 1
    for ch in choices:
        count *= len(ch)
        if count > EXACT_LIMIT:
            return None
    # Depth-first over the classes; a branch stops when it cannot fit or cannot beat the best found.
    rest = [0.0] * (len(names) + 1)
    for i in range(len(names) - 1, -1, -1):
        rest[i] = rest[i + 1] + max([0.0] + [c["gain"] for c in choices[i][1:]])
    best = {"gain": -1.0, "cost": 0.0, "pick": []}

    def walk(i, gain, cost, pick):
        if cost > budget + 1e-9 or gain + rest[i] < best["gain"] - 1e-15:
            return
        if i == len(names):
            if gain > best["gain"] + 1e-15 or (abs(gain - best["gain"]) <= 1e-15 and cost < best["cost"]):
                best.update(gain=gain, cost=cost, pick=list(pick))
            return
        for c in sorted(choices[i], key=lambda c: -(c["gain"] if c else 0.0)):
            if c is None:
                walk(i + 1, gain, cost, pick)
            else:
                pick.append(c)
                walk(i + 1, gain + c["gain"], cost + c["extra"], pick)
                pick.pop()

    walk(0, 0.0, 0.0, [])
    steps = [{"id": c["id"], "cls": c["cls"], "rung": c["rung"], "type": c["type"], "gain": c["gain"],
              "extra": c["extra"], "tensors": c["tensors"]} for c in sorted(best["pick"], key=lambda c: (-ratio_of(c), c["id"]))]
    return steps, best["cost"], {c["cls"]: c for c in best["pick"]}


def rule_lines_for(taken, sens):
    final = {}
    for c in taken:
        final[c["cls"]] = c["type"]
    lines = []
    for cls in sorted(sens.get("classes", {})):
        typ = final.get(cls, Q101_TYPE)
        if cls in ("token_embd", "output"):
            rule = "=" + cls + ".weight"
        else:
            rule = cls + ".weight$"
        lines.append((rule, typ, "qalloc %s -> %s" % (cls, typ)))
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sens", required=True)
    ap.add_argument("--budget-bytes", type=float, default=None)
    ap.add_argument("--target-bytes", type=float, default=None)
    ap.add_argument("--base-bytes", type=float, default=None)
    ap.add_argument("--out-rules", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--scores-dir", default=None,
                    help="folder of score_<class>_<101|100|q6k|q8>.json with per-document results")
    ap.add_argument("--min-z", type=float, default=None,
                    help="noise rule: allow a step only when its gain is this many standard errors across the "
                         "calibration documents (needs --scores-dir; off by default)")
    ap.add_argument("--solver", default="exact", choices=("exact", "greedy"),
                    help="exact (default) tries every combination of one type per class and falls back to greedy above "
                         "%d combinations; greedy takes the best step per byte each time" % EXACT_LIMIT)
    ap.add_argument("--objective", default="kl", choices=OBJECTIVES,
                    help="what counts as damage: kl, ppl, top1, or standard (all three as shares)")
    args = ap.parse_args(argv)
    sens = load_json(args.sens)
    budget = args.budget_bytes
    if budget is None and args.target_bytes is not None:
        if args.base_bytes is None:
            print("need --base-bytes with --target-bytes", file=sys.stderr)
            return 2
        budget = args.target_bytes - args.base_bytes
    if budget is None:
        print("need --budget-bytes or --target-bytes", file=sys.stderr)
        return 2
    if budget < 0:
        print("target below base bytes", file=sys.stderr)
        return 2
    min_z = args.min_z if (args.min_z is not None and args.min_z > 0 and args.scores_dir) else None
    try:
        cands = candidates_from_sens(sens, args.scores_dir, args.objective)
    except ValueError as err:
        print(str(err), file=sys.stderr)
        return 2
    solver = args.solver
    found = exact(cands, budget, min_z) if solver == "exact" else None
    if found is None:
        solver = "greedy"
        found = greedy(cands, budget, min_z)
    steps, used, _current = found
    total_kl = sum(float(e["q101"]["kl_mean"])
                   for e in sens.get("classes", {}).values())
    # The total at the base in the objective's own unit (for `standard` the shares add up to 1).
    total = sum({c["cls"]: c["base"] for c in cands}.values())
    gained = sum(s["gain"] for s in steps)
    predicted = max(0.0, total - gained)
    lines = rule_lines_for(steps, sens)
    with open(args.out_rules, "w") as f:
        for rule, typ, why in lines:
            f.write("%s %s  # %s\n" % (rule, typ, why))
    out = {"budget": budget, "base_bytes": args.base_bytes,
           "target_bytes": args.target_bytes,
           "used_extra": used,
           "predicted_bytes": ((args.base_bytes or 0.0) + used),
           "objective": args.objective, "solver": solver,
           "total_101_kl": total_kl, "predicted_kl": predicted if args.objective == "kl" else None,
           "total_101_damage": total, "predicted_damage": predicted,
           "min_z": min_z,
           "not_bought": {} if solver == "exact" else
           {k: (None if v is None else round(v, 2)) for k, v in sorted(getattr(greedy, "skipped", {}).items())},
           "picks": [{"id": s["id"], "gain": s["gain"], "extra": s["extra"],
                      "reason": "%s/byte %.6g" % (args.objective, ratio_of(s))}
                     for s in steps]}
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print("picks %d used %.0f predicted %.6g" % (len(steps), used, predicted))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
