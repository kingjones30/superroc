#!/usr/bin/env python3
"""Fail when a test keeps its largest error in a way that drops NaN.

`worst = std::max(worst, error)` returns `worst` when `error` is not a number,
and `if (error > worst) worst = error` does nothing: a kernel that writes only
NaN gets a largest error of zero and passes. The rule: under tests/ and in
src/**/*_test.cpp, the new value goes through OrInf() of
tests/testing/or_inf.hpp, which makes it infinite.
It holds where an error is kept: the accumulator is named like one, or the new
value is the size of a difference. The largest value of an input, a size or a
position is no error.

`--self-test` checks the rule on samples.
"""

from __future__ import annotations

import pathlib
import re
import sys

NAME = r"[A-Za-z_][\w.]*(?:->\w+)*(?:\[[^\]]*\])*"
# Comments and strings keep their length, so that places stay right.
TEXT = re.compile(
    r'R"(\w*)\(.*?\)\1"|"(?:\\.|[^"\\\n])*"|//[^\n]*|/\*.*?\*/', re.DOTALL
)
MAXIMUM = re.compile(
    r"(%s)\s*=\s*(?:std::|::)?(?:max|fmax|fmaxf)(?:<[\w: ]+>)?\(" % NAME
)
ERROR_NAME = re.compile(
    r"worst|err|diff|gap|(?:^|_|\.)rel(?:_|$)|_rel\b|ulp|(?:^|_)kl(?:_|$)|rmse|delta", re.I
)
# Names of the error names that count things: no number of these is a NaN.
COUNTED = re.compile(r"rank|rows|wave|index|position", re.I)
SOURCES = {".cpp", ".hip", ".cc", ".hpp"}


def closing(text: str, start: int) -> int:
    """The place of the parenthesis that closes the one at `start`."""
    depth = 0
    for i in range(start, len(text)):
        depth += (text[i] == "(") - (text[i] == ")")
        if not depth:
            return i
    return len(text)


def arguments(text: str) -> list[tuple[int, int]]:
    """Begin and end of each argument in the text between two parentheses."""
    parts, depth, begin = [], 0, 0
    for i, c in enumerate(text):
        depth += (c in "({[") - (c in ")}]")
        if c == "," and not depth:
            parts.append((begin, i))
            begin = i + 1
    return parts + [(begin, len(text))]


def is_error(name: str, value: str) -> bool:
    if COUNTED.search(name):
        return False
    if ERROR_NAME.search(name):
        return True
    for match in re.finditer(r"\bf?abs(?:f)?\(", value):
        inner = value[match.end() : closing(value, match.end() - 1)]
        if re.search(r"[\w)\]]\s*-\s*[\w(]", inner):
            return True
    return False


def blind(text: str) -> list[tuple[int, str, list[tuple[int, int]]]]:
    """(place, accumulator, [begin and end of the new value]) of every error that is kept without OrInf."""
    text = TEXT.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), text)
    out = []
    for match in MAXIMUM.finditer(text):
        begin = match.end()
        end = closing(text, begin - 1)
        spans = [(begin + a, begin + b) for a, b in arguments(text[begin:end])]
        words = [" ".join(text[a:b].split()) for a, b in spans]
        if match[1] not in words:
            continue
        new = [s for s, w in zip(spans, words) if w != match[1]]
        out.append((match.start(), match[1], new))
    for match in re.finditer(r"\bif\s*\(", text):
        end = closing(text, match.end() - 1)
        condition = re.fullmatch(r"\s*(.+?)\s*>\s*(%s)\s*" % NAME, text[match.end() : end], re.DOTALL)
        if not condition or "&&" in condition[0] or "||" in condition[0]:
            continue
        then = re.match(r"\s*\{?\s*(%s)\s*=\s*([^;]+);" % NAME, text[end + 1 : end + 401])
        if then and then[1] == condition[2]:
            at = match.end()
            out.append(
                (
                    match.start(),
                    then[1],
                    [
                        (at + condition.start(1), at + condition.end(1)),
                        (end + 1 + then.start(2), end + 1 + then.end(2)),
                    ],
                )
            )
    return [
        (place, name, spans)
        for place, name, spans in sorted(out)
        if any(
            "OrInf(" not in text[a:b] and is_error(name, text[a:b]) for a, b in spans
        )
    ]


def self_test() -> int:
    samples = [
        ("max", "worst = std::max(worst, std::abs(a - b));", 1),
        ("max, other order", "worst = std::max(std::abs(a - b), worst);", 1),
        ("max of a difference", "m = std::max(m, std::abs(a[i] - b[i]));", 1),
        ("if", "if (d > max_diff) max_diff = d;", 1),
        ("if in braces", "if (error > r.max_err) {\n  r.max_err = error;\n  at = i;\n}", 1),
        ("two lines", "max_rel = std::max(\n    max_rel, rel);", 1),
        ("OrInf", "worst = std::max(worst, OrInf(std::abs(a - b)));", 0),
        ("OrInf in if", "if (OrInf(d) > worst) worst = OrInf(d);", 0),
        ("OrInf only in the comparison", "if (OrInf(d) > worst) worst = d;", 1),
        ("largest input", "amax = std::max(amax, std::abs(x[i]));", 0),
        ("size", "bytes = std::max(bytes, offset + size);", 0),
        ("best score", "if (score > best) best = score;", 0),
        ("comment", "// worst = std::max(worst, error);", 0),
        ("two maxima", "double top = std::max(a, b);", 0),
        ("rank", "if (rank > worst_rank) worst_rank = rank;", 0),
    ]
    failed = [name for name, text, want in samples if len(blind(text)) != want]
    for name in failed:
        print(f"self-test: {name}")
    print(f"self-test: {len(samples) - len(failed)} of {len(samples)} samples right")
    return 1 if failed else 0


def main() -> int:
    if "--self-test" in sys.argv[1:]:
        return self_test()
    if self_test():
        return 1
    root = pathlib.Path(__file__).resolve().parents[2]
    files = found = 0
    paths = sorted(
        [*(root / "tests").rglob("*"), *(root / "src").rglob("*_test.cpp")]
    )
    for path in paths:
        if path.suffix not in SOURCES:
            continue
        files += 1
        text = path.read_text(errors="replace")
        for place, name, _ in blind(text):
            found += 1
            line = text.count("\n", 0, place) + 1
            print(f"{path.relative_to(root)}:{line}: {name} drops an error that is NaN")
    if found:
        print(f"{found} places: use OrInf() of tests/testing/or_inf.hpp")
        return 1
    print(f"{files} test files under tests/ and src, no largest error drops NaN")
    return 0


if __name__ == "__main__":
    sys.exit(main())
