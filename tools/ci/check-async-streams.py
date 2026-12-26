#!/usr/bin/env python3
"""Fail when an asynchronous HIP copy or clear names no stream.

Without its last argument such a call runs on the default stream, which does
not wait for the non-blocking streams the engine uses, and they do not wait for
it: a clear can land on rows written after it. Pass the stream, or write
nullptr where the default stream is meant.
"""
import pathlib
import re
import subprocess
import sys

ARGUMENTS = {  # with the stream
    "hipMemcpyAsync": 5,
    "hipMemcpyHtoDAsync": 4,
    "hipMemcpyDtoHAsync": 4,
    "hipMemcpyDtoDAsync": 4,
    "hipMemcpy2DAsync": 8,
    "hipMemcpy3DAsync": 2,
    "hipMemsetAsync": 4,
    "hipMemsetD8Async": 4,
    "hipMemsetD16Async": 4,
    "hipMemsetD32Async": 4,
    "hipMemset2DAsync": 6,
    "hipMemset3DAsync": 4,
}
# These run everything on the default stream, so leaving it out is right.
DEFAULT_STREAM = ("src/models/ling3/", "src/models/deepseek_v4_flash/")
CALL = re.compile(r"\b(" + "|".join(ARGUMENTS) + r")\s*\(")
SKIP = re.compile(
    r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])+\'', re.S)


def blank(text):
    """Comments and strings as spaces, so offsets and lines stay."""
    return SKIP.sub(lambda m: re.sub(r"[^\n]", " ", m.group()), text)


def arguments(text, start):
    """How many arguments the call whose '(' ends at `start` has."""
    depth, count, some = 1, 1, False
    for at in range(start, len(text)):
        c = text[at]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                return count if some else 0
        elif c == "," and depth == 1:
            count += 1
        some = some or not c.isspace()
    return None


def problems(name, source):
    text = blank(source)
    for call in CALL.finditer(text):
        got = arguments(text, call.end())
        if got is not None and got < ARGUMENTS[call.group(1)]:
            line = text.count("\n", 0, call.start()) + 1
            yield f"{name}:{line}: {call.group(1)} names no stream"


def self_test():
    bad = 'f(hipMemset2DAsync(a[1, 2], g(b, c), 0, w, h)); // stream\n'
    good = 'f(hipMemset2DAsync(a, g(b, c), 0, w, h, stream));\n' \
           '// hipMemcpyAsync(a, b)\nputs("hipMemcpyAsync(a, b)");\n'
    assert len(list(problems("t", bad))) == 1, "a missing stream is not found"
    assert not list(problems("t", good)), "a correct call is reported"


def main():
    self_test()
    root = pathlib.Path(__file__).resolve().parents[2]
    files = subprocess.run(["git", "ls-files", "src"], cwd=root, check=True,
                           capture_output=True, text=True).stdout.split("\n")
    found, seen = [], 0
    for name in files:
        if name.startswith(DEFAULT_STREAM):
            continue
        if pathlib.Path(name).suffix in {".cpp", ".hpp", ".h", ".hip", ".inc"}:
            seen += 1
            found += problems(name, (root / name).read_text(errors="replace"))
    print("\n".join(found) if found
          else f"{seen} source files, every asynchronous copy names its stream")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
