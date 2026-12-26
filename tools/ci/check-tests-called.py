#!/usr/bin/env python3
"""Fail when a test function is written but nothing starts it.

A test that no one calls compiles, is counted by a reader and checks nothing.
The rule: every `Test...`/`test_...` function under tests/ is used in the file
that defines it, or in a test file that has no function of that name itself.
Comments, strings, `#if 0` blocks and forward declarations are not uses.

The same goes for the CMake files:
- a `*_test` file under tests/ that no CMakeLists.txt names,
- a `*_test` program that no add_test runs,
- a test without one of the labels cpu, gpu and hip: the release checks choose
  their tests by these. A program that only prints times has the label bench
  instead, so that it does not count as a passed test,
- a mode that a test reads from SUPERROC_TEST_* and that no test sets.
What is meant to stay outside stands in tests-allowed.txt with its reason. An
entry there that is no longer needed is an error too.

`--self-test` checks the rules on samples.
"""

from __future__ import annotations

import collections
import pathlib
import re
import sys

NAME = r"(?:Test|test_)\w*"
SIGNATURE = (
    r"^[ \t]*(?:static |inline |constexpr )*(?:void|bool|int) (%s)\s*"
    r"\((?:[^;{}()]|\([^()]*\)|\{\})*\)\s*(?:noexcept\s*)?" % NAME
)
DEFINITION = re.compile(SIGNATURE + r"\{", re.MULTILINE)
DECLARATION = re.compile(SIGNATURE + r";", re.MULTILINE)
# A string first, so that a `//` inside one does not start a comment.
TEXT = re.compile(
    r'R"(\w*)\(.*?\)\1"|"(?:\\.|[^"\\\n])*"|//[^\n]*|/\*.*?\*/', re.DOTALL
)
DISABLED = re.compile(
    r"^[ \t]*#[ \t]*if[ \t]+0\b.*?^[ \t]*#[ \t]*(?:endif|else|elif)\b",
    re.MULTILINE | re.DOTALL,
)
SOURCES = {".cpp", ".hip", ".cc", ".hpp"}


def uncalled(texts: dict[str, str]) -> list[tuple[str, str]]:
    """(file, function) for every test function that nothing uses."""
    defined, used = {}, {}
    for path, text in texts.items():
        text = DISABLED.sub("", TEXT.sub('""', text))
        defined[path] = collections.Counter(DEFINITION.findall(text))
        used[path] = (
            collections.Counter(re.findall(r"\b%s" % NAME, text))
            - collections.Counter(DECLARATION.findall(text))
            - defined[path]
        )
    # A name that several files define is private to each: another file's test of
    # the same name does not start this one.
    elsewhere = {
        name
        for path, names in used.items()
        for name in names
        if name not in defined[path]
    }
    return [
        (path, name)
        for path, names in defined.items()
        for name in names
        if name not in used[path] and name not in elsewhere
    ]


TOKEN = re.compile(
    r'\[(=*)\[.*?\]\1\]|#\[(=*)\[.*?\]\2\]|#[^\n]*|"((?:\\.|[^"\\])*)"|([()])|([^\s()"#]+)',
    re.DOTALL,
)
LABELS = {"cpu", "gpu", "hip", "bench"}


def commands(text: str) -> list[tuple[str, list[str]]]:
    """The commands of a CMake file: (name in lower case, arguments)."""
    out, name, args, depth = [], None, [], 0
    for match in TOKEN.finditer(text):
        quoted, paren, word = match[3], match[4], match[5]
        if paren == "(":
            depth += 1
        elif paren == ")":
            depth -= 1
            if not depth and name:
                out.append((name.lower(), args))
                name, args = None, []
        elif quoted is not None and depth:
            args.append(quoted)
        elif word:
            if depth:
                args.append(word)
            else:
                name = word
    return out


class CMake:
    """Just enough of CMake to know the tests: both sides of every `if` count."""

    def __init__(self) -> None:
        self.functions: dict[str, tuple[list[str], list]] = {}
        self.programs: dict[str, list[str]] = {}
        self.tests: dict[str, dict] = {}

    def run(self, body: list, scope: dict[str, str]) -> None:
        i = 0
        while i < len(body):
            name, raw = body[i]
            args = [a for word in raw for a in self.expand(word, scope).split(";") if a]
            if name in ("function", "macro", "foreach"):
                end, depth = i + 1, 1
                while depth:
                    depth += (body[end][0] == name) - (body[end][0] == "end" + name)
                    end += 1
                inner = body[i + 1 : end - 1]
                if name != "foreach":
                    self.functions[args[0].lower()] = (raw[1:], inner)
                else:
                    items = [a for a in args[1:] if a not in ("IN", "ITEMS", "LISTS")]
                    for item in items:
                        self.run(inner, scope | {args[0]: item})
                i = end
                continue
            if name == "set" and args:
                scope[args[0]] = ";".join(args[1:])
            elif name == "add_executable" and args:
                self.programs[args[0]] = args[1:]
            elif name == "add_test" and args[:1] == ["NAME"]:
                self.tests[args[1]] = {
                    "command": args[args.index("COMMAND") + 1 :],
                    "labels": set(),
                    "environment": [],
                }
            elif name == "set_tests_properties" and "PROPERTIES" in raw:
                self.properties(raw, scope)
            elif name in self.functions:
                names, inner = self.functions[name]
                # A quoted list stays one argument of the call.
                values = [self.expand(word, scope) for word in raw]
                given = dict(zip(names, values)) | {"ARGN": ";".join(values[len(names) :])}
                self.run(inner, scope | given)
            i += 1

    def properties(self, raw: list[str], scope: dict[str, str]) -> None:
        at = raw.index("PROPERTIES")
        names = [n for w in raw[:at] for n in self.expand(w, scope).split(";")]
        rest = [self.expand(word, scope) for word in raw[at + 1 :]]
        for key, value in zip(rest[::2], rest[1::2]):
            for test in (self.tests[n] for n in names if n in self.tests):
                if key == "LABELS":
                    test["labels"] = set(value.split(";"))
                elif key == "ENVIRONMENT":
                    test["environment"] = value.split(";")

    @staticmethod
    def expand(word: str, scope: dict[str, str]) -> str:
        for _ in range(4):
            word, n = re.subn(
                r"\$\{(\w+)\}", lambda m: scope.get(m[1], "@" + m[1] + "@"), word
            )
            if not n:
                break
        return word


def left_out(cmake: dict[str, str], sources: dict[str, str]) -> set[tuple[str, str]]:
    """(rule, name) for every test that the CMake files leave out."""
    build, found = CMake(), set()
    parsed = {path: commands(text) for path, text in cmake.items()}
    # Functions first: a file may call one that another file defines.
    for body in parsed.values():
        for i, (name, args) in enumerate(body):
            if name in ("function", "macro"):
                end = next(j for j in range(i, len(body)) if body[j][0] == "end" + name)
                build.functions[args[0].lower()] = (args[1:], body[i + 1 : end])
    for body in parsed.values():
        build.run(body, {})
    # set_tests_properties of another file or of a later line.
    for body in parsed.values():
        for name, args in body:
            if name == "set_tests_properties" and "PROPERTIES" in args:
                build.properties(args, {})
    every = "\n".join(re.sub(r"#[^\n]*", "", text) for text in cmake.values())
    for path in sources:
        file = pathlib.PurePath(path)
        if file.name.split(".")[0].endswith("_test") and file.name not in every:
            named = {w for args in build.programs.values() for w in args}
            named |= {w for t in build.tests.values() for w in t["command"]}
            if not any(w.endswith(file.name) for w in named):
                found.add(("file", path))
    started = {
        pathlib.PurePath(w[len("$<TARGET_FILE:") : -1] if w.startswith("$<") else w).name
        for test in build.tests.values()
        for w in test["command"]
    }
    for name, files in build.programs.items():
        if name.endswith("_test") and name not in started and files[:1] != ["ALIAS"]:
            found.add(("program", name))
    for name, test in build.tests.items():
        if not test["labels"] & LABELS:
            found.add(("label", name))
    given = {e.split("=", 1)[0] for t in build.tests.values() for e in t["environment"]}
    for path, text in sources.items():
        text = DISABLED.sub("", text)
        given |= set(re.findall(r'\bsetenv\(\s*"(SUPERROC_TEST_\w+)"', text))
    for text in sources.values():
        for name in re.findall(r'getenv\(\s*"(SUPERROC_TEST_\w+)"', text):
            if name not in given:
                found.add(("mode", name))
    return found


def not_allowed(found: set[tuple[str, str]], allowed: str) -> list[str]:
    """What is left after the list of exceptions, and what is wrong with that list."""
    listed, out = {}, []
    for line in allowed.splitlines():
        if line.strip() and not line.startswith("#"):
            rule, name, *reason = line.split(None, 2)
            listed[rule, name] = reason
            if not reason:
                out.append(f"tests-allowed.txt: {rule} {name} has no reason")
    text = {
        "file": "no CMakeLists.txt names this test file",
        "program": "this test program is built, but no add_test runs it",
        "label": "this test has none of the labels cpu, gpu, hip and bench, so no check runs it",
        "mode": "no test sets this mode, so the code behind it never runs",
    }
    out += [f"{name}: {text[rule]}" for rule, name in sorted(found - set(listed))]
    out += [
        f"tests-allowed.txt: {rule} {name} is no longer needed"
        for rule, name in sorted(set(listed) - found)
    ]
    return out


def self_test_cmake() -> list[str]:
    add = "add_executable(a_test a_test.cpp)\n"
    run = "add_test(NAME a_test COMMAND a_test)\n"
    label = 'set_tests_properties(a_test PROPERTIES LABELS "cpu;x")\n'
    plain = {"tests/a_test.cpp": ""}
    helper = (
        "function(add_x target source labels)\n  add_executable(${target} ${source})\n"
        "  add_test(NAME x.${target} COMMAND ${target})\n"
        '  set_tests_properties(x.${target} PROPERTIES LABELS "${labels}")\nendfunction()\n'
    )
    mode = {"tests/a_test.cpp": 'if (getenv("SUPERROC_TEST_M")) {}'}
    samples = [
        ("complete", add + run + label, plain, set()),
        ("no add_test", add, plain, {("program", "a_test")}),
        ("add_test in a comment", add + "# " + run, plain, {("program", "a_test")}),
        ("no label", add + run, plain, {("label", "a_test")}),
        ("file not named", add + run + label, plain | {"tests/b_test.cpp": ""}, {("file", "tests/b_test.cpp")}),
        ("file named in a comment", "# b_test.cpp\n" + add + run + label, plain | {"tests/b_test.cpp": ""}, {("file", "tests/b_test.cpp")}),
        ("file with two endings", add + run + label, plain | {"tests/b_test.hip.cpp": ""}, {("file", "tests/b_test.hip.cpp")}),
        ("through a function", helper + 'add_x(a_test a_test.cpp "gpu;hip")\n', plain, set()),
        ("through a function, no label", helper + 'add_x(a_test a_test.cpp "slow")\n', plain, {("label", "x.a_test")}),
        ("in a loop", "foreach(n IN ITEMS a b)\n" + add.replace("a_test", "${n}_test") + run.replace("a_test", "${n}_test") + label.replace("a_test", "${n}_test") + "endforeach()\n", plain | {"tests/b_test.cpp": ""}, set()),
        ("mode nobody sets", add + run + label, mode, {("mode", "SUPERROC_TEST_M")}),
        ("mode set by CMake", add + run + label + 'set_tests_properties(a_test PROPERTIES ENVIRONMENT "SUPERROC_TEST_M=1;B=2")\n', mode, set()),
        ("mode set by the test", add + run + label, {"tests/a_test.cpp": 'setenv("SUPERROC_TEST_M", "1", 1); getenv("SUPERROC_TEST_M");'}, set()),
    ]
    failed = [name for name, cmake, files, want in samples if left_out({"CMakeLists.txt": cmake}, files) != want]
    if len(not_allowed({("label", "a")}, "label a why\nlabel b why\nlabel c\n")) != 3:
        failed.append("list of exceptions")
    print(f"self-test, CMake: {len(samples) + 1 - len(failed)} of {len(samples) + 1} samples right")
    return failed


def self_test() -> int:
    body = "() {\n}\n"
    call = "int main() {\n  TestA();\n}\n"
    samples = [
        ("called", {"a.cpp": "void TestA" + body + call}, 0),
        ("not called", {"a.cpp": "void TestA" + body}, 1),
        ("called from another file", {"a.hpp": "void TestA" + body, "b.cpp": call}, 0),
        (
            "same name in two files, one called",
            {"a.cpp": "void TestA" + body + call, "b.cpp": "void TestA" + body},
            1,
        ),
        ("declared only", {"a.cpp": "void TestA();\nvoid TestA" + body}, 1),
        ("noexcept", {"a.cpp": "void TestA() noexcept {\n}\n"}, 1),
        ("indented", {"a.cpp": "  static void TestA() {\n  }\n"}, 1),
        ("default argument", {"a.cpp": "void TestA(Options o = {}) {\n}\n"}, 1),
        ("function argument", {"a.cpp": "void TestA(int (*f)(int)) {\n}\n"}, 1),
        ("named in a string", {"a.cpp": "void TestA" + body + 'auto s = "TestA";\n'}, 1),
        (
            "named in a comment",
            {"a.cpp": "void TestA" + body + 'auto s = "//"; // TestA\n'},
            1,
        ),
        (
            "called in #if 0",
            {"a.cpp": "void TestA" + body + "#if 0\n" + call + "#endif\n"},
            1,
        ),
        ("in a table", {"a.cpp": "void TestA" + body + "auto t = {&TestA};\n"}, 0),
    ]
    failed = [
        name for name, texts, found in samples if len(uncalled(texts)) != found
    ]
    print(f"self-test: {len(samples) - len(failed)} of {len(samples)} samples right")
    failed += self_test_cmake()
    for name in failed:
        print(f"self-test: {name}")
    return 1 if failed else 0


def main() -> int:
    if "--self-test" in sys.argv[1:]:
        return self_test()
    if self_test():
        return 1
    root = pathlib.Path(__file__).resolve().parents[2]
    texts = {
        str(path.relative_to(root)): path.read_text(errors="replace")
        for path in sorted((root / "tests").rglob("*"))
        if path.suffix in SOURCES
    }
    found = uncalled(texts)
    for path, name in found:
        print(f"{path}: {name} is never called")
    cmake = {
        str(path.relative_to(root)): path.read_text(errors="replace")
        for folder in ("src", "tests", "tools")
        for path in sorted((root / folder).rglob("CMakeLists.txt"))
    }
    cmake["CMakeLists.txt"] = (root / "CMakeLists.txt").read_text(errors="replace")
    for path in sorted((root / "tests").rglob("*_test.py")):
        texts[str(path.relative_to(root))] = path.read_text(errors="replace")
    allowed = (root / "tools/ci/tests-allowed.txt").read_text()
    wrong = not_allowed(left_out(cmake, texts), allowed)
    for line in wrong:
        print(line)
    if found or wrong:
        return 1
    print(
        f"{len(texts)} test files, every test function is called, every test"
        " runs in a check or stands in tests-allowed.txt"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
