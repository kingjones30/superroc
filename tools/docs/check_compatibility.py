#!/usr/bin/env python3
"""Check that docs/COMPATIBILITY.md covers every weight type and family.

Reads the engine sources (the only truth) and the doc tables:
a GgmlType of src/core/gguf_reader.hpp with no Table 1 row, a loader
architecture of src/core/model_family.hpp with no Table 2 row, or a
Lemonade shim family of tools/lemonade/llama-server with no covering
row fails with exit 1 and names what is missing. Standard library only.
"""

import re
import sys
from pathlib import Path

DOC = Path("docs/COMPATIBILITY.md")
READER = Path("src/core/gguf_reader.hpp")
FAMILIES = Path("src/core/model_family.hpp")
SHIM = Path("tools/lemonade/llama-server")


def enum_types(root: Path) -> list:
    """GgmlType member names without the leading k, in enum order."""
    text = (root / READER).read_text()
    body = text.split("enum class GgmlType", 1)[1].split("};", 1)[0]
    return re.findall(r"\bk([A-Za-z0-9_]+)\s*=", body)


def family_arches(root: Path) -> list:
    """(arch, prefix_match) rows of kModelFamilies, in table order."""
    text = (root / FAMILIES).read_text()
    return re.findall(
        r"\{ModelFamilyId::\w+,\s*\"([^\"]+)\",\s*(true|false)", text
    )


def shim_families(root: Path) -> list:
    """Architecture names in the Lemonade shim FAMILIES set."""
    text = (root / SHIM).read_text()
    body = text.split("FAMILIES = {", 1)[1].split("}", 1)[0]
    return re.findall(r"\"([^\"]+)\"", body)


def doc_types(text: str) -> set:
    """Type names from the first column of Table 1."""
    names = set()
    for line in text.splitlines():
        match = re.match(r"\| ([A-Za-z0-9_]+) \|", line)
        if match and match.group(1) != "Type":
            names.add(match.group(1))
    return names


def doc_arches(text: str) -> set:
    """Architecture names from the first column of Table 2."""
    names = set()
    for line in text.splitlines():
        match = re.match(r"\| `([^`]+)` \|", line)
        if match and match.group(1) != "Architecture":
            names.add(match.group(1))
    return names


def check(root: Path, doc_path: Path = DOC) -> list:
    """Missing doc rows for the sources under root. Empty means covered."""
    missing = []
    have_types = doc_types((root / doc_path).read_text())
    for name in enum_types(root):
        if name not in have_types:
            missing.append("weight type %s has no Table 1 row" % name)
    arches = family_arches(root)
    have_arches = doc_arches((root / doc_path).read_text())
    for arch, _prefix in arches:
        if arch not in have_arches:
            missing.append("architecture %s has no Table 2 row" % arch)
    prefixes = [arch for arch, prefix in arches if prefix == "true"]
    for name in shim_families(root):
        covered = name in have_arches or any(
            name.startswith(p) for p in prefixes
        )
        if not covered:
            missing.append("shim family %s has no covering Table 2 row" % name)
    return missing


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    missing = check(root)
    for line in missing:
        print("check_compatibility: missing " + line)
    if missing:
        return 1
    print("check_compatibility: docs/COMPATIBILITY.md covers all types")
    print("and architectures")
    return 0


if __name__ == "__main__":
    sys.exit(main())
