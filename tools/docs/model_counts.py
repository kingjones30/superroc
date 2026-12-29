#!/usr/bin/env python3
"""Count the models of this project four ways and say what each count means.

The four counts:

a  Published models: every public repository of the model account, taken from
   the Hugging Face models API.
b  ROCmFP4 builds: the published models whose repository name contains
   "ROCmFP4" in any case.
c  Lemonade list: the models in docs/lemonade/catalog.json and the distinct
   Hugging Face repositories those models take their files from.
d  Measured on Super Roc: the distinct repositories linked in a table row of
   README.md, between "## Models" and the next "## " heading, whose Prompt or
   Generation cell holds a number.

It also prints how many repositories of d are in b, and the names in d that
are not in a. Those are dead links and there must be none.

Usage:

    python3 tools/docs/model_counts.py              print the counts
    python3 tools/docs/model_counts.py --write      write docs/MODEL-COUNTS.md
    python3 tools/docs/model_counts.py --check      check the written files
    python3 tools/docs/model_counts.py --json FILE  use a saved API answer

--check needs no network. It recomputes c and d from the repository and
fails with exit code 1 when docs/MODEL-COUNTS.md or the README line
disagrees with them. Only the Python 3 standard library is used.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import sys
import urllib.request
from typing import Dict, List, Optional, Sequence, Set, Tuple

API_URL = (
    "https://huggingface.co/api/models?author=kingjones777&limit=1000&full=true"
)

# The repository owner whose public repositories are counted.
OWNER = "kingjones777"

# A repository link in a Markdown table cell.
REPO_RE = re.compile(
    r"https://huggingface\.co/" + OWNER + r"/([A-Za-z0-9][A-Za-z0-9._-]*)"
)

# A table separator row such as |---|---:|:--:|.
SEPARATOR_RE = re.compile(r"^:?-+:?$")

# The bold label at the start of a count row.
LABEL_RE = re.compile(r"^\*\*(.+?)\*\*")

# The labels of the count table, in the order they are written.
COUNT_LABELS = ("a", "b", "c models", "c repositories", "d")

# The labels of the count table, mapped to the key used in code.
COUNT_KEYS = {
    "a": "a",
    "b": "b",
    "c models": "c_models",
    "c repositories": "c_repositories",
    "d": "d",
}


# ---------------------------------------------------------------- repository


def default_root() -> str:
    """The repository root, taken from the place of this file."""
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(here, os.pardir, os.pardir))


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


def write_text(path: str, text: str) -> None:
    directory = os.path.dirname(path)
    if directory and not os.path.isdir(directory):
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def bare_name(full_id: str) -> str:
    """The repository name without the owner prefix."""
    return full_id.split("/", 1)[1] if "/" in full_id else full_id


# ------------------------------------------------------------------ catalog


def catalog_entries(catalog_path: str) -> Dict[str, object]:
    """The models of the Lemonade catalog, keyed by model name.

    The catalog is a map of model name to model entry. A file that puts the
    models under a "models" key is read the same way.
    """
    with open(catalog_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    raw: object = data
    if isinstance(data, dict) and "models" in data:
        raw = data["models"]

    entries: Dict[str, object] = {}
    if isinstance(raw, dict):
        for name, entry in raw.items():
            entries[str(name)] = entry
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                name = str(item.get("name", ""))
                entries[name] = item
    else:
        raise SystemExit("cannot read the Lemonade catalog at " + catalog_path)
    return entries


def entry_repositories(entry: object) -> Set[str]:
    """The Hugging Face repositories one catalog entry takes its files from."""
    found: Set[str] = set()
    if not isinstance(entry, dict):
        return found

    checkpoints = entry.get("checkpoints")
    if isinstance(checkpoints, dict):
        values = checkpoints.values()
    elif isinstance(checkpoints, list):
        values = checkpoints
    else:
        values = ()
    for value in values:
        if isinstance(value, str) and value:
            found.add(value.split(":")[0])

    for key in ("repo", "mmproj", "draft"):
        value = entry.get(key)
        if isinstance(value, str) and value:
            found.add(value.split(":")[0])

    return found


def entry_main_repositories(entry: object) -> Set[str]:
    """The repository one catalog entry takes its main weights from."""
    if not isinstance(entry, dict):
        return set()
    checkpoints = entry.get("checkpoints")
    if isinstance(checkpoints, dict):
        value = checkpoints.get("main")
        if isinstance(value, str) and value:
            return {value.split(":")[0]}
        if len(checkpoints) == 1:
            only = list(checkpoints.values())[0]
            if isinstance(only, str) and only:
                return {only.split(":")[0]}
    repo = entry.get("repo")
    if isinstance(repo, str) and repo:
        return {repo.split(":")[0]}
    return set()


def lemonade_counts(catalog_path: str) -> Tuple[int, int, int]:
    """The catalog model count, its distinct repositories and its main ones."""
    entries = catalog_entries(catalog_path)
    repositories: Set[str] = set()
    main: Set[str] = set()
    for entry in entries.values():
        repositories |= entry_repositories(entry)
        main |= entry_main_repositories(entry)
    return len(entries), len(repositories), len(main)


# ------------------------------------------------------------------- readme


def split_row(line: str) -> List[str]:
    """The cells of one Markdown table row."""
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def is_separator(line: str) -> bool:
    """True for a Markdown table separator row such as |---|---|."""
    if not line.strip().startswith("|"):
        return False
    cells = split_row(line)
    if not cells:
        return False
    return all(SEPARATOR_RE.match(cell) for cell in cells)


def models_section_lines(readme: str) -> List[str]:
    """The lines between the heading "## Models" and the next "## " heading."""
    lines = readme.split("\n")
    start = None
    for index, line in enumerate(lines):
        if line.strip() == "## Models":
            start = index + 1
            break
    if start is None:
        raise SystemExit("README.md has no heading '## Models'")

    end = len(lines)
    for index in range(start, len(lines)):
        if lines[index].startswith("## "):
            end = index
            break
    return lines[start:end]


def measured_repositories(readme: str) -> List[str]:
    """The repositories of the measured Models table rows, sorted.

    A row counts when the table it belongs to has a Prompt or a Generation
    column and that cell of the row holds a number.
    """
    section = models_section_lines(readme)
    header: Optional[List[str]] = None
    repositories: Set[str] = set()

    for index, line in enumerate(section):
        if not line.strip().startswith("|"):
            # A line that is not a table row ends the current table.
            header = None
            continue

        if is_separator(line):
            continue

        if index + 1 < len(section) and is_separator(section[index + 1]):
            header = split_row(line)
            continue

        if header is None:
            continue

        cells = split_row(line)
        speed_columns = [
            position
            for position, name in enumerate(header)
            if "prompt" in name.lower() or "generation" in name.lower()
        ]
        measured = any(
            position < len(cells) and re.search(r"\d", cells[position])
            for position in speed_columns
        )
        if not measured:
            continue

        for name in REPO_RE.findall(line):
            repositories.add(name)

    return sorted(repositories)


def readme_sentence(a: object, b: object, d: object) -> str:
    """The one sentence that goes under the heading "## Models"."""
    return (
        "There are {a} public model repositories, {b} of them ROCmFP4 builds; {d} have a "
        "measured speed on Super Roc in the table below ([what each number counts]"
        "(docs/MODEL-COUNTS.md)).".format(a=a, b=b, d=d)
    )


def readme_count_paragraph(readme: str) -> Optional[str]:
    """The paragraph under the heading "## Models" that holds the counts."""
    lines = readme.split("\n")
    index = None
    for position, line in enumerate(lines):
        if line.strip() == "## Models":
            index = position + 1
            break
    if index is None:
        return None

    paragraph: List[str] = []
    for line in lines[index:]:
        if not line.strip():
            if paragraph:
                break
            continue
        paragraph.append(line.strip())
    text = " ".join(paragraph)
    return text if "MODEL-COUNTS.md" in text else None


# ---------------------------------------------------------------- published


def model_ids_from_payload(payload: object) -> List[str]:
    """The repository ids of an API answer."""
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict) and isinstance(payload.get("models"), list):
        items = payload["models"]
    else:
        raise SystemExit("the API answer is not a list of models")

    names: List[str] = []
    for item in items:
        if isinstance(item, dict):
            name = item.get("id") or item.get("modelId")
            if isinstance(name, str) and name:
                names.append(name)
        elif isinstance(item, str):
            names.append(item)
    return names


def fetch_published(url: str = API_URL) -> List[str]:
    """Ask the Hugging Face API for the public repositories of the account."""
    request = urllib.request.Request(url, headers={"User-Agent": "model-counts/1"})
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return model_ids_from_payload(payload)


def published_names(json_path: Optional[str]) -> List[str]:
    """The repository ids, from the network or from a saved API answer."""
    if json_path:
        with open(json_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return model_ids_from_payload(payload)
    return fetch_published()


def rocmfp4_names(names: Sequence[str]) -> List[str]:
    """The repository ids that contain ROCmFP4 in any case."""
    return [name for name in names if "rocmfp4" in name.lower()]


# -------------------------------------------------------------------- file


def render_doc(
    a: int,
    b: int,
    c_models: int,
    c_repositories: int,
    c_main_repositories: int,
    d_repositories: Sequence[str],
    d_in_b: int,
    dead_links: Sequence[str],
    day: str,
) -> str:
    """The text of docs/MODEL-COUNTS.md."""
    lines: List[str] = []
    lines.append("# Model counts")
    lines.append("")
    lines.append("Several numbers of models appear in our pages.")
    lines.append("They count different things, so they do not contradict each other.")
    lines.append("")
    lines.append("Date: " + day + " (UTC)")
    lines.append("")
    lines.append("| Count | What it means | Where it comes from |")
    lines.append("| ---: | --- | --- |")
    lines.append(
        "| {a} | **a** published models: every public repository of the "
        "model account. | the Hugging Face models API |".format(a=a)
    )
    lines.append(
        "| {b} | **b** ROCmFP4 builds: published repositories whose name "
        "contains ROCmFP4. | the same API answer |".format(b=b)
    )
    lines.append(
        "| {n} | **c models**: the models in the Lemonade list. | "
        "docs/lemonade/catalog.json |".format(n=c_models)
    )
    lines.append(
        "| {n} | **c repositories**: distinct repositories they take files "
        "from; {m} hold the main weights. | the same catalog |".format(
            n=c_repositories, m=c_main_repositories
        )
    )
    lines.append(
        "| {n} | **d** measured on Super Roc: distinct repositories in "
        "measured README table rows. | README.md, section Models |".format(
            n=len(d_repositories)
        )
    )
    lines.append("")
    lines.append(
        "The a and b counts come from the public API answer of the model "
        "account:"
    )
    lines.append("<" + API_URL + ">")
    lines.append("")
    lines.append(
        "The d count is the number of distinct repositories linked in a row "
        "of the Models table"
    )
    lines.append(
        "in README.md whose Prompt or Generation cell holds a number. "
        "{n} of the {d} are in b.".format(n=d_in_b, d=len(d_repositories))
    )
    if dead_links:
        lines.append(
            "These of them are not in a, so their links are dead: "
            + ", ".join(dead_links)
            + "."
        )
    else:
        lines.append(
            "Every one of them is also in a, so every link points at a "
            "published repository."
        )
    lines.append("")
    lines.append("## The repositories of d")
    lines.append("")
    for name in d_repositories:
        lines.append(
            "- <https://huggingface.co/{owner}/{name}>".format(
                owner=OWNER, name=name
            )
        )
    lines.append("")
    lines.append("## How to recompute")
    lines.append("")
    lines.append("    python3 tools/docs/model_counts.py --write")
    lines.append("    python3 tools/docs/model_counts.py --check")
    lines.append("")
    lines.append(
        "--write asks the API and writes this file. --check needs no network: "
        "it recomputes"
    )
    lines.append(
        "c and d from the repository and fails when this file or the README "
        "line disagrees."
    )
    lines.append("")
    return "\n".join(lines)


def doc_counts(doc_text: str) -> Dict[str, int]:
    """The counts of a written docs/MODEL-COUNTS.md, keyed by COUNT_KEYS."""
    counts: Dict[str, int] = {}
    for line in doc_text.split("\n"):
        if not line.strip().startswith("|"):
            continue
        cells = split_row(line)
        if len(cells) < 2 or not cells[0].isdigit():
            continue
        match = LABEL_RE.match(cells[1])
        if not match:
            continue
        key = COUNT_KEYS.get(match.group(1).strip())
        if key:
            counts[key] = int(cells[0])
    return counts


def doc_links(doc_text: str) -> List[str]:
    """The repository names listed as links in docs/MODEL-COUNTS.md."""
    return sorted(set(REPO_RE.findall(doc_text)))


def normalize(text: str) -> str:
    """The text with every run of whitespace reduced to one space."""
    return " ".join(text.split())


# ------------------------------------------------------------------ checks


def run_check(root: str) -> int:
    """Check the written files against the repository. Returns an exit code."""
    problems: List[str] = []

    catalog_path = os.path.join(root, "docs", "lemonade", "catalog.json")
    readme_path = os.path.join(root, "README.md")
    doc_path = os.path.join(root, "docs", "MODEL-COUNTS.md")

    for path in (catalog_path, readme_path, doc_path):
        if not os.path.isfile(path):
            print("missing " + path, file=sys.stderr)
            return 1

    c_models, c_repositories, _ = lemonade_counts(catalog_path)
    d_repositories = measured_repositories(read_text(readme_path))
    doc_text = read_text(doc_path)
    counts = doc_counts(doc_text)

    for key in COUNT_KEYS.values():
        if key not in counts:
            problems.append("docs/MODEL-COUNTS.md has no count for " + key)
    if "c_models" in counts and counts["c_models"] != c_models:
        problems.append(
            "docs/MODEL-COUNTS.md says {n} Lemonade list models, the catalog "
            "holds {m}".format(n=counts["c_models"], m=c_models)
        )
    if "c_repositories" in counts and counts["c_repositories"] != c_repositories:
        problems.append(
            "docs/MODEL-COUNTS.md says {n} Lemonade list repositories, the "
            "catalog holds {m}".format(n=counts["c_repositories"], m=c_repositories)
        )
    if "d" in counts and counts["d"] != len(d_repositories):
        problems.append(
            "docs/MODEL-COUNTS.md says {n} measured repositories, the README "
            "table holds {m}".format(n=counts["d"], m=len(d_repositories))
        )

    listed = doc_links(doc_text)
    if listed != list(d_repositories):
        missing = sorted(set(d_repositories) - set(listed))
        extra = sorted(set(listed) - set(d_repositories))
        if missing:
            problems.append("docs/MODEL-COUNTS.md does not list: " + ", ".join(missing))
        if extra:
            problems.append("docs/MODEL-COUNTS.md lists unknown: " + ", ".join(extra))

    paragraph = readme_count_paragraph(read_text(readme_path))
    if paragraph is None:
        problems.append("README.md has no count line under the heading '## Models'")
    elif "a" in counts and "b" in counts:
        expected = readme_sentence(counts["a"], counts["b"], len(d_repositories))
        if normalize(paragraph) != normalize(expected):
            problems.append(
                "the README line under '## Models' does not match the counts:\n"
                "  found:    " + normalize(paragraph) + "\n"
                "  expected: " + normalize(expected)
            )

    if problems:
        for problem in problems:
            print("FAIL: " + problem, file=sys.stderr)
        return 1

    print("model counts agree")
    print("  Lemonade list models:       {n}".format(n=c_models))
    print("  Lemonade list repositories: {n}".format(n=c_repositories))
    print("  measured repositories:      {n}".format(n=len(d_repositories)))
    return 0


# -------------------------------------------------------------------- main


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Count the models of this project four ways."
    )
    parser.add_argument(
        "--root",
        default=default_root(),
        help="the repository root (default: the repository of this file)",
    )
    parser.add_argument(
        "--json",
        dest="json_path",
        default=None,
        help="read a saved API answer from this file instead of the network",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="write docs/MODEL-COUNTS.md",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="check docs/MODEL-COUNTS.md and the README line, without the network",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    root = os.path.abspath(args.root)
    catalog_path = os.path.join(root, "docs", "lemonade", "catalog.json")
    readme_path = os.path.join(root, "README.md")
    doc_path = os.path.join(root, "docs", "MODEL-COUNTS.md")

    if args.check:
        return run_check(root)

    for path in (catalog_path, readme_path):
        if not os.path.isfile(path):
            print("missing " + path, file=sys.stderr)
            return 1

    try:
        published = published_names(args.json_path)
    except (OSError, ValueError, SystemExit) as error:
        print("cannot read the model list: " + str(error), file=sys.stderr)
        return 1

    builds = rocmfp4_names(published)
    c_models, c_repositories, c_main = lemonade_counts(catalog_path)
    d_repositories = measured_repositories(read_text(readme_path))

    a_names = {bare_name(name) for name in published}
    b_names = {bare_name(name) for name in builds}
    d_in_b = len([name for name in d_repositories if name in b_names])
    dead_links = [name for name in d_repositories if name not in a_names]

    print("a  published models: {n}".format(n=len(published)))
    print("   every public repository of the model account, from the API")
    print("b  ROCmFP4 builds: {n}".format(n=len(builds)))
    print("   published models whose repository name contains ROCmFP4, any case")
    print("c  Lemonade list models: {n}".format(n=c_models))
    print("   the models in docs/lemonade/catalog.json")
    print("c  Lemonade list repositories: {n}".format(n=c_repositories))
    print("   the distinct repositories those models take their files from")
    print("d  measured on Super Roc: {n}".format(n=len(d_repositories)))
    print("   distinct repositories in measured README table rows, section Models")
    print("   of d, in b: {n}".format(n=d_in_b))
    print(
        "   of d, not in a: {n}".format(n=len(dead_links))
        + ("" if not dead_links else " (" + ", ".join(dead_links) + ")")
    )

    if args.write:
        day = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
        write_text(
            doc_path,
            render_doc(
                len(published),
                len(builds),
                c_models,
                c_repositories,
                c_main,
                d_repositories,
                d_in_b,
                dead_links,
                day,
            ),
        )
        print("wrote " + doc_path)

    if dead_links:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
