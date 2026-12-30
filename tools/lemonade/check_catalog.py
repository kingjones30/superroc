#!/usr/bin/env python3
"""Check that Lemonade finds the files of every entry of our catalog.

Reads docs/lemonade/catalog.json and the file list of each Hugging Face page
and looks for the files the way Lemonade does (src/cpp/server/hf_variants.cpp
and registry_files.cpp there). Needs the network; downloads no model.
Run it after make_catalog.py and after files were added to a page: a second
GGUF of the same quantization changes the names Lemonade gives.
"""

import concurrent.futures
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
CATALOG = ROOT / "docs" / "lemonade" / "catalog.json"

_QUANT = re.compile(
    r"(?:^|[-._/])((?:UD[-_])?(?:Q\d+(?:_\d)?(?:_K)?(?:_(?:M|S|L|XL|XXL))?"
    r"|IQ\d+(?:_(?:M|S|L|XS|XXS|NL))?|F(?:16|32)|BF16|MXFP\d+(?:_MOE)?))"
    r"(?=[-._/]|$)", re.IGNORECASE)
_SHARD = re.compile(r"^(.+)[-._]\d{5}-of-(\d{5})\.gguf$", re.IGNORECASE)


class Wrong(Exception):
    pass


def _is_draft(path):
    name = path.rsplit("/", 1)[-1].lower()
    return (name.startswith(("mtp-", "dflash-")) or "-mtp-ud-" in name
            or name == "dflash.gguf")


def variants(names):
    """{Lemonade's name in lower case: files} of the GGUF files of a page."""
    models = sorted(n for n in names if n.lower().endswith(".gguf")
                    and "mmproj" not in n.lower() and not _is_draft(n))
    folders, series, quant_of, count = {}, {}, {}, {}
    for name in models:
        if "/" in name:
            folders.setdefault(name.split("/")[0], []).append(name)
            continue
        quant = _QUANT.search(name)
        if not quant:
            continue
        shard = _SHARD.match(name)
        key = shard.group(1) if shard else name
        if key not in series:
            quant_of[key] = quant.group(1).lower()
            count[quant_of[key]] = count.get(quant_of[key], 0) + 1
        series.setdefault(key, []).append(name)
    found = {}
    for folder, files in folders.items():
        quant = _QUANT.search(folder)
        found[(quant.group(1) if quant else folder).lower()] = files
    for key, files in series.items():
        quant = quant_of[key]
        found[quant if count[quant] == 1 else files[0][:-5].lower()] = files
    return found


def files_of(variant, names):
    """The files Lemonade downloads for REPO:variant, or Wrong."""
    if variant.lower().endswith((".gguf", ".bin")):
        if variant not in names:
            raise Wrong("no such file")
        files = [variant]
    else:
        known = variants(names)
        files = known.get(variant.lower())
        if files is None:
            files = [n for n in names if "mmproj" not in n.lower()
                     and n.lower().endswith(variant.lower() + ".gguf")]
            if len(files) != 1:
                raise Wrong("no files; the names there are: %s"
                            % (", ".join(sorted(known)) or "none"))
    shard = _SHARD.match(files[0])
    if shard and len(files) != int(shard.group(2)):
        raise Wrong("%d of %d parts" % (len(files), int(shard.group(2))))
    return files


def page_files(repo):
    request = urllib.request.Request(
        "https://huggingface.co/api/models/" + repo,
        headers={"User-Agent": "superroc-catalog-check"})
    with urllib.request.urlopen(request, timeout=30) as reply:
        return [f["rfilename"] for f in json.load(reply)["siblings"]]


def main():
    with open(CATALOG) as fh:
        catalog = json.load(fh)
    wanted = [(name, *checkpoint.split(":", 1))
              for name, entry in catalog.items()
              for checkpoint in entry["checkpoints"].values()]
    repos = sorted({repo for _, repo, _ in wanted})
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        pages = dict(zip(repos, pool.map(page_files, repos)))
    wrong = 0
    for name, repo, variant in wanted:
        try:
            files_of(variant, pages[repo])
        except Wrong as error:
            wrong += 1
            print("WRONG %s: %s:%s: %s" % (name, repo, variant, error))
    print("%d models, %d files or series, %d wrong"
          % (len(catalog), len(wanted), wrong))
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
