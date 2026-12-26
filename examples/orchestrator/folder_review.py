#!/usr/bin/env python3
"""A small agent: a lead looks at a folder and hands out one review per file; a last task writes the report.

  ./folder_review.py FOLDER ["what to look for"]

Needs only the Python standard library. It reads files and prints a report; it changes nothing. SUPERROC_URL,
SUPERROC_MODEL and SUPERROC_API_KEY change the server, the model and the key.

The parts that every agent of this kind has:
  1. the lead sees only names, sizes and first lines, and answers with JSON that can name nothing but these files;
  2. each worker sees its own file and nothing else, so no worker needs room for the whole folder;
  3. the report sees only what the workers found.
"""

import json
import os
import pathlib
import sys
import urllib.error
import urllib.request

URL = os.environ.get("SUPERROC_URL", "http://127.0.0.1:8080")
HEADERS = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("SUPERROC_API_KEY", "none")}
MOST_FILES = 12  # the server takes 16 tasks in one plan (--subagents-max-tasks), the report is one of them
MOST_BYTES = 60000  # of one file; the server takes 65,536 bytes of text in one task


def ask(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(URL + path, data=data, headers=HEADERS)) as reply:
            return json.load(reply)
    except urllib.error.HTTPError as error:
        sys.exit("%s: %s" % (path, json.load(error)["error"]["message"]))


def read_folder(folder):
    """{name: text} of the text files, without hidden ones."""
    files = {}
    for path in sorted(folder.rglob("*")):
        name = path.relative_to(folder)
        if path.is_file() and not any(part.startswith(".") for part in name.parts):
            raw = path.read_bytes()[:MOST_BYTES]
            if raw and b"\0" not in raw:
                # Bytes of another encoding become longer marks, so the limit is taken from the text that is sent.
                text = raw.decode("utf-8", errors="replace")
                files[str(name)] = text.encode()[:MOST_BYTES].decode("utf-8", errors="ignore")
    return files


def choose(model, files, goal):
    """The lead: which files are worth a review, and what to look for in each."""
    shape = {"type": "object", "required": ["reviews"], "properties": {"reviews": {
        "type": "array", "minItems": 1, "maxItems": MOST_FILES,
        "items": {"type": "object", "required": ["file", "look_for"], "properties": {
            "file": {"type": "string", "enum": list(files)}, "look_for": {"type": "string"}}}}}}
    listing = "\n".join("- %s (%d characters): %s" % (name, len(text), text.strip().split("\n")[0][:100])
                        for name, text in files.items())
    reply = ask("/v1/chat/completions", {
        "model": model, "temperature": 0, "max_tokens": 1500, "enable_thinking": False,
        "response_format": {"type": "json_schema", "json_schema": {"name": "reviews", "schema": shape}},
        "messages": [{"role": "user", "content": "Files of a folder:\n%s\n\nGoal of the review: %s\nChoose at most %d files "
                                                 "that matter for it and say in one sentence what to look for in each."
                                                 % (listing, goal, MOST_FILES)}]})
    chosen = {}
    try:
        for entry in json.loads(reply["choices"][0]["message"]["content"])["reviews"]:
            chosen[entry["file"]] = entry["look_for"]
    except (ValueError, KeyError, TypeError):  # cut off by max_tokens, for example
        pass
    if not chosen:
        print("The lead gave no list that can be read, so the first files are taken.")
        chosen = dict.fromkeys(list(files)[:MOST_FILES], goal)
    return chosen


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    goal = sys.argv[2] if len(sys.argv) > 2 else "mistakes that a user of this folder would run into"
    files = read_folder(pathlib.Path(sys.argv[1]))
    if not files:
        sys.exit("no text files in " + sys.argv[1])
    model = os.environ.get("SUPERROC_MODEL") or ask("/v1/models")["data"][0]["id"]

    chosen = choose(model, files, goal)
    print("The lead chose %d of %d files:" % (len(chosen), len(files)))
    for name, look_for in chosen.items():
        print("  %s: %s" % (name, look_for))

    # A task id becomes a reference like {{file 1}}. File names would not do: a dot in {{main.py}} means a JSON field.
    # Nor may a name put braces of its own into the prompt of the report.
    ids = {"file %d" % i: name for i, name in enumerate(chosen, 1)}
    shown = {task: name.replace("{", "[").replace("}", "]") for task, name in ids.items()}
    result = ask("/v1/orchestrations", {
        "model": model, "temperature": 0, "max_tokens": 600, "enable_thinking": False,
        "messages": [{"role": "system", "content": "You review files. Name the line, the problem and the fix. If there is "
                                                   "nothing wrong, say so in one sentence."}],
        "tasks": [{"id": task, "references": False,  # the file may hold {{...}} of its own
                   "prompt": "%s\n\nLook for: %s\n\n%s" % (name, chosen[name], files[name])}
                  for task, name in ids.items()],
        "final": {"max_tokens": 1000, "prompt": "Write the report: the most important findings first, each with its file. "
                                                "Findings:\n\n" + "\n\n".join("%s:\n{{%s}}" % (name, task)
                                                                                for task, name in shown.items())}})
    for entry in result["results"]:
        if entry["status"] != "completed":  # one failed file does not hide the others, but the report was not written
            print("%s: %s" % (ids.get(entry["id"], "report"), entry["error"]["message"]))
    if result["output"] is None:
        print("\n".join("%s:\n%s\n" % (ids[r["id"]], r["content"]) for r in result["results"] if r["status"] == "completed"))
        sys.exit(1)
    print("\n" + result["output"])
    work = result["usage"]["orchestration"]
    print("\n%.1f s, %d at once" % (work["wall_ms"] / 1000, work["max_parallel"]))


if __name__ == "__main__":
    main()
