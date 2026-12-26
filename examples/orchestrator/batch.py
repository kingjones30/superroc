#!/usr/bin/env python3
"""One question about many texts, answered as JSON, each result shown as soon as it is there.

Needs only the Python standard library:  ./batch.py  or  ./batch.py mail1.txt mail2.txt ...
SUPERROC_URL, SUPERROC_MODEL and SUPERROC_API_KEY change the server, the model and the key.
"""

import json
import os
import sys
import urllib.error
import urllib.request

URL = os.environ.get("SUPERROC_URL", "http://127.0.0.1:8080")
HEADERS = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("SUPERROC_API_KEY", "none")}
MAIL = [
    "My order 1182 came without the pedals. Please send them, I want to ride at the weekend.",
    "Do you also repair electric bikes? Mine makes a noise when I brake.",
    "You charged me twice for order 1204! I want the second payment back today.",
    "Thanks for the quick repair, the bike runs like new.",
    "Is the red city bike in size 54 still there? I would pick it up tomorrow.",
    "I sent the helmet back two weeks ago and heard nothing. Order 1129.",
]
ANSWER = {
    "type": "json_schema",
    "json_schema": {"name": "sorted_mail", "schema": {
        "type": "object",
        "required": ["topic", "urgent", "order"],
        "properties": {
            "topic": {"type": "string", "enum": ["order", "payment", "repair", "question", "praise"]},
            "urgent": {"type": "boolean"},
            "order": {"type": ["integer", "null"]},
        },
    }},
}


def send(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    try:
        return urllib.request.urlopen(urllib.request.Request(URL + path, data=data, headers=HEADERS))
    except urllib.error.HTTPError as error:  # a plan that cannot run is refused as a whole, with a reason
        sys.exit("%s: %s" % (path, json.load(error)["error"]["message"]))


def events(reply):
    """The events of a stream: (name, data)."""
    name = ""
    for raw in reply:
        line = raw.decode().rstrip("\r\n")
        if line.startswith("event: "):
            name = line[7:]
        elif line.startswith("data: ") and line != "data: [DONE]":
            yield name, json.loads(line[6:])


def main():
    texts = [open(name, encoding="utf-8").read() for name in sys.argv[1:]] or MAIL
    with send("/v1/models") as reply:
        model = os.environ.get("SUPERROC_MODEL") or json.load(reply)["data"][0]["id"]
    plan = {
        "model": model,
        "stream": True,
        "temperature": 0,
        "max_tokens": 200,
        "enable_thinking": False,  # a thought would count against max_tokens
        "messages": [{"role": "system", "content": "You sort the mail of a bicycle shop."}],
        # "references": False: a mail is somebody else's text, and {{...}} in it is not a reference to a task.
        "tasks": [{"id": "mail %d" % i, "prompt": text, "references": False, "response_format": ANSWER}
                  for i, text in enumerate(texts, 1)],
    }
    failed = 0
    with send("/v1/orchestrations", plan) as reply:
        for name, data in events(reply):
            if name == "task.completed":
                cut = " [cut off at max_tokens]" if data["result"]["finish_reason"] == "length" else ""
                print("%s: %s%s" % (data["task"], data["result"]["content"], cut), flush=True)
            elif name in ("task.failed", "task.cancelled", "task.skipped"):
                failed += 1
                print("%s: %s" % (data["task"], data["error"]["message"]), flush=True)
            elif name == "orchestration.completed":
                usage = data["usage"]
                print("%d tasks, %d tokens read, %d of them from the cache, %d written, %.1f s" % (
                    data["counts"]["total"], usage["prompt_tokens"], usage["orchestration"]["cached_prompt_tokens"],
                    usage["completion_tokens"], usage["orchestration"]["wall_ms"] / 1000))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
