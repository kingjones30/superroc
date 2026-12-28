#!/usr/bin/env python3
"""Writes maker_thinking.json: what each maker's own chat template makes of
every thinking setting.

usage: generate.py TEMPLATE_DIR > maker_thinking.json

TEMPLATE_DIR holds one <model>.jinja for each entry of MODELS, the
tokenizer.chat_template of that model's file. The texts come from the
templates alone, through jinja2 as the makers' own tools run it, so the test
that reads them compares two implementations. EXPECTED says which of the
maker's levels each word has to become; it is written by hand from the makers'
pages and is not read from the server's table.
"""

import datetime
import hashlib
import json
import pathlib
import sys

import jinja2
import jinja2.ext
import jinja2.sandbox

DATE = "2026-12-19"
WORDS = ["none", "minimal", "low", "medium", "high", "xhigh", "max"]
OFF = {"enable_thinking": False}


def level(word):
    return {"reasoning_effort": word}


# What a request that says nothing gets, then the seven words, weakest first:
# the applied word, or a pair of it and the template's arguments.
MODELS = {
    "qwen4": ["high", ("off", OFF), "low", "low", "high", "high", "xhigh", "xhigh"],
    "venus": ["xhigh", ("off", OFF), "low", "low", "high", "high", "xhigh", "xhigh"],
    "qwen38": ["xhigh", ("off", OFF), "low", "low", "medium", "xhigh", "xhigh", "xhigh"],
    "gemma31": [("off", OFF), ("off", OFF)] + [("on", {"enable_thinking": True})] * 6,
    "glimmer15": ["xhigh", "low", "low", "low", "medium", "high", "xhigh", "xhigh"],
    "glimmer1": ["high", "low", "low", "low", "medium", "high", "xhigh", "xhigh"],
    "nemochonk": ["high", "low", "low", "low", "high", "high", "max", "max"],
    "inkling2": ["high", "none", "minimal", "low", "medium", "high", "xhigh", "max"],
    "flint": [("model", {})] * 8,
}

# The fields stand out of alphabetical order, and the call writes code: the
# places where a formatter can say something else than the model wrote.
TOOL = {
    "type": "function",
    "function": {
        "name": "write_file",
        "description": "Writes 'content' to a file",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "lines": {"type": "array", "items": {"type": "integer"}},
            },
            "required": ["path", "content"],
        },
    },
}
CALL = {
    "role": "assistant",
    "content": "",
    "tool_calls": [
        {
            "id": "call00001",
            "type": "function",
            "function": {
                "name": "write_file",
                "arguments": {
                    "path": "a.py",
                    "content": "if a < b and c > 'é' & 1:\n\tx = {\"k\": '\\n'}",
                    "lines": [1, 2],
                },
            },
        }
    ],
}
RESULT = {
    "role": "tool",
    "tool_call_id": "call00001",
    "name": "write_file",
    "content": "It's <done> & saved",
}


def user(text):
    return {"role": "user", "content": text}


# No earlier turn brings a thought along: that is how most clients send them.
CHATS = {
    "question": ([user("Hello")], None),
    "second question": (
        [
            {"role": "system", "content": "Be brief."},
            user("Hello"),
            {"role": "assistant", "content": "Hi."},
            user("And now?"),
        ],
        None,
    ),
    "tools": ([user("Write it")], [TOOL]),
    "tool result": ([user("Write it"), CALL, RESULT], [TOOL]),
}


class Generation(jinja2.ext.Extension):
    """A mark around the model's own words for training. It writes nothing."""

    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


# The token in front of a prompt, where our formatter writes it as text.
FIRST = {"glimmer1": "<|im_start|>", "glimmer15": "<|im_start|>", "nemochonk": "<s>"}


def template(text):
    # The settings and the filter of transformers' apply_chat_template.
    env = jinja2.sandbox.ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=[Generation, "jinja2.ext.loopcontrols"],
    )

    def tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(
            value,
            ensure_ascii=ensure_ascii,
            indent=indent,
            separators=separators,
            sort_keys=sort_keys,
        )

    def refuse(message):
        raise jinja2.TemplateError(message)

    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = refuse
    env.globals["strftime_now"] = datetime.date.fromisoformat(DATE).strftime
    return env.from_string(text)


def main():
    folder = pathlib.Path(sys.argv[1])
    out = {"date": DATE, "words": ["-"] + WORDS, "tool": TOOL, "models": {}}
    for name, expected in MODELS.items():
        raw = (folder / f"{name}.jinja").read_bytes()
        compiled = template(raw.decode())
        texts = []
        chats = {}
        for title, (messages, tools) in CHATS.items():
            shown = []
            for entry in expected:
                word, arguments = entry if isinstance(entry, tuple) else (entry, level(entry))
                # Glimmer 1.0 has a name of its own for the setting.
                if name == "glimmer1":
                    arguments = {"reasoning_strength": word}
                text = compiled.render(
                    messages=messages,
                    tools=tools,
                    add_generation_prompt=True,
                    bos_token=FIRST.get(name, ""),
                    eos_token="</s>" if name == "nemochonk" else "",
                    current_date=DATE,
                    **arguments,
                )
                if text not in texts:
                    texts.append(text)
                shown.append(texts.index(text))
            chats[title] = {"messages": messages, "tools": tools is not None, "texts": shown}
        out["models"][name] = {
            "template_sha256": hashlib.sha256(raw).hexdigest(),
            "applied": [e[0] if isinstance(e, tuple) else e for e in expected],
            "chats": chats,
            "texts": texts,
        }
    json.dump(out, sys.stdout, indent=1, ensure_ascii=False)
    print()


main()
