#!/usr/bin/env python3
"""Writes the golden conversations of the Hy4.1 Flash chat template.

The maker's library renders the conversations with its jinja2 template, so
the golden file is what that template writes: the text of the prompt and the
ids the tokenizer gives it. The C++ side must write the same text and the same
ids for all of them.

The golden file is a header (hy4_chat_golden.hpp) with the data in it, because
a test binary is the only thing that reaches the box a test runs on.

Run:
  python3 make.py [path/to/tokenizer.json] [path/to/ref]

The tokenizer.json is read from $SUPERROC_HY4_TOKENIZER when that is set.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_REF = os.environ.get("HY4_REF", "hy4-ref")  # the maker's files
DEFAULT_TOKENIZER = os.path.join(DEFAULT_REF, "tokenizer.json")
HEADER = os.path.join(HERE, "hy4_chat_golden.hpp")

TOOL_WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "The weather of a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}

TOOL_SEARCH = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Searches the web.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer"},
                "ratio": {"type": "number"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "filters": {
                    "type": "object",
                    "properties": {"lang": {"type": "string"}},
                },
            },
            "required": ["query"],
        },
    },
}

USER = {"role": "user", "content": "What is the weather in Paris?"}
USER_SHORT = {"role": "user", "content": "And in Tokyo?"}
SYSTEM = {"role": "system", "content": "You are a helpful assistant."}
SYSTEM_SECOND = {"role": "system", "content": "Answer in one line."}


def conversation(name, messages, tools=(), effort="high",
                  add_generation_prompt=True):
    return {
        "name": name,
        "messages": messages,
        "tools": list(tools),
        "effort": effort,
        "add_generation_prompt": add_generation_prompt,
    }


def assistant_call(call_id, name, arguments, content="", reasoning=None):
    """An assistant turn that calls a tool."""
    call = {"function": {"name": name, "arguments": arguments}}
    if call_id is not None:
        call["id"] = call_id
    message = {"role": "assistant", "content": content, "tool_calls": [call]}
    if reasoning is not None:
        message["reasoning"] = reasoning
    return message


def tool_result(call_id, content):
    """The result of a tool call."""
    message = {"role": "tool", "content": content}
    if call_id is not None:
        message["tool_call_id"] = call_id
    return message


CONVERSATIONS = [
    conversation("a user and nothing else", [USER]),
    conversation("a user without the generation prompt", [USER],
                 add_generation_prompt=False),
    conversation("a leading system message", [SYSTEM, USER]),
    conversation("tools without a system message", [USER],
                 tools=[TOOL_WEATHER]),
    conversation("a leading system message and tools", [SYSTEM, USER],
                 tools=[TOOL_WEATHER]),
    conversation("a call and its result", [
        USER,
        assistant_call("call_1", "get_weather",
                       {"city": "Paris", "days": 3}),
        tool_result("call_1", "18 degrees"),
    ], tools=[TOOL_WEATHER]),
    conversation("two calls in one turn with the results in the other order", [
        USER,
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_1", "function": {
                "name": "get_weather", "arguments": {"city": "Paris"}}},
            {"id": "call_2", "function": {
                "name": "search", "arguments": {"query": "Paris weather"}}},
        ]},
        tool_result("call_2", "rain in Paris"),
        tool_result("call_1", "18 degrees"),
    ], tools=[TOOL_WEATHER, TOOL_SEARCH]),
    conversation("a call whose result has no id", [
        USER,
        assistant_call("call_1", "get_weather", {"city": "Paris"}),
        tool_result(None, "18 degrees"),
    ], tools=[TOOL_WEATHER]),
    conversation("a call without an id", [
        USER,
        assistant_call(None, "get_weather", {"city": "Paris"}),
        tool_result("call_1", "18 degrees"),
    ], tools=[TOOL_WEATHER]),
    conversation("an empty thought", [
        USER,
        {"role": "assistant", "content": "It is warm.", "reasoning": ""},
        USER_SHORT,
    ]),
    conversation("a thought without tools", [
        USER,
        {"role": "assistant", "content": "It is warm.",
         "reasoning": "The user asks about the weather."},
        USER_SHORT,
    ]),
    conversation("a thought in the last turn without tools", [
        USER,
        {"role": "assistant", "content": "It is warm.",
         "reasoning": "The user asks about the weather."},
    ]),
    conversation("a thought with tools", [
        USER,
        assistant_call("call_1", "get_weather", {"city": "Paris"},
                       reasoning="A tool is needed."),
        tool_result("call_1", "18 degrees"),
        {"role": "assistant", "content": "It is warm.",
         "reasoning": "The tool answered."},
    ], tools=[TOOL_WEATHER]),
    conversation("the effort no_think", [USER], effort="no_think"),
    conversation("the effort no_think with a thought in the history", [
        USER,
        {"role": "assistant", "content": "It is warm.",
         "reasoning": "The user asks about the weather."},
    ], effort="no_think"),
    conversation("the effort high with a thought in the history", [
        USER,
        {"role": "assistant", "content": "It is warm.",
         "reasoning": "The user asks about the weather."},
    ], effort="high"),
    conversation("content as a list of text parts", [
        {"role": "user", "content": [
            {"type": "text", "text": "What is the weather "},
            {"type": "text", "text": "in Paris?"},
        ]},
    ]),
    conversation("a number as an argument", [
        USER,
        assistant_call("call_1", "search",
                       {"query": "Paris", "ratio": 2.5}),
        tool_result("call_1", "nothing"),
    ], tools=[TOOL_SEARCH]),
    conversation("a list as an argument", [
        USER,
        assistant_call("call_1", "search",
                       {"query": "Paris", "tags": ["weather", "news"]}),
        tool_result("call_1", "nothing"),
    ], tools=[TOOL_SEARCH]),
    conversation("a null as an argument", [
        USER,
        assistant_call("call_1", "search",
                       {"query": "Paris", "limit": None}),
        tool_result("call_1", "nothing"),
    ], tools=[TOOL_SEARCH]),
    conversation("a nested object as an argument", [
        USER,
        assistant_call("call_1", "search",
                       {"query": "Paris",
                        "filters": {"lang": "fr", "fresh": True}}),
        tool_result("call_1", "nothing"),
    ], tools=[TOOL_SEARCH]),
    conversation("Chinese text", [
        {"role": "user", "content": "北京的天气怎么样？"},
        {"role": "assistant", "content": "晴，28度。", "reasoning": "用户问天气。"},
    ]),
    conversation("Japanese and German text", [
        {"role": "user", "content": "Größe und Straße, 日本語のテキスト。"},
    ]),
    conversation("a long conversation", [
        SYSTEM,
        USER,
        {"role": "assistant", "content": "Let me look that up.",
         "reasoning": "A tool gives the weather."},
        assistant_call("call_1", "get_weather", {"city": "Paris"}),
        tool_result("call_1", "18 degrees"),
        {"role": "assistant", "content": "It is 18 degrees in Paris."},
        USER_SHORT,
    ], tools=[TOOL_WEATHER]),
]

# The control words of the maker's template, with their ids.
CONTROL_IDS = {
    "<｜hy_start:opensource｜>": 120000,
    "<｜hy_middle:opensource｜>": 120001,
    "<｜hy_end:opensource｜>": 120025,
    "<think:opensource>": 120029,
    "</think:opensource>": 120030,
    "<tool_call:opensource>": 120033,
    "</tool_call:opensource>": 120034,
    "<tool_calls:opensource>": 120035,
    "</tool_calls:opensource>": 120036,
    "<tool_response:opensource>": 120037,
    "</tool_response:opensource>": 120038,
    "<｜reasoning_mode:opensource｜>": 120039,
    "<arg_key:opensource>": 120040,
    "</arg_key:opensource>": 120041,
    "<arg_value:opensource>": 120042,
    "</arg_value:opensource>": 120043,
}

# The control words of the rendered text, the longest first.
CONTROL_PATTERN = re.compile(
    "(" + "|".join(re.escape(spelling)
                   for spelling in sorted(CONTROL_IDS, key=len, reverse=True)) +
    ")")


def environment():
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    # The maker's library writes the JSON of a value as json.dumps does with
    # the ensure_ascii it is given: the keys keep their order and nothing is
    # sorted.
    env.filters["tojson"] = lambda value, ensure_ascii=True: json.dumps(
        value, ensure_ascii=ensure_ascii)
    return env


def render(env, template_text, conversation):
    template = env.from_string(template_text)
    return template.render(
        messages=conversation["messages"],
        tools=conversation["tools"],
        reasoning_effort=conversation["effort"],
        add_generation_prompt=conversation["add_generation_prompt"],
    )


def piece_wise_ids(text, tokenizer):
    """The ids of the text with the control words as their own ids and the
    text between them tokenized."""
    ids = []
    for piece in CONTROL_PATTERN.split(text):
        if piece in CONTROL_IDS:
            ids.append(CONTROL_IDS[piece])
        else:
            ids.extend(tokenizer.encode(piece, add_special_tokens=False).ids)
    return ids


def chunks(text, limit=40000):
    out = []
    start = 0
    size = len(text)
    while start < size:
        end = min(start + limit, size)
        if end < size:
            newline = text.find("\n", end - 1)
            end = size if newline < 0 else newline + 1
        out.append(text[start:end])
        start = end
    return out


def literal(name, text, tag):
    closing = ")" + tag + "\""
    if closing in text:
        raise SystemExit("make: the data holds the delimiter " + tag)
    pieces = chunks(text)
    if not pieces:
        return "inline constexpr char %s[] = \"\";\n" % name
    parts = ['    R"%s(%s)%s"' % (tag, piece, tag) for piece in pieces]
    # A char array, not a string_view: the length of a string_view is a
    # constant expression that walks the whole text, and the compiler stops
    # that walk after 262144 steps.
    return ("inline constexpr char %s[] =\n%s;\n" %
            (name, "\n".join(parts)))


def main():
    argv = sys.argv[1:]
    ref = argv[1] if len(argv) > 1 else DEFAULT_REF
    tokenizer_path = argv[0] if argv else os.environ.get(
        "SUPERROC_HY4_TOKENIZER", DEFAULT_TOKENIZER)

    maker_path = os.path.join(ref, "chat_template.jinja")
    other_path = os.path.join(ref, "chat_template.6124c78e.jinja")
    for path in (maker_path, other_path, tokenizer_path):
        if not os.path.exists(path):
            sys.stderr.write("make: no %s\n" % path)
            return 1

    with open(maker_path, "r", encoding="utf-8") as handle:
        maker_template = handle.read()
    with open(other_path, "r", encoding="utf-8") as handle:
        other_template = handle.read()

    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(tokenizer_path)

    env = environment()
    conversations = []
    for conversation in CONVERSATIONS:
        text = render(env, maker_template, conversation)
        other_text = render(env, other_template, conversation)
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        # The ids of the text with the control words given as ids are the ids
        # of the whole text: the tokenizer splits the text at the control
        # words anyway.
        if piece_wise_ids(text, tokenizer) != ids:
            sys.stderr.write("make: %s: the ids of the whole text and the "
                             "ids of the pieces differ\n" % conversation["name"])
            return 1
        conversations.append({
            "name": conversation["name"],
            "messages": conversation["messages"],
            "tools": conversation["tools"],
            "effort": conversation["effort"],
            "add_generation_prompt": conversation["add_generation_prompt"],
            "text": text,
            "text_other": other_text,
            "ids": ids,
        })

    document = {
        "templates": {"maker": maker_template, "other": other_template},
        "conversations": conversations,
    }
    data = json.dumps(document, ensure_ascii=False, indent=1)

    with open(HEADER, "w", encoding="utf-8") as out:
        out.write("// Generated by golden/make.py out of the Hy4.1 Flash chat\n"
                  "// templates. Do not edit: write the script instead.\n"
                  "#pragma once\n"
                  "\n"
                  "#include <string_view>\n"
                  "\n"
                  "namespace superroc::testing::hy4 {\n"
                  "\n")
        out.write("/// The golden conversations, the template texts and the\n"
                  "/// ids the tokenizer gives the rendered text.\n")
        out.write(literal("kChatGolden", data, "HY4CHATEND"))
        out.write("\n}  // namespace superroc::testing::hy4\n")

    print("make: %d conversations, %d bytes of golden file" %
          (len(conversations), os.path.getsize(HEADER)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
