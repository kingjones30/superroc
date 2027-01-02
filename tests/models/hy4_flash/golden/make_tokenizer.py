#!/usr/bin/env python3
"""Writes what the Hy4.1 Flash tokenizer test needs out of the model's tokenizer.json.

hy4_tokenizer_golden.hpp holds 60 texts with the ids the tokenizers library gives them. The words, the merges and the
added tokens belong to the model: they go into the folder SUPERROC_HY4_VOCAB (default hy4-vocab) as vocab.txt,
merges.txt and added.txt, and never into the repository. The test reads them from there and is skipped without them.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TOKENIZER = os.path.join(
    os.environ.get("HY4_REF", "hy4-ref"), "tokenizer.json")
HEADER = os.path.join(HERE, "hy4_tokenizer_golden.hpp")

# The 60 texts of the golden file: code, prose, numbers, Chinese, Japanese,
# German, emoji, many spaces and line breaks, tabs, and the control words as
# text.
TEXTS = [
    "",
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "Hy4.1 Flash is a small mixture of experts.",
    "int main(void) { return 0; }",
    "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
    "SELECT id, name FROM users WHERE age >= 18 ORDER BY name;",
    "const x = 42; // a comment\nconst y = {a: 1, b: [2, 3]};\n",
    "https://example.com/path?query=1&other=2#fragment",
    "C:\\Users\\name\\Documents\\file.txt",
    "a < b && c > d",
    "if (x <= 3 || y >= 7) { return true; }",
    "print(\"hello world\")",
    "git commit -m \"fix: the parser\"",
    "0",
    "1234567890",
    "3.14159265358979",
    "1 2 3 4 5 6 7 8 9 10",
    "42% of 100 is 42.0",
    "-17",
    "1,000,000",
    "你好，世界！",
    "今天天气很好，我们去公园散步吧。",
    "中华人民共和国万岁",
    "山水相逢，君子之交",
    "こんにちは世界",
    "カタカナとひらがなと漢字",
    "東京都渋谷区神宮前",
    "Für die Größe: Straße, Fuß, schön, Maß, Käse",
    "Größe, Straße, Öl, Übung, Größer",
    "Äpfel, Öl, Bär, Löwe, Mädchen",
    "Der Fluß überquorte die Straße",
    "🎉",
    "👍🏽 👨‍👩‍👧‍👦 🏳️‍🌈",
    "Emoji with skin tone: 👋🏻 👋🏼 👋🏽 👋🏾 👋🏿",
    "Symbols: © ® ™ ° ± × ÷ € £ ¥",
    " ",
    "  ",
    "    ",
    "\t",
    "\t\t",
    "\t tab \t inside \t",
    "\n",
    "\n\n",
    "line one\nline two\nline three",
    "line one\r\nline two\r\n",
    "  \n  \n  ",
    "trailing spaces   ",
    "   leading spaces",
    "mixed \t\n\r whitespace \u00a0\u3000here",
    "<｜hy_start:opensource｜>",
    "<｜hy_middle:opensource｜>",
    "<｜hy_end:opensource｜>",
    "<｜hy_start:opensource｜>hello<｜hy_middle:opensource｜>world<｜hy_end:opensource｜>",
    "<think:opensource>reasoning</think:opensource>",
    "<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city"
    "<arg_key:opensource>unit</arg_key:opensource>Paris</arg_value:opensource>"
    "</tool_call:opensource></tool_calls:opensource>",
    "Text with a control word in it: <｜hy_end:opensource｜> and more.",
    "数字 123 和 456 混在一起",
    "混合 mixed 日本語 text with 数字 42",
    "Größe 123 mit 中文 und 日本語",
]


def tokenizer_path(argv):
    if len(argv) > 1:
        return argv[1]
    env = os.environ.get("SUPERROC_HY4_TOKENIZER")
    if env:
        return env
    return DEFAULT_TOKENIZER


def chunks(text, limit=40000):
    """Splits the text into pieces of at most `limit` characters that all end
    at a line end, so that each piece is one raw string literal."""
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
    """The C++ raw string literals of `text`, one per chunk."""
    closing = ")" + tag + "\""
    if closing in text:
        raise SystemExit("make_tokenizer: the data holds the delimiter " + tag)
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
    path = tokenizer_path(sys.argv)
    if not os.path.exists(path):
        sys.stderr.write("make_tokenizer: no tokenizer.json at %s\n" % path)
        return 1
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    vocab = data["model"]["vocab"]
    merges = data["model"]["merges"]
    added = data["added_tokens"]

    # The ids are the line numbers: the vocabulary first, the added tokens
    # after it.
    tokens = [None] * (len(vocab) + len(added))
    for text, tid in vocab.items():
        tokens[tid] = text
    for entry in added:
        tokens[entry["id"]] = entry["content"]
    if any(token is None for token in tokens):
        sys.stderr.write("make_tokenizer: the ids are not contiguous\n")
        return 1

    vocab_text = ""
    for token in tokens[:len(vocab)]:
        if "\n" in token or "\r" in token:
            sys.stderr.write("make_tokenizer: a token holds a newline\n")
            return 1
        vocab_text += token + "\n"

    added_text = ""
    for entry in added:
        content = entry["content"]
        if "\t" in content or "\n" in content or "\r" in content:
            sys.stderr.write("make_tokenizer: an added token holds a tab\n")
            return 1
        added_text += "%d\t%s\n" % (entry["id"], content)

    merges_text = ""
    for merge in merges:
        left, right = merge[0], merge[1]
        if " " in left or " " in right:
            sys.stderr.write("make_tokenizer: a merge part holds a space\n")
            return 1
        merges_text += left + " " + right + "\n"

    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(path)
    ref_text = ""
    for text in TEXTS:
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        ref_text += json.dumps({"text": text, "ids": ids},
                               ensure_ascii=False) + "\n"

    with open(HEADER, "w", encoding="utf-8") as out:
        out.write("// Generated by golden/make_tokenizer.py out of the Hy4.1\n"
                  "// Flash tokenizer.json. Do not edit: write the script\n"
                  "// instead.\n"
                  "#pragma once\n"
                  "\n"
                  "#include <string_view>\n"
                  "\n"
                  "namespace superroc::testing::hy4 {\n"
                  "\n")
        out.write("/// The 60 texts with the ids the tokenizers library\n"
                  "/// gives them, one JSON object per line.\n")
        out.write(literal("kTokenRef", ref_text, "HY4REFEND"))
        out.write("\n}  // namespace superroc::testing::hy4\n")

    # The words themselves belong to the model: they go into a folder of their
    # own, never into the repository.
    folder = os.environ.get("SUPERROC_HY4_VOCAB", "hy4-vocab")
    os.makedirs(folder, exist_ok=True)
    for name, text in (("vocab.txt", vocab_text), ("added.txt", added_text),
                       ("merges.txt", merges_text)):
        with open(os.path.join(folder, name), "w", encoding="utf-8") as out:
            out.write(text)

    size = os.path.getsize(HEADER)
    print("make_tokenizer: %d tokens, %d merges, %d added tokens, %d texts, "
          "%d bytes of golden file" %
          (len(tokens), len(merges), len(added), len(TEXTS), size))
    return 0


if __name__ == "__main__":
    sys.exit(main())
