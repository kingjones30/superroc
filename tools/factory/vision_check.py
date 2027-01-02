"""Image input of a build: whether the source takes images, which projector ships, and the check that it works
(the OpenAI image API with two real PNGs, a same-prompt cache reversal and a picture whose four quarters differ)."""

import base64
import json
import os
import re
import struct
import urllib.request
import zlib


# A picture of one colour looks the same when its patches are mixed up. This one does not: top left, top right, bottom left, bottom right.
QUARTERS = (("red", (255, 0, 0)), ("blue", (0, 0, 255)), ("green", (0, 160, 0)), ("yellow", (255, 220, 0)))
QUESTION = ("This image has four quarters, each filled with one color. Name the color of the top left, the top right, the bottom left "
            "and the bottom right quarter, in this order. Reply with exactly four color words.")


def png(*colors):
    """A PNG of one colour, 224 x 224, or of four quarters, 448 x 448."""
    side = 224 if len(colors) == 1 else 448

    def chunk(kind, data):
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data))
        )

    header = struct.pack(">2I5B", side, side, 8, 2, 0, 0, 0)
    rows = [colors] if len(colors) == 1 else [colors[:2], colors[2:]]
    pixels = b"".join((b"\0" + b"".join(bytes(c) * (side // len(row)) for c in row)) * (side // len(rows)) for row in rows)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(pixels))
        + chunk(b"IEND", b"")
    )


def call(base, route, body=None):
    r = urllib.request.Request(
        base + "/v1/" + route,
        data=json.dumps(body).encode() if body else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(r, timeout=120) as response:
        return json.load(response)


def look(base, model, picture, question):
    url = "data:image/png;base64," + base64.b64encode(picture).decode()
    content = [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": question},
    ]
    result = call(
        base,
        "chat/completions",
        dict(
            model=model,
            messages=[dict(role="user", content=content)],
            temperature=0,
            max_tokens=48,
            reasoning_effort="none",
            stream=False,
        ),
    )
    return (result["choices"][0]["message"].get("content") or "").strip()


def quarters(base, model="m"):
    """The reply about the picture with four quarters, and whether the last four colours it names are in the right order."""
    text = look(base, model, png(*(rgb for _, rgb in QUARTERS)), QUESTION)
    words = re.findall(r"\b(%s)\b" % "|".join(name for name, _ in QUARTERS), text.lower())
    # Only the last four: a model may reason aloud before the answer, naming colours as it goes.
    return text, words[-4:] == [name for name, _ in QUARTERS]


def probe(base):
    model = call(base, "models")["data"][0]
    if "image" not in model.get("architecture", {}).get("input_modalities", []):
        return {"advertised": False, "passed": False}
    answers = []
    for rgb in [(255, 0, 0), (0, 0, 255), (255, 0, 0)]:
        text = look(base, model["id"], png(rgb), "What color fills this image? Reply with exactly one color word.")
        answers.append(text.lower().strip(" .!"))
    text, placed = quarters(base, model["id"])
    return {
        "advertised": True,
        "answers": answers,
        "quarters": text,
        "placed": placed,
        "passed": answers == ["red", "blue", "red"] and placed,
    }


TAGS = {
    "image-text-to-text",
    "image-to-text",
    "visual-question-answering",
    "vision-language",
    "multimodal",
}
CONFIG_KEYS = ("vision_config", "vision_encoder", "mm_vision_tower")
# Architectures whose loader refuses --mmproj. The test compares this list with the engine's sources.
NO_PROJECTOR = {
    "cohere2moe",
    "deepseek4",
    "deepseek41",
    "flint",
    "gemma4",
    "hy_v4_flash",
    "lfm2",
    "lfm2moe",
    "llama",
    "minicpm5_moe",
    "raon1",
}


def takes_images(tags, files, config, fam, arch=""):
    """Why the source counts as a model that takes images, or None. CONFIG is its config.json, None for a GGUF
    source: then the config its family was recorded from speaks for it."""
    tag = sorted(TAGS.intersection(str(t) for t in tags or []))
    if tag:
        return "its repository is tagged %s" % tag[0]
    proj = [f for f in files if os.path.basename(f).lower().startswith("mmproj")]
    if proj:
        return "its repository holds %s" % os.path.basename(proj[0])
    key = [k for k in CONFIG_KEYS if (config or {}).get(k) is not None]
    if key:
        return "its config.json has %s" % key[0]
    if (fam.get("mmproj") or {}).get("file") or (fam.get("mmproj") or {}).get("ship"):
        return "its family names an image projector"
    known = ((fam.get("match") or {}).get("config") or {}).get("keys") or {}
    if config is None and any(k.split(".")[0] in CONFIG_KEYS for k in known):
        return "its family's config.json has an image encoder"
    return "it is a nemochonk model" if "nemochonk" in str(arch) else None


def refusal(plan, fam):
    """Why a build of this plan cannot ship working image input, or None. A text-only plan has nothing to refuse."""
    named = (fam.get("mmproj") or {}).get("file")
    why = plan.get("takes_images") or (
        "the plan requires images" if plan.get("requires_vision")
        else "its family names an image projector" if named else None)
    if plan.get("text_only") or not why:
        return None
    arch = fam.get("arch") or plan.get("arch")
    if arch in NO_PROJECTOR:
        lack = "the engine loads no image projector for %s" % arch
    elif not named:
        lack = "family %s records no image projector" % (fam.get("name") or plan.get("family"))
    else:
        return None
    return "the source takes images (%s), and %s: plan it with --text-only to build it without image input" % (why, lack)


def for_build(fam, plan):
    """FAM as this build uses it. A build with image input always ships the projector its family names, also one that
    another repository publishes; a text-only build has none, in the package, the recipe or the command."""
    mm = dict(fam.get("mmproj") or {})
    if plan.get("text_only"):
        mm = {"ship": False}
    elif mm.get("file") and not mm.get("ship"):
        mm.update(ship=True, borrowed=True)
    return dict(fam, mmproj=mm)


def folder(out):
    """(plan, the one model of the record) of the factory folder that OUT is written to, or ({}, {}) elsewhere."""
    got = []
    for name in ("plan.json", "intake.json"):
        path = os.path.join(os.path.dirname(os.path.abspath(out)), name)
        got.append({})
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                got[-1] = json.load(f)
    return got[0], (got[1].get("models") or [{}])[0]


def text_only(plan, model):
    return bool(plan.get("text_only") or (model.get("metadata") or {}).get("text_only"))


def required(plan, model):
    if text_only(plan, model):
        return False
    identity = " ".join(
        str(x.get(k, ""))
        for x in (plan, model)
        for k in (
            "arch",
            "architecture",
            "family",
            "source",
            "base_models",
            "repo",
            "model",
        )
    ).lower()
    return bool(
        plan.get("requires_vision")
        or (model.get("metadata") or {}).get("requires_vision")
        or model.get("mmproj")
        or "image" in (model.get("input_modalities") or [])
        or "nemochonk" in identity
    )


def passed(check):
    v = (check or {}).get("vision") or {}
    return (
        v.get("advertised") is True
        and v.get("passed") is True
        and v.get("answers") == ["red", "blue", "red"]
        and v.get("placed", True) is True  # a check.json of an earlier release has no quarters
    )


if __name__ == "__main__":
    import sys

    result = probe(sys.argv[1])
    print(json.dumps(result))
    sys.exit(0 if result["passed"] else 1)
