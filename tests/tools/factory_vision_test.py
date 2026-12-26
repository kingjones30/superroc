"""Image input in the model factory: which models take images, which builds must ship it, and what passes its check."""

import glob
import json
import os
import re
import sys
import unittest
from unittest.mock import patch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tools", "factory"))
import vision_check as v  # noqa: E402


class VisionTest(unittest.TestCase):
    def test_detection(self):
        self.assertFalse(v.required({}, {"source": "base/text"}))
        self.assertTrue(v.required({"requires_vision": True}, {}))
        self.assertTrue(v.required({"base_models": ["mistralai/NemoChonk-Nano"]}, {}))
        self.assertTrue(v.required({}, {"mmproj": "m.gguf"}))
        self.assertTrue(v.required({}, {"metadata": {"requires_vision": True}}))
        self.assertFalse(v.required({"text_only": True, "base_models": ["x/NemoChonk"]}, {}))

    def test_sources_that_take_images(self):
        def why(tags=(), files=(), config=None, fam=None, arch=""):
            return v.takes_images(tags, files, config, fam or {}, arch)

        known = {"match": {"config": {"keys": {"vision_config.depth": 27}}}}
        self.assertIsNone(why())
        self.assertIsNone(why(tags=["text-generation"], files=["model-bf16.gguf"], config={"model_type": "m"}))
        self.assertIn("image-text-to-text", why(tags=["image-text-to-text"]))
        self.assertIn("mmproj-a.gguf", why(files=["sub/mmproj-a.gguf"]))
        self.assertIn("vision_config", why(config={"vision_config": {}}))
        self.assertIn("projector", why(fam={"mmproj": {"file": "mmproj.gguf", "ship": False}}))
        self.assertIn("image encoder", why(fam=known))
        self.assertIsNone(why(config={"model_type": "m"}, fam=known))  # the source's own config decides
        self.assertIn("nemochonk", why(arch="nemochonk"))

    def test_build_without_a_way_to_images_is_refused(self):
        plan = {"takes_images": "a reason", "requires_vision": True, "arch": "qwen35"}
        named = {"name": "f", "arch": "qwen35", "mmproj": {"file": "p.gguf", "ship": False}}
        bare = {"name": "f", "arch": "qwen35", "mmproj": {"ship": False}}
        self.assertIsNone(v.refusal(plan, named))
        self.assertIsNone(v.refusal({}, bare))
        self.assertIn("family f records no image projector: plan it with --text-only", v.refusal(plan, bare))
        self.assertIn("no image projector for gemma4", v.refusal(plan, dict(named, arch="gemma4")))
        self.assertIn("gemma4", v.refusal({}, dict(named, arch="gemma4")))  # a plan from before images were asked for
        self.assertIsNone(v.refusal(dict(plan, text_only=True), dict(named, arch="gemma4")))

    def test_what_ships(self):
        fam = {"name": "f", "mmproj": {"file": "p.gguf", "ship": False, "repo": "x/y"}}
        self.assertTrue(v.for_build(fam, {})["mmproj"]["ship"])
        self.assertFalse(fam["mmproj"]["ship"])
        self.assertEqual(v.for_build(fam, {"text_only": True})["mmproj"], {"ship": False})
        self.assertEqual(v.for_build({"name": "f"}, {})["mmproj"], {})

    def test_quarters_reads_the_last_four_colour_words(self):
        aloud = ("The image shows a 2x2 grid:\n- Top left: red\n- Top right: blue\n- Bottom left: green\n"
                 "- Bottom right: yellow\n\nSo output: red blue green yellow")
        for reply, placed in ((aloud, True), ("red blue green yellow", True), ("red blue yellow green", False),
                              (aloud.replace("output: red blue", "output: blue red"), False), ("red blue green", False)):
            with patch.object(v, "look", return_value=reply):
                self.assertEqual(v.quarters("base")[1], placed, reply)

    def test_refusing_loaders_are_the_engines(self):
        """vision_check.NO_PROJECTOR against the loader: change it when the engine learns to load a projector."""
        with open(os.path.join(ROOT, "src", "core", "model_family.hpp"), encoding="utf-8") as f:
            rows = re.findall(r'\{ModelFamilyId::\w+,\s*"([^"]+)",\s*\w+,\s*"([^"]*)"', f.read())
        self.assertGreater(len(rows), 10)
        refusing = {arch for arch, why in rows if "vision" in why}
        with open(os.path.join(ROOT, "src", "cli", "serve", "inference_backend.cpp"), encoding="utf-8") as f:
            text = f.read()
        refusing |= set(re.findall(r'SetError\(error, "(\w+) does not support vision', text))
        if "DeepSeek does not support --mmproj" in text:
            refusing |= {"deepseek4", "deepseek41"}
        self.assertEqual(v.NO_PROJECTOR, refusing)

    def test_every_family_ships_images_or_says_why_not(self):
        silent = []
        for path in sorted(glob.glob(os.path.join(ROOT, "tools", "factory", "families", "*.json"))):
            with open(path, encoding="utf-8") as f:
                fam = json.load(f)
            mm = v.for_build(fam, {})["mmproj"]
            if mm.get("file"):
                self.assertTrue(mm.get("repo") and mm.get("rev") and re.fullmatch("[0-9a-f]{64}", mm.get("sha256") or "") and mm.get("size"), path)
            if v.refusal({"takes_images": v.takes_images([], [], None, fam, fam["arch"])}, fam):
                silent.append(fam["name"])
        self.assertEqual(silent, ["arete-27b", "deepseek-v4.1-flash-1214-uncensored", "gemma-4-26b-a4b", "gemma-4-31b", "glide-27b", "kat-coder-v2.5-abl"])

    def test_missing(self):
        self.assertFalse(v.passed(None))
        self.assertFalse(v.passed({"pass": True, "vision": {"passed": True}}))
        with patch.object(v, "call", return_value={"data": [{"id": "text"}]}):
            self.assertFalse(v.probe("local")["passed"])

    def test_earlier_release(self):
        self.assertTrue(v.passed({"vision": {"advertised": True, "passed": True, "answers": ["red", "blue", "red"]}}))

    def test_cache(self):
        model = {"data": [{"id": "m", "architecture": {"input_modalities": ["image"]}}]}
        for answers, expected in [
            (("red", "red", "red", "red blue green yellow"), False),
            (("red", "blue", "red", "Red, blue, green and yellow."), True),
            (("red", "blue", "red", "red green blue yellow"), False),
            (("red", "blue", "red", "red blue"), False),
        ]:
            responses = [model] + [
                {"choices": [{"message": {"content": x}}]} for x in answers
            ]
            with patch.object(v, "call", side_effect=responses):
                self.assertEqual(v.passed({"vision": v.probe("local")}), expected)


if __name__ == "__main__":
    unittest.main()
