#!/usr/bin/env python3
"""Tests for tools/docs/check_compatibility.py."""

import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "check_compatibility", ROOT / "tools/docs/check_compatibility.py"
)
COMPAT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COMPAT)


class CheckCompatibilityTest(unittest.TestCase):
    def test_real_files_pass(self):
        self.assertEqual(COMPAT.check(ROOT), [])

    def test_missing_type_row_fails(self):
        text = (ROOT / "docs/COMPATIBILITY.md").read_text()
        row = "| Q8_0 | 8 | 8.5 | 0.20.0 | yes | yes |\n"
        self.assertIn(row, text)
        folder = Path(tempfile.mkdtemp())
        try:
            copy = folder / "compat-copy.md"
            copy.write_text(text.replace(row, ""))
            missing = COMPAT.check(ROOT, copy)
            self.assertTrue(any("Q8_0" in line for line in missing), missing)
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def test_missing_arch_row_fails(self):
        lines = (ROOT / "docs/COMPATIBILITY.md").read_text().splitlines(
            keepends=True
        )
        cut = [line for line in lines if not line.startswith("| `llama` |")]
        self.assertLess(len(cut), len(lines))
        folder = Path(tempfile.mkdtemp())
        try:
            copy = folder / "compat-copy.md"
            copy.write_text("".join(cut))
            missing = COMPAT.check(ROOT, copy)
            self.assertTrue(any("llama" in line for line in missing), missing)
        finally:
            shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
