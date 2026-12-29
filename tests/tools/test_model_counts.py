#!/usr/bin/env python3
"""CPU-only regressions for tools/docs/model_counts.py.

The counts come from a small made-up API answer and a small made-up catalog
in a temporary folder, so no network is used. The check mode must pass on
the written files and fail when the README line changes.
"""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "model_counts", ROOT / "tools/docs/model_counts.py")
MC = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MC)

API = [
    {"id": "kingjones777/Alpha-ROCmFP4-GGUF"},
    {"id": "kingjones777/Beta-GGUF"},
    {"id": "other/Other-GGUF"},
]

CATALOG = {
    "models": {
        "Alpha": {
            "checkpoints": {
                "main": "kingjones777/Alpha-ROCmFP4-GGUF:alpha.gguf"}},
        "Beta": {
            "checkpoints": {
                "main": "kingjones777/Beta-GGUF:beta.gguf",
                "mmproj": "kingjones777/Beta-mmproj-BF16.gguf"}},
    }
}

LINE = (
    "There are 3 public model repositories, 1 of them ROCmFP4 builds; 2 have a "
    "measured speed on Super Roc in the table below ([what each number counts]"
    "(docs/MODEL-COUNTS.md))."
)

README = """# Test

## Models

{line}

Measured on one system.

| Model | File | Prompt tok/s | Generation tok/s |
|---|---|---:|---:|
| Alpha | [file](https://huggingface.co/kingjones777/Alpha-ROCmFP4-GGUF) | 10.0 | 2.0 |
| Beta | [file](https://huggingface.co/kingjones777/Beta-GGUF) | 11.0 | 3.0 |
| Other | [file](https://huggingface.co/kingjones777/Other-Missing-GGUF) | - | - |

## Next

| Model | File | Prompt tok/s |
|---|---|---:|
| Late | [file](https://huggingface.co/kingjones777/Late-ROCmFP4-GGUF) | 99 |
""".replace("{line}", LINE)


class ModelCountsTest(unittest.TestCase):
    @contextlib.contextmanager
    def repo(self, readme=README, catalog=CATALOG, api=API):
        """A repository root with a catalog, a README and a saved API answer."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "docs/lemonade").mkdir(parents=True)
            (root / "docs/lemonade/catalog.json").write_text(
                json.dumps(catalog))
            (root / "README.md").write_text(readme)
            api_path = root / "api.json"
            api_path.write_text(json.dumps(api))
            yield root, api_path

    def run_tool(self, root, api_path, *args):
        """Run main() with the temporary root; return the exit code and output."""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = MC.main(
                ["--root", str(root), "--json", str(api_path), *args])
        return code, out.getvalue(), err.getvalue()

    def test_counts_from_a_saved_answer(self):
        with self.repo() as (root, api_path):
            code, out, _ = self.run_tool(root, api_path, "--write")
            self.assertEqual(code, 0)
            for line in (
                    "published models: 3",
                    "ROCmFP4 builds: 1",
                    "Lemonade list models: 2",
                    "Lemonade list repositories: 3",
                    "measured on Super Roc: 2",
                    "of d, in b: 1",
                    "of d, not in a: 0"):
                self.assertIn(line, out)

    def test_written_file_holds_the_counts_and_the_links(self):
        with self.repo() as (root, api_path):
            self.run_tool(root, api_path, "--write")
            doc = (root / "docs/MODEL-COUNTS.md").read_text()
            self.assertIn("# Model counts", doc)
            self.assertIn("Date:", doc)
            self.assertIn("| 3 |", doc)
            self.assertIn("| 1 |", doc)
            self.assertIn("| 2 |", doc)
            self.assertIn(
                "https://huggingface.co/kingjones777/Alpha-ROCmFP4-GGUF", doc)
            self.assertIn(
                "https://huggingface.co/kingjones777/Beta-GGUF", doc)
            # A linked but unmeasured row is not in d, and neither is a table
            # after the next "## " heading.
            self.assertNotIn("Other-Missing-GGUF", doc)
            self.assertNotIn("Late-ROCmFP4-GGUF", doc)

    def test_check_passes_on_the_written_files(self):
        with self.repo() as (root, api_path):
            self.run_tool(root, api_path, "--write")
            code, out, err = self.run_tool(root, api_path, "--check")
            self.assertEqual(code, 0, err)
            self.assertIn("model counts agree", out)

    def test_check_fails_when_the_readme_line_changes(self):
        with self.repo() as (root, api_path):
            self.run_tool(root, api_path, "--write")
            readme = root / "README.md"
            readme.write_text(
                readme.read_text().replace("There are 3 public",
                                           "There are 4 public"))
            code, _, err = self.run_tool(root, api_path, "--check")
            self.assertEqual(code, 1)
            self.assertIn("README line", err)

    def test_check_fails_when_the_catalog_changes(self):
        with self.repo() as (root, api_path):
            # The doc is written from a catalog that holds 3 repositories.
            self.run_tool(root, api_path, "--write")
            (root / "docs/lemonade/catalog.json").write_text(json.dumps({
                "models": {
                    "Alpha": {"checkpoints": {
                        "main": "kingjones777/Alpha-ROCmFP4-GGUF:alpha.gguf"}},
                }
            }))
            code, _, err = self.run_tool(root, api_path, "--check")
            self.assertEqual(code, 1)
            self.assertIn("Lemonade list", err)

    def test_dead_link_fails(self):
        with self.repo() as (root, api_path):
            readme = root / "README.md"
            readme.write_text(readme.read_text().replace(
                "| - | - |\n\n## Next",
                "| - | - |\n"
                "| Gamma | [file](https://huggingface.co/kingjones777/"
                "Gamma-ROCmFP4-GGUF) | 12.0 | 4.0 |\n\n## Next"))
            code, out, _ = self.run_tool(root, api_path)
            self.assertEqual(code, 1)
            self.assertIn("of d, not in a: 1", out)
            self.assertIn("Gamma-ROCmFP4-GGUF", out)

    def test_a_flat_catalog_is_read_like_the_models_key(self):
        flat = {name: entry for name, entry in CATALOG["models"].items()}
        with self.repo(catalog=flat) as (root, api_path):
            code, out, _ = self.run_tool(root, api_path)
            self.assertEqual(code, 0)
            self.assertIn("Lemonade list models: 2", out)
            self.assertIn("Lemonade list repositories: 3", out)


if __name__ == "__main__":
    unittest.main()
