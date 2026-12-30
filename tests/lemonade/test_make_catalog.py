import importlib.util
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]


def load(name):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "tools" / "lemonade" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


make_catalog = load("make_catalog")
check_catalog = load("check_catalog")


class MakeCatalogTest(unittest.TestCase):
    def entry(self, file_name):
        return {"name": "M", "repo": "o/r", "file": file_name, "mmproj": None,
                "draft": None, "labels": ["chat"], "size_gb": 1.0,
                "superroc_args": ["-t", "0"]}

    def test_single_file_checkpoint(self):
        catalog, args = make_catalog.build([self.entry("M-Q4.gguf")])
        self.assertEqual(catalog["M"]["checkpoints"]["main"], "o/r:M-Q4.gguf")
        self.assertEqual(args, {"M-Q4.gguf": ["-t", "0"]})

    def test_split_file_checkpoint_is_the_name_lemonade_gives(self):
        entry = dict(self.entry("M-Q4_0-X-00001-of-00002.gguf"), variant="Q4_0")
        catalog, args = make_catalog.build([entry])
        self.assertEqual(catalog["M"]["checkpoints"]["main"], "o/r:Q4_0")
        # The launcher sees the first part's file name.
        self.assertEqual(args, {"M-Q4_0-X-00001-of-00002.gguf": ["-t", "0"]})

    def test_split_file_without_its_name_is_refused(self):
        with self.assertRaises(SystemExit):
            make_catalog.build([self.entry("M-Q4-00001-of-00002.gguf")])


class CheckCatalogTest(unittest.TestCase):
    def files(self, checkpoint, *names):
        return check_catalog.files_of(checkpoint, list(names))

    def test_split_file(self):
        parts = ["M-Q4_0-X-00001-of-00002.gguf", "M-Q4_0-X-00002-of-00002.gguf"]
        self.assertEqual(self.files("Q4_0", "mmproj-M.gguf", *parts), parts)
        # The full name finds nothing, one part's name only that part.
        for name in ("M-Q4_0-X", parts[0], parts[0][:-5]):
            with self.assertRaises(check_catalog.Wrong):
                self.files(name, *parts)

    def test_two_files_of_one_quantization_are_named_after_the_file(self):
        parts = ["M-Q4_0-X-00001-of-00002.gguf", "M-Q4_0-X-00002-of-00002.gguf"]
        names = ["M-Q4_0-Y.gguf", *parts]
        with self.assertRaises(check_catalog.Wrong):
            self.files("Q4_0", *names)
        self.assertEqual(self.files(parts[0][:-5], *names), parts)

    def test_single_file(self):
        self.assertEqual(self.files("M-Q4.gguf", "M-Q4.gguf"), ["M-Q4.gguf"])
        with self.assertRaises(check_catalog.Wrong):
            self.files("N.gguf", "M-Q4.gguf")


if __name__ == "__main__":
    unittest.main()
