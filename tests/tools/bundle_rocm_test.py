#!/usr/bin/env python3
"""Check the standalone runtime with small ELF libraries and no GPU."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
LIBS = ("libamdhip64.so.7", "librocblas.so.5", "libhipblaslt.so.1",
        "librocroller.so.1", "libroctx64.so.4", "libamd_comgr.so.3",
        "librocprofiler-register.so.0", "libhsa-runtime64.so.1")


@unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux ELF tools")
class BundleRocmTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rocm = self.root / "rocm"
        self.lib = self.rocm / "lib"
        self.lib.mkdir(parents=True)
        self.out = self.root / "bundle"
        self.script = self.root / "bundle-rocm.sh"
        shutil.copyfile(ROOT / "tools/release/bundle-rocm.sh", self.script)
        # Build a single forwarding call so the test needs no ROCm headers.
        (self.root / "hipblas_small.cpp").write_text(
            'extern "C" void rocblas_create_handle();\n'
            'extern "C" void hipblasCreate() { rocblas_create_handle(); }\n')
        for name in LIBS:
            self.compile_lib(name)
        for name in LIBS[:2]:
            (self.lib / name.rsplit(".", 1)[0]).symlink_to(name)
        for project in ("rocblas", "hipblaslt"):
            directory = self.lib / project / "library"
            directory.mkdir(parents=True)
            for file in ("TensileLibrary.dat", "kernel_gfx1151.co", "kernel_gfx1100.co"):
                (directory / file).touch()
        for project in ("rocblas", "hipblas", "comgr", "hsa-runtime64", "hip", "hipblaslt", "roctracer",
                        "rocprofiler-register"):
            directory = self.rocm / "share/doc" / project
            directory.mkdir(parents=True)
            shutil.copyfile(ROOT / "LICENSE", directory / "LICENSE")

    def compile_lib(self, name, *dependencies):
        source = "void rocblas_create_handle(void) {}" if name == LIBS[1] else ""
        subprocess.run(["cc", "-shared", "-fPIC", "-Wl,-soname," + name,
                        "-o", self.lib / name, "-x", "c", "-", "-x", "none",
                        "-Wl,--no-as-needed", *dependencies],
                       input=source, text=True, check=True)

    def bundle(self):
        return subprocess.run(["bash", self.script, self.out, self.rocm],
                              capture_output=True, text=True)

    def test_missing_dependency_is_named(self):
        missing = "libunbundled.so.1"
        self.compile_lib(missing)
        self.compile_lib(LIBS[-1], self.lib / missing)
        result = self.bundle()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(f"{LIBS[-1]} needs missing library {missing}", result.stderr)

    def test_chips_and_licenses(self):
        result = self.bundle()
        self.assertEqual(result.returncode, 0, result.stderr)
        for project in ("rocblas", "hipblaslt"):
            directory = self.out / project / "library"
            self.assertEqual({file.name for file in directory.iterdir()},
                             {"TensileLibrary.dat", "kernel_gfx1151.co"})
        licenses = self.out / "licenses"
        for name in (*LIBS, "libhipblas.so.3"):
            files = list(licenses.glob(name + ".LICENSE*"))
            self.assertEqual(len(files), 1, name)
            self.assertTrue(files[0].read_text().strip(), name)


if __name__ == "__main__":
    unittest.main()
