"""Run the release install check against small, local loader and GPU fixtures."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class InstallCheck(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        script = (Path(__file__).resolve().parents[3] / "install.sh").read_text()
        for name in ("opt/rocm", "proc/meminfo", "sys/class/kfd"):
            script = script.replace("/" + name, "./" + name)
        (self.root / "check").write_text(script)
        for name in ("opt/rocm/.info", "proc", "bin"):
            (self.root / name).mkdir(parents=True)
        (self.root / "proc/meminfo").write_text("MemTotal: 32000000 kB\n")
        self.exec_file("rocminfo", "echo 'Name: gfx1151'")
        self.exec_file("superroc", 'echo "$VERSION_TEXT"; exit "$VERSION_RC"')
        self.exec_file("ldd", 'echo called >> calls; echo "$DEPS"; exit "$LD_RC"')

    def exec_file(self, name, text):
        dest = self.root / "bin" / name
        dest.write_text("#!/bin/sh\n" + text + "\n")
        dest.chmod(0o755)

    def check(self, expected, version="7.2.4", deps=None, version_rc=0,
              version_text="Super Roc 0.27.1", ld_rc=0):
        (self.root / "opt/rocm/.info/version").write_text(version + "\n")
        (self.root / "calls").write_text("")
        if deps is None:
            deps = "libamdhip64.so.7 => /opt/rocm/lib/libamdhip64.so.7 (0x1)"
        env = dict(os.environ, PATH=f"{self.root}/bin:{os.environ['PATH']}",
                   DEPS=deps, LD_RC=str(ld_rc), VERSION_TEXT=version_text,
                   VERSION_RC=str(version_rc))
        result = subprocess.run(["sh", "check", "bin"], env=env, cwd=self.root,
                                capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        self.assertEqual((self.root / "calls").read_text(), "called\n")
        return result.stdout

    def test_supported_runtime(self):
        for version in ("7.2", "7.2.4", "7.2.4-1"):
            with self.subTest(version=version):
                self.assertIn("4/4 PASS", self.check(0, version=version))

    def test_wrong_runtime(self):
        self.assertIn("[2/4] FAIL", self.check(1, version="7.20.1"))

    def test_unresolved_hip(self):
        result = self.check(1, deps="libamdhip64.so.7 => not found")
        self.assertIn("[2/4] FAIL", result)
        self.assertIn("[3/4] FAIL", result)

    def test_loader_diagnostics(self):
        for args in (dict(deps=""), dict(ld_rc=1), dict(version_rc=1),
                     dict(version_text="cannot start"), dict(deps="not a dynamic executable")):
            with self.subTest(**args):
                self.assertIn("[3/4] FAIL", self.check(1, **args))

    def test_missing_dependency(self):
        deps = "libamdhip64.so.7 => /lib/hip (0x1)\nlibcrypto.so.3 => not found"
        result = self.check(1, deps=deps, version_rc=127)
        self.assertIn("[2/4] PASS", result)
        self.assertIn("1 resolved", result)
        self.assertIn("libssl3t64", result)
