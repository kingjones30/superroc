#!/usr/bin/env python3
"""CPU-only regressions for the kernel resource check."""

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "kernel_resources", ROOT / "tools/ci/check-kernel-resources.py")
RESOURCES = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RESOURCES)


class KernelResourcesTest(unittest.TestCase):
    def test_bundler_gets_one_output_per_target(self):
        targets = ["host-x86_64-unknown-linux-gnu-", "hipv4-amdgcn-amd-amdhsa--gfx1151"]
        payloads = [b"", b"device code"]
        # An unsupported compression method requires the external fallback,
        # independently of the Python version or installed zstd packages.
        blob = b"CCOB" + struct.pack("<HH", 3, 65535) + bytes(24)

        def bundler(command, **kwargs):
            if "--list" in command:
                return subprocess.CompletedProcess(command, 0, "\n".join(targets))
            outputs = [arg.removeprefix("--output=") for arg in command
                       if arg.startswith("--output=")]
            self.assertEqual(len(outputs), len(targets))
            self.assertIn("--targets=" + ",".join(targets), command)
            for output, payload in zip(outputs, payloads):
                Path(output).write_bytes(payload)
            return subprocess.CompletedProcess(command, 0)

        with mock.patch.object(RESOURCES.subprocess, "run", side_effect=bundler):
            result = RESOURCES.inflate_ccob(blob, "/hip/clang-offload-bundler")
        self.assertEqual(list(RESOURCES.bundle_entries(result)), list(zip(targets, payloads)))

    def test_hip_bundler_precedes_unrelated_path_compiler(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch.object(RESOURCES.shutil, "which", side_effect=lambda name: "/path/" + name), \
             mock.patch.object(RESOURCES.os.path, "isfile", return_value=True), \
             mock.patch.object(RESOURCES.subprocess, "run", return_value=
                               subprocess.CompletedProcess([], 0, "/hip/bin\n")):
            self.assertEqual(RESOURCES.find_bundler(None), "/hip/bin/clang-offload-bundler")

    def test_missing_explicit_bundler_fails(self):
        with mock.patch.object(RESOURCES.os.path, "isfile", return_value=False):
            with self.assertRaisesRegex(SystemExit, "offload bundler not found"):
                RESOURCES.find_bundler("/missing/bundler")


def kernel(scratch, vgpr=100, spill=0):
    return {"arch": "gfx1151", "scratch": scratch, "vgpr": vgpr, "vgpr_spill": spill, "sgpr_spill": 0}


class ScratchBudgetTest(unittest.TestCase):
    """The command on made-up kernels: `binaries` maps a path to its kernels."""

    def run_tool(self, binaries, *arguments):
        out = io.StringIO()
        with mock.patch.object(RESOURCES, "binary_kernels", side_effect=lambda path, _: binaries[path]), \
             mock.patch.object(RESOURCES, "find_bundler", return_value=None), \
             mock.patch.object(RESOURCES, "demangle", side_effect=lambda names: {n: n for n in names}), \
             mock.patch.object(sys, "argv", ["check-kernel-resources.py", *arguments]), \
             contextlib.redirect_stdout(out):
            return RESOURCES.main(), out.getvalue()

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.baseline = os.path.join(folder.name, "baseline.json")
        self.write({"attn": {"max_scratch": 64, "comment": "private array"}, "gone": {"max_scratch": 8, "comment": "old"}})

    def write(self, allow):
        Path(self.baseline).write_text(json.dumps({"default_max_scratch": 0, "allow": allow}))

    def allowances(self):
        return json.loads(Path(self.baseline).read_text())["allow"]

    def test_baseline_reports_a_new_spill(self):
        good = {"attn": kernel(64), "mlp": kernel(0)}
        self.assertEqual(self.run_tool({"new": good}, "new", "--baseline", self.baseline)[0], 0)
        for bad in ({"attn": kernel(68), "mlp": kernel(0)}, {"attn": kernel(64), "mlp": kernel(4, 256, 1)}):
            self.assertEqual(self.run_tool({"new": bad}, "new", "--baseline", self.baseline)[0], 1)

    def test_compare_fails_only_for_scratch_nobody_accepted(self):
        old = {"attn": kernel(60), "rows": kernel(100, 256, 20)}
        check = lambda cand: self.run_tool({"old": old, "new": cand}, "new", "--compare", "old", "--baseline", self.baseline)
        # Accepted in the baseline, or no more than in the old binary.
        rc, out = check({"attn": kernel(64), "rows": kernel(100, 256, 20)})
        self.assertEqual(rc, 0, out)
        # An old kernel got worse.
        rc, out = check({"attn": kernel(64), "rows": kernel(104, 256, 21)})
        self.assertEqual(rc, 1)
        self.assertIn("FAIL 104 B", out)
        # A kernel that the old binary does not have spills.
        rc, out = check({"attn": kernel(64), "rows": kernel(100, 256, 20), "tile": kernel(96, 256, 47)})
        self.assertEqual(rc, 1)
        self.assertIn("new kernel with scratch: 96 B", out)
        self.assertIn("FAIL 96 B", out)

    def test_compare_names_kernels_that_are_gone_and_fails_on_fewer_waves(self):
        old = {"attn": kernel(0, 96), "rows": kernel(0, 96), "tail": kernel(0, 96)}
        check = lambda cand: self.run_tool({"old": old, "new": cand}, "new", "--compare", "old", "--baseline", self.baseline)
        rc, out = check({"attn": kernel(0, 96), "rows": kernel(0, 96)})
        self.assertEqual(rc, 0, out)
        self.assertIn("GONE only in the base binary: tail", out)
        self.assertIn("1 kernels are gone", out)
        # 96 registers leave room for 16 waves, 160 for 9.
        slower = {"attn": kernel(0, 160), "rows": kernel(0, 96), "tail": kernel(0, 96)}
        rc, out = check(slower)
        self.assertEqual(rc, 1)
        self.assertIn("FAIL 9 waves on a compute unit, 16 in the base binary: attn", out)
        for waves, want in ((9, 0), (10, 1)):
            baseline = json.loads(Path(self.baseline).read_text())
            baseline["fewer_waves"] = {"attn": {"waves": waves, "comment": "measured with it"}}
            Path(self.baseline).write_text(json.dumps(baseline))
            self.assertEqual(check(slower)[0], want)

    def test_a_kernel_with_one_more_switch_is_the_same_kernel(self):
        gemm = lambda args, params="PKvS4_i": f"_ZN4roc4gemmILi128E{args}EEv{params}"
        old, new, on = gemm("Lb1ELb0E"), gemm("Lb1ELb0ELj0ELb0E", "PKvS4_iPKi"), gemm("Lb1ELb0ELj0ELb1E")
        self.write({old: {"max_scratch": 48, "comment": "private array"}})
        # The allowance follows the kernel, but not to the form with the new switch on.
        self.assertEqual(self.run_tool({"new": {new: kernel(48)}}, "new", "--baseline", self.baseline)[0], 0)
        self.assertEqual(self.run_tool({"new": {new: kernel(52)}}, "new", "--baseline", self.baseline)[0], 1)
        self.assertEqual(self.run_tool({"new": {on: kernel(48)}}, "new", "--baseline", self.baseline)[0], 1)
        # Two kernels fit the old name: neither gets its allowance.
        twins = {new: kernel(48), gemm("Lb1ELb0ELj0ELb0E", "PKvS4_f"): kernel(0)}
        self.assertEqual(self.run_tool({"new": twins}, "new", "--baseline", self.baseline)[0], 1)
        # Two builds: the renamed kernel is compared, not listed as new.
        for scratch, want in ((48, 0), (52, 1)):
            rc, out = self.run_tool({"old": {old: kernel(48)}, "new": {new: kernel(scratch)}}, "new", "--compare", "old")
            self.assertEqual(rc, want, out)
            self.assertIn("0 one side only", out)

    def test_a_kernel_with_a_count_of_one_is_the_same_kernel(self):
        # Two parts of a group are a kernel of their own; one part is the old kernel.
        old = "_ZN2sr4GemmILb1ELb0ELb1EEEvPKvm"
        one, two = "_ZN2sr4GemmILb1ELb0ELb1ELi1EEEvPKvm", "_ZN2sr4GemmILb1ELb0ELb1ELi2EEEvPKvm"
        self.assertEqual(RESOURCES.renamed({old: {}}, {one: {}, two: {}}), {one: old})
        # A new switch that is on is not the old kernel.
        self.assertEqual(RESOURCES.renamed({old: {}}, {"_ZN2sr4GemmILb1ELb0ELb1ELb1EEEvPKvm": {}}), {})

    def test_compare_without_baseline_fails_when_scratch_increases(self):
        old = {"rows": kernel(100)}
        for scratch, want in ((100, 0), (96, 0), (104, 1)):
            rc, _ = self.run_tool({"old": old, "new": {"rows": kernel(scratch)}}, "new", "--compare", "old")
            self.assertEqual(rc, want)

    def test_refresh_keeps_reasons_and_asks_for_new_ones(self):
        now = {"attn": kernel(48), "rows<2>": kernel(100, 256, 20), "tile": kernel(96, 256, 47)}
        before = self.allowances()
        rc, out = self.run_tool({"new": now}, "new", "--write-baseline", self.baseline)
        self.assertEqual(rc, 1)
        self.assertIn("2 new or larger allowances need a reason", out)
        self.assertEqual(self.allowances(), before)
        # One group: the other kernels stay as they were.
        self.assertEqual(self.run_tool({"new": now}, "new", "--write-baseline", self.baseline,
                                       "--only", "rows<", "--note", "measured with it")[0], 0)
        self.assertEqual(self.allowances(), dict(before, **{"rows<2>": {"max_scratch": 100, "comment": "measured with it"}}))
        self.assertEqual(self.run_tool({"new": now}, "new", "--baseline", self.baseline)[0], 1)
        # A group that does not exist is a typing error, not a success.
        with self.assertRaisesRegex(SystemExit, "no kernel"):
            self.run_tool({"new": now}, "new", "--write-baseline", self.baseline, "--only", "row<", "--note", "x")
        # The rest: an allowance shrinks and keeps its reason, a kernel that is gone leaves.
        self.assertEqual(self.run_tool({"new": now}, "new", "--write-baseline", self.baseline, "--note", "wide tile")[0], 0)
        self.assertEqual(self.allowances(), {"attn": {"max_scratch": 48, "comment": "private array"},
                                             "rows<2>": {"max_scratch": 100, "comment": "measured with it"},
                                             "tile": {"max_scratch": 96, "comment": "wide tile"}})
        self.assertEqual(self.run_tool({"new": now}, "new", "--baseline", self.baseline)[0], 0)

    def test_refresh_for_two_compilers_allows_the_larger_need(self):
        first = {"attn": kernel(48), "rows": kernel(100, 256, 20)}
        second = {"attn": kernel(56), "rows": kernel(12, 256, 3), "tile": kernel(96, 256, 47)}
        self.assertEqual(self.run_tool({"a": first, "b": second}, "a", "--also", "b",
                                       "--write-baseline", self.baseline, "--note", "both")[0], 0)
        self.assertEqual({n: e["max_scratch"] for n, e in self.allowances().items()}, {"attn": 56, "rows": 100, "tile": 96})
        for build in (first, second):
            self.assertEqual(self.run_tool({"x": build}, "x", "--baseline", self.baseline)[0], 0)

    def test_a_twin_of_a_listed_kernel_needs_its_own_reason(self):
        gemm = lambda args: f"_ZN4roc4gemmILi128E{args}EEvPKv"
        old, twin = gemm("Lb1ELb0E"), gemm("Lb1ELb0ELj0E")
        self.write({old: {"max_scratch": 48, "comment": "private array"}})
        self.assertEqual(self.run_tool({"new": {old: kernel(48), twin: kernel(48)}}, "new", "--baseline", self.baseline)[0], 1)

    def test_refresh_keeps_the_reason_of_a_renamed_kernel(self):
        gemm = lambda args, params="PKv": f"_ZN4roc4gemmILi128E{args}EEv{params}"
        old, new = gemm("Lb1ELb0E"), gemm("Lb1ELb0ELj0E", "PKvi")
        self.write({old: {"max_scratch": 48, "comment": "private array"}})
        self.assertEqual(self.run_tool({"new": {new: kernel(40)}}, "new", "--write-baseline", self.baseline)[0], 0)
        self.assertEqual(self.allowances(), {new: {"max_scratch": 40, "comment": "private array"}})


if __name__ == "__main__":
    unittest.main()
