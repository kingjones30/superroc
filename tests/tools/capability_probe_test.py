#!/usr/bin/env python3
"""CPU-only regressions for the NPU capability probe.

The probe must parse saved text correctly, must report the blocked state on a
machine whose IOMMU is off, must report a missing NPU as missing, and must
never contain anything that writes to the system.
"""

import importlib.util
import io
import json
import re
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROBE_PATH = ROOT / "tools" / "npu" / "capability_probe.py"
FIXTURES = ROOT / "tests" / "tools" / "fixtures" / "npu_capability"

SPEC = importlib.util.spec_from_file_location("capability_probe", PROBE_PATH)
PROBE = importlib.util.module_from_spec(SPEC)
sys.modules["capability_probe"] = PROBE
SPEC.loader.exec_module(PROBE)


class ParseTest(unittest.TestCase):
    def test_cmdline_finds_amd_iommu(self):
        parsed = PROBE.parse_cmdline(
            "BOOT_IMAGE=/vmlinuz-7.0.0-34-generic root=/dev/mapper/x ro "
            "amd_iommu=off amdgpu.sg_display=0 ttm.pages_limit=33554432"
        )
        self.assertEqual(parsed["amd_iommu"], "off")
        self.assertIsNone(parsed["iommu"])
        self.assertIn("ttm.pages_limit=33554432", parsed["flags"])

    def test_cmdline_without_iommu_settings(self):
        parsed = PROBE.parse_cmdline("BOOT_IMAGE=/vmlinuz-6.8.0-138-generic ro quiet")
        self.assertIsNone(parsed["amd_iommu"])
        self.assertIsNone(parsed["iommu"])

    def test_lspci_finds_the_signal_processing_device(self):
        text = (
            "c6:00.1 Signal processing controller [1180]: Advanced Micro Devices, "
            "Inc. [AMD] Device [1022:17f0] (rev 11)\n"
            "\tSubsystem: Advanced Micro Devices, Inc. [AMD] Device [1022:17f0]\n"
            "\tKernel driver in use: amdxdna\n"
            "\tKernel modules: amdxdna\n"
            "c5:00.0 VGA compatible controller [0300]: Advanced Micro Devices, Inc. "
            "[AMD/ATI] Device [1022:1586] (rev 00)\n"
            "\tKernel driver in use: amdgpu\n"
        )
        devices = PROBE.parse_lspci(text)
        self.assertEqual(len(devices), 2)
        npu = devices[0]
        self.assertEqual(npu["slot"], "c6:00.1")
        self.assertEqual(npu["class_code"], "1180")
        self.assertEqual(npu["vendor_id"], "1022")
        self.assertEqual(npu["device_id"], "17f0")
        self.assertEqual(npu["revision"], "11")
        self.assertEqual(npu["driver"], "amdxdna")
        self.assertEqual(devices[1]["class_code"], "0300")

    def test_kernel_log_counts_sva_bind_failures(self):
        text = (
            "Sep 27 19:48:06 amdaimax2 kernel: amdxdna 0000:c6:00.1: [drm] Load firmware "
            "amdnpu/17f0_11/npu_7.sbin\n"
            "Sep 27 19:48:08 amdaimax2 kernel: [drm] Initialized amdxdna_accel_driver 0.7.0 "
            "for 0000:c6:00.1 on minor 0\n"
            "Oct 27 01:04:50 amdaimax2 kernel: amdxdna 0000:c6:00.1: [drm] *ERROR* "
            "amdxdna_drm_open: SVA bind device failed, ret -19\n"
            "Oct 27 01:06:36 amdaimax2 kernel: amdxdna 0000:c6:00.1: [drm] *ERROR* "
            "amdxdna_drm_open: SVA bind device failed, ret -19\n"
        )
        parsed = PROBE.parse_kernel_log(text)
        self.assertEqual(parsed["sva_bind_failures"], 2)
        self.assertEqual(parsed["sva_bind_ret"], "-19")
        self.assertTrue(parsed["driver_initialized"])
        self.assertEqual(parsed["firmware_loaded"], "amdnpu/17f0_11/npu_7.sbin")

    def test_id_output_groups_are_names(self):
        parsed = PROBE.parse_id_output(
            "uid=1000(user) gid=1000(user) groups=1000(user),4(adm),993(render)"
        )
        self.assertEqual(parsed["user"], "user")
        self.assertIn("render", parsed["groups"])
        self.assertIn("adm", parsed["groups"])

    def test_iommu_group_listing_ignores_comments_and_totals(self):
        parsed = PROBE.parse_iommu_groups("# comment\ntotal 0\n0\n1\n")
        self.assertEqual(parsed, ["0", "1"])

    def test_device_listing_reads_mode_owner_and_numbers(self):
        parsed = PROBE.parse_device_listing(
            "# comment\ntotal 0\ncrw-rw---- 1 root render 261, 0 Sep 30 04:53 accel0\n"
        )
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["name"], "accel0")
        self.assertEqual(parsed[0]["mode"], "crw-rw----")
        self.assertEqual(parsed[0]["owner"], "root")
        self.assertEqual(parsed[0]["group"], "render")
        self.assertEqual(parsed[0]["major"], 261)

    def test_xrt_version(self):
        self.assertEqual(
            PROBE.parse_xrt_version("XRT build version: 2.21.75\nBuild hash: \n"),
            "2.21.75",
        )
        self.assertIsNone(PROBE.parse_xrt_version("bash: xrt-smi: command not found"))


class FixtureProbeTest(unittest.TestCase):
    def test_blocked_machine_reports_the_sva_iommu_cause(self):
        report = PROBE.probe_fixture(FIXTURES / "blocked_iommu_off")
        self.assertTrue(report.device_present)
        self.assertTrue(report.driver_loaded)
        self.assertEqual(report.pci_slot, "c6:00.1")
        self.assertEqual(report.pci_device_id, "17f0")
        self.assertEqual(report.device_node, "/dev/accel/accel0")
        self.assertEqual(report.xrt_version, "2.21.75")
        self.assertEqual(report.iommu_group_count, 0)
        self.assertIsNone(report.device_iommu_group)
        self.assertFalse(report.open_ok)
        reason = PROBE.blocked_reason(report)
        self.assertIsNotNone(reason)
        self.assertIn("amd_iommu=off", reason)
        self.assertIn("IOMMU group", reason)
        self.assertIn("ENODEV", reason)

    def test_machine_without_an_npu_reports_it_absent(self):
        report = PROBE.probe_fixture(FIXTURES / "no_npu")
        self.assertFalse(report.device_present)
        self.assertFalse(report.driver_loaded)
        reason = PROBE.blocked_reason(report)
        self.assertIsNotNone(reason)
        self.assertIn("no NPU device is present", reason)

    def test_machine_with_a_working_npu_reports_ready(self):
        """The other state of the same hardware: the IOMMU is on and the
        device opens. The probe must not report a blocker there."""
        report = PROBE.probe_fixture(FIXTURES / "npu_working")
        self.assertTrue(report.device_present)
        self.assertTrue(report.driver_loaded)
        self.assertTrue(report.open_ok)
        self.assertIsNone(report.open_error)
        self.assertEqual(report.iommu_group_count, 32)
        self.assertEqual(report.device_iommu_group, "0")
        self.assertEqual(report.cmdline_flags["amd_iommu"], "on")
        self.assertEqual(report.cmdline_flags["iommu"], "pt")
        self.assertIsNone(PROBE.blocked_reason(report))

    def test_working_machine_prints_no_blocked_line(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = PROBE.main(["--fixture", str(FIXTURES / "npu_working")])
        self.assertEqual(code, 0)
        output = buffer.getvalue()
        self.assertNotIn(PROBE.BLOCKED_PREFIX, output)
        self.assertIn("OK:", output)

    def test_probe_exits_zero_and_prints_one_blocked_line(self):
        expectations = {
            "blocked_iommu_off": ("SVA", "shared virtual addressing"),
            "no_npu": ("no NPU device is present",),
        }
        for name, needles in expectations.items():
            with self.subTest(fixture=name):
                buffer = io.StringIO()
                with redirect_stdout(buffer):
                    code = PROBE.main(["--fixture", str(FIXTURES / name)])
                self.assertEqual(code, 0)
                output = buffer.getvalue()
                blocked = [
                    line for line in output.splitlines() if line.startswith(PROBE.BLOCKED_PREFIX)
                ]
                self.assertEqual(len(blocked), 1, output)
                # Assert on the blocked line itself: appending the searched
                # phrase to the haystack would make the assertion vacuous.
                self.assertTrue(any(n in blocked[0] for n in needles), blocked[0])

    def test_failed_open_recorded_in_xrt_is_not_usable(self):
        report = PROBE.probe_fixture(FIXTURES / "blocked_open_eacces")
        self.assertTrue(report.device_present)
        self.assertTrue(report.driver_loaded)
        self.assertEqual(report.device_node, "/dev/accel/accel0")
        self.assertFalse(report.open_ok)
        self.assertIn("Permission denied", report.open_error)
        self.assertFalse(report.usable)
        reason = PROBE.blocked_reason(report)
        self.assertIsNotNone(reason)
        self.assertIn("Permission denied", reason)

    def test_snapshot_without_an_open_record_is_not_usable(self):
        # An xrt-smi snapshot that lists only the version does not prove the
        # device opens; the probe must treat it as "no recorded open".
        node = "/dev/accel/accel0"
        parsed = PROBE.parse_xrt_open(
            "XRT build version: 2.21.75\nBuild hash:\n", node)
        self.assertEqual(parsed, (False, None, "no recorded open"))
        self.assertEqual(
            PROBE.parse_xrt_open(
                "# open /dev/accel/accel0: ok (read-only open)", node),
            (True, None, None),
        )
        failed_ok, failed_errno, failed_message = PROBE.parse_xrt_open(
            "[xrt-smi] ERROR: Open /dev/accel/accel0 failed (err=-19): "
            "No such device",
            node,
        )
        self.assertFalse(failed_ok)
        self.assertEqual(failed_errno, 19)
        self.assertIn("No such device", failed_message)

    def test_open_error_after_success_wins(self):
        # Every line is scanned: an error recorded after an ok annotation is
        # the truth (xrt-smi can print the version and then fail to open).
        parsed = PROBE.parse_xrt_open(
            "# open /dev/accel/accel0: ok (read-only open)\n"
            "[xrt-smi] ERROR: Open /dev/accel/accel0 failed (err=-13): "
            "Permission denied\n",
            "/dev/accel/accel0",
        )
        self.assertFalse(parsed[0])
        self.assertEqual(parsed[1], 13)
        self.assertIn("Permission denied", parsed[2])

    def test_open_success_for_another_node_does_not_count(self):
        # A snapshot that opened a different accel node says nothing about
        # the node the report describes.
        parsed = PROBE.parse_xrt_open(
            "# open /dev/accel/accel1: ok (read-only open)\n",
            "/dev/accel/accel0",
        )
        self.assertEqual(parsed, (False, None, "no recorded open"))

    def test_live_open_annotation_round_trips(self):
        # probe_live records its own read-only open with this annotation, so
        # a saved live snapshot is self-describing.
        node = "/dev/accel/accel0"
        ok_line = PROBE.format_xrt_open_annotation(node, True, None, None)
        self.assertEqual(PROBE.parse_xrt_open(ok_line, node), (True, None, None))
        error_line = PROBE.format_xrt_open_annotation(
            node, False, 13, "Permission denied")
        parsed = PROBE.parse_xrt_open(error_line, node)
        self.assertFalse(parsed[0])
        self.assertEqual(parsed[1], 13)
        self.assertIn("Permission denied", parsed[2])

    def test_vfio_bound_device_is_not_driver_loaded(self):
        report = PROBE.probe_fixture(FIXTURES / "blocked_vfio")
        self.assertTrue(report.device_present)
        self.assertFalse(report.driver_loaded)
        self.assertFalse(report.usable)
        reason = PROBE.blocked_reason(report)
        self.assertIsNotNone(reason)
        self.assertIn("amdxdna driver is not loaded", reason)

    def test_json_usable_is_false_for_every_blocked_fixture(self):
        blocked = ("blocked_iommu_off", "no_npu", "blocked_open_eacces", "blocked_vfio")
        for name in blocked:
            with self.subTest(fixture=name):
                buffer = io.StringIO()
                with redirect_stdout(buffer):
                    code = PROBE.main(["--fixture", str(FIXTURES / name), "--json"])
                self.assertEqual(code, 0)
                data = json.loads(buffer.getvalue())
                self.assertFalse(data["usable"], data)
                self.assertIsNotNone(data["blocked_reason"], data)

    def test_json_usable_is_true_for_the_working_fixture(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = PROBE.main(["--fixture", str(FIXTURES / "npu_working"), "--json"])
        self.assertEqual(code, 0)
        data = json.loads(buffer.getvalue())
        self.assertTrue(data["usable"], data)
        self.assertIsNone(data["blocked_reason"], data)

    def test_probe_exits_zero_on_this_machine(self):
        """The live probe must run anywhere and must not raise."""
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = PROBE.main([])
        self.assertEqual(code, 0)
        self.assertTrue(buffer.getvalue().strip())


class ReadOnlyTest(unittest.TestCase):
    """The probe must never contain anything that changes the system."""

    def test_source_has_no_write_or_privilege_operations(self):
        source = PROBE_PATH.read_text(encoding="utf-8")
        forbidden = [
            r"\bsudo\b",
            r"\bmodprobe\b",
            r"\brmmod\b",
            r"\bsysctl\b",
            r"\bchown\b",
            r"\bchmod\b",
            r"\bsetpci\b",
            r"\bupdate-grub\b",
            r"\breboot\b",
            r"\bshutdown\b",
            r"mkfs",
            r"\bos\.remove\b",
            r"\bshutil\.rmtree\b",
            r"O_WRONLY",
            r"O_RDWR",
            r"\bwrite\s*\(",
        ]
        for pattern in forbidden:
            with self.subTest(pattern=pattern):
                self.assertIsNone(
                    re.search(pattern, source),
                    f"capability_probe.py must not contain {pattern!r}",
                )

    def test_probe_only_opens_the_device_read_only(self):
        source = PROBE_PATH.read_text(encoding="utf-8")
        self.assertIn("os.O_RDONLY", source)
        self.assertNotIn("O_WRONLY", source)


if __name__ == "__main__":
    unittest.main()
