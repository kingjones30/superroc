#!/usr/bin/env python3
"""capability_probe.py — read-only capability probe for the XDNA NPU.

Reports what the local machine can tell us about an AMD XDNA (XDNA2) NPU:
driver presence, device node, PCI id and revision, firmware files, XRT
version, IOMMU group state, render-group membership, and whether opening the
device actually succeeds.

The probe never writes to the system. It reads /proc, /sys and /dev metadata,
optionally runs ``xrt-smi --version`` and ``journalctl -k`` (both read-only),
and opens the device node read-only to see whether the open succeeds. It never
runs a privileged command, never loads or unloads a kernel module, never
writes to a device, and never touches a clock.

When the NPU cannot be used the probe prints exactly one line starting with
``BLOCKED:`` naming the reason and the cause, and exits 0. A machine with no
NPU at all is also reported (as absent) and exits 0.

Usage:
    python3 tools/npu/capability_probe.py                # probe this machine
    python3 tools/npu/capability_probe.py --json         # machine-readable
    python3 tools/npu/capability_probe.py --fixture DIR  # probe saved text
"""

from __future__ import annotations

import argparse
import errno
import grp
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

BLOCKED_PREFIX = "BLOCKED: "

# PCI class 0x1180 is "Signal processing controller" — the class the amdxdna
# driver binds to. The XDNA NPU sits on this class.
SIGNAL_PROCESSING_CLASS = 0x1180

# Directories the probe reads. None of them is ever written to.
SYSFS_PCI_DEVICES = Path("/sys/bus/pci/devices")
SYSFS_ACCEL_CLASS = Path("/sys/class/accel")
SYSFS_IOMMU_GROUPS = Path("/sys/kernel/iommu_groups")
DEV_ACCEL = Path("/dev/accel")
FIRMWARE_ROOT = Path("/lib/firmware/amdnpu")
PROC_CMDLINE = Path("/proc/cmdline")
PROC_MODULES = Path("/proc/modules")


# --------------------------------------------------------------------------
# Parsing helpers. Each takes saved text and returns plain data, so every
# parser is unit-testable without the machine it came from.
# --------------------------------------------------------------------------


def parse_cmdline(text: str) -> Dict[str, object]:
    """Split a kernel command line into its flags."""
    flags: List[str] = []
    for token in text.split():
        if "=" in token:
            key, value = token.split("=", 1)
            flags.append(f"{key}={value}")
        else:
            flags.append(token)
    amd_iommu = None
    iommu = None
    for flag in flags:
        if flag.startswith("amd_iommu="):
            amd_iommu = flag.split("=", 1)[1]
        elif flag.startswith("iommu="):
            iommu = flag.split("=", 1)[1]
    return {"flags": flags, "amd_iommu": amd_iommu, "iommu": iommu}


def parse_lspci(text: str) -> List[Dict[str, str]]:
    """Parse ``lspci -nnk`` output into one record per device."""
    devices: List[Dict[str, str]] = []
    current: Optional[Dict[str, str]] = None
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line:
            continue
        if re.match(r"^(?:[0-9a-f]{4}:)?[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f]\s", line):
            slot = line.split()[0]
            rest = line[len(slot):].strip()
            match = re.match(
                r"(?P<cls>[^:]+?)\s*\[(?P<cc>[0-9a-fA-F]{4})\]:\s*"
                r"(?P<vendor>.*?)\s*\[(?P<vid>[0-9a-fA-F]{4}):(?P<did>[0-9a-fA-F]{4})\]"
                r"(?:\s*\(rev\s*(?P<rev>[0-9a-fA-F]+)\))?",
                rest,
            )
            current = {
                "slot": slot,
                "class": match.group("cls") if match else "",
                "class_code": match.group("cc") if match else "",
                "vendor": match.group("vendor") if match else "",
                "vendor_id": match.group("vid") if match else "",
                "device_id": match.group("did") if match else "",
                "revision": match.group("rev") if match else "",
                "driver": "",
            }
            devices.append(current)
        elif current is not None:
            stripped = line.strip()
            if stripped.startswith("Kernel driver in use:"):
                current["driver"] = stripped.split(":", 1)[1].strip()
            elif stripped.startswith("Kernel modules:"):
                current["modules"] = stripped.split(":", 1)[1].strip()
    return devices


def parse_pci_sysfs(text: str) -> Dict[str, str]:
    """Parse a flat ``key: value`` sysfs dump of one PCI device."""
    fields: Dict[str, str] = {}
    for raw in text.splitlines():
        if ":" not in raw:
            continue
        key, value = raw.split(":", 1)
        fields[key.strip()] = value.strip()
    return fields


def parse_lsmod(text: str) -> List[str]:
    """Return the names of loaded kernel modules."""
    modules: List[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        modules.append(line.split()[0])
    return modules


def parse_module_params(text: str) -> Dict[str, str]:
    """Parse ``cat /sys/module/<name>/parameters/*`` style text."""
    params: Dict[str, str] = {}
    for raw in text.splitlines():
        if ":" not in raw:
            continue
        key, value = raw.split(":", 1)
        params[key.strip()] = value.strip()
    return params


def parse_device_listing(text: str) -> List[Dict[str, object]]:
    """Parse an ``ls -l`` listing of character-device nodes."""
    entries: List[Dict[str, object]] = []
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip():
            continue
        if line.lstrip().startswith("#") or line.lstrip().startswith("total"):
            continue
        parts = line.split()
        if len(parts) < 9:
            continue
        mode = parts[0]
        owner = parts[2]
        group = parts[3]
        name = parts[-1]
        major = minor = None
        match = re.search(r"(\d+),\s*(\d+)", line)
        if match:
            major, minor = int(match.group(1)), int(match.group(2))
        entries.append(
            {
                "name": name,
                "mode": mode,
                "owner": owner,
                "group": group,
                "major": major,
                "minor": minor,
            }
        )
    return entries


def parse_firmware_listing(text: str) -> List[str]:
    """Return the firmware file paths found in a ``find``-style listing."""
    files: List[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("/"):
            files.append(line)
    return files


def parse_iommu_groups(text: str) -> List[str]:
    """Return the IOMMU group names present on the machine."""
    groups: List[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("total"):
            continue
        groups.append(line)
    return groups


def parse_id_output(text: str) -> Dict[str, object]:
    """Parse the output of ``id`` into the user and its groups."""
    groups: List[str] = []
    user = ""
    match = re.search(r"uid=(\d+)\(([^)]*)\)", text)
    uid = int(match.group(1)) if match else None
    if match:
        user = match.group(2)
    group_match = re.search(r"groups=(.*)", text)
    if group_match:
        for token in group_match.group(1).replace("\n", " ").split(","):
            token = token.strip()
            if not token:
                continue
            name_match = re.match(r"\d+\(([^)]*)\)$", token)
            groups.append(name_match.group(1) if name_match else token)
    return {"user": user, "uid": uid, "groups": groups}


def parse_xrt_version(text: str) -> Optional[str]:
    """Extract the XRT build version from ``xrt-smi --version`` output."""
    match = re.search(r"XRT build version:\s*(\S+)", text)
    return match.group(1) if match else None


_XRT_OPEN_OK = re.compile(
    r"^\s*#\s*open\s+(?P<node>\S+)\s*:\s*ok\b", re.IGNORECASE
)
_XRT_OPEN_ERROR = re.compile(
    r"xrt-smi\]\s*ERROR:\s*Open\s+(?P<node>\S+)\s+failed\s*"
    r"\(err=(?P<errno>-?\d+)\)(?::\s*(?P<message>.*))?",
    re.IGNORECASE,
)


def parse_xrt_open(
    text: str, device_node: str
) -> Tuple[bool, Optional[int], Optional[str]]:
    """Interpret the device-open result recorded in a saved xrt-smi snapshot.

    A fixture records one of three states: an ``xrt-smi`` error while opening
    the device node, an explicit success annotation from the read-only open
    taken with the snapshot, or nothing about opening at all. Every line is
    scanned, and any recorded open error wins over a success annotation even
    when the error follows it. A success counts only when it names the device
    node the rest of the report describes; a success for another node says
    nothing about this one. Merely listing the XRT version does not prove the
    device opens, so a snapshot without a matching record is treated as "no
    recorded open" and the device is not usable. Returns
    ``(open_ok, errno, message)``.
    """
    open_ok = False
    for line in text.splitlines():
        error = _XRT_OPEN_ERROR.search(line)
        if error:
            recorded = int(error.group("errno"))
            message = (error.group("message") or "").strip()
            if message:
                return False, abs(recorded), (
                    f"{message} (from the saved xrt-smi output)")
            return False, abs(recorded), (
                "open failed (from the saved xrt-smi output)")
        success = _XRT_OPEN_OK.search(line)
        if success and device_node and success.group("node") == device_node:
            open_ok = True
    if open_ok:
        return True, None, None
    return False, None, "no recorded open"


def format_xrt_open_annotation(
    device_node: str,
    open_ok: bool,
    errno_value: Optional[int],
    message: Optional[str],
) -> str:
    """Render the provenance line ``parse_xrt_open`` reads back.

    A live capture can record the result of its own read-only open with this
    helper, so the saved text is self-describing: the probe that consumes it
    does not have to guess whether the device opened.
    """
    if open_ok:
        return f"# open {device_node}: ok (read-only open)"
    if errno_value is not None:
        return (
            f"[xrt-smi] ERROR: Open {device_node} failed (err=-{errno_value})"
            f": {message or 'open failed'}"
        )
    return ""


def parse_kernel_log(text: str) -> Dict[str, object]:
    """Summarise the amdxdna messages in a kernel log."""
    sva_errors = re.findall(r"amdxdna_drm_open: SVA bind device failed, ret (-?\d+)", text)
    initialized = re.findall(r"Initialized amdxdna_accel_driver", text)
    firmware = re.findall(r"Load firmware (\S+)", text)
    other_errors = [
        line.strip()
        for line in text.splitlines()
        if "amdxdna" in line and "*ERROR*" in line and "SVA bind device failed" not in line
    ]
    return {
        "sva_bind_failures": len(sva_errors),
        "sva_bind_ret": sva_errors[-1] if sva_errors else None,
        "driver_initialized": bool(initialized),
        "firmware_loaded": firmware[0] if firmware else None,
        "other_errors": other_errors[:5],
    }


def blocked_reason(report: "Report") -> Optional[str]:
    """Return the single reason the NPU cannot be used, or None if it can.

    The reason names the cause, not just the symptom.
    """
    if not report.device_present:
        return "no NPU device is present on this machine (no PCI device of class 1180)"
    if not report.driver_loaded:
        return (
            "the amdxdna driver is not loaded "
            f"(device {report.pci_slot} found, driver module absent)"
        )
    if not report.device_node:
        return f"the driver is loaded but no device node exists under /dev/accel for {report.pci_slot}"
    if report.open_error is not None and report.open_errno == errno.ENODEV:
        if report.iommu_group_count == 0 or not report.device_iommu_group:
            cmd = report.cmdline_flags.get("amd_iommu")
            if cmd == "off":
                cause = "the kernel was booted with amd_iommu=off, so there are no IOMMU groups"
            elif cmd is None:
                cause = (
                    "the device has no IOMMU group, so shared virtual addressing cannot be bound "
                    "(no amd_iommu setting on the kernel command line)"
                )
            else:
                cause = (
                    f"the device has no IOMMU group (amd_iommu={cmd} on the kernel command line), "
                    "so shared virtual addressing cannot be bound"
                )
            return (
                f"opening {report.device_node} failed with ENODEV: the amdxdna driver binds "
                f"shared virtual addressing at open time, which needs an IOMMU group, and {cause}"
            )
        return (
            f"opening {report.device_node} failed with ENODEV even though IOMMU group "
            f"{report.device_iommu_group} exists"
        )
    if report.open_error is not None:
        return f"opening {report.device_node} failed: {report.open_error}"
    if not report.firmware_files:
        return f"no firmware files for the NPU chip/revision under {FIRMWARE_ROOT}"
    return None


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------


@dataclass
class Report:
    host: str = ""
    kernel: str = ""
    driver_loaded: bool = False
    driver_modules: List[str] = field(default_factory=list)
    device_present: bool = False
    pci_slot: str = ""
    pci_class: str = ""
    pci_vendor_id: str = ""
    pci_device_id: str = ""
    pci_revision: str = ""
    device_node: str = ""
    device_node_mode: str = ""
    device_node_owner: str = ""
    device_node_group: str = ""
    device_node_accessible: bool = False
    firmware_files: List[str] = field(default_factory=list)
    firmware_loaded: Optional[str] = None
    xrt_version: Optional[str] = None
    xrt_snapshot: Optional[str] = None
    iommu_group_count: int = 0
    device_iommu_group: Optional[str] = None
    cmdline_flags: Dict[str, object] = field(default_factory=dict)
    user: str = ""
    user_groups: List[str] = field(default_factory=list)
    in_render_group: bool = False
    open_ok: bool = False
    open_errno: Optional[int] = None
    open_error: Optional[str] = None
    kernel_log: Dict[str, object] = field(default_factory=dict)

    @property
    def usable(self) -> bool:
        # Every blocking fact counts, not only the open result: a report whose
        # device, driver or node is missing is not usable even if some earlier
        # step happened to record a successful open.
        return (
            self.open_ok
            and self.open_error is None
            and blocked_reason(self) is None
            and self.device_present
            and self.driver_loaded
            and bool(self.device_node)
        )

    def to_json(self) -> Dict[str, object]:
        data = dict(self.__dict__)
        data["usable"] = self.usable
        data["blocked_reason"] = blocked_reason(self)
        return data


# --------------------------------------------------------------------------
# Live probing. Every function here only reads.
# --------------------------------------------------------------------------


def _run_readonly(cmd: Sequence[str], timeout: float = 20.0) -> Optional[str]:
    """Run a read-only command and return its stdout, or None on failure."""
    try:
        proc = subprocess.run(
            list(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.decode("utf-8", "replace")


def _run_readonly_merged(cmd: Sequence[str], timeout: float = 20.0) -> Optional[str]:
    """Run a read-only command and return stdout+stderr, whatever the exit code.

    ``xrt-smi --version`` prints the version and then fails while trying to
    open the device, so its exit code cannot be used to decide success.
    """
    try:
        proc = subprocess.run(
            list(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout.decode("utf-8", "replace")


def _read_text(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def live_cmdline() -> str:
    return _read_text(PROC_CMDLINE) or ""


def live_modules() -> List[str]:
    text = _read_text(PROC_MODULES)
    if text is None:
        return []
    return parse_lsmod(text)


def live_pci_devices() -> List[Dict[str, str]]:
    """Describe every PCI device on the bus from sysfs."""
    devices: List[Dict[str, str]] = []
    try:
        entries = sorted(SYSFS_PCI_DEVICES.iterdir())
    except OSError:
        return devices
    for entry in entries:
        vendor = _read_text(entry / "vendor")
        device = _read_text(entry / "device")
        revision = _read_text(entry / "revision")
        pci_class = _read_text(entry / "class")
        if vendor is None or device is None:
            continue
        driver_link = entry / "driver"
        driver = ""
        try:
            driver = os.path.basename(os.readlink(str(driver_link)))
        except OSError:
            driver = ""
        iommu_group = ""
        group_link = entry / "iommu_group"
        try:
            iommu_group = os.path.basename(os.readlink(str(group_link)))
        except OSError:
            iommu_group = ""
        devices.append(
            {
                "slot": entry.name,
                "vendor_id": vendor.strip().replace("0x", ""),
                "device_id": device.strip().replace("0x", ""),
                "revision": (revision or "").strip().replace("0x", ""),
                "class": (pci_class or "").strip().replace("0x", ""),
                "driver": driver,
                "iommu_group": iommu_group,
            }
        )
    return devices


def live_accel_nodes() -> List[Dict[str, object]]:
    """Describe the /dev/accel nodes and the sysfs class entries behind them."""
    nodes: List[Dict[str, object]] = []
    try:
        entries = sorted(SYSFS_ACCEL_CLASS.iterdir())
    except OSError:
        entries = []
    for entry in entries:
        dev_text = _read_text(entry / "dev")
        major = minor = None
        if dev_text:
            parts = dev_text.strip().split(":")
            if len(parts) == 2:
                major, minor = int(parts[0]), int(parts[1])
        node_path = DEV_ACCEL / entry.name
        mode = owner = group = ""
        try:
            stat = os.stat(str(node_path))
            mode = oct(stat.st_mode & 0o7777)
            try:
                group = grp.getgrgid(stat.st_gid).gr_name
            except KeyError:
                group = str(stat.st_gid)
            try:
                import pwd

                owner = pwd.getpwuid(stat.st_uid).pw_name
            except KeyError:
                owner = str(stat.st_uid)
        except OSError:
            pass
        device_link = entry / "device"
        slot = ""
        try:
            slot = os.path.basename(os.readlink(str(device_link)))
        except OSError:
            slot = ""
        nodes.append(
            {
                "name": entry.name,
                "path": str(node_path),
                "major": major,
                "minor": minor,
                "mode": mode,
                "owner": owner,
                "group": group,
                "slot": slot,
                "accessible": os.access(str(node_path), os.R_OK),
            }
        )
    return nodes


def live_firmware_files() -> List[str]:
    """List the firmware files present under /lib/firmware/amdnpu."""
    files: List[str] = []
    if not FIRMWARE_ROOT.is_dir():
        return files
    for root, _dirs, names in os.walk(str(FIRMWARE_ROOT)):
        for name in sorted(names):
            files.append(os.path.join(root, name))
    return sorted(files)


def live_iommu_groups() -> List[str]:
    try:
        return sorted(p.name for p in SYSFS_IOMMU_GROUPS.iterdir())
    except OSError:
        return []


def live_xrt_snapshot() -> Optional[str]:
    """Capture the merged xrt-smi output a saved snapshot would hold."""
    return _run_readonly_merged(["xrt-smi", "--version"])


def live_xrt_version() -> Optional[str]:
    text = live_xrt_snapshot()
    if text is None:
        return None
    return parse_xrt_version(text)


def live_kernel_log(limit: int = 200) -> str:
    """Best-effort read of the kernel log lines mentioning amdxdna."""
    text = _run_readonly(
        ["journalctl", "-k", "--no-pager", "--grep", "amdxdna", "-n", str(limit)],
        timeout=30.0,
    )
    init = _run_readonly(
        ["journalctl", "-k", "--no-pager", "--grep", "Initialized amdxdna", "-n", "5"],
        timeout=30.0,
    )
    parts = [part for part in (init, text) if part]
    if parts:
        return "\n".join(parts)
    text = _run_readonly(["dmesg"], timeout=20.0)
    if text is None:
        return ""
    return "\n".join(line for line in text.splitlines() if "amdxdna" in line)


def live_user_groups() -> List[str]:
    names = set()
    for gid in os.getgroups():
        try:
            names.add(grp.getgrgid(gid).gr_name)
        except KeyError:
            names.add(str(gid))
    return sorted(names)


def try_open(node: str) -> "tuple[Optional[int], Optional[str]]":
    """Open the device node read-only. Returns (errno, message)."""
    try:
        fd = os.open(node, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
    except OSError as exc:
        return exc.errno, f"{errno.errorcode.get(exc.errno, exc.errno)}: {exc.strerror}"
    else:
        os.close(fd)
        return None, None


def probe_live() -> Report:
    report = Report()
    report.host = os.uname().nodename
    report.kernel = os.uname().release

    report.cmdline_flags = parse_cmdline(live_cmdline())

    modules = live_modules()
    report.driver_modules = [m for m in modules if m.startswith("amdxdna")]
    report.driver_loaded = bool(report.driver_modules)

    pci_devices = live_pci_devices()
    npu = None
    for device in pci_devices:
        try:
            dev_class = int(device.get("class", ""), 16)
        except ValueError:
            dev_class = -1
        # sysfs reports class/subclass/prog-if as 0x118000 for class 0x11,
        # subclass 0x80: drop the programming interface byte to compare.
        if (dev_class >> 8) == SIGNAL_PROCESSING_CLASS:
            npu = device
            break
    if npu is not None:
        report.device_present = True
        report.pci_slot = npu["slot"]
        report.pci_class = npu["class"]
        report.pci_vendor_id = npu["vendor_id"]
        report.pci_device_id = npu["device_id"]
        report.pci_revision = npu["revision"]

    groups = live_iommu_groups()
    report.iommu_group_count = len(groups)
    if npu is not None and npu.get("iommu_group"):
        report.device_iommu_group = npu["iommu_group"]

    nodes = live_accel_nodes()
    if nodes:
        node = nodes[0]
        report.device_node = node["path"]
        report.device_node_mode = str(node["mode"])
        report.device_node_owner = str(node["owner"])
        report.device_node_group = str(node["group"])
        report.device_node_accessible = bool(node["accessible"])
        if not report.pci_slot and node.get("slot"):
            report.pci_slot = str(node["slot"])

    report.firmware_files = live_firmware_files()
    xrt_text = live_xrt_snapshot()
    report.xrt_version = parse_xrt_version(xrt_text) if xrt_text else None

    report.user = os.environ.get("USER", "") or ""
    try:
        import pwd

        report.user = pwd.getpwuid(os.getuid()).pw_name
    except (KeyError, ImportError):
        pass
    report.user_groups = live_user_groups()
    report.in_render_group = "render" in report.user_groups

    annotation = ""
    if report.device_node:
        err, message = try_open(report.device_node)
        report.open_errno = err
        report.open_error = message
        report.open_ok = err is None
        annotation = format_xrt_open_annotation(
            report.device_node, report.open_ok, report.open_errno,
            report.open_error)
    if xrt_text or annotation:
        report.xrt_snapshot = "\n".join(
            part for part in (xrt_text or "", annotation) if part)

    report.kernel_log = parse_kernel_log(live_kernel_log())
    if report.kernel_log.get("firmware_loaded"):
        report.firmware_loaded = str(report.kernel_log["firmware_loaded"])
    return report


# --------------------------------------------------------------------------
# Fixture probing: the same report, built from saved text only.
# --------------------------------------------------------------------------

FIXTURE_FILES = {
    "cmdline": "cmdline.txt",
    "modules": "modules.txt",
    "pci": "pci.txt",
    "accel": "accel.txt",
    "firmware": "firmware.txt",
    "iommu_groups": "iommu_groups.txt",
    "device_iommu_group": "device_iommu_group.txt",
    "xrt": "xrt.txt",
    "kernel_log": "kernel_log.txt",
    "id": "id.txt",
}


def probe_fixture(directory: Path) -> Report:
    """Build a report from saved text files in ``directory``."""
    report = Report()
    report.host = "fixture"
    report.kernel = "fixture"

    def load(key: str) -> str:
        path = directory / FIXTURE_FILES[key]
        text = _read_text(path)
        if text is None:
            raise FileNotFoundError(f"fixture file not found: {path}")
        return text

    def load_optional(key: str) -> str:
        """Read a fixture file that is allowed to be missing."""
        return _read_text(directory / FIXTURE_FILES[key]) or ""

    report.cmdline_flags = parse_cmdline(load("cmdline"))

    modules = parse_lsmod(load("modules"))
    report.driver_modules = [m for m in modules if m == "amdxdna"]
    report.driver_loaded = bool(report.driver_modules)

    pci_devices = parse_lspci(load("pci"))
    npu = None
    for device in pci_devices:
        if device.get("class_code", "") == "1180":
            npu = device
            break
    if npu is not None:
        report.device_present = True
        report.pci_slot = npu.get("slot", "")
        report.pci_class = npu.get("class", "")
        report.pci_vendor_id = npu.get("vendor_id", "")
        report.pci_device_id = npu.get("device_id", "")
        report.pci_revision = npu.get("revision", "")
        # Only the amdxdna driver counts. A device bound to vfio-pci (or any
        # other driver) is present but not usable by this stack.
        if npu.get("driver") == "amdxdna":
            report.driver_loaded = True
            if "amdxdna" not in report.driver_modules:
                report.driver_modules = ["amdxdna"]

    groups = parse_iommu_groups(load("iommu_groups"))
    report.iommu_group_count = len(groups)

    # The group the device itself is in, when the machine has one.
    device_groups = parse_iommu_groups(load_optional("device_iommu_group"))
    if device_groups:
        report.device_iommu_group = device_groups[0]

    nodes = parse_device_listing(load("accel"))
    if nodes:
        node = nodes[0]
        node_name = str(node["name"])
        report.device_node = node_name if "/" in node_name else f"/dev/accel/{node_name}"
        report.device_node_mode = str(node["mode"])
        report.device_node_owner = str(node["owner"])
        report.device_node_group = str(node["group"])

    report.firmware_files = parse_firmware_listing(load("firmware"))
    report.xrt_version = parse_xrt_version(load("xrt"))
    report.kernel_log = parse_kernel_log(load("kernel_log"))
    if report.kernel_log.get("firmware_loaded"):
        report.firmware_loaded = str(report.kernel_log["firmware_loaded"])

    ident = parse_id_output(load("id"))
    report.user = str(ident.get("user", ""))
    report.user_groups = [str(g) for g in ident.get("groups", [])]
    report.in_render_group = "render" in report.user_groups

    # A fixture describes a machine; it cannot be opened. The saved xrt-smi
    # snapshot records what happened when the read-only open was taken: an
    # explicit success, an open error, or nothing. Only an explicit success
    # makes the device usable; a snapshot with no record is not evidence that
    # the device opens. A saved kernel log showing SVA bind failures overrides
    # a success record, because those failures mean the device never opened.
    open_ok, open_errno, open_error = parse_xrt_open(load("xrt"),
                                                     report.device_node)
    report.open_ok = open_ok
    report.open_errno = open_errno
    report.open_error = open_error
    if report.kernel_log.get("sva_bind_failures"):
        report.open_ok = False
        report.open_errno = errno.ENODEV
        report.open_error = "ENODEV: No such device (from the saved kernel log)"
    return report


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------


def format_report(report: Report) -> str:
    lines: List[str] = []
    lines.append("SuperROC NPU capability probe (read-only)")
    lines.append(f"  host              : {report.host}  kernel: {report.kernel}")
    driver = "amdxdna loaded" if report.driver_loaded else "amdxdna NOT loaded"
    lines.append(f"  driver            : {driver}")
    if report.device_present:
        lines.append(
            f"  pci device        : {report.pci_slot} {report.pci_vendor_id}:{report.pci_device_id} "
            f"rev {report.pci_revision} (class {report.pci_class})"
        )
    else:
        lines.append("  pci device        : none found in class 1180 (signal processing)")
    if report.device_node:
        lines.append(
            f"  device node       : {report.device_node} "
            f"({report.device_node_owner}:{report.device_node_group} {report.device_node_mode})"
        )
    else:
        lines.append("  device node       : none")
    lines.append(
        f"  firmware          : {len(report.firmware_files)} file(s) under {FIRMWARE_ROOT}"
        + (f", loaded {report.firmware_loaded}" if report.firmware_loaded else "")
    )
    lines.append(f"  xrt               : {report.xrt_version or 'not installed'}")
    lines.append(
        f"  iommu             : {report.iommu_group_count} group(s); "
        f"device group: {report.device_iommu_group or 'none'}"
    )
    amd_iommu = report.cmdline_flags.get("amd_iommu")
    iommu = report.cmdline_flags.get("iommu")
    lines.append(
        "  kernel cmdline    : amd_iommu="
        f"{amd_iommu if amd_iommu is not None else '(unset)'}"
        f", iommu={iommu if iommu is not None else '(unset)'}"
    )
    lines.append(
        f"  permissions       : user {report.user} groups {','.join(report.user_groups)}; "
        f"in render group: {'yes' if report.in_render_group else 'no'}"
    )
    if report.open_ok:
        lines.append("  open              : succeeded (read-only open of the device node)")
    elif report.open_error:
        lines.append(f"  open              : FAILED ({report.open_error})")
    else:
        lines.append("  open              : not attempted (no device node to open)")
    sva_failures = report.kernel_log.get("sva_bind_failures", 0)
    lines.append(
        f"  kernel log        : {sva_failures} 'SVA bind device failed' line(s)"
        f", driver initialised: {'yes' if report.kernel_log.get('driver_initialized') else 'no'}"
    )
    reason = blocked_reason(report)
    if reason:
        lines.append(BLOCKED_PREFIX + reason)
    else:
        lines.append("OK: the NPU device opens; shared virtual addressing is bound.")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only capability probe for the XDNA NPU."
    )
    parser.add_argument(
        "--fixture",
        metavar="DIR",
        help="probe saved fixture text from DIR instead of the live machine",
    )
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = parser.parse_args(argv)

    try:
        if args.fixture:
            report = probe_fixture(Path(args.fixture))
        else:
            report = probe_live()
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report.to_json(), indent=2, sort_keys=True))
    else:
        print(format_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
