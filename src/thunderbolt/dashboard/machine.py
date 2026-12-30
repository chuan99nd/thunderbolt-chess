"""How busy this machine is, from ``psutil`` and commands macOS ships with (D-045, D-047).

For the owner's glance, not for evidence: the last hours are held in memory and
gone when the server stops, and a busy GPU is not a well-used one
(docs/MONITORING_PLAN.md section 2).
"""

from __future__ import annotations

import plistlib
import re
import subprocess
import threading
import time
from collections import deque
from typing import Any
from xml.parsers.expat import ExpatError

import psutil

EVERY = 2.0  # seconds from one sample to the next
KEPT = 6 * 3600  # seconds of samples held in memory


def _output(*command: str) -> bytes:
    """What ``command`` prints; empty where it is missing or fails."""
    try:
        return subprocess.run(command, capture_output=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return b""


def gpu_busy(ioreg: str) -> int | None:
    """Percent of time the Apple GPU was busy, from its driver's entry in ``ioreg``."""
    found = re.search(r'"Device Utilization %"=(\d+)', ioreg)
    return int(found[1]) if found else None


def memory_used(vm_stat: str) -> int | None:
    """Bytes held by programs, the system and the compressor; files cached in memory not counted."""
    size = re.search(r"page size of (\d+) bytes", vm_stat)
    pages = {name: int(n) for name, n in re.findall(r"^(.+?):\s+(\d+)\.$", vm_stat, re.M)}
    try:
        programs = pages["Anonymous pages"] - pages["Pages purgeable"]
        used = programs + pages["Pages wired down"] + pages["Pages occupied by compressor"]
    except KeyError:
        return None
    return used * int(size[1]) if size else None


def core_kinds(device_tree: bytes) -> list[str]:
    """``P`` (performance) or ``E`` (efficiency) for every core, in the order ``psutil`` has them.

    ``device_tree`` is the property list ``ioreg`` prints of the node ``cpus``; empty elsewhere.
    """
    try:
        cores = plistlib.loads(device_tree)[0]["IORegistryEntryChildren"]
        found = {core["logical-cpu-id"]: core["cluster-type"] for core in cores}
    except (plistlib.InvalidFileException, ExpatError, LookupError):
        return []
    return [found[core].rstrip(b"\0").decode() for core in sorted(found)]


def usage() -> dict[str, Any]:
    """One sample: time, use of CPU, its cores and GPU in percent, memory and swap in bytes.

    The CPU's is the average since the call before, so the first call says nothing about
    it. What cannot be read is None, never zero.
    """
    cores = psutil.cpu_percent(percpu=True)
    return {
        "time": round(time.time(), 1),
        "cpu": round(sum(cores) / len(cores), 1),
        "cores": cores,
        "gpu": gpu_busy(_output("ioreg", "-r", "-d", "1", "-c", "IOAccelerator").decode()),
        "memory": memory_used(_output("vm_stat").decode()),
        "swap": psutil.swap_memory().used,
    }


class Sampler:
    """Reads the machine in the background until closed, and holds the last ``KEPT`` seconds."""

    def __init__(self) -> None:
        self._fixed = {
            "every": EVERY,
            "memory_total": psutil.virtual_memory().total,
            "core_kinds": core_kinds(
                _output("ioreg", "-a", "-r", "-l", "-p", "IODeviceTree", "-n", "cpus")
            ),
        }
        self._samples: deque[dict[str, Any]] = deque(maxlen=int(KEPT / EVERY))
        self._closed = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        usage()
        while not self._closed.wait(EVERY):
            self._samples.append(usage())

    def since(self, moment: float) -> dict[str, Any]:
        """What does not change, and the samples taken after ``moment`` (seconds since 1970)."""
        return self._fixed | {"samples": [s for s in self._samples.copy() if s["time"] > moment]}

    def close(self) -> None:
        self._closed.set()
