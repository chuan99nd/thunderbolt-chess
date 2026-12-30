"""How busy this machine is right now, from commands macOS ships with (D-045).

For the owner's glance, not for evidence: nothing is stored, and a busy GPU is
not a well-used one (docs/MONITORING_PLAN.md section 2).
"""

from __future__ import annotations

import re
import subprocess


def _output(*command: str) -> str:
    """What ``command`` prints; empty where it is missing or fails."""
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def cpu_busy(iostat: str) -> int | None:
    """Percent of all cores in use, from the last line of ``iostat``: user, system, idle, loads."""
    found = re.search(r"^\s*\d+\s+\d+\s+(\d+)(?:\s+[\d.]+){3}\s*\Z", iostat, re.M)
    return 100 - int(found[1]) if found else None


def gpu_busy(ioreg: str) -> int | None:
    """Percent of time the Apple GPU was busy, from its driver's entry in ``ioreg``."""
    found = re.search(r'"Device Utilization %"=(\d+)', ioreg)
    return int(found[1]) if found else None


def usage() -> dict[str, int | None]:
    """CPU and GPU use in percent, None where it cannot be read. Takes one second."""
    # the first report of iostat is the average since boot, the second covers one second
    return {
        "cpu": cpu_busy(_output("iostat", "-n", "0", "-w", "1", "-c", "2")),
        "gpu": gpu_busy(_output("ioreg", "-r", "-d", "1", "-c", "IOAccelerator")),
    }
