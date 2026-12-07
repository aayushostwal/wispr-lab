"""Shared helpers for the benchmarks: machine info, load guard, tables, result files."""

import importlib.metadata as md
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

DATA = Path(__file__).parent / "data"
RESULTS = Path(__file__).parent / "results"
MAX_LOAD = 3.0


def _sh(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def machine_info() -> dict:
    """Chip, macOS version, Python and library versions."""
    libs = ["faster-whisper", "ctranslate2", "silero-vad", "torch", "numpy", "anthropic"]
    versions = {}
    for lib in libs:
        try:
            versions[lib] = md.version(lib)
        except md.PackageNotFoundError:
            versions[lib] = "not installed"
    return {
        "chip": _sh("sysctl", "-n", "machdep.cpu.brand_string"),
        "macos": _sh("sw_vers", "-productVersion"),
        "python": platform.python_version(),
        "libraries": versions,
    }


def print_machine_info() -> dict:
    """Print machine info and return it."""
    info = machine_info()
    print(f"chip: {info['chip']} | macOS {info['macos']} | Python {info['python']}")
    print("libraries: " + ", ".join(f"{k} {v}" for k, v in info["libraries"].items()))
    return info


def require_quiet_machine(max_load: float = MAX_LOAD) -> None:
    """Exit without timing anything if the 1-minute load average is above max_load."""
    load = os.getloadavg()[0]
    if load > max_load:
        print(f"machine is busy, results would be noisy (1-minute load average {load:.1f}, limit {max_load})")
        sys.exit(1)


def start(title: str) -> dict:
    """Print the title and machine info, then enforce the load guard."""
    print(f"== {title} ==")
    info = print_machine_info()
    require_quiet_machine()
    return info


def format_table(headers: list[str], rows: list[list]) -> str:
    """Render a plain-text table."""
    cells = [headers] + [[str(c) for c in r] for r in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(headers))]
    lines = ["  ".join(c.ljust(w) for c, w in zip(r, widths)) for r in cells]
    lines.insert(1, "  ".join("-" * w for w in widths))
    return "\n".join(lines)


def save_results(name: str, payload: dict) -> Path:
    """Write payload to bench/results/<name>-<timestamp>.json and return the path."""
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(payload, indent=2))
    print(f"saved {path}")
    return path
