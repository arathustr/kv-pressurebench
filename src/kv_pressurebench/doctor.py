from __future__ import annotations

import importlib.util
import json
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import Any

from . import __version__


@dataclass(frozen=True)
class DoctorReport:
    package_version: str
    python: str
    platform: str
    executable: str
    optional_packages: dict[str, bool]
    nvidia_smi: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "package_version": self.package_version,
            "python": self.python,
            "platform": self.platform,
            "executable": self.executable,
            "optional_packages": self.optional_packages,
            "nvidia_smi": self.nvidia_smi,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)


def _package_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _nvidia_smi() -> dict[str, Any]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"available": False, "reason": "nvidia-smi not found on PATH"}
    try:
        result = subprocess.run(
            [
                exe,
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
    except Exception as exc:  # pragma: no cover - hardware/environment dependent
        return {"available": False, "reason": repr(exc)}
    if result.returncode != 0:
        return {
            "available": False,
            "returncode": result.returncode,
            "stderr": result.stderr.strip(),
        }
    rows = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 3:
            rows.append({"name": parts[0], "memory_total_mib": parts[1], "driver_version": parts[2]})
    return {"available": True, "gpus": rows}


def collect_doctor_report() -> DoctorReport:
    return DoctorReport(
        package_version=__version__,
        python=sys.version.replace("\n", " "),
        platform=platform.platform(),
        executable=sys.executable,
        optional_packages={
            "torch": _package_available("torch"),
            "transformers": _package_available("transformers"),
            "vllm": _package_available("vllm"),
            "pandas": _package_available("pandas"),
            "pyarrow": _package_available("pyarrow"),
        },
        nvidia_smi=_nvidia_smi(),
    )

