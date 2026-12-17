"""What every benchmark result file should carry: the environment it was measured in and the raw repeats.

    from record import capture_env, summarize
    res = dict(env=capture_env(), ...)
    res["decode"]["bs8"] = summarize([2.99, 3.01, 3.02], keep="min")

``capture_env`` records the GPU, driver, CUDA, library versions, the EPODE_* switches and the git commit, so that a
number can be traced to the code and hardware that produced it. It records no network addresses or user names.
``summarize`` keeps every repeat next to the statistic that is reported.
"""

from __future__ import annotations

import datetime
import os
import platform
import statistics
import subprocess
import sys
from typing import Dict, List, Sequence

LIBS = ("torch", "triton", "transformers", "vllm", "safetensors", "numpy")


def _version(mod: str):
    try:
        from importlib.metadata import version

        return version(mod)
    except Exception:
        return None


def _git_commit(path: str):
    try:
        out = subprocess.run(["git", "-C", path, "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "-C", path, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, timeout=10)
        return (out.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")) if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def capture_env() -> Dict:
    env = {
        "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "cpu_count": os.cpu_count(),
        "libraries": {m: _version(m) for m in LIBS if _version(m)},
        "epode_switches": {k: v for k, v in sorted(os.environ.items()) if k.startswith("EPODE_")},
        "git_commit": _git_commit(os.path.dirname(os.path.abspath(__file__))),
        "argv": sys.argv[:1] + [os.path.basename(a) if os.path.sep in a else a for a in sys.argv[1:]],
    }
    try:
        import torch

        env["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            env["gpu"] = {"name": p.name, "capability": f"sm_{p.major}{p.minor}", "memory_gib": round(p.total_memory / 2 ** 30, 1),
                          "count": torch.cuda.device_count()}
            q = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,clocks.max.sm,power.limit", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=20)
            if q.returncode == 0 and q.stdout.strip():
                drv, clk, pwr = [x.strip() for x in q.stdout.splitlines()[0].split(",")]
                env["gpu"].update(driver=drv, max_sm_clock=clk, power_limit=pwr)
    except (ImportError, OSError, subprocess.SubprocessError, ValueError):
        pass
    return env


def summarize(samples: Sequence[float], keep: str = "min", digits: int = 2) -> Dict:
    """The reported value (``keep`` = min, median or mean of the repeats) together with all repeats and their spread."""
    xs: List[float] = [float(x) for x in samples]
    if not xs:
        raise ValueError("no samples")
    pick = {"min": min, "median": statistics.median, "mean": statistics.fmean}[keep]
    out = {"value": round(pick(xs), digits), "stat": keep, "n": len(xs), "samples": [round(x, digits + 2) for x in xs],
           "median": round(statistics.median(xs), digits)}
    if len(xs) > 1:
        out["spread_pct"] = round(100 * (max(xs) - min(xs)) / statistics.median(xs), 2) if statistics.median(xs) else None
    return out
