"""Run once per root process. Refuse timings unless AC stays connected."""

import argparse
import ctypes
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import psutil

from app.core.onnx_rppg import DEFAULT_MODEL
from benchmark.dl.profile_onnx import profile
from benchmark.dl.protocol import ENV, ROOT, require_tuning
from benchmark.dl.source import checked, provenance, save


def power():
    class Status(ctypes.Structure):
        _fields_ = [
            (key, ctypes.c_ubyte) for key in ("ac", "battery_flags", "percent", "system_flag")
        ]
        _fields_ += [("seconds_left", ctypes.c_uint32), ("full_seconds", ctypes.c_uint32)]

    if sys.platform != "win32":
        raise RuntimeError("Windows power telemetry required")
    data = Status()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(data)):
        raise ctypes.WinError()
    if data.ac != 1:
        raise RuntimeError("AC unavailable or unknown")
    return {k: getattr(data, k) for k, _ in Status._fields_}


def metadata():
    import winreg

    with winreg.OpenKey(
        winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
    ) as key:
        cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    plan = subprocess.check_output(["powercfg", "/getactivescheme"], text=True).strip()
    return dict(cpu=cpu, power_plan=plan, psutil=psutil.__version__)


def session(path, stamp):
    info = metadata()
    readings = []
    result = profile([DEFAULT_MODEL] * 2, check_power=lambda: readings.append(power()))
    peak = psutil.Process().memory_info().peak_wset
    result.update(peak_wset=peak, peak_rss_mb=peak / 1e6)
    save(path, stamp, pid=os.getpid(), power=readings, **info, **result)


def execute(folder, expected, trial):
    stamp = provenance(expected)
    stage = checked(folder / "parity.json", stamp)
    if not stage["passed"]:
        raise RuntimeError("No passing parity on this commit")
    stamp["crop_cache_sha256"] = stage["crop_cache_sha256"]
    checked(folder / "stress.json", stamp)
    if trial is not None:
        session(folder / f"ac_{trial}.json", stamp)
        return
    sessions = []
    for i in (1, 2, 3):
        subprocess.run(
            [
                str(ROOT / ".venv/Scripts/python.exe"),
                "-B",
                "-u",
                "-m",
                "benchmark.dl.ac_sessions",
                str(folder),
                "--expected-commit",
                expected,
                "--trial",
                str(i),
            ],
            cwd=ROOT,
            env={**os.environ, **ENV},
            check=True,
        )
        sessions.append(checked(folder / f"ac_{i}.json", stamp))
    trials = [
        {
            (sec, require_tuning(row["subject"])): row["bpm"]
            for sec, rows in s["trials"].items()
            for row in rows
        }
        for s in sessions
    ]
    deterministic = len(trials[0]) == 16 and trials[0] == trials[1] == trials[2]

    def spread(values):
        return dict(
            zip(
                ("min", "median", "p95", "max"),
                map(float, np.percentile(values, [0, 50, 95, 100])),
                strict=True,
            )
        )

    stats = {}
    for sec in ("20", "10"):
        stats[sec] = {
            k: {
                stat: spread([s["stats"][sec][k][stat] for s in sessions])
                for stat in ("median", "p95")
            }
            for k in ("mp_ms", "model_ms", "full_ms", "clip_s")
        }
    passed = all(r["budget_pass"] for s in sessions for r in s["stats"].values())
    save(
        folder / "sessions.json",
        stamp,
        stats=stats,
        peak_mb=spread([s["peak_rss_mb"] for s in sessions]),
        deterministic=deterministic,
        budget_passed=passed,
        passed=deterministic and passed,
    )
    if not deterministic:
        raise AssertionError("Cross-session BPM mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--trial", type=int, choices=(1, 2, 3))
    args = parser.parse_args()
    execute(args.folder, args.expected_commit, args.trial)
