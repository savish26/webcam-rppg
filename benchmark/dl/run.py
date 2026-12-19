"""Reproduce Phase 5B parity, two-fold CV and independent root-interpreter timing."""

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from app.core import onnx_rppg as scan
from benchmark.dl import parity
from benchmark.dl.export_onnx import FP32
from benchmark.dl.manifest import write_manifest
from benchmark.dl.protocol import (
    CONFIG,
    DURATIONS,
    ENV,
    FOLDS,
    LIMITS,
    ROOT,
    SUBJECTS,
    evaluation_ids,
)
from benchmark.dl.tuning import clips, paths
from benchmark.phase5 import signals
from benchmark.phase5.models import MANIFEST, sha

INT8 = FP32.with_name("efficientphys_pure_int8.onnx")


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class Calibration(CalibrationDataReader):
    def __init__(self, subjects):
        self.subjects = iter(subjects)

    def get_next(self):
        subject = next(self.subjects, None)
        if subject is None:
            return None
        _, crops, _, _, _ = next(clips(subject, 20))
        return {"frames": scan.prepare(crops)[: scan.CHUNK].copy()}


def calibrate(source, path, subjects):
    quantize_static(
        source,
        path,
        Calibration(subjects),
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=["Conv", "Gemm", "MatMul"],
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        calibration_providers=["CPUExecutionProvider"],
    )

    write_manifest(path)


def predictions(models):
    fp = scan.load_session(FP32)
    rows = []
    for fold, model in models.items():
        quant = scan.load_session(model)
        for subject in evaluation_ids(fold):
            for seconds in DURATIONS:
                for index, rgb, gt, t, grid in clips(subject, seconds):
                    x = scan.prepare(rgb)
                    a, b = (
                        signals.bvp_welch_4096(
                            scan.reconstruct(scan.predict_raw(session, x), t, grid)[1]
                        )
                        for session in (fp, quant)
                    )
                    rows.append(
                        dict(
                            subject=subject,
                            fold=fold,
                            seconds=seconds,
                            window=index,
                            fp32=a,
                            int8=b,
                            reference=gt,
                        )
                    )
            print("Scored evaluation subject", subject, flush=True)
    return rows


def accuracy(rows, seconds):
    per_subject = {}
    for subject in SUBJECTS:
        group = [r for r in rows if r["subject"] == subject and r["seconds"] == seconds]
        if (
            not group
            or any(subject not in evaluation_ids(r["fold"]) for r in group)
            or sorted(r["window"] for r in group) != list(range(len(group)))
        ):
            raise ValueError("Incomplete or contaminated out-of-fold predictions")
        a, b = (
            float(np.mean([abs(r[k] - r["reference"]) for r in group])) for k in ("fp32", "int8")
        )
        per_subject[subject] = dict(
            windows=len(group), fp32=a, int8=b, change=b - a, fold=group[0]["fold"]
        )
    (first,) = [
        r
        for r in rows
        if r["subject"] == CONFIG["parity_subject"] and r["seconds"] == seconds and r["window"] == 0
    ]
    clip = abs(first["int8"] - first["fp32"])
    a, b = (float(np.mean([x[k] for x in per_subject.values()])) for k in ("fp32", "int8"))
    worst = max(x["change"] for x in per_subject.values())
    passed = (
        clip <= LIMITS["clip_delta"]
        and abs(b - a) <= LIMITS["mae_delta"]
        and worst <= LIMITS["subject_increase"]
    )
    return dict(
        per_subject=per_subject,
        fp32=a,
        int8=b,
        drift=abs(b - a),
        worst=worst,
        clip_delta=clip,
        passed=passed,
    )


def latency(fp, quant):
    gains = {}
    for key in ("full_ms", "model_ms"):
        gains[key] = 1 - quant[key]["p95"] / fp[key]["p95"]
    passed = (
        quant["full_ms"]["p95"] <= (1 - LIMITS["full_gain"]) * fp["full_ms"]["p95"]
        and quant["model_ms"]["p95"] <= (1 - LIMITS["model_gain"]) * fp["model_ms"]["p95"]
    )
    return dict(gains=gains, passed=passed)


def profile(output, paths):
    python = ROOT / (".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python")
    subprocess.run(
        [str(python), "-B", "-m", "benchmark.dl.profile_onnx", str(output), *map(str, paths)],
        cwd=ROOT,
        env={**os.environ, **ENV},
        check=True,
    )
    return json.loads(output.read_text(encoding="utf-8"))


def main():
    if INT8.exists():
        raise FileExistsError("Move any previous local INT8 model aside before evaluation.")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "--", "app", "benchmark"]):
        raise RuntimeError("Commit app and benchmark sources before measuring.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output = ROOT / "experiments" / f"{stamp}_phase5b_onnx"
    output.mkdir()
    print(output, flush=True)
    (output / "git_commit.txt").write_text(commit + "\n", encoding="utf-8")
    save(
        output / "config.json",
        dict(
            **CONFIG,
            git_commit=commit,
            fp32_sha256=sha(FP32),
            fp32_bytes=FP32.stat().st_size,
            checkpoint_manifest_sha256=sha(MANIFEST),
            tracks_sha256={s: sha(p) for s, p in paths().items()},
        ),
    )
    save(output / "parity.json", parity.check())
    cache = ROOT / "benchmark/.cache"
    cache.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=cache) as folder:
        source = Path(folder) / "prepared.onnx"
        quant_pre_process(str(FP32), str(source), skip_optimization=True, skip_symbolic_shape=True)
        models = {key: Path(folder) / f"{key}.onnx" for key in FOLDS}
        for key, path in models.items():
            calibrate(source, path, FOLDS[key])
        save(
            output / "folds.json",
            {
                k: dict(
                    bytes=p.stat().st_size,
                    sha256=sha(p),
                    calibration=FOLDS[k],
                    evaluation=evaluation_ids(k),
                )
                for k, p in models.items()
            },
        )
        rows = predictions(models)
        save(output / "predictions.json", rows)
        scores = {str(sec): accuracy(rows, sec) for sec in DURATIONS}
        save(output / "accuracy.json", scores)
        fp = profile(output / "fp32.json", [FP32] * len(FOLDS))
        quant = profile(output / "int8.json", models.values())
        timing = {s: latency(fp["stats"][s], quant["stats"][s]) for s in scores}
        primary = str(CONFIG["primary_seconds"])
        passed = scores[primary]["passed"] and timing[primary]["passed"]
        result = dict(accuracy_pass=scores[primary]["passed"], latency=timing, retain_int8=passed)
        if passed:
            final = Path(folder) / "final.onnx"
            calibrate(source, final, SUBJECTS)
            scan.load_session(final)
            final.replace(INT8)
            write_manifest(INT8)
            result.update(int8_sha256=sha(INT8), int8_bytes=INT8.stat().st_size)
    save(output / "decision.json", result)
    print(result)


if __name__ == "__main__":
    main()
