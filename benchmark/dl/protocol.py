"""Phase 5B tuning-only protocol shared by isolated Python processes."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FOLDS = {"A": (1, 3, 4, 5), "B": (8, 9, 10, 11)}
SUBJECTS = FOLDS["A"] + FOLDS["B"]
DURATIONS = (20, 10)
THREADS = 4
ENV = dict(
    OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1"
)
LIMITS = dict(
    clip_delta=0.50, mae_delta=0.50, subject_increase=1.50, full_gain=0.10, model_gain=0.25
)
CONFIG = dict(
    calibration=FOLDS,
    subjects=SUBJECTS,
    durations_sec=DURATIONS,
    env=ENV,
    threads=THREADS,
    primary_seconds=20,
    secondary_seconds=10,
    grid_hz=30,
    chunk_frames=180,
    endpoint="bvp_welch_4096",
    split="UBFC-rPPG clean tuning only",
    int8_limits=LIMITS,
    parity_subject=1,
    parity_start_s=0,
    calibration_data="First 180 samples of the first globally standardized 20 s window per ID",
    quantization="MinMax QDQ Conv/Gemm/MatMul per-channel signed weights, unsigned activations",
    accuracy="All complete windows, mean absolute error per subject, then equal subject weights",
    timing="First window per ID per duration, warm up once per fold and duration, linear p95",
    decision="Both gates on primary 20 s, report 10 s separately",
)


def require_tuning(subject):
    """Fail closed even when Python assertions are disabled."""
    if type(subject) is not int or subject not in SUBJECTS:
        raise ValueError(f"Forbidden subject ID {subject!r}")
    return subject


def evaluation_ids(fold):
    return tuple(s for s in SUBJECTS if s not in FOLDS[fold])
