"""Install and verify the pinned scientific evaluator without touching the app environment."""

import hashlib
import importlib.util
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLBOX = HERE / "vendor" / "rPPG-Toolbox"
UPSTREAM = "https://github.com/ubicomplab/rPPG-Toolbox.git"
REVISION = "b7500b848f84ad7f86e277b4612563b69f4f88f9"
SOURCE_SHA256 = "e7bd06b26440e741f6303b08aa01c012f72823732510b867e77fd8bf6438882b"


def git(*args):
    return subprocess.check_output(["git", "-C", str(TOOLBOX), *args], text=True).strip()


def _load_module():
    source = TOOLBOX / "evaluation" / "post_process.py"
    if not source.is_file() or not (TOOLBOX / ".git").exists():
        raise RuntimeError("Run benchmark/setup_toolbox.py to install the pinned evaluator")
    if git("rev-parse", "HEAD") != REVISION:
        raise RuntimeError("The Toolbox checkout differs from the evaluation pin")
    code = source.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(code).hexdigest() != SOURCE_SHA256:
        raise RuntimeError("Toolbox evaluator has changed since the pinned revision")
    # The upstream CLI imports Torch. The original postprocessor only needs NumPy and SciPy.
    spec = importlib.util.spec_from_file_location("toolbox_post_process", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_scorer():
    return _load_module().calculate_metric_per_video


def matrix_scorer():
    """Pinned FFT/SNR path, sharing the linear detrending operator by window length.

    The unreported, quadratic all-lag MACC calculation is omitted in matrix runs.
    The original scorer is retained for the CLI and numerical parity tests.
    """
    from functools import lru_cache

    import numpy as np
    from scipy.signal import butter, filtfilt

    module = _load_module()
    coeff = butter(1, [0.6 / 30 * 2, 3.3 / 30 * 2], btype="bandpass")

    @lru_cache(maxsize=16)
    def operator(n):
        return module._detrend(np.eye(n), 100)

    def score(predicted, target, *, fs, diff_flag, use_bandpass, hr_method):
        if (fs, diff_flag, use_bandpass, hr_method) != (30, False, True, "FFT"):
            raise ValueError("Only raw 30 Hz paired Toolbox FFT is supported")
        matrix = operator(len(target))
        pred, ref = (filtfilt(*coeff, matrix @ x) for x in (predicted, target))
        reference = module._calculate_fft_hr(ref, fs=fs)
        estimated = module._calculate_fft_hr(pred, fs=fs)
        snr = module._calculate_SNR(pred, reference, fs=fs)
        return reference, estimated, snr, None

    return score


def install():
    if not TOOLBOX.exists():
        TOOLBOX.mkdir(parents=True)
        git("init", "-q")
        git("remote", "add", "origin", UPSTREAM)
    if not (TOOLBOX / ".git").exists() or git("remote", "get-url", "origin") != UPSTREAM:
        raise RuntimeError(f"Unexpected existing checkout at {TOOLBOX}")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Refusing to modify a locally edited Toolbox checkout")
    git(
        "sparse-checkout",
        "set",
        "evaluation",
        "configs",
        "dataset/data_loader",
        "unsupervised_methods",
        "neural_methods/model",
    )
    git("fetch", "--depth=1", "--filter=blob:none", "origin", REVISION)
    git("checkout", "--detach", REVISION)
    load_scorer()
    print(f"Verified rPPG-Toolbox {REVISION}")


if __name__ == "__main__":
    install()
