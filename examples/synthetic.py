"""Compare pulse projections on deliberately confounded synthetic RGB traces."""

import numpy as np

from app.core import dsp
from app.core.signal_extractors import ALGORITHMS, extract_pulse


def synthetic_trace(bpm, seed=42):
    rng = np.random.default_rng(seed)
    times = np.cumsum(1 / rng.uniform(22.0, 30.0, 400))
    times = times[times < 12.0]
    pulse = np.sin(2 * np.pi * (bpm / 60) * times)
    brightness = 3 * np.sin(2 * np.pi * 1.5 * times)
    rgb = np.array([163.0, 117.0, 91.0]) + pulse[:, None] * [0.38, 1.35, 0.23]
    rgb += brightness[:, None] + rng.normal(0, 0.12, size=rgb.shape)
    return times, rgb


def main():
    print("Synthetic RGB only. Competing brightness oscillation at 90 cycles/min.")
    for target in (72, 110):
        times, rgb = synthetic_trace(target)
        _, uniform = dsp.resample_uniform(times, rgb)
        print(f"\nTarget {target} BPM  |  {len(times)} irregular samples")
        print("Method   Peak (BPM)   SNR (dB)")
        for method in ALGORITHMS:
            trace = extract_pulse(method, uniform)
            peak, snr = dsp.estimate_bpm_snr(dsp.bandpass(trace))
            print(f"{method:<7} {peak:>10.2f} {snr:>10.2f}")


if __name__ == "__main__":
    main()
