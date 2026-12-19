"""Independent Welch parity and an audit of competing peaks on the tuning split."""

from functools import lru_cache

import numpy as np
from scipy import signal

from app.core import dsp
from benchmark.phase5.signals import CLASSICAL, FS, RESOLUTIONS, bvp_welch_4096
from benchmark.phase5.statistics import agreement, keymap
from benchmark.setup_toolbox import load_scorer


def native_nfft(n):
    return 1 << (n - 1).bit_length()


@lru_cache(maxsize=2)
def smoothness_operator(n):
    # Independent second differences for the pinned smoothness-priors detrending.
    identity = np.eye(n)
    second = np.diff(identity, n=2, axis=0)
    return identity - np.linalg.inv(identity + 100**2 * second.T @ second)


def toolbox_filter(x):
    coeff = signal.butter(1, [0.6, 3.3], fs=FS, btype="bandpass")
    return signal.filtfilt(*coeff, smoothness_operator(len(x)) @ x)


def spectrum(filtered, window, nfft):
    f, p = signal.welch(
        filtered, fs=FS, window=window, nperseg=len(filtered), noverlap=0, nfft=nfft, detrend=False
    )
    return f * 60, p


def peak(spec, limits=(36, 198)):
    bpm, power = spec
    inside = (bpm >= limits[0]) & (bpm <= limits[1])
    return float(bpm[inside][np.argmax(power[inside])])


def matched_welch(x):
    """Match b7500b8's periodogram via an independent one-segment Welch call."""
    return peak(spectrum(toolbox_filter(x), "boxcar", native_nfft(len(x))))


def nearby_pair(filtered, window, targets, tolerance):
    """Two distinct local maxima in one spectrum, with an intervening local minimum."""
    f, p = spectrum(filtered, window, 32768)
    peaks = signal.find_peaks(p)[0]
    peaks = peaks[(f[peaks] >= 36) & (f[peaks] <= 198)]
    p = p / max(p[peaks], default=1.0)
    maxima = []
    for target in targets:
        candidates = peaks[abs(f[peaks] - target) <= tolerance]
        if not len(candidates):
            return None
        maxima.append(int(candidates[np.argmin(abs(f[candidates] - target))]))
    a, b = sorted(maxima)
    if a == b:
        return None
    valley = float(np.min(p[a : b + 1]))
    if valley >= min(p[a], p[b]):
        return None
    return dict(
        window=window,
        peaks_bpm=[float(f[i]) for i in maxima],
        relative_power=[float(p[i]) for i in maxima],
        valley_relative_power=valley,
    )


def explain(x, primary, toolbox):
    """Change one processing choice at a time. Do not use these alternatives for scoring."""
    native = toolbox_filter(x)
    band = dsp.bandpass(x)
    nfft = native_nfft(len(x))
    tight = (42, 180)
    targets = (primary, toolbox)
    half_bin = 60 * FS / nfft / 2
    spectra = [
        nearby_pair(u, w, targets, half_bin) for u, w in ((band, "hann"), (native, "boxcar"))
    ]
    steps = [
        peak(spectrum(native, "boxcar", nfft)),
        peak(spectrum(native, "boxcar", nfft), tight),
        peak(spectrum(native, "boxcar", 4096), tight),
        peak(spectrum(native, "hann", 4096), tight),
        peak(spectrum(band, "hann", 4096), tight),
    ]
    if steps[0] != toolbox or steps[-1] != primary:
        raise RuntimeError("Spectral audit failed to reproduce endpoints")
    return dict(
        native_bpm=steps[0],
        narrow_search_bpm=steps[1],
        fine_grid_bpm=steps[2],
        hann_bpm=steps[3],
        primary_bpm=steps[4],
        peak_evidence=[v for v in spectra if v is not None],
        two_peaks=any(spectra),
        nearest_boxcar_pair=nearby_pair(native, "boxcar", targets, 2 * half_bin),
    )


class Audit:
    def __init__(self):
        self.references = {}
        self.curves = {}
        self.green = {}
        self.checked = 0
        self.original = load_scorer()

    def check(self, row, raw, ref):
        if row["split"] != "tuning":
            raise ValueError("Peak diagnostics are restricted to tuning")
        key = (row["seconds"], row["subject"], row["window"])
        ref_key = row["toolbox_fft_gt"]
        if matched_welch(raw) != row["toolbox_fft_pred"]:
            raise RuntimeError(f"Matched Welch prediction disagrees at {key} {row['method']}")
        self.checked += 1
        if key not in self.references:
            # Check against the actual upstream implementation, including its own detrend.
            gt, pred, _, _ = self.original(
                ref, ref, fs=FS, diff_flag=False, use_bandpass=True, hr_method="FFT"
            )
            matched = matched_welch(ref)
            if not matched == gt == pred == ref_key:
                raise RuntimeError(f"Matched Welch reference disagrees at {key}")
            primary = bvp_welch_4096(ref)
            if abs(primary - ref_key) > 3.5:
                self.curves[key] = (
                    spectrum(dsp.bandpass(ref), "hann", 32768),
                    spectrum(toolbox_filter(ref), "boxcar", 32768),
                )
            self.references[key] = dict(
                seconds=key[0],
                subject=key[1],
                window=key[2],
                start_s=row["start_s"],
                welch=primary,
                toolbox=ref_key,
                matched=matched,
                gap=abs(primary - ref_key),
                **explain(ref, primary, ref_key),
            )
        prior = self.references[key]
        if prior["toolbox"] != ref_key or prior["welch"] != row["bvp_welch_4096_gt"]:
            raise RuntimeError(f"Reference varies between methods or conditions at {key}")
        if (
            row["condition"] == "clean"
            and not row["gated"]
            and row["method"] == "GREEN"
            and key[0] == 10
        ):
            a, b = row["bvp_welch_4096_pred"], row["toolbox_fft_pred"]
            err_a, err_b = abs(a - prior["welch"]), abs(b - prior["toolbox"])
            self.green[key] = dict(
                subject=key[1],
                window=key[2],
                start_s=row["start_s"],
                welch_ref=prior["welch"],
                toolbox_ref=prior["toolbox"],
                welch_error=err_a,
                toolbox_error=err_b,
                abs_error_gap=abs(err_a - err_b),
                **explain(raw, a, b),
            )

    def plot(self, target):
        if not self.curves:
            return
        from matplotlib.figure import Figure

        count = (len(self.curves) + 1) // 2
        fig = Figure(figsize=(11, 2.55 * count + 1.4), layout="constrained")
        axes = fig.subplots(count, 2, squeeze=False).ravel()
        fig.suptitle(
            "Row 1 BVP  |  Tuning windows with peak differences above 3.5 BPM",
            fontsize=15,
            fontweight="bold",
        )
        for ax in axes[len(self.curves) :]:
            ax.set_axis_off()
        for ax, (key, values) in zip(axes[: len(self.curves)], self.curves.items(), strict=True):
            d = self.references[key]
            a, b = d["welch"], d["toolbox"]
            start = d["start_s"]
            sec, subject, _ = key
            ax.set_title(f"Subject {subject}    {start:g}–{start + sec:g} s", loc="left")
            for (f, power), color, label, bpm, marker in zip(
                values, ("#10667A", "#BF4A20"), ("Hann", "Toolbox"), (a, b), ("o", "s"), strict=True
            ):
                inside = (f >= 36) & (f <= 198)
                p = power / np.max(power[inside])
                ax.plot(f, p, color=color, lw=1.65, label=f"{label}   {bpm:.2f}")
                ax.scatter(
                    [bpm], [np.interp(bpm, f, p)], color=color, marker=marker, s=32, zorder=5
                )
            ax.set(xlim=(min(a, b) - 11, max(a, b) + 11), ylim=(0, 1.11))
            ax.set_xlabel("BPM")
            ax.set_ylabel("Relative power")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=0.15)
            ax.legend(loc="lower center", fontsize=8, ncols=2, framealpha=0.95)
        fig.savefig(target, dpi=180)

    def summary(self):
        return dict(
            reference_windows=list(self.references.values()),
            matched_predictions=self.checked,
            matched_reference_windows=len(self.references),
            green_10s=sorted(self.green.values(), key=lambda w: -w["abs_error_gap"]),
        )


def check_gates(results, audit, limits):
    gates = agreement(results)
    stats = keymap(results)
    for sec in (20, 10):
        g = gates[str(sec)]
        differences = {}
        for m in CLASSICAL:
            v = stats["clean", sec, False, m]
            a, b = (v[r]["pooled_window_mae"] for r in RESOLUTIONS[:2])
            differences[m] = abs(a - b)
        refs = [d for d in audit["reference_windows"] if d["seconds"] == sec]
        if len(refs) != stats["clean", sec, False, "POS"]["total"]:
            raise ValueError("Missing Row 1 windows")
        gaps = np.array([d["gap"] for d in refs])
        outliers = [d for d in refs if d["gap"] > limits["row1_outlier_threshold_bpm"]]
        two_bins = 2 * 60 * FS / native_nfft(sec * FS)
        strict_count = sum(d["gap"] > two_bins for d in refs)
        share = len(outliers) / len(refs)
        checks = dict(
            aggregate=g["difference"] <= limits["four_method_subject_mae_gap_max_bpm"],
            row1_median=bool(np.median(gaps) <= limits["row1_median_absolute_difference_max_bpm"]),
            fraction=share <= limits["row1_outlier_max_fraction"],
            two_native_bins_fraction=strict_count / len(refs)
            <= limits["row1_outlier_max_fraction"],
            two_peaks=all(d["two_peaks"] for d in outliers),
            matched=all(d["matched"] == d["toolbox"] for d in refs),
        )
        if sec == 20:
            checks["pooled_each"] = (
                max(differences.values()) <= limits["per_method_pooled_20s_mae_gap_max_bpm"]
            )
        g.update(
            pooled_differences=differences,
            row1_count=len(refs),
            row1_mean_absolute=float(gaps.mean()),
            row1_median_absolute=float(np.median(gaps)),
            row1_outliers=len(outliers),
            row1_outlier_share=share,
            two_bins_bpm=two_bins,
            two_bins_outliers=strict_count,
            checks=checks,
            passed=all(checks.values()),
        )
    return gates
