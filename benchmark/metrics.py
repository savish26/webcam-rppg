"""Window-weighted statistics against synchronized contact PPG and publication figures."""

import csv
import json
import math
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import pearsonr

RESOLUTIONS = ("toolbox_fft", "welch_hr")
REJECTION_KEYS = (
    "blur",
    "low_light",
    "overexposed",
    "head_pose",
    "motion",
    "low_skin_pixels",
    "low_snr",
    "clock_gap",
    "short_roi_window",
    "no_face",
)


def resolved(rows, resolution):
    if resolution == "toolbox_fft":
        return rows
    if resolution != "welch_hr":
        raise ValueError("Unknown resolution")
    return [
        dict(
            r,
            status=r["status"]
            if r["status"] != "ok"
            else (r.get("welch_hr_status") or "missing_welch"),
            ground_truth_bpm=r.get("welch_hr_ground_truth_bpm"),
            predicted_bpm=r.get("welch_hr_predicted_bpm"),
        )
        for r in rows
    ]


def metrics(rows):
    """Retain the FFT result keys and add named statistics for each reference."""
    result = _statistics(rows)
    n = result["n_windows"]
    reasons = Counter({key: 0 for key in REJECTION_KEYS})
    reasons.update(r.get("rejection_reason") or r["status"] for r in rows if r["status"] != "ok")
    result.update(
        n_scored=n,
        n_total=len(rows),
        coverage_pct=100 * n / len(rows) if rows else None,
        n_scored_subjects=len({r.get("subject") for r in rows if r["status"] == "ok"}),
        rejection_counts=dict(reasons),
        n_snr_fallback=sum(bool(r.get("snr_fallback")) for r in rows),
    )
    for resolution in RESOLUTIONS:
        s = _statistics(resolved(rows, resolution))
        result.update(
            {
                f"{resolution}_{k}": val
                for k, val in s.items()
                if k not in ("mean_snr_db", "known_signal_mae_bpm")
            }
        )
        result[f"{resolution}_coverage_pct"] = 100 * s["n_windows"] / len(rows) if rows else None
    return result


def _statistics(rows):
    """Return native JSON scalars. Undefined statistics are null, including empty strata."""
    valid = [r for r in rows if r["status"] == "ok"]
    result = {
        "n_windows": len(valid),
        "n_excluded": len(rows) - len(valid),
        "mae_bpm": None,
        "rmse_bpm": None,
        "mape_pct": None,
        "pearson_r": None,
        "pearson_p": None,
        "mean_snr_db": None,
        "bias_bpm": None,
        "sd_bpm": None,
        "loa_lower_bpm": None,
        "loa_upper_bpm": None,
    }
    if any(row.get("programmed_bpm") is not None for row in rows):
        result["known_signal_mae_bpm"] = None
    if not valid:
        return result
    gt, pred, snr = np.array(
        [(r["ground_truth_bpm"], r["predicted_bpm"], r["snr_db"]) for r in valid], dtype=float
    ).T
    if not np.isfinite([gt, pred, snr]).all() or np.any(gt <= 0):
        raise ValueError("Require finite measurements and positive reference HR")
    diff = pred - gt
    bias = float(diff.mean())
    result.update(
        mae_bpm=float(np.mean(np.abs(diff))),
        rmse_bpm=float(np.sqrt(np.mean(diff**2))),
        mape_pct=float(100 * np.mean(np.abs(diff) / gt)),
        mean_snr_db=float(snr.mean()),
        bias_bpm=bias,
    )
    if len(diff) >= 2:
        sd = float(np.std(diff, ddof=1))
        result.update(sd_bpm=sd, loa_lower_bpm=bias - 1.96 * sd, loa_upper_bpm=bias + 1.96 * sd)
        if np.ptp(gt) > 0 and np.ptp(pred) > 0:
            r, p = pearsonr(gt, pred)
            result.update(pearson_r=float(r), pearson_p=float(p))
    oracle = [
        abs(w["predicted_bpm"] - w["programmed_bpm"])
        for w in valid
        if w.get("programmed_bpm") is not None
    ]
    if oracle:
        result["known_signal_mae_bpm"] = float(np.mean(oracle))
    return result


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(v, sort_keys=True) if isinstance(v, dict) else v
                    for k, v in row.items()
                }
            )


def _plot(path, groups, stats, label, agreement):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    ink, teal, rust, grid = "#19324A", "#007D79", "#BC532D", "#DAE3EA"
    cols = min(3, len(groups))
    rows = math.ceil(len(groups) / cols)
    width, height = max(5.8, 3.65 * cols), 3.35 * rows + 1.65
    fig = Figure(figsize=(width, height), facecolor="white")
    FigureCanvasAgg(fig)
    axes = fig.subplots(rows, cols, squeeze=False).ravel()
    fig.subplots_adjust(
        left=0.79 / width,
        right=1 - 0.32 / width,
        top=1 - 1.42 / height,
        bottom=0.86 / height,
        wspace=0.32,
        hspace=0.58,
    )
    title = "Bland–Altman agreement" if agreement else "Predicted BPM vs. ground truth BPM"
    fig.text(0.06, 1 - 0.37 / height, title, color=ink, fontsize=16, weight="bold")
    fig.text(0.06, 1 - 0.68 / height, label, color=teal, fontsize=10, weight="bold")
    key = (
        "Solid line = mean bias    ·    Dashed lines = bias ± 1.96 sample SD"
        if agreement
        else "Dashed line = identity    ·    Each point is one paired window"
    )
    if agreement and all(s["sd_bpm"] == 0 for s in stats.values()):
        key = "Constant differences within each method. Limits coincide with bias."
    fig.text(0.06, 1 - 0.94 / height, key, color=ink, fontsize=9)

    valid = [w for group in groups.values() for w in group if w["status"] == "ok"]
    bpm = [r[k] for r in valid for k in ("ground_truth_bpm", "predicted_bpm")]
    xlim = (min(bpm) - 4, max(bpm) + 4)
    bounds = [
        abs(s[k])
        for s in stats.values()
        for k in ("loa_lower_bpm", "loa_upper_bpm")
        if s[k] is not None
    ]
    ylimit = 1.18 * max(
        [1.0, *bounds, *(abs(w["predicted_bpm"] - w["ground_truth_bpm"]) for w in valid)]
    )
    for ax, (method, group) in zip(axes, groups.items(), strict=False):
        s = stats[method]
        ax.set_title(
            f"{method} · n = {s['n_windows']}/{s['n_total']} ({s['coverage_pct']:.1f}%)",
            loc="left",
            color=ink,
            weight="bold",
            fontsize=10,
            pad=9,
        )
        ax.set_axisbelow(True)
        ax.grid(color=grid, lw=0.55)
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#91A4B3")
        ax.tick_params(colors=ink, labelsize=8, length=2)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        x = np.array([r["ground_truth_bpm"] for r in group if r["status"] == "ok"])
        y = np.array([r["predicted_bpm"] for r in group if r["status"] == "ok"])
        ax.set_xlim(*xlim)
        if agreement:
            x, y = (x + y) / 2, y - x
            ax.set_ylim(-ylimit, ylimit)
            if s["bias_bpm"] is not None:
                ax.axhline(s["bias_bpm"], lw=1.3, color=ink)
            if s["sd_bpm"] is not None and s["sd_bpm"] > 0:
                for limit in ("loa_lower_bpm", "loa_upper_bpm"):
                    ax.axhline(s[limit], color=rust, ls="--", lw=1.1)
        else:
            ax.set_ylim(*xlim)
            ax.plot(xlim, xlim, color=ink, lw=1, ls="--")
            ax.set_aspect("equal", adjustable="box")
        ax.scatter(
            x, y, color=teal, s=24, alpha=0.72, edgecolors="white", linewidths=0.45, zorder=3
        )
    for index, ax in enumerate(axes[len(groups) :]):
        ax.axis("off")
        if index or max(map(len, groups)) > 7 or len(groups) > 8:
            continue
        ax.text(
            0,
            0.96,
            "Window statistics  /  BPM",
            transform=ax.transAxes,
            va="top",
            color=ink,
            size=10,
            weight="bold",
        )
        labels = (
            ("bias_bpm", "loa_lower_bpm", "loa_upper_bpm") if agreement else ("mae_bpm", "rmse_bpm")
        )
        header = "Bias    Low   High" if agreement else " MAE   RMSE"
        lines = [f"{'':7}{header}"]
        for method, s in stats.items():
            values = [f"{s[k]:6.2f}" if s[k] is not None else "    NA" for k in labels]
            lines.append(f"{method:<6}" + " ".join(values))
        ax.text(
            0,
            0.76,
            "\n".join(lines),
            va="top",
            fontsize=8.6,
            fontfamily="monospace",
            color=ink,
            linespacing=1.65,
            transform=ax.transAxes,
        )
    fig.supxlabel(
        "Mean of prediction and reference (BPM)" if agreement else "Ground truth (BPM)",
        fontsize=10,
        color=ink,
        y=0.18 / height,
    )
    fig.supylabel(
        "Prediction − reference (BPM)" if agreement else "Prediction (BPM)",
        fontsize=10,
        color=ink,
        x=0.11 / width,
    )
    fig.savefig(path, dpi=300)
    fig.clear()


def export(directory, windows, metadata):
    groups = defaultdict(list)
    subjects = defaultdict(list)
    for row in windows:
        groups[row["algorithm"]].append(row)
        subjects[(row["subject"], row["algorithm"])].append(row)

    context = {key: metadata[key] for key in ("dataset", "split", "synthetic")}
    stats = {method: metrics(group) for method, group in groups.items()}
    for method, group in groups.items():
        stats[method]["n_scored_subjects"] = len(
            {r["subject"] for r in group if r["status"] == "ok"}
        )
    by_subject = [
        {**context, "subject": sub, "algorithm": method, **metrics(group)}
        for (sub, method), group in subjects.items()
    ]
    write_csv(directory / "windows.csv", [{**context, **w} for w in windows])
    write_csv(directory / "per_subject_metrics.csv", by_subject)
    summary = {
        **metadata,
        "aggregate": stats,
        "coverage_pct": {m: s["coverage_pct"] for m, s in stats.items()},
        "rejection_counts": {m: s["rejection_counts"] for m, s in stats.items()},
    }
    (directory / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    if not any(w["status"] == "ok" for w in windows):
        return summary
    label = "SYNTHETIC FIXTURE" if metadata["synthetic"] else metadata["dataset"]
    count = metadata["n_subjects"]
    unit = "subject" if count == 1 else "subjects"
    label += f"   /   {metadata['split'].upper()}   /   {count} {unit}"
    _plot(directory / "bland_altman.png", groups, stats, label, True)
    _plot(directory / "scatter.png", groups, stats, label, False)
    return summary
