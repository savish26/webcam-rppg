"""Paired inference and paper tables for an already scored Phase 4 matrix."""

from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.stats import wilcoxon

from benchmark.metrics import RESOLUTIONS, _plot, metrics, resolved, write_csv


def _paired_data(rows, resolution):
    pairs = {}
    for row in resolved(rows, resolution):
        if row["status"] != "ok":
            return None
        key = tuple(
            row[k]
            for k in (
                "dataset",
                "split",
                "subject",
                "session",
                "window_sec",
                "window",
                "start_s",
                "last_sample_s",
                "n_samples",
            )
        )
        if key in pairs:
            raise ValueError("Duplicate paired window")
        gt = row["ground_truth_bpm"]
        pairs[key] = (gt, abs(row["predicted_bpm"] - gt))
    return pairs


def paired_test(left, right, resolution):
    """Never join on a surviving subset. Ties with zero differences have p=1 by convention."""
    a, b = (_paired_data(rows, resolution) for rows in (left, right))
    if not a or not b or a.keys() != b.keys() or any(a[k][0] != b[k][0] for k in a):
        return None
    differences = np.array([a[k][1] - b[k][1] for k in a])
    if not np.isfinite(differences).all():
        raise ValueError("Nonfinite absolute error")
    if np.any(differences):
        stat, p = wilcoxon(
            differences, zero_method="wilcox", alternative="two-sided", method="auto"
        )
    else:
        stat, p = 0.0, 1.0
    return dict(
        resolution=resolution,
        p_value=float(p),
        significant=bool(p < 0.05),
        statistic=float(stat),
        n_pairs=len(a),
        n_nonzero=int(np.count_nonzero(differences)),
    )


def reference(variant):
    """Comparator used for each row of the main table."""
    case, method = variant.split(".")
    if case == "short":
        return "short.POS"
    if case in ("baseline", "evm"):
        return "baseline.POS"
    return "baseline." + method


def contrasts(groups):
    tests = []
    for a, b in combinations(groups, 2):
        ca, ma = a.split(".")
        cb, mb = b.split(".")
        roi = {
            "baseline",
            "forehead_mask",
            "forehead_raw",
            "static_mask",
            "static_raw",
            "dynamic_raw",
        }
        if not (
            a == reference(b)
            or b == reference(a)
            or (ma == mb and ca in roi and cb in roi)
            or (ca == cb and ca in ("baseline", "short", "evm"))
            or (ma == mb and ca == "baseline" and cb == "evm")
        ):
            continue
        for res in RESOLUTIONS:
            result = paired_test(groups[a], groups[b], res)
            if result:
                tests.append(dict(left=a, right=b, **result))
    # Report unadjusted flags as requested, and Holm-adjusted p across the stated family.
    for res in RESOLUTIONS:
        family = sorted([t for t in tests if t["resolution"] == res], key=lambda t: t["p_value"])
        last = 0.0
        for i, t in enumerate(family):
            last = min(1.0, max(last, (len(family) - i) * t["p_value"]))
            t["holm_p"] = last
            t["holm_significant"] = last < 0.05
    return tests


def strata(rows, columns):
    """Aggregate only supplied annotations, keeping dataset, split and method separate."""
    strata_groups = defaultdict(list)
    for r in rows:
        for col in columns.get(r["dataset"], []):
            if r.get(col) is not None:
                key = (r["dataset"], r["split"], r["case"], r["algorithm"], col, r[col])
                strata_groups[key].append(r)
    return [
        dict(dataset=d, split=s, case=c, algorithm=m, condition=k, value=v, **metrics(g))
        for (d, s, c, m, k, v), g in strata_groups.items()
    ]


def sensitivity(groups):
    """Descriptive, post hoc diagnostics only. Never change the primary pairs."""
    rows = []
    for variant, windows in groups.items():
        if not variant.startswith("baseline."):
            continue
        for label, subset in [
            ("all", windows),
            ("no_device_samples_below_40", [w for w in windows if w["hr_below_40"] == 0]),
            (
                "no_short_context_or_stall",
                [w for w in windows if not w["context_samples"] and w["max_frame_gap_s"] <= 0.5],
            ),
            (
                "no_flags",
                [
                    w
                    for w in windows
                    if w["hr_below_40"] == 0
                    and not w["context_samples"]
                    and w["max_frame_gap_s"] <= 0.5
                ],
            ),
        ]:
            rows.append(dict(variant=variant, diagnostic=label, **metrics(subset)))
    return rows


def _fmt(n, digits=2):
    return f"{n:.{digits}f}" if n is not None else "--"


def _p(t):
    if not t:
        return "--"
    return f"{t['p_value']:.4g}" + ("*" if t["significant"] else "")


def _table(heading, headers, rows, md, tex):
    if not rows:
        return
    md.extend(
        [
            "",
            f"## {heading}",
            "",
            "| " + " | ".join(headers) + " |",
            "|:---|" + "---:|" * (len(headers) - 1),
        ]
    )

    def line(values):
        text = " & ".join(map(str, values))
        return text.replace("_", r"\_").replace("%", r"\%") + r" \\"

    tex.extend(
        [
            r"\begin{table*}[htbp]",
            r"\centering\footnotesize",
            r"\caption{" + heading + r" (UBFC-rPPG tuning)}",
            r"\setlength{\tabcolsep}{3pt}",
            r"\resizebox{\linewidth}{!}{%",
            r"\begin{tabular}{l" + "r" * (len(headers) - 1) + "}",
            r"\toprule",
            line(headers),
            r"\midrule",
        ]
    )
    for row in rows:
        md.append("| " + " | ".join(map(str, row)) + " |")
        tex.append(line(row))
    tex.extend([r"\bottomrule", r"\end{tabular}", "}", r"\end{table*}", ""])


def _comparison(path, groups, res, title):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    names = list(groups)
    errors = [
        [
            abs(w["predicted_bpm"] - w["ground_truth_bpm"])
            for w in resolved(g, res)
            if w["status"] == "ok"
        ]
        for g in groups.values()
    ]
    if not any(errors):
        return
    height = max(3.8, 0.31 * len(names) + 1.5)
    fig = Figure(figsize=(10.5, height), layout="constrained")
    FigureCanvasAgg(fig)
    bars, boxes = fig.subplots(1, 2, sharey=True)
    fig.suptitle(f"{title}   /   {res}    ·    UBFC tuning", fontsize=13, weight="bold")
    y = np.arange(len(names))
    means = [np.mean(e) if e else np.nan for e in errors]
    bars.barh(y, means, height=0.65, color="#107573")
    boxes.boxplot(
        errors,
        orientation="horizontal",
        positions=y,
        patch_artist=True,
        boxprops={"facecolor": "#b7e0dc", "edgecolor": "#107573"},
        medianprops={"color": "#9b3b18", "linewidth": 1.5},
        flierprops={"markersize": 3, "markeredgecolor": "#b35432"},
    )
    for ax, label in [(bars, "Mean absolute error (BPM)"), (boxes, "Absolute window error (BPM)")]:
        ax.set_xlabel(label)
        ax.grid(axis="x", color="#d2dbe4", linewidth=0.55)
        ax.set_axisbelow(True)
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.tick_params(labelsize=8, length=0, pad=5)
    bars.set_yticks(
        y,
        labels=[
            f"{name} ({len(e)}/{len(groups[name])}, {100 * len(e) / len(groups[name]):.1f}%)"
            for name, e in zip(names, errors, strict=True)
        ],
    )
    bars.invert_yaxis()
    fig.savefig(path, dpi=300)
    fig.clear()


def _retained(stats):
    n = stats["welch_hr_n_windows"]
    total = stats["n_total"]
    return f"{n}/{total} ({100 * n / total:.1f}%)" if total else "0/0 (undefined)"


def generate(directory, groups, summary, manifest):
    stats = {**summary["aggregate"], **summary["synthetic_perturbations"]}
    tests = contrasts(groups)
    if tests:
        write_csv(directory / "wilcoxon.csv", tests)
    lookup = {(frozenset((r["left"], r["right"])), r["resolution"]): r for r in tests}
    conditions = strata((row for g in groups.values() for row in g), summary["conditions"])
    if conditions:
        write_csv(directory / "strata.csv", conditions)
    revision = summary["git_commit"] + (" (modified)" if summary["dirty"] else "")
    md = [
        "# Phase 4 | UBFC-rPPG tuning",
        "",
        f"Revision {revision} · {summary['n_subjects']} tuning subjects. "
        "Each retained window has equal weight. No Kalman smoothing was applied.",
        "",
        *summary["skipped"],
        "",
        "FFT uses the paired BVP spectral peak from the pinned Toolbox. Welch uses a 4096-point "
        "PSD and the arithmetic mean of device HR samples in each window. MAE and RMSE are in BPM. "
        "The r columns are Pearson correlations. See aggregate.csv for MAPE, bias, limits of "
        "agreement, Pearson p and coverage.",
        "",
        "The p columns compare absolute errors by two-sided paired Wilcoxon signed ranks. "
        "An asterisk means raw p < 0.05. Only complete, identical windows with identical "
        "references qualify. Dashes indicate no comparison or an undefined statistic. "
        "All-zero differences are assigned p = 1. The CSV also gives Holm adjustments per "
        "resolution. Repeated windows within one subject are dependent, so these analyses "
        "are exploratory. The different window lengths and gated subsets are never paired.",
        "",
        "The baseline uses masked dynamic fusion at 20 s. Short uses 10 s. Single-region "
        "runs use the forehead. Raw disables masking. Static averages RGB before projection. "
        "Each ungated method uses the strongest eligible region if every ROI is below threshold.",
        "",
        "For ungated paired-clock stalls up to 1 s, interpolation keeps the acquisition "
        "timeline. Short tails use preceding optical context for extraction only. "
        "windows.csv records support, the longest gap and samples used as context. "
        "A short tail has limited frequency resolution even with zero padding.",
        "",
    ]
    tex = [
        "% Requires booktabs and graphicx. Errors in BPM. Each p is versus the named reference.",
        "% Asterisk denotes unadjusted two-sided Wilcoxon p < 0.05. See wilcoxon.csv for Holm.",
    ]
    for d in manifest:
        if d["transform"]["kind"] == "clean" and d["hr_below_40"]:
            md.append(
                f"Reference flag for subject {d['subject']} — {d['hr_below_40']} "
                "retained HR samples below 40 BPM. No device samples were censored."
            )
    diagnostics = sensitivity(groups)
    if diagnostics:
        write_csv(directory / "sensitivity.csv", diagnostics)
        summary["sensitivity"] = diagnostics
    sections = [
        ("Algorithm comparison", ["baseline"]),
        (
            "Region and mask comparison",
            [
                "forehead_raw",
                "forehead_mask",
                "static_raw",
                "static_mask",
                "dynamic_raw",
                "baseline",
            ],
        ),
        ("Gate calibration", ["gate_before", "gate_after"]),
        ("Ten-second windows", ["short"]),
        ("Eulerian magnification", ["evm"]),
        ("Synthetic perturbations of real tuning video", ["dim", "mjpeg"]),
    ]
    for title, cases in sections:
        rows = []
        for c in cases:
            for key, s in stats.items():
                if key.split(".")[0] != c:
                    continue
                if title.startswith("Region") and key.split(".")[1] in ("GREEN", "LGI"):
                    continue
                ref = reference(key)
                sample = f"{s['n_scored']}/{s['n_total']}"
                row = [
                    key,
                    sample,
                    _fmt(s["coverage_pct"], 1),
                    ref
                    if ref != key and (frozenset((key, ref)), "toolbox_fft") in lookup
                    else "--",
                ]
                for res in RESOLUTIONS:
                    t = lookup.get((frozenset((key, ref)), res))
                    row.extend(
                        [
                            _fmt(s[res + "_mae_bpm"]),
                            _fmt(s[res + "_rmse_bpm"]),
                            _fmt(s[res + "_pearson_r"], 3),
                            _p(t),
                        ]
                    )
                row.insert(8, _retained(s))
                rows.append(row)
        _table(
            title,
            [
                "Variant",
                "Scored",
                "%",
                "Reference",
                "FFT MAE",
                "RMSE",
                "r",
                "p",
                "Welch n (%)",
                "Welch MAE",
                "RMSE",
                "r",
                "p",
            ],
            rows,
            md,
            tex,
        )
    if diagnostics:
        md.extend(
            [
                "",
                "The next table is a post hoc sensitivity check. Each row removes only "
                "windows containing device readings below 40 BPM. The full matrix and all "
                "tests above retain those windows. Additional timing checks are in "
                "sensitivity.csv.",
            ]
        )
        rows = []
        for d in diagnostics:
            if d["diagnostic"] != "no_device_samples_below_40":
                continue
            s = stats[d["variant"]]
            rows.append(
                [
                    d["variant"],
                    _retained(s),
                    _retained(d),
                    _fmt(s["welch_hr_mae_bpm"]),
                    _fmt(d["welch_hr_mae_bpm"]),
                    _fmt(s["welch_hr_rmse_bpm"]),
                    _fmt(d["welch_hr_rmse_bpm"]),
                    _fmt(s["welch_hr_pearson_r"], 3),
                    _fmt(d["welch_hr_pearson_r"], 3),
                ]
            )
        _table(
            "Welch sensitivity to device readings below 40 BPM",
            [
                "Variant",
                "All n (%)",
                "Subset n (%)",
                "MAE all",
                "MAE subset",
                "RMSE all",
                "RMSE subset",
                "r all",
                "r subset",
            ],
            rows,
            md,
            tex,
        )
    columns = [
        "blur",
        "low_light",
        "overexposed",
        "head_pose",
        "motion",
        "low_skin_pixels",
        "low_snr",
        "clock_gap",
        "short_roi_window",
    ]
    rows = [
        [k, s["n_scored_subjects"], *[s["rejection_counts"][c] for c in columns]]
        for k, s in summary["calibration"].items()
    ]
    _table(
        "Primary window rejection reasons",
        [
            "Variant",
            "Subjects",
            "Blur",
            "Dark",
            "Clip",
            "Pose",
            "Motion",
            "Skin",
            "SNR",
            "Gap",
            "Tail",
        ],
        rows,
        md,
        tex,
    )
    rows = []
    for d in manifest:
        if d["transform"]["kind"] != "clean":
            continue
        flags = d["quality_flags"]
        rows.append(
            [
                d["subject"],
                d["frames"],
                _fmt(d["pitch_median_deg"]),
                _fmt(d["pitch_abs_p99_deg"]),
                *(
                    flags.get(k, {}).get("EXCESSIVE_ROTATION", "--")
                    for k in ("gate_before", "gate_after")
                ),
                _fmt(d["max_frame_gap_s"], 3),
                d["hr_below_40"],
            ]
        )
    _table(
        "Frame diagnostics",
        [
            "ID",
            "Frames",
            "Pitch median",
            "Abs pitch p99",
            "Pose before",
            "Pose after",
            "Max gap (s)",
            "HR below 40",
        ],
        rows,
        md,
        tex,
    )
    md.extend(
        [
            "",
            "Frame warning counts can overlap. Each excluded window has one primary reason. "
            "A sustained pitch can remove a complete recording with the old 20 degree limit. "
            "The calibrated gate changes pitch and optical SNR only.",
            "",
            "The perturbations change decoded frames before tracking. EVM applies a "
            "Laplacian spatial band and a temporal bandpass. Exact settings are in config.yaml.",
        ]
    )
    md.extend(
        [
            "",
            "## Comparisons after multiple testing adjustment",
            "",
            "These contrasts pass Holm adjustment within their resolution. "
            "The full list and nonzero pair counts are in wilcoxon.csv.",
        ]
    )
    significant = [
        [
            t["left"],
            t["right"],
            t["resolution"],
            t["n_pairs"],
            t["n_nonzero"],
            f"{t['p_value']:.4g}",
            f"{t['holm_p']:.4g}",
        ]
        for t in tests
        if t["holm_significant"]
    ]
    if not significant:
        md.append("No contrasts passed the adjusted threshold.")
    _table(
        "Holm-adjusted Wilcoxon results",
        ["Left", "Right", "Resolution", "Pairs", "Nonzero", "Raw p", "Holm p"],
        significant,
        md,
        tex,
    )
    (directory / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (directory / "tables.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    for res in RESOLUTIONS:
        for section, title, keys in [
            ("clean", "Clean recordings", summary["aggregate"]),
            ("stress", "Synthetic perturbations of real video", summary["synthetic_perturbations"]),
        ]:
            subset = {k: groups[k] for k in keys}
            _comparison(directory / f"{section}_{res}.png", subset, res, title)
            ba = {
                k.split(".")[-1] if section == "clean" else k: resolved(g, res)
                for k, g in subset.items()
                if section != "clean" or k.startswith("baseline.")
            }
            if any(w["status"] == "ok" for g in ba.values() for w in g):
                _plot(
                    directory / f"bland_altman_{section}_{res}.png",
                    ba,
                    {k: metrics(g) for k, g in ba.items()},
                    f"{title} / tuning / {res}",
                    True,
                )
    return tests
