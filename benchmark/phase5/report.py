"""Publish auditable per-window, per-subject and subject-balanced results."""

import csv
import json

from benchmark.metrics import write_csv
from benchmark.phase5.evaluation import UNSUPPORTED
from benchmark.phase5.seal import read, save
from benchmark.phase5.signals import RESOLUTIONS
from benchmark.phase5.statistics import PRIMARY, aggregate


def unsupported_audit(run, rows):
    """Write one row per unsupported interval, including those with neural crops."""
    excluded = []
    for w in rows:
        if w.get("reason") != UNSUPPORTED or w["gated"] or w["method"] != "POS":
            continue
        excluded.append(
            dict(
                subject_id=w["subject"],
                duration_sec=w["seconds"],
                window_start_s=w["start_s"],
                window_end_s=w["start_s"] + w["seconds"],
                tracked_frames=w["n_tracked"],
                total_frames=w["frames"],
                valid_roi_samples_by_region=w["valid_roi_samples_by_region"],
                classical_error=w["classical_error"],
                neural_crop_available=w["neural_crop_available"],
            )
        )
    columns = (
        "subject_id",
        "duration_sec",
        "window_start_s",
        "window_end_s",
        "tracked_frames",
        "total_frames",
        "valid_roi_samples_by_region",
        "classical_error",
        "neural_crop_available",
    )
    with (run / "unsupported_windows.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for item in excluded:
            writer.writerow(
                {
                    **item,
                    "valid_roi_samples_by_region": json.dumps(
                        item["valid_roi_samples_by_region"], sort_keys=True
                    ),
                }
            )
    return excluded


def publish(run, rows, records):
    stats, persons = aggregate(rows)
    fields = dict.fromkeys(k for r in rows for k in r)
    write_csv(run / "windows.csv", [{**fields, **r} for r in rows])
    write_csv(run / "per_subject.csv", persons)
    save(run / "recordings.json", records)
    flat = []
    for s in stats:
        base = {k: v for k, v in s.items() if k not in RESOLUTIONS}
        for res in RESOLUTIONS:
            flat.append(dict(**base, resolution=res, **(s[res] or {})))
    all_fields = dict.fromkeys(k for r in flat for k in r)
    write_csv(run / "aggregate.csv", [{**all_fields, **r} for r in flat])
    return stats, persons


def fmt(x):
    return f"{x:.4f}" if x is not None else "--"


def gate_report(run, summary):
    audit = read(run / "peak_audit.json")
    allowed = summary["heldout_permitted"]
    verdict = "Passed" if allowed else "Blocked pending Architect review"
    lines = [
        "",
        f"## Tuning gate | {verdict}",
        "",
        "The initial discrepancy review predated the 10% cap. The proposed cap was adopted "
        "unchanged before the matched-settings and two-peak analysis. No window was removed.",
        "",
        f"Matched Welch reproduced the pinned FFT bin exactly on "
        f"{audit['matched_predictions']} scored predictions and "
        f"{audit['matched_reference_windows']} distinct Row 1 windows. The original function "
        "also scored each reference directly. The independent implementation used second "
        "differences with lambda 100, order-one zero-phase Butterworth filtering, "
        "0.60–3.30 Hz search, a boxcar and the next power of two.",
        "",
        "| Seconds | Four-method gap | Mean absolute Row 1 gap | Median | >3.5 BPM | "
        "Two bins (BPM) | Above two bins | Failed checks |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for sec, g in summary["gate"].items():
        failed = ", ".join(k for k, passed in g["checks"].items() if not passed) or "none"
        lines.append(
            f"| {sec} | {fmt(g['difference'])} | {fmt(g['row1_mean_absolute'])} "
            f"| {fmt(g['row1_median_absolute'])} | {g['row1_outliers']}/{g['row1_count']} "
            f"({g['row1_outlier_share']:.2%}) | {fmt(g['two_bins_bpm'])} "
            f"| {g['two_bins_outliers']} | {failed} |"
        )
    lines.extend(
        [
            "",
            "### Classical agreement by method",
            "",
            "Absolute MAE gaps in BPM. The pooled 20 s column is the per-method gate. "
            "The 10 s differences are diagnostics.",
            "",
            "| Method | 20 s pooled | 20 s subject | 10 s pooled | 10 s subject |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for method in summary["gate"]["20"]["individual_differences"]:
        gaps = " | ".join(
            fmt(summary["gate"][sec][k][method])
            for sec in ("20", "10")
            for k in ("pooled_differences", "individual_differences")
        )
        lines.append(f"| {method} | {gaps} |")
    lines.extend(
        [
            "",
            "### Row 1 outliers",
            "",
            "Read left to right from native Toolbox, changing one setting at a time. "
            "Narrow restricts the search to 42–180 BPM. Fine uses 4096 bins. Hann changes "
            "the taper. Primary adds the linear detrend and fourth-order 0.70–3.00 Hz filter. "
            "Peak evidence uses a 32768-point frequency grid for inspection only. "
            "Both local maxima must be within half a native bin of the selections in one "
            "spectrum, separated by a valley. Zero padding adds no physical resolution.",
            "",
            "| Subject | Interval (s) | Native | Narrow | Fine | Hann | Primary | "
            "Maxima in BPM (relative power) and valley |",
            "|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for r in audit["reference_windows"]:
        if r["gap"] <= 3.5:
            continue
        pair = r["peak_evidence"][0] if r["two_peaks"] else r["nearest_boxcar_pair"]
        label = "Verified" if r["two_peaks"] else "**Unresolved at half-bin tolerance**"
        if pair:
            peaks = ", ".join(
                f"{f:.2f} ({p:.3f})"
                for f, p in zip(pair["peaks_bpm"], pair["relative_power"], strict=True)
            )
            label += f" {pair['window']} {peaks}, valley {pair['valley_relative_power']:.3f}"
        vals = " | ".join(
            fmt(r[k])
            for k in ("native_bpm", "narrow_search_bpm", "fine_grid_bpm", "hann_bpm", "primary_bpm")
        )
        t = r["start_s"]
        lines.append(f"| {r['subject']} | {t:g}–{t + r['seconds']:g} | {vals} | {label} |")
    if (run / "row1_outliers.png").exists():
        lines.extend(["", "![Row 1 peak comparison](row1_outliers.png)", ""])
    green = audit["green_10s"]
    few = [r for r in green if r["abs_error_gap"] > 10]
    others = [r for r in green if r["abs_error_gap"] <= 10]

    def gap(rows):
        return sum(w["welch_error"] - w["toolbox_error"] for w in rows) / len(rows)

    lines.extend(
        [
            "",
            "### GREEN at 10 seconds",
            "",
            f"{len(few)} of {len(green)} windows differ by more than 10 BPM in absolute error. "
            f"The pooled signed MAE difference is {gap(green):.4f} BPM. "
            f"The remaining {len(others)} windows average {gap(others):.4f} BPM difference. "
            "This decomposition is descriptive. All windows contribute to the gate. Compare "
            "each GREEN estimate with the corresponding reference to separate optical peak "
            "errors from shifts in the reference peak. The narrow column shows the impact "
            "of the peak-search band alone. Full details are in peak_audit.json.",
            "",
            "| Subject | Start s | Welch GREEN / Row 1 | FFT GREEN / Row 1 | "
            "FFT narrow | Error gap |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in green[:5]:
        lines.append(
            f"| {r['subject']} | {r['start_s']:g} "
            f"| {fmt(r['primary_bpm'])} / {fmt(r['welch_ref'])} "
            f"| {fmt(r['native_bpm'])} / {fmt(r['toolbox_ref'])} "
            f"| {fmt(r['narrow_search_bpm'])} | {fmt(r['abs_error_gap'])} |"
        )
    return lines


def render(run, summary):
    held = "decision" in summary
    selected = summary["selection"]
    name = selected["selected"]
    ids = summary.get("evaluated_subjects", summary["subjects"])
    lines = [
        "# Phase 5A | " + ("Held-out evaluation" if held else "Tuning and selection"),
        "",
        f"Revision {summary['git_commit']} · {len(ids)} UBFC-rPPG subjects.",
        "",
        f"Selected candidate **{name}**, tier {selected['tier']}. See the configuration "
        "snapshot for checkpoint hashes, preprocessing and the fixed decision thresholds.",
    ]
    if held:
        d = summary["decision"]
        counts = summary["excluded_by_duration"]
        lines.extend(
            [
                "",
                "## Paired exclusions and coverage",
                "",
                f"**20 s exclusions {counts['20']} · 10 s exclusions {counts['10']}**. "
                "Each unsupported interval was excluded across all methods and both gate states. "
                "The denominator includes every scheduled window. Extraction counts usable "
                "outputs for that method and gate before paired exclusions. "
                "Scored counts follow exclusions. Quality rejections remain method-specific.",
                "",
                "The Architect authorized benchmark-only handling of absent ROI support after "
                "two incomplete attempts. No partial results from those attempts were used. "
                "See unsupported_windows.csv and the full authorization in config.json.",
                "",
            ]
        )
        for item in summary["unsupported_windows"]:
            tag = "**PRIMARY 20 s EXCLUSION**" if item["duration_sec"] == 20 else "10 s exclusion"
            lines.append(
                f"- {tag} · Subject {item['subject_id']} at "
                f"{item['window_start_s']:g}–{item['window_end_s']:g} s. "
                f"Tracked {item['tracked_frames']}/{item['total_frames']} frames. "
                f"Neural crop available {item['neural_crop_available']}."
            )
        lines.extend(
            [
                "",
                f"## Verdict {d['verdict']}",
                "",
                f"On the primary 20 s ungated endpoint, the mean of subject MAEs is "
                f"{fmt(d['pos_mae'])} BPM for POS and {fmt(d['neural_mae'])} BPM for {name}. "
                f"The required improvement is {fmt(d['required_gain'])} BPM. "
                f"The observed improvement is {fmt(d['improvement'])} BPM.",
                "",
                f"Neural minus POS paired 95% interval {d['neural_minus_pos_ci']}. "
                f"The CPU p95 is {fmt(d['cpu_p95_ms'])} ms/frame and update p95 "
                f"is {fmt(d['update_p95_s'])} s. The tuning compression gain is "
                f"{fmt(d['compression_gain'])} BPM.",
                "",
                f"Verdict A checks (gain, CI, CPU, update) {list(d['A_criteria'].values())}. "
                f"Scan latency passed {d['scan_latency_passed']}. Longest 20 s and 10 s "
                f"clips took {fmt(d['clip_max_s']['20'])} s and {fmt(d['clip_max_s']['10'])} s. "
                f"B1 accuracy passed {d['B1']}. B2 accuracy passed {d['B2']}.",
                "",
                f"Live default **{d['live_default']}**. Phase 5B authorized by rule "
                f"**{d['phase5b_authorized']}**. No export or app integration has been performed.",
            ]
        )
        lines.extend(
            [
                "",
                "## Held-out CPU latency (descriptive only)",
                "",
                "First five subjects. These observations have no effect on selection or verdict.",
                "",
                "| Duration | MP ms/frame | Model ms/frame | Full ms/frame | Clip s | Update s |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for sec, v in summary["heldout_cpu_latency"].items():
            times = " | ".join(
                f"{v[k]['median']:.4f} / {v[k]['p95']:.4f}"
                for k in ("mp_ms", "model_ms", "full_ms", "clip_s", "update_s")
            )
            lines.append(f"| {sec} s | {times} |")
        lines.extend(
            [
                "",
                "### CPU p95 comparison",
                "",
                "Drift is relative to the frozen tuning p95. A flag means more than 25% slower. "
                "The verdict uses the frozen tuning measurements exclusively.",
                "",
                "| Seconds | Layer | Tuning p95 | Held-out p95 | Drift | Flag |",
                "|---:|---|---:|---:|---:|---|",
            ]
        )
        for row in summary["latency_comparison"]:
            flag = "**>25% slower**" if row["slower_over_25_pct"] else "–"
            lines.append(
                f"| {row['seconds']} | {row['layer']} | {fmt(row['tuning_p95'])} "
                f"| {fmt(row['heldout_p95'])} | {row['drift_pct']:+.2f}% | {flag} |"
            )
        resources = summary["heldout_resources"]
        lines.extend(
            [
                "",
                f"Held-out peak main-process RAM "
                f"{fmt(resources['main_process_peak_ram_mib'])} MiB, excluding worker processes. "
                f"Peak CUDA tensor allocation {fmt(resources['torch_peak_vram_mib'])} MiB. "
                "Both include the benchmark harness. The tuning profile below reports model sizes.",
            ]
        )
        if summary["waiver_status"]:
            lines.extend(
                [
                    "",
                    "## Known Limitations & Disclosures",
                    "",
                    "- The Architect waived the 20 s Row 1 outlier fraction. Three of 21 tuning "
                    "windows exceeded the threshold (14.29% versus 10.0%). At 10 s, four of 44 "
                    "exceeded it (9.09%). The 10% threshold was non-blind. The largest tuning "
                    "differences were inspected before its adoption.",
                    "- The unexplained tuning outlier was UBFC-rPPG Subject 3, 10 s, 30–40 s. "
                    "The strict two-peak matching requirement was waived for this window alone.",
                    "- The original failed diagnostics remain recorded. Both waivers preceded "
                    "held-out access. See the verbatim authorization in config.json.",
                    "- Only the tuning-selected candidate was evaluated on these subjects. "
                    "Timing used the first five subjects. Gated estimates can cover different "
                    "sets of windows and people. These results apply to UBFC-rPPG Dataset 2.",
                ]
            )
    else:
        lines.extend(gate_report(run, summary))
        lines.extend(["", "## Primary agreement gate", "", *summary["skipped"], ""])
        for duration, g in summary["gate"].items():
            lines.append(
                f"- {duration} s absolute aggregate gap {fmt(g['difference'])} BPM. "
                f"Mean MAEs {g['means']}. Individual gaps {g['individual_differences']}."
            )
    lines.extend(
        [
            "",
            "## Tuning-only ranking",
            "",
            "The 20 s CPU p95 for both throughput and the incremental update determines "
            "live eligibility. Compression is the mean of Q40 and Q15 MAEs.",
            "",
            "| Model | Tier | Clean MAE | Compression MAE | CPU p95 ms/frame | Update p95 s |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for m in selected["ranking"]:
        lines.append(
            f"| {m['model']} | {m['tier']} | {fmt(m['mae'])} | {fmt(m['compression_mae'])} "
            f"| {fmt(m['cpu_p95_ms'])} | {fmt(m['update_s'])} |"
        )
    lines.extend(
        [
            "",
            "## Subject-balanced results",
            "",
            "MAE is the arithmetic mean of subject MAEs. RMSE is the square root of mean "
            "subject MSE. Pearson r compares subject means. The n column counts subjects "
            "with at least one retained window. Timing and device flags are in windows.csv. "
            "The device endpoint keeps flagged readings. The PSD endpoints use row 1.",
            "",
            "Q70, Q40, Q15 and dim are synthetic perturbations of real tuning recordings.",
        ]
    )
    for res in RESOLUTIONS:
        lines.extend(
            [
                "",
                "### " + res,
                "",
                "| Condition | s | Gate | Method | n | Extraction | Scored / total (%) | "
                "MAE | RMSE | r |",
                "|---|---:|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for s in summary["results"]:
            values = s[res] or {}
            measures = " | ".join(fmt(values.get(k)) for k in ("mae", "rmse", "pearson_r"))
            lines.append(
                f"| {s['condition']} | {s['seconds']} | {s['gated']} | {s['method']} "
                f"| {s['n']} | {s['extraction_coverage_pct']:.2f}% | "
                f"{s['scored']}/{s['total']} ({s['coverage_pct']:.2f}%) | {measures} |"
            )
    if held:
        lines.extend(
            [
                "",
                "## Paired subject tests",
                "",
                "Differences are neural minus classical MAE. Holm families contain the four "
                "comparisons within a duration and resolution. The primary endpoint is "
                + PRIMARY
                + " at 20 s. Other tests are secondary.",
                "",
                "| Endpoint | s | Comparator | n | Delta | 95% CI | p | Holm p |",
                "|---|---:|---|---:|---:|---|---:|---:|",
            ]
        )
        for r in summary["tests"]:
            lines.append(
                f"| {r['resolution']} | {r['seconds']} | {r['baseline']} | {r['n']} "
                f"| {fmt(r['delta'])} | {fmt(r['ci'][0])}, {fmt(r['ci'][1])} "
                f"| {r['p']:.6g} | {r['holm_p']:.6g} |"
            )
    lines.extend(
        [
            "",
            "## Latency on tuning recordings",
            "",
            "Times are median / p95 over five clips after warm-up. MP, model and full are "
            "milliseconds per frame. Clip and update are seconds. Peak process working set "
            "and peak Torch allocation are in MiB.",
            "",
            "| Model | Device | s | MP | Model | Full | Clip | Update | RAM | VRAM | MB |",
            "|---|---|---:|---|---|---|---|---|---:|---:|---:|",
        ]
    )
    for method, devices in summary["profiles"].items():
        for device, stats in devices.items():
            for s in ("20", "10"):
                timings = " | ".join(
                    f"{stats[s][k]['median']:.4f} / {stats[s][k]['p95']:.4f}"
                    for k in ("mp_ms", "model_ms", "full_ms", "clip_s", "update_s")
                )
                lines.append(
                    f"| {method} | {device} | {s} | {timings} "
                    f"| {stats['peak_ram_mib']:.1f} | {fmt(stats['peak_vram_mib'])} "
                    f"| {stats['checkpoint_mb']:.2f} |"
                )
    (run / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    save(run / "summary.json", summary)
