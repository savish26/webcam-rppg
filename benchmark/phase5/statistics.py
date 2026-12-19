"""Subject-weighted endpoints, paired inference, candidate selection and decision gates."""

from collections import defaultdict

import numpy as np
from scipy.stats import pearsonr, wilcoxon

from benchmark.phase5.signals import CLASSICAL, RESOLUTIONS

SEED = 20261218
DRAWS = 10000
PRIMARY = RESOLUTIONS[0]
RULE = dict(
    mid_floor=0.35,
    mid_fraction=0.25,
    ci_upper_exclusive=0.0,
    live_p95=33.3,
    update_exclusive_s=1.0,
    scan_p95=66.7,
    maximum_clip_s={"20": 40.0, "10": 20.0},
    b1_gain=3.0,
    b1_margin=1.0,
    b2_margin=0.50,
)


def correlation(x, y):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(pearsonr(x, y).statistic)


def aggregate(rows):
    """Subjects have equal weight regardless of window count or recording duration."""
    groups = defaultdict(list)
    for w in rows:
        groups[w["condition"], w["seconds"], w["gated"], w["method"]].append(w)
    results = []
    per_subject = []
    for (condition, seconds, gated, method), samples in groups.items():
        meta = dict(condition=condition, seconds=seconds, gated=gated, method=method)
        accepted = [w for w in samples if w["ok"]]
        people = sorted({w["subject"] for w in accepted})
        extracted = sum(w.get("extracted", w["ok"]) for w in samples)
        out = dict(
            **meta,
            n_scored=len(accepted),
            n_total=len(samples),
            n_extracted=extracted,
            extraction_coverage_pct=100 * extracted / len(samples),
            n=len(people),
            total=len(samples),
            scored=len(accepted),
            coverage_pct=100 * len(accepted) / len(samples),
        )
        for res in RESOLUTIONS:
            persons = []
            for subject in people:
                valid = [w for w in accepted if w["subject"] == subject]
                x, y = np.asarray([(w[res + "_gt"], w[res + "_pred"]) for w in valid]).T
                error = y - x
                scheduled = sum(w["subject"] == subject for w in samples)
                persons.append(
                    dict(
                        **meta,
                        subject=subject,
                        resolution=res,
                        windows=len(valid),
                        n_total=scheduled,
                        coverage_pct=100 * len(valid) / scheduled,
                        mae=float(np.mean(abs(error))),
                        mse=float(np.mean(error**2)),
                        rmse=float(np.sqrt(np.mean(error**2))),
                        mean_reference=float(x.mean()),
                        mean_prediction=float(y.mean()),
                        pearson_r=correlation(x, y),
                    )
                )
            per_subject.extend(persons)
            if persons:
                vals = [w[res + "_pred"] - w[res + "_gt"] for w in accepted]
                out[res] = dict(
                    mae=float(np.mean([p["mae"] for p in persons])),
                    rmse=float(np.sqrt(np.mean([p["mse"] for p in persons]))),
                    mean_subject_rmse=float(np.mean([p["rmse"] for p in persons])),
                    pearson_r=correlation(
                        [p["mean_reference"] for p in persons],
                        [p["mean_prediction"] for p in persons],
                    ),
                    pooled_window_mae=float(np.mean(np.abs(vals))),
                    pooled_window_rmse=float(np.sqrt(np.mean(np.square(vals)))),
                )
            else:
                out[res] = None
        results.append(out)
    return results, per_subject


def keymap(results):
    return {(r["condition"], r["seconds"], r["gated"], r["method"]): r for r in results}


def agreement(results):
    stats = keymap(results)
    gate = {}
    for sec in (20, 10):
        matrix = np.array(
            [[stats["clean", sec, False, m][r]["mae"] for r in RESOLUTIONS[:2]] for m in CLASSICAL]
        )
        means = matrix.mean(axis=0)
        diffs = abs(matrix[:, 0] - matrix[:, 1])
        gate[str(sec)] = dict(
            means=dict(zip(RESOLUTIONS[:2], means.tolist(), strict=True)),
            difference=float(abs(means[0] - means[1])),
            individual_differences=dict(zip(CLASSICAL, diffs.tolist(), strict=True)),
            passed=bool(abs(means[0] - means[1]) <= 1.0),
        )
    return gate


def compression(stats, method):
    return float(np.mean([stats[q, 20, False, method][PRIMARY]["mae"] for q in ("Q40", "Q15")]))


def select(results, profiles):
    stats = keymap(results)
    ranks = []
    for model, devices in profiles.items():
        cpu = devices["cpu"]["20"]
        p95 = cpu["full_ms"]["p95"]
        update = cpu["update_s"]["p95"]
        tier = 3
        if p95 <= RULE["scan_p95"]:
            tier = 2
        if p95 <= RULE["live_p95"] and update < RULE["update_exclusive_s"]:
            tier = 1
        ranks.append(
            dict(
                model=model,
                tier=tier,
                mae=stats["clean", 20, False, model][PRIMARY]["mae"],
                compression_mae=compression(stats, model),
                cpu_p95_ms=p95,
                update_s=update,
            )
        )
    ranks.sort(key=lambda x: (x["tier"], x["mae"], x["compression_mae"], x["cpu_p95_ms"]))
    return dict(
        selected=ranks[0]["model"],
        tier=ranks[0]["tier"],
        ranking=ranks,
        pos_compression_mae=compression(stats, "POS"),
    )


def paired_ci(neural, pos, seed=SEED):
    if not neural or neural.keys() != pos.keys():
        raise ValueError("Need paired subjects")
    delta = np.asarray([neural[k] - pos[k] for k in sorted(pos)], dtype=float)
    draws = np.random.default_rng(seed).choice(delta, size=(DRAWS, len(delta)), replace=True)
    return np.percentile(draws.mean(axis=1), [2.5, 97.5]).tolist()


def subject_tests(persons, candidate, subjects):
    tests = []
    for sec in (20, 10):
        for res in RESOLUTIONS[:2]:
            by_method = defaultdict(dict)
            for p in persons:
                if (
                    p["gated"]
                    or p["resolution"] != res
                    or p["seconds"] != sec
                    or p["condition"] != "clean"
                ):
                    continue
                by_method[p["method"]][p["subject"]] = p["mae"]
            neural = by_method[candidate]
            if (
                not neural
                or not set(neural) <= set(subjects)
                or (sec == 20 and set(neural) != set(subjects))
            ):
                raise ValueError("Candidate has incomplete subject coverage")
            family = []
            for method in CLASSICAL:
                control = by_method[method]
                ci = paired_ci(neural, control)
                diff = np.array([neural[i] - control[i] for i in sorted(neural)])
                p = float(wilcoxon(diff, alternative="two-sided").pvalue) if np.any(diff) else 1.0
                family.append(
                    dict(
                        seconds=sec,
                        resolution=res,
                        neural=candidate,
                        baseline=method,
                        n=len(neural),
                        delta=float(diff.mean()),
                        ci=ci,
                        p=p,
                    )
                )
            holm = 0.0
            for i, row in enumerate(sorted(family, key=lambda r: r["p"])):
                holm = min(1.0, max(holm, (len(family) - i) * row["p"]))
                row["holm_p"] = holm
            tests.extend(family)
    return tests


def verdict(pos, neural, ci, latency, update, compression_gain, clip_max):
    mid = max(RULE["mid_floor"], RULE["mid_fraction"] * pos)
    a = dict(
        improvement=pos - neural >= mid,
        ci=ci[1] < RULE["ci_upper_exclusive"],
        cpu=latency <= RULE["live_p95"],
        live_update=update < RULE["update_exclusive_s"],
    )
    scan = latency <= RULE["scan_p95"] and all(
        clip_max[s] <= limit for s, limit in RULE["maximum_clip_s"].items()
    )
    b1 = compression_gain >= RULE["b1_gain"] and neural <= pos + RULE["b1_margin"]
    b2 = neural <= pos + RULE["b2_margin"]
    if all(a.values()):
        result = "A"
    elif scan and b1:
        result = "B1"
    elif scan and b2:
        result = "B2"
    else:
        result = "C"
    return dict(
        verdict=result,
        A_criteria=a,
        scan_latency_passed=scan,
        B1=b1,
        B2=b2,
        pos_mae=pos,
        neural_mae=neural,
        improvement=pos - neural,
        required_gain=mid,
        neural_minus_pos_ci=ci,
        cpu_p95_ms=latency,
        update_p95_s=update,
        compression_gain=compression_gain,
        clip_max_s=clip_max,
        phase5b_authorized=result != "C",
        live_default="candidate" if result == "A" else "POS",
    )
