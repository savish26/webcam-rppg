# Phase 5A cross-dataset evaluation

This is an offline Windows benchmark. Keep the live environment isolated. The two models use official PURE training and validation releases from the pinned Toolbox tree. UBFC is an evaluation target in the upstream YAML filenames. No UBFC subject enters training or model updates. The allowlist is limited to EfficientPhys and TS-CAN. Both predict differences. The official PURE PhysNet configuration uses difference labels, which do not fit the proposed identity reconstruction for a raw waveform. RhythmMamba is outside this allowlist.

## Reproducing the environment

Run from the project root in PowerShell. See [dataset setup](../benchmark/DATASET_SETUP.md) for the original benchmark environment and UBFC Dataset 2 layout. These additions target the Python 3.11 CUDA 12.8 benchmark environment used here.

```powershell
uv pip install --python .\benchmark\.venv\Scripts\python.exe -r benchmark/requirements-phase5.txt
.\benchmark\.venv\Scripts\python.exe -B benchmark/setup_toolbox.py
```

Obtain any authorized research checkpoints separately under the [local weight policy](LICENSES_AND_WEIGHTS.md). The app and source distribution contain none.

Validation compares the local configs, model code and weights with upstream Git blobs, checks the training and validation datasets and hashes the checkpoint bytes. The two networks load with strict parameter matching in evaluation mode. Model weights, the private dataset and run outputs are excluded from Git. Keep the local tuning cache private. Unlike Phase 4, `benchmark/.cache/phase5_tuning/` contains resized facial images from the eight licensed offline recordings. No held-out crops are cached on disk.

## Completed study

The original 34 held-out subjects are permanently retired. The public release disables the one-shot entry point, excludes all prior Git history and omits the frozen evidence, attempt log and completion lock. The historical code remains available for review and tests using generated inputs. The public UBFC evaluator accepts only the original eight tuning IDs.

The study used a clean source revision, tuning-only profiles, an explicit gate, hashed protocol inputs, a single execution lock and an append-only attempt log. After an unsupported optical window interrupted the first attempt, a documented recovery excluded unsupported windows across all paired methods. No primary subject was lost. The report recorded two pre-run diagnostic waivers concerning the 20 s reference outlier fraction and one unresolved 10 s reference peak. The 10% cap was set after viewing the largest tuning differences.

The decision was B2 for the original Phase 5A pipeline only.

> On clean held-out video, EfficientPhys and POS are equivalent within the CI (-0.013 BPM, 95% CI [-0.246, +0.198], p = 0.68). On tuning data with synthetic compression, EfficientPhys is worse (-11.98 BPM, 8 subjects).

## Endpoints and timing

One causal MediaPipe VIDEO track per recording and condition drives both skin-masked dynamic SNR fusion and 1.5× padded square RGB crops. We score complete, nonoverlapping 20 s and 10 s windows starting at the common clock origin. Unfinished tails are excluded by design. Timestamp duplicates retain the first pair. No samples are borrowed from adjacent windows. Both optical and row 1 reference signals use the same 30 Hz grid. Classical RGB is interpolated before extraction. Neural predictions are reconstructed on the original frame clock and then interpolated. Missing crop support uses nearest tracked crops inside the window. Gating applies Phase 4 quality checks including 28° pitch, 20° yaw and roll, a 0.5 s support limit and a −1 dB optical threshold. An unsupported window is excluded across all methods and logged. Losing all primary windows for any subject stops the evaluation.

TS-CAN concatenates normalized differences and standardized appearance. EfficientPhys takes standardized RGB and repeats the last input in each 180-frame chunk for internal differencing. The final chunk aligns to the right, discards overlapped outputs and preserves the remaining values without rescaling. Each reconstructed window uses one cumulative sum and a single linear detrend and fourth-order zero-phase bandpass before full-window Hann Welch. The independent Toolbox path uses its native detrending and FFT. Device HR stays separate, with row 2 values outside 40–200 BPM flagged and retained.

Stress conditions use in-memory JPEG encoding per frame at 70, 40 or 15, or multiply intensities by 0.45 before tracking. Selection uses clean 20 s subject MAE within the best CPU tier, breaking ties by mean Q40/Q15 MAE then full CPU p95. The 20 s p95 incremental update is the live check. It measures 30 new frames and full-window DSP. The cached outputs of complete chunks stay fixed on their original 180-frame boundaries. The update standardizes the current window, finishes newly complete chunks and recomputes the backward-aligned trailing chunk, replacing the old partial tail. The first five test subjects would supply descriptive CPU times during the shared track. Only the frozen tuning times enter the decision. Throughput excludes initialization. Scan limits use the longest observed clip of each duration.

Per-subject MAE values have equal weight. RMSE takes the square root after averaging subject MSEs. Correlation compares subject means. Gated rows show the number of retained people and scored windows. Wilcoxon signed-rank comparisons are two-sided, paired by subject and Holm-adjusted within each four-comparison duration and endpoint family. The percentile interval uses 10,000 paired subject draws with seed 20261218. Only the 20 s ungated row 1 Welch comparison against POS determines the accuracy verdict. Consult `decision_verdict.json`, `summary.json`, `report.md`, `per_subject.csv` and `windows.csv` in the sealed experiment. Generalization beyond this single dataset remains untested.

## Metric gate

The absolute gap between the four-method averages of subject MAEs must be at most 1 BPM separately at each duration. The absolute gap of each method's pooled 20 s MAEs must also be at most 1 BPM. Report individual 10 s differences separately. Unique Row 1 windows must have median absolute difference at most 1 BPM. Report both the mean and median. Per duration, at most 10% may differ by over 3.5 BPM. Also check two exact native bins since the 512-point 10 s FFT has twice the bin width of the 1024-point 20 s FFT. The same windows remain in all analyses.

Reproduce every native peak with single-segment Welch at the Toolbox settings. Verify Row 1 directly against the original pinned implementation. Resolve outliers by finding two distinct maxima with a valley in one finely sampled spectrum. The audit uses half a native bin as the matching tolerance and records wider neighborhoods separately. The finer grid describes the spectrum of the same samples. It supplies no additional physiological observations. See `peak_audit.json` for each intermediate peak when changing band, grid, taper and preprocessing separately. A failed gate records `heldout_permitted=false`. A blocked protocol never authorizes attempts, overrides, or promotion.
