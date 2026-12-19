# Phase 4 tuning protocol

From the project root in PowerShell, run the complete matrix with the isolated benchmark interpreter.

```powershell
.\benchmark\.venv\Scripts\python.exe .\benchmark\run_ablations.py
```

The runner resolves only UBFC Dataset 2 tuning folders for IDs 1, 3, 4, 5, 8, 9, 10 and 11. It refuses changes to this partition or a test split. The assignment in the output describes processed subjects only. The remaining subjects stay reserved. PURE and MMPD produce skip notices even if populated during Phase 4. The `strata` function accepts annotated window rows with dataset, split, subject, case and algorithm, plus motion, lighting or skin_tone entries listed in the matrix. It skips absent annotations. No attributes are inferred from face colors.

## Matrix and feature cache

Use `benchmark/configs/ablation_matrix.yaml` to configure the cases. The default comparison uses a skin mask, SNR-weighted fusion, 20-second windows, no frame gate and no temporal stabilizer. Ten-second windows test the live buffer duration using the same offline scorer. The benchmark's single-region control is the forehead alone. The matrix projects static RGB separately in each window for timing parity with adaptively fused regions. The older standalone static control in `eval_app_pipeline.py` still projects continuous segments.

The initial pass runs MediaPipe on each original or transformed recording. One detector pass per variant provides masked and unmasked RGB, per-ROI counts, pose, motion, exposure, skin support, sharpness and synchronized references. The ignored `benchmark/.cache/` contains sensitive numeric features. It contains no frame images. Each view key combines the recording signature, mask and mode. Views share numeric arrays instead of duplicating video decoding. The signature includes the resolved source paths, sizes, modification times, cache schema, detector hash, dependency versions, mask settings and preprocessing parameters. Each manifest records the original input SHA-256 from extraction. Reuse checks file metadata to avoid rereading videos. Use `--refresh-cache` after external replacements that preserve file metadata or changes to the extraction code. Bump the schema when changing feature definitions.

- EVM makes a first pass to retain one spatial Laplacian band, filters its pixels on the measured-time 30 Hz grid from 0.70 to 3.00 Hz, samples the result back at the recorded timestamps, and reconstructs an amplified delta in a second pass. It separates gaps above 0.5 s. Pyramid level 3 and alpha 10 are the matrix defaults.
- Dim light multiplies decoded intensities by 0.45. MJPEG uses an in-memory JPEG encode/decode of every frame at quality 15 with original timing. This models severe quantization at a fixed quality, without targeting a particular bitrate. Both are synthetic changes to real video before tracking. They have separate summary groups and figures.

## Gate and coverage

Calibration used optical features and tuning coverage. A steady pitch above the old 20-degree cutoff discarded entire recordings, even with modest yaw and roll. The configured 28-degree pitch limit covers the highest subject-level 99th percentile of absolute pitch rounded up. Yaw and roll retain their 20-degree limits. Keeping 0 dB still left some algorithms below 75% coverage. Lowering the optical cutoff by one dB brought all five into the target range while retaining low-SNR rejections. The defaults apply to the UBFC benchmark. The generic live gate keeps its original rotation and SNR defaults.

With the gate disabled, the strongest measurable ROI is used if none reaches the SNR cutoff. No reference signal informs this decision. Tracking gaps above 0.5 s remain unsupported. For paired UBFC capture gaps up to 1 s the ungated run linearly interpolates both modalities at their actual times. For a tail shorter than 48 samples, ungated extraction and ranking use just enough preceding optical context to reach 48 samples. Scoring uses only the tail. Zero padding cannot recover missing cycles. Shorter than 28 samples is insufficient for the Welch path. Missing signals stay excluded. The gated run retains the original 0.5 s support rule and rejects tails shorter than the projection length.

Each excluded window has one primary reason. For a frame-level support failure, the most frequent warning in the interval determines the category. Per-recording frame counts can overlap. Report coverage alongside gated errors because the samples differ. The post hoc sensitivity CSV also shows what changes after separately excluding weak time support or windows containing device readings below 40 BPM. Primary results keep those windows.

## Metrics and inference

- `toolbox_fft_*` uses paired optical and BVP peaks from the pinned Toolbox. Matrix scoring reuses the upstream detrending operator by length and its FFT and SNR functions. It omits unused all-lag correlation. Tests compare the outputs against the unmodified scorer. Existing unprefixed metric names retain their FFT meaning.
- `welch_hr_*` uses the app's fourth-order zero-phase bandpass and Welch PSD with 4096 FFT points. The reference is the arithmetic mean of native device HR samples in the time interval, using row 2 after paired timestamp deduplication. Windows are half-open with the final endpoint included. A missing HR channel invokes Welch on synchronized BVP. A present but invalid HR channel never triggers reference substitution.
- Errors use prediction minus reference. Limits of agreement are bias plus and minus 1.96 sample SD. Pearson correlations are undefined for constant inputs. Pooled windows weight longer recordings more heavily.
- Signed-rank tests compare absolute errors only for identical complete subject/session/time grids and identical references. Raw two-sided p-values use SciPy's Wilcoxon method with zero differences removed. An all-tie contrast gets p = 1. Holm adjustment is applied separately per resolution. Window dependence within subjects and calibration on these same recordings make p-values exploratory.

Each timestamped folder under `experiments/` includes the effective YAML, source revision, recording hashes, summary JSON, window and subject CSVs, Markdown, LaTeX tables using booktabs and graphicx, and 300 dpi figures. Use the exact commit and stored matrix when reproducing a run. The report names the comparator for each displayed p-value. All tested pairs and adjustments are in `wilcoxon.csv`.
