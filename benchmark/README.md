# Offline rPPG validation

Start with the generated fixture. The historical Phase 5A held-out study is permanently closed. Archive checks and real-video integration tests require private assets and skip when those inputs are absent. See [source and asset terms](../docs/LICENSES_AND_WEIGHTS.md) before installing the optional research dependencies.

[Installation, dataset layouts and commands](DATASET_SETUP.md) cover a clean setup, the synthetic fixture and all three real-data tracks. No dataset files or model weights are versioned.

## Phase 4 tuning

Run the complete [Phase 4 protocol](../docs/phase4.md) from the project root.

~~~powershell
.\benchmark\.venv\Scripts\python.exe .\benchmark\run_ablations.py
~~~

The matrix uses only the eight original UBFC tuning subjects. It reports paired Toolbox FFT and Welch versus device HR, calibrated coverage, region and algorithm controls, window duration, EVM and separately labeled video perturbations. Feature reuse is local to the ignored benchmark cache.

## Implementation boundary

The benchmark loads the pinned [rPPG-Toolbox source](https://github.com/ubicomplab/rPPG-Toolbox/tree/b7500b848f84ad7f86e277b4612563b69f4f88f9) into `benchmark/vendor/rPPG-Toolbox` using `setup_toolbox.py`. The Git revision and the evaluator's normalized SHA-256 are checked before use. A sparse checkout keeps the required CPU scoring code separate from neural network training. The generated requirements lock covers the adapter and that evaluation subset. Running the complete upstream training CLI would require its own training dependencies.

The YAML files are adapter configurations with the upstream `INFERENCE.EVALUATION_WINDOW` and FFT settings. Use them with `eval_app_pipeline.py`. Subject lists, timestamp readers and the Phase 1 extractor dispatcher belong to this adapter.

## Evaluation protocol

1. Discover recordings by numeric subject and session. Refuse duplicate sessions, overlapping or incomplete partitions and reassignments relative to earlier results for that dataset in this archive. A run processes only the requested split.
2. Each real recording starts with fresh `app.core.face_roi.FaceROI` state. The standalone static control combines the three RGB means with equal weight. Adaptive modes keep independent traces. Synchronized reference PPG enters the scorer only. It never chooses a face region, algorithm or time shift.
3. Restrict the inputs to their common time support. Use the app's time-based linear resampling at 30 Hz. Interpolate tracking gaps up to the app's 0.5 s limit. An ungated paired UBFC acquisition stall may be bridged up to 1 s for both modalities. Keep longer gaps on the timeline and exclude intersecting windows. Invalid clocks fail the run.
4. For the standalone static control, run the exact `app.core.pipeline.extract_pulse` dispatch for GREEN, CHROM, POS, OMIT and LGI once per continuous supported segment. The [upstream unsupervised protocol](https://github.com/ubicomplab/rPPG-Toolbox/blob/b7500b848f84ad7f86e277b4612563b69f4f88f9/unsupervised_methods/unsupervised_predictor.py) then divides each trace and its reference into matching nonoverlapping windows. Default length is 20 s. This provides a finer FFT grid for steady signals than the shorter live buffer. Setting `USE_SMALLER_WINDOW: false` scores the entire recording. The upstream filter needs more than nine samples, so tails of nine or fewer samples are marked `short_tail`. The static control includes longer partial windows and records their sizes. Adaptive modes project and select regions separately within each window, and require 1.6 s of optical support. Ungated tails can use preceding optical context for projection and selection only.
5. The original [calculate_metric_per_video](https://github.com/ubicomplab/rPPG-Toolbox/blob/b7500b848f84ad7f86e277b4612563b69f4f88f9/evaluation/post_process.py) runs on paired raw waveforms with `diff_flag=False`, bandpass enabled, and FFT HR. Its detrending, 0.6–3.3 Hz filter, next-power-of-two periodogram and reference-based SNR apply to both sides of the comparison. SNR uses power around the reference fundamental and second harmonic within ±0.1 Hz relative to remaining in-band power. Live app estimates use a different Welch and peak-based SNR definition. Keep the two protocols separate.

## Phase 3 controls

The published config snapshot includes the effective options, including threshold defaults. CLI values override YAML. A positive `window_sec` must span a whole number of grid samples. Older files can use `INFERENCE.EVALUATION_WINDOW.WINDOW_SIZE`. An explicit `--window-sec` enables windowing.

| Option | Behavior |
| --- | --- |
| `--roi-mode static_3roi` | Phase 2 control, one projection per supported RGB segment |
| `--roi-mode single` | Fixed forehead-only benchmark control |
| `--roi-mode dynamic_snr_weighted` | Project each valid region per window, balance its amplitude and polarity, and fuse by linear power ratios |
| `--min-roi-snr-db` | Minimum optical SNR for single or weighted fusion. UBFC uses -1 dB. Ungated low-SNR windows fall back to the strongest valid region |
| `--use-skin-mask` | Apply landmark exclusions and configurable `skin_mask` thresholds |
| `--use-quality-gate` | Apply `quality_gate` thresholds to real face recordings |

The real-data templates retain the unmasked, ungated static control unless overridden. Compare like-for-like subject and session IDs, input hashes, window boundaries and coverage. Gated adaptive mode requires 1.6 s to score a window. The static control retains the upstream tail policy. Compare on shared eligible windows when exclusions differ. Region SNR for selection comes from optical Welch peaks alone. The Toolbox uses reference PPG only after fusion. Each window records ROI weights and optical SNR where applicable. Per-recording metadata includes detection coverage, warning counts, median valid pixels and clock provenance. The Kalman display is excluded.

The mock image has no face. It exercises masking on three colour strips, and quality gate tests use generated landmark, pose and image inputs. The stress test in `tests/test_phase3.py` adds reproducible independent noise to both cheek traces and compares dynamic fusion with two equal-weight controls. The first uses the original Phase 2 projection. The second projects the same RGB mean in each independent 20 s window to match the timing of dynamic fusion. All three must score all six windows. This checks algorithm behavior only.

## Reporting and interpretation

Each algorithm gets an independent row per subject and pooled window statistics across the selected partition. Longer recordings contribute more windows. Metrics include MAE, RMSE, MAPE against positive reference HR, Pearson r and its two-sided p-value, and mean SNR in dB. The signed error is prediction minus reference. Limits of agreement use mean error ± 1.96 times the sample SD. Undefined values are null in JSON or blank in CSV.

Pearson p-values use the ordinary independent-pairs calculation. Repeated windows from the same subject are correlated. Treat pooled p-values and the unadjusted limits as descriptive. They do not establish subject-level clinical validity. Check scored and excluded counts, especially short tails or lost tracking, before comparing runs. A run with no scorable windows reports zero coverage with undefined error statistics.

Each completed run has a fresh UTC name. Files are prepared together and published by renaming a staging directory. The runner never updates completed results. The summary records the source hash, dirty state, versions, subject assignments and Toolbox pin. Input hashes and clock bounds are in `recordings.json`. Only the synthetic fixture has an additional programmed-rate error. It is labeled throughout and excluded from real-data comparisons.

To replay a recorded configuration, use its stored source revision and the same input bytes. In PowerShell, replace the example path with the run directory printed by the evaluator.

```powershell
$run = "experiments/<timestamp>_<experiment_name>"
& .\benchmark\.venv\Scripts\python.exe benchmark/eval_app_pipeline.py --config "$run/config.yaml"
```

If the data moved, add `--data-root` and check the per-recording hashes. Reproduce local edits separately if the original summary reports a dirty working tree.
