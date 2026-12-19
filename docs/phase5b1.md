# Phase 5B.1 · Recorded-scan integrity and validation protocol

> On clean held-out video, EfficientPhys and POS are equivalent within the CI (-0.013 BPM, 95% CI [-0.246, +0.198], p = 0.68). On tuning data with synthetic compression, EfficientPhys is worse (-11.98 BPM, 8 subjects).

**Verdict B2 applies strictly to the validated Phase 5A pipeline.** Phase 5B interpolates RGB crops before inference. Phase 5A integrated native-frame predictions before interpolating the waveform. The public API uses the first acquired frame as the grid origin. A frozen benchmark window can start slightly earlier. The validation below checks these distinctions without changing the limits. POS remains live. Recorded scans require explicit opt-in. No Phase 6 interface is included.

This historical protocol stopped at the parity gate. Its runner belongs to commit `cc2b1ed`. See [Phase 5B.2](phase5b.md) for the current implementation.

## Verification and order of work

This section records historical steps that require the private archive. For public setup and tests, follow the [README](../README.md).

Run these from the repository root. The benchmark suite uses an explicit directory because the root pytest configuration selects app tests by default. The shared `--capture=sys` setting avoids the Windows pyreadline3 teardown problem.

```powershell
.\.venv\Scripts\pytest.exe -v app/tests
.\benchmark\.venv\Scripts\pytest.exe -v benchmark/tests
.\work\lint\Scripts\ruff.exe check app benchmark --exclude vendor
.\work\lint\Scripts\ruff.exe format --check app benchmark --exclude vendor
```

For a committed revision with local authorized tuning assets and a verified local export, `.\benchmark\.venv\Scripts\python.exe -B -m benchmark.dl.hardening` requires a clean tree. It writes a new run under `experiments` and records that revision in each JSON file. The runtime guard rejects IDs outside 1, 3, 4, 5, 8, 9, 10, 11. Required local evidence includes the Phase 4 clean feature cache and window table from `20261218T011052.381887Z_phase4_ablations`, the Phase 5A frozen tuning table and the Phase 5B clean track hashes. Do not regenerate or inspect retired recordings.

### Frame and window accountability

The frame log is sparse. The recording frame count plus each rejected index, timestamp and simultaneous reason codes determine every decision. Unlisted indices passed. Counts overlap. Legacy warnings remain available. Rotation reasons distinguish yaw, pitch and roll. The live thresholds retain the original numerical tolerance. Phase 4 feature replay retains its exact comparisons. The calibrated benchmark uses pitch 28°, yaw and roll 20°, and the −1 dB ROI cutoff. Generic live defaults remain unchanged.

`test_phase4_frame_and_window_invariance` checks every frame against pre-refactor clean masks, the per-axis replay against the original features and every algorithm/window status against the saved Phase 4 table. Phase 4 includes short tails. Its 29 windows per algorithm differ from the complete-window parity schedule. The acceptance target is 22/29 (75.9%) for GREEN and CHROM and 23/29 (79.3%) for the other three methods. Present retained counts, denominator and percentage alongside gated statistics, separately for each endpoint. Reported frame events within a rejected window can co-occur. They do not individually establish causation.

### Parity and stop rule

1. Assert exact input identity on a uniform 30 Hz clip. Read the frozen clean ungated tuning CSV and check its hash. Match the archive to frame counts, gaps, window offsets and source hashes. Lock membership before scoring. Incomplete tails are separately classified. A scheduled clip needs at least 180 original frames and (n − 1) / elapsed seconds ≥ 25. A long internal gap alone does not disqualify it.
2. Decode each matched interval and run `RecordedScan.analyze` with its original timestamps. Score its cumulative output using frozen `bvp_welch_4096` and archived Row 1 targets. The saved tuning CSV provides predictions, without waveform samples. Reconstruct the Phase 5A waveform from the original tracks, checkpoint and device using the original evaluation code. Require exact agreement with every archived prediction and reference. Use equal weighting across subjects after averaging absolute errors within each subject.
3. The absolute MAE change must be ≤0.25 BPM overall and ≤1.00 BPM for every subject at **both** durations. Report raw waveform Pearson r, clock-aligned r, bandpassed r and spectral peaks. Raw r <0.99 flags waveform divergence. A peak shift of one full-window Fourier spacing (60 / duration in BPM) flags a resolved peak change. These diagnostics may overlap. Compare linear pre-interpolation and the original order on identical tracked crops. Nearest-frame repeats are diagnostic only. No after-the-fact removal of windows or changes to thresholds.
4. Stop on parity failure. Only a pass permits the following stress protocol and three separate AC-powered root processes. Each process verifies CPU-only inference, four intra-op and one inter-op thread and checks Windows power before warm-ups and after clips. Compare per-clip averages, clip times and peak process RSS. The prior root process total includes model arenas, decoder and tracker memory. Crop-only storage does not cap total RSS.

**Stress sampling rule**

select the **nearest source frame** to each target time `k / 25 s` (and `k / 20 s`, `k / 15 s`), preserving the **real source timestamps**.

Collapse duplicate selections without inventing timestamps. Actual rate governs every refusal, including a nominal 25 fps clip measuring below 25. Jitter perturbs acquisition intervals with a fixed seed and preserves elapsed time. Compare mirrored POS and EfficientPhys BPM against their respective original clips. A complete stress case requires ≤0.50 BPM aggregate MAE drift and ≤1.50 BPM per subject. No threshold changes are authorized.

## Implementation checklist

| Requirement | Test |
| --- | --- |
| Independent random-weight graph matches seeded numerical projection on real CPU Runtime | `app/tests/test_hardening.py::test_random_fixture_real_cpu_inference` |
| Optional extra and lock exclusion of PyTorch and ONNX exporter | `app/tests/test_hardening.py::test_onnxruntime_optional_extra_only` |
| Fewer than 180 frames or measured rate below 25 | `app/tests/test_hardening.py::test_short_and_low_fps_refusals` |
| Missing graph or runtime returns unavailable | `app/tests/test_onnx_rppg.py::test_opt_in_and_missing_artifacts` |
| Decoder frames released before next input request | `test_no_full_frames_retained_between_reads` |
| Two resolutions × BGR/RGB × mirrored/original | `test_real_crop_pixel_equality`, one tuning clip, eight cases of eight frames each |
| Pre-session manifest and post-session metadata | `test_manifest_rejected_before_session`, `test_runtime_metadata_rejected_before_run`, `test_provider_fallback_rejected` |

### Complete app change list since Phase 5A

| Phase | Added | Modified |
| --- | --- | --- |
| 5B | `core/onnx_rppg.py`, `tests/fixtures/random.onnx`, `tests/test_onnx_rppg.py` | `core/face_roi.py` and `tests/test_capture_and_cli.py` for manual local model acquisition |
| 5B.1 | `tests/fixtures/random.onnx.json`, `tests/test_hardening.py` | `core/quality_gate.py` and `core/pipeline.py` for diagnostics, `core/onnx_rppg.py` for integrity checks, frame lifetime, RGB support and waveform access |

Phase 5B added optional `onnxruntime==1.23.2` to `pyproject.toml` and updated `uv.lock` with its dependencies. The separate benchmark extra includes `onnx==1.20.0`. Phase 5B.1 adds no runtime dependency. Re-export locally to create the sidecar. See [license and source audit](LICENSES_AND_WEIGHTS.md).

### Package gate and archive reconciliation

Both Windows environments use MediaPipe 0.10.31. The locked Windows x64 wheel is `mediapipe-0.10.31-py3-none-win_amd64.whl`. Its embedded `mediapipe-0.10.31.dist-info/WHEEL` tag reads `cp39-cp39-linux_x86_64`. This discrepancy triggers the `uv pip check` platform warning. The Windows DLL loads in the VIDEO tests. Keep a clean-environment install, wheel metadata inspection, package check and actual packaged VIDEO smoke test as a pre-Phase 7 gate.

Phase 5A result commit `e48eb0e` staged 13 paths. The completion lock hashes 11 files in the result directory. The other two paths are `experiments/phase5_heldout_ATTEMPTS.jsonl` and `experiments/phase5_heldout_LOCK.json`. Phase 5B verified those 11 payload hashes and checked the lock separately. Neither count implies missing payloads.
