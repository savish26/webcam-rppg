# Phase 5B · Experimental recorded scans

**Phase 5B status**

> **FP32 export verified. End-to-end pipeline not validated.**

Phase 5B interpolated cropped images before inference and failed [Phase 5B.1](phase5b1.md) parity. The Phase 5B.2 measurements below supersede its latency and memory figures. Verdict B2 remains formally tied to the Phase 5A pipeline. No retired subject may be reused.

POS remains the live default. EfficientPhys has no camera loop, continuous mode or CLI hotkey. It is off by default. Its intended use here is an optional second estimate after completing a recording.

> On clean held-out video, EfficientPhys and POS are equivalent within the CI (-0.013 BPM, 95% CI [-0.246, +0.198], p = 0.68). On tuning data with synthetic compression, EfficientPhys is worse (-11.98 BPM, 8 subjects).

The accepted Phase 5A verdict is **B2**, clean non-inferiority. The compression result argues against substituting this model for POS. No retired subject participates in Phase 5B. See the [weight and license policy](LICENSES_AND_WEIGHTS.md) before installing the optional runtime or exporting anything.

## Phase 5B.2 · Tuning validation

**Matched parity passed.** The 20 s and 10 s schedules had zero MAE drift for all eight subjects. All 65 BPMs matched the saved PyTorch reference and every filtered waveform exceeded r = 0.999. Production retains the stricter 0.5 s limit, so two windows containing the same 0.746 s capture gap would be refused. This comparison shares cached crops and a frozen time grid. It does not extend Verdict B2 to the recorded-scan API.

**Stress testing found two limits.** The 25.0 fps guard refused 60/65 nominal 25 fps windows. Only one 20 s window was eligible (1/21, 4.76%) and its drift was 0.8789 BPM. The four eligible 10 s windows (4/44, 9.09%) covered only two people. This cannot establish native 25 fps performance. In the mirror test, EfficientPhys exceeded the 1.50 BPM subject limit at 20 s (2.3438 BPM, 20/21 paired windows overall, 95.24%). POS passed the rate and mirror tests. Both methods passed all five jitter seeds. The 0.5 s default remains unchanged, with substantial sensitivity to injected gaps on short recordings.

The private tuning archive retains the paired denominators, seed-level results, waveform diagnostics and gap sizes.

### Validated CPU measurements

**Timing PASS · determinism PASS.** Worst-session full p95 was 20.250 ms/frame (limit 66.7). Clip p95 reached 9.805 s for 20 s and 5.902 s for 10 s (limits 40.0 and 20.0 s). 16/16 subject-duration outputs agreed exactly across all three processes. The highest OS peak working set was **1212.436 MB**.

Three independent Windows processes used the PyTorch-free root environment on AC power. All 60 sampled power readings reported AC connected. The CPU was **AMD Ryzen 7 5800H with Radeon Graphics**. ONNX Runtime 1.23.2 used `CPUExecutionProvider`, `ORT_ENABLE_ALL` and fixed `intra_op_num_threads=4`, `inter_op_num_threads=1`.

Values are **median / p95** over eight clips per duration in each process, one first clip per tuning subject. Each per-frame figure divides processing time by the clip’s native frame count. Each fold and duration had a separate excluded warm-up. Windows peak working set is the high-water mark of the entire process, repeated across both durations in the table.

| Session | s | MediaPipe ms/frame | ONNX ms/frame | Full ms/frame | Clip time (s) | Peak MB | Budget |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 20 | 8.204 / 9.430 | 2.720 / 2.869 | 13.962 / 15.326 | 8.297 / 9.099 | 1212.150 | PASS |
| 1 | 10 | 7.729 / 9.417 | 2.682 / 3.005 | 13.447 / 15.747 | 4.024 / 4.546 | 1212.150 | PASS |
| 2 | 20 | 7.821 / 9.376 | 2.742 / 2.867 | 13.433 / 15.664 | 7.999 / 9.310 | 1212.436 | PASS |
| 2 | 10 | 8.451 / 9.406 | 2.706 / 3.086 | 14.420 / 15.776 | 4.230 / 4.671 | 1212.436 | PASS |
| 3 | 20 | 8.095 / 10.127 | 2.710 / 2.828 | 13.757 / 16.422 | 8.157 / 9.805 | 1211.023 | PASS |
| 3 | 10 | 9.453 / 12.435 | 2.751 / 3.222 | 15.575 / 20.250 | 4.680 / 5.902 | 1211.023 | PASS |

| s | Statistic | MediaPipe ms/frame | ONNX ms/frame | Full ms/frame | Clip time (s) |
| --- | --- | --- | --- | --- | --- |
| 20 | median | 7.821–8.204 | 2.710–2.742 | 13.433–13.962 | 7.999–8.297 |
| 20 | p95 | 9.376–10.127 | 2.828–2.869 | 15.326–16.422 | 9.099–9.805 |
| 10 | median | 7.729–9.453 | 2.682–2.751 | 13.447–15.575 | 4.024–4.680 |
| 10 | p95 | 9.406–12.435 | 3.005–3.222 | 15.747–20.250 | 4.546–5.902 |

The peak remained near the historical 1.2 GB level. Each clip was processed from disk through tracking, inference and DSP. Recorder time and ONNX session creation are excluded. Memory uses `psutil.Process().memory_info().peak_wset` in decimal MB, including runtime libraries and warm-ups.

The figures above refer to the historical study revision `1c01b26c09eebf7b27cd5728336fd2fd470a7277`. The public source snapshot excludes study inputs and derived traces.

## Local setup

Use the existing two Windows environments and the pinned Toolbox source. Manually place the verified Face Landmarker asset at `app/models/face_landmarker.task` and the authorized checkpoint at `benchmark/models/PURE_EfficientPhys.pth`. The exporter checks the upstream commit, model, configs, Git blobs and checkpoint SHA-256. Run from the project root.

```powershell
uv sync --locked --extra test --extra onnx --extra profiling --inexact
uv pip install --python benchmark/.venv/Scripts/python.exe -r benchmark/requirements-phase5b.txt
.\benchmark\.venv\Scripts\python.exe -B -m benchmark.dl.export_onnx
```

The local export is `app/models/efficientphys_pure_fp32.onnx`. Phase 5B.1 requires its adjacent `.onnx.json` sidecar. Re-export old local graphs to create it. The wrapper verifies file size, SHA-256 and the declared contract before creating a CPU-only session from the checked bytes. It verifies the runtime tensors before inference. This checks integrity against corruption. It cannot establish authenticity if both files are replaced. The [Phase 6A desktop](phase6a.md) adds a first-load hash prompt. The low-level Python API remains the caller’s responsibility. See [hardening and validation](phase5b1.md). Verdict B2 applies strictly to the Phase 5A pipeline. The pinned PyTorch version warns that the selected TorchScript exporter is deprecated. The exporter produces a checked, single-file opset 17 graph. No CPU FP16 conversion is used. The only ONNX graph under version control is a random 1×1 convolution with spatial averaging, generated independently by `benchmark.dl.make_fixture`. Never use that fixture for measurement.

## Analyze one completed clip

Supply a finite sequence of BGR frames in memory or a finite local decoder and its paired monotonic acquisition times in seconds. Collect timestamps at capture time. Decoding speed and camera settings cannot substitute for timestamps.

```python
from app.core.onnx_rppg import RecordedScan

scanner = RecordedScan(enabled=True)
result = scanner.analyze(frames_bgr, timestamps_sec, seconds=20)
if result.status == "ok":
    print(result.bpm, result.fps)
else:
    print(result.status, result.reason)
```

`seconds` is optional. The native timestamp guard requires finite strictly increasing observations. Effective FPS = `(N - 1) / (t_last - t_first)`. Fewer than two timestamps, nonpositive elapsed time, duplicates, non-finite values, fewer than 180 native frames or an effective rate below 25.0 fps trigger a structured refusal. Separate `capture_frame_gap_exceeded` and `face_dropout_gap_exceeded` codes distinguish gaps in all timestamps from gaps between tracked faces. Exactly 0.5 s is allowed. The default is 0.5 s. Only the ungated historical parity comparison and informational gap experiment explicitly allow 1.0 s. No rate relaxation is permitted.

## Phase 5B.2 processing contract

1. Retain native RGB crops, their tracking flags and acquisition timestamps. Use the nearest tracked crop only for a missing detection within supported time limits. No frame-rate conversion is performed on the images.
2. Standardize the complete window using one mean and population standard deviation across RGB channels, as in Phase 5A. The fixed graph takes [180,3,72,72] FP32 samples and returns [180,1] differences. The repeated final frame is internal to the graph.
3. Start chunks at native indices 0, 180, … and align a final incomplete chunk to N − 180. Discard its duplicate prefix. Joining yields exactly N raw differences. Integrate once across all N, without per-chunk scaling or resets.
4. Linearly interpolate this one-dimensional waveform onto the 30 Hz window clock using actual timestamps. An explicit benchmark start aligns half-open intervals to the frozen schedule. For a standalone clip the grid begins at its first timestamp.
5. Linearly detrend, filter once with the zero-phase fourth-order 0.70–3.00 Hz Butterworth and search those inclusive limits on the single-segment Hann Welch spectrum. The spacing is 30 × 60 / 4096 = 0.439453125 BPM. Investigate even one bin of disagreement at filtered r ≥ 0.999 using adjacent powers. Do not retune.

## Historical protocol and gates

These steps document the original study. They depend on private research artifacts outside the public release.

Use a clean checkout of the measured commit, the original local Phase 4 and 5A tuning evidence, the Phase 5B clean track cache and the FP32 export with its sidecar. The source loader permits only subjects 1, 3, 4, 5, 8, 9, 10 and 11. Every stage verifies the full expected commit, working tree, model SHA-256, sidecar and pinned reference CSV. The first command prints its run directory. Set `$run` to that exact directory for subsequent commands. Stop immediately on parity failure.

```powershell
$expected = git rev-parse HEAD
.\benchmark\.venv\Scripts\python.exe -B -m benchmark.dl.hardening --expected-commit $expected
if ($LASTEXITCODE) { throw "Parity gate stopped" }
$run = Read-Host "Run folder printed by hardening"
.\benchmark\.venv\Scripts\python.exe -B -m benchmark.dl.stress $run --expected-commit $expected
if ($LASTEXITCODE) { throw "Stress runner stopped" }
.\.venv\Scripts\python.exe -B -m benchmark.dl.ac_sessions $run --expected-commit $expected
```

The registered requirements are aggregate MAE drift ≤0.25 BPM and maximum subject MAE drift ≤1.00 BPM at both durations, with filtered waveform r ≥0.999 on every window. Compare 21 complete 20 s and 44 complete 10 s intervals on identical cached crops. Retain native, uniform and filtered waveforms with cache fingerprints. Separately record ordinary production refusals.

Stress comparisons use the `bvp_welch_4096` reference on paired windows, then average subject MAEs equally. Report retained n and coverage, the mean absolute change in predicted BPM and the absolute change in MAE. The rate subsample rule is nearest source frame to each `k / fps` target time, retaining real source timestamps. Duplicate picks are retained once. Repeated 66.7 ms intervals in a 30 to 25 fps conversion differ from native camera timing. An unmeasured subject prevents a full eight-subject pass.

- Measure POS alongside EfficientPhys. Compare gated POS also on the intersection of gated clean and 25 fps windows. The 15 and 20 fps POS comparisons and synthetic gap sweep are informational.
- Jitter independently perturbs interior timestamps within ±6 ms with fixed seeds 101–105 and joint rejection of invalid clocks. Endpoints stay fixed. The native network output is identical, so resample its archived cumulative trace against each perturbed clock. Recompute POS. Exclude existing gaps over 0.5 s from jitter and injection experiments and disclose these exclusions.
- Re-track mirrored frames with fresh VIDEO tracking. Evaluate BPM changes. For each gated stress condition, require aggregate drift ≤0.50 BPM and maximum individual drift ≤1.50 BPM. Use the worst seed for each criterion. Report peak changes of at least one independent spacing and filtered waveform correlations below 0.99. Do not change guards on failure.
- Remove a contiguous block of captures to obtain the closest available gap from below at 0.10, 0.25, 0.50 and 1.00 s, prioritizing positions near the middle of the window. Preserve surviving timestamps and report realized gaps.
- Measure warmed CPU sessions in three independent root processes on AC power. Require worst-session full p95 ≤66.7 ms/frame and clip p95 ≤40 s / 20 s for 20 s / 10 s clips, with identical BPMs. Log the Windows power plan and OS process peak working set in decimal MB.

The private archive contains the pre-change snapshot used to verify invariance of the original quality checks.

## Historical Phase 5B export and source audit

This table describes the superseded Phase 5B implementation for provenance. Use the Phase 5B.2 order above for current scans.

The [pinned tree](https://github.com/ubicomplab/rPPG-Toolbox/tree/b7500b848f84ad7f86e277b4612563b69f4f88f9) is the source for the following comparison. Paths in the middle column are relative to that tree. The project uses the trained model with its own tracked face and primary endpoint.

| Stage | Toolbox b7500b8 | Project recorded scan |
| --- | --- | --- |
| Input | `configs/infer_configs/PURE_UBFC-rPPG_EFFICIENTPHYS.yaml`, `dataset/data_loader/{PURELoader,UBFCrPPGLoader,BaseLoader}.py` use RGB, static first-frame Haar detection, 1.5× enlargement, image-bound clipping and 72×72 area resize. | `FaceROI.observe` returns pre-gate MediaPipe VIDEO points per frame. `square` reproduces `benchmark/phase5/tracks.py` with bounds in pixel coordinates, rounded center, rounded half-width of 0.75× the larger span, replicated borders, area resize and BGR to RGB. Missing detections use the nearest valid crop in the same window, earlier on ties. |
| Time | The source loader takes complete 180-frame chunks and drops the remainder. | The requested 5B path linearly interpolates crops onto the 30.0 Hz grid **before** chunking. At subframe edges it holds the nearest in-window endpoint. Both parity paths use those same samples. The archived 5A `evaluation.neural_wave` actually interpolated the reconstructed waveform **after** native-frame inference. That order can change predictions. 5B cannot be read as a new estimate of held-out accuracy. |
| Scaling | `BaseLoader.standardized_data` centers and scales across the video before chunking, replacing NaNs with zero. `Standardized` is the input. `DiffNormalized` describes the target. | The project uses float32, a single scalar mean and population SD across the entire independent RGB window, SD floor 1e-7. Transpose to contiguous TCHW. No external input differencing or per-chunk scaling. |
| Context | `neural_methods/trainer/EfficientPhysTrainer.py` flattens NDCHW batches of up to four clips, trims to a multiple of depth × GPU count and repeats the last frame once for the configured single GPU. | Each invocation accepts `frames` float32 [180,3,72,72]. The graph appends one last-frame copy internally, as the isolated 5A predictor did per chunk. This avoids crossing independent clips. |
| Network | `neural_methods/model/EfficientPhys.py` uses temporal first differences, inference batch normalization, four temporal shifts, convolutions, tanh, normalized sigmoid attention, average pooling and dense layers. Dropout is inactive. | Equivalent adjacent subtraction and concatenation replace difference and in-place shifts for export. Eighteen groups of ten shift the first two channel thirds in opposite directions with zero boundaries. The remaining channels pass through. The original learned layers produce `diff` float32 [180,1]. |
| Join | `evaluation/metrics.py` reorders outputs by chunk index. | Keep fixed starts 0, 180, … and align the last incomplete chunk to the end. At 600 samples, starts are 0, 180, 360 and 420. Discard 120 duplicate predictions from the last chunk. Join raw predictions with no scaling, smoothing or overlap averaging. |
| Reconstruction | `evaluation/post_process.py` integrates differential outputs once, applies a smoothness-prior detrend with λ = 100 and first-order forward/backward 0.6–3.3 Hz Butterworth filtering, then a rectangular next-power-of-two periodogram and in-band peak search. | The 5A primary endpoint integrates once in float64, linearly detrends and uses `app.core.dsp.bandpass`, fourth-order Butterworth 0.70–3.00 Hz, zero-phase SOS. One full-length periodic Hann segment, zero overlap, 4096-point FFT and inclusive 0.70–3.00 Hz peak search reproduce `signals.bvp_welch_4096`. Constant PSD normalization cancels at peak selection. The benchmark applies the same primary endpoint to synchronized Row 1 BVP without integrating the reference. |

## Verification on Windows

Run `.\.venv\Scripts\pytest.exe -v app/tests` and `.\benchmark\.venv\Scripts\pytest.exe -v benchmark/tests`. The app tests exercise real ONNX Runtime using the independent fixture when the extra is installed. The benchmark's integration checks require the local model, checkpoint and clean tuning tracks. With the Windows optional extra, pytest's default file-descriptor capture can trigger a `pyreadline3` invalid-handle message at interpreter shutdown. The project now configures Python-level capture automatically.

As documented in the [README](../README.md), `uv pip check` flags the internal platform tag in MediaPipe 0.10.31. Check actual VIDEO execution with `.\.venv\Scripts\python.exe -m app.run_cli --smoke`. Both environments retain the pinned package.
