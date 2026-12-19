# Webcam rPPG

**Can an ordinary webcam pick up a pulse, and when should the software withhold a reading?** Heart Project explores both questions. It tracks small changes in facial skin colour, compares five signal-processing methods, and shows why a frame or measurement window was rejected.

[Try a synthetic signal](#try-a-synthetic-signal) · [Desktop setup](#desktop-setup) · [Signal processing](docs/architecture.md) · [Offline evaluation](benchmark/README.md) · [License](LICENSE)

![Heart Project desktop with the camera off, regional POS selected, and no pulse estimate](docs/desktop.png)

**Status — research prototype, development paused.** The desktop and offline evaluator work independently. Live readings can be intermittent on consumer cameras. Reliability across cameras is still an open question. Do not use this project for medical decisions.

## Try a synthetic signal

With Git, [uv](https://docs.astral.sh/uv/) and Python 3.11, run the following from a terminal. This example needs only NumPy and SciPy. It opens no camera and uses no model, dataset or personal data.

~~~shell
git clone https://github.com/savish26/webcam-rppg.git
cd webcam-rppg
uv run --no-project --python 3.11 --with numpy --with scipy python -m examples.synthetic
~~~

The [example](examples/synthetic.py) generates a known pulse, irregular timestamps, a competing brightness oscillation and sensor noise. Watch which frequency each method selects. A strong spectral peak can come from motion or lighting. The displayed signal-to-noise ratio (SNR) alone cannot tell you whether a peak is physiological.

## Desktop setup

Windows x64 with Python 3.11 is the tested desktop environment. From the repository root in PowerShell, install the app and its test dependencies.

~~~powershell
uv sync --locked --python 3.11 --extra desktop --extra test --extra onnx
.\.venv\Scripts\python.exe -m pytest app/tests -q -rs
~~~

1. Review the [asset terms](docs/LICENSES_AND_WEIGHTS.md). Download Google's [Face Landmarker task](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) separately and save it as `app/models/face_landmarker.task`. The app verifies its SHA-256 before use.
2. Run the smoke check on blank frames, then launch the desktop. Select **Start camera** when ready.

~~~powershell
.\.venv\Scripts\python.exe -m app.run_cli --smoke
.\.venv\Scripts\python.exe -m app
~~~

3. Face a steady, diffuse light and allow the 10-second window to fill. **Show all checks** separates the current image quality from recent signal history. Use `python -m app --camera 1` in the activated environment to select another device.

The desktop runs locally. It keeps preview frames in memory and saves measurements only on **Export session CSV**. Keep exports private. The optional recorded scan is disabled without separately authorized weights. The ONNX Runtime extra above enables fixture tests. It supplies no model. The live pulse path uses no PyTorch.

For the OpenCV preview, run `.\.venv\Scripts\python.exe -m app.run_cli`. **A** cycles algorithms, **R** resets history and **Q** quits. This CLI writes local diagnostic metadata under ignored `app/sessions/`. Neither interface saves raw video. The [desktop guide](docs/phase6a.md) covers capture settings, signal quality and troubleshooting.

## How the pipeline works

| Step | Implementation | Design choice |
| --- | --- | --- |
| Capture | [OpenCV](app/core/camera.py) | Timestamp each frame. Compare measured throughput with the camera's advertised rate. |
| Track | [MediaPipe landmarks](app/core/face_roi.py) and [skin mask](app/core/skin_mask.py) | Sample the forehead and both cheeks while excluding eyes, lips and other unreliable pixels. |
| Check | [Quality gate](app/core/quality_gate.py) | Flag blur, exposure, pose, motion and missing skin support. Keep frame and window reasons separate. |
| Extract | [GREEN, CHROM, POS, OMIT and LGI](app/core/signal_extractors.py) | Resample RGB traces onto a 30 Hz grid. POS is the live default. |
| Combine | [Regional fusion](app/core/multi_roi.py) and [DSP](app/core/dsp.py) | Compare regional and averaged signals. Detrend, filter at 0.70–3.00 Hz, and locate the Welch spectral peak. |
| Display | [Rolling pipeline](app/core/pipeline.py) and [Qt desktop](app/ui/window.py) | Withhold unsupported estimates. Apply Kalman smoothing only to the live display. |

## What the experiments showed

The [offline study](docs/phase5a.md) compared the original pipeline against synchronized reference signals on UBFC-rPPG. The primary 20-second comparison used 34 held-out subjects without gating. The gated comparison retained 27/34 subjects and approximately 68% of windows. Each subject contributed equally.

> On clean held-out video, EfficientPhys and POS are equivalent within the CI (-0.013 BPM, 95% CI [-0.246, +0.198], p = 0.68). On tuning data with synthetic compression, EfficientPhys is worse (-11.98 BPM, 8 subjects).

These differences compare two methods. They do not give the absolute error of a webcam reading. The original study decision applies only to the evaluated Phase 5A pipeline. [EfficientPhys](docs/phase5b.md) remains an optional, experimental comparison on completed recordings.

### The unresolved live-camera problem

A face can track well while its pulse signal is too weak to separate from lighting changes or motion. Head rotation can also interrupt the sequence of usable samples. The app now reports measured FPS, exposure, pose, regional SNR, frame gaps and matched checks for two ways of combining regions. Camera hardware is one possible contributor. Its effect has not been isolated.

The [next validation protocol](docs/phase6_webcam_protocol.md) calls for synchronized reference measurements. Both error and the proportion of time a reading is available matter. Reporting only accepted windows can hide poor coverage.

## Evaluation and privacy

- **App tests** use synthetic traces, simulated capture and a 233-byte random ONNX test fixture. The Windows MediaPipe 0.10.31 wheel can trigger a platform-tag warning. The smoke command exercises the actual VIDEO task.
- **Benchmark tests** use a separate environment and an independently fetched, pinned evaluator. Follow the [synthetic dataset walkthrough](benchmark/DATASET_SETUP.md). Tests requiring private artifacts skip when they are absent.
- **Research archive** stays private. The repository starts with a source snapshot. Historical revision IDs in the study notes refer to the original archive. The 34 held-out subjects are retired. No personal session logs, biomedical traces, recordings, real weights or third-party source trees are included.

## License and credits

[MIT](LICENSE) covers this project's original code and documentation. External tools, datasets, models and checkpoints have separate terms. Read [Licenses and local assets](docs/LICENSES_AND_WEIGHTS.md) before using the optional research stack. The project builds on work by the MediaPipe team, the authors of the classical rPPG methods, EfficientPhys, rPPG-Toolbox and the dataset creators.
