# Project Contract: Non-Invasive rPPG Heart Rate Monitoring System

## Repository Structure (Two-Track Architecture)
- `/app`        : Lightweight, local-first real-time rPPG engine & user application (minimal dependencies, zero PyTorch training code).
- `/benchmark`  : Offline scientific validation & deep learning benchmarking built around `ubicomplab/rPPG-Toolbox` and reproducible YAML configs.
- `/experiments`: Immutable timestamped JSON/CSV logs, Bland-Altman plots, and ablation tables generated strictly from real dataset runs.
- `/docs`       : Architecture notes, failure-case analyses, and paper revision artifacts.

## Non-Negotiable Engineering Rules
1. **Scientific Integrity**: Never fabricate, smooth, or hardcode metrics. Every MAE, RMSE, Pearson r, and SNR number must be programmatically computed from real dataset outputs and saved with git commit hash + config metadata.
2. **Modern APIs Only**: Use `mediapipe.tasks.vision.FaceLandmarker` (with `face_landmarker.task`), NOT the deprecated/removed `mp.solutions.face_mesh`.
3. **Never Assume Constant FPS**: Always record monotonic hardware/perf_counter timestamps per frame and resample irregularly spaced signals to a uniform grid before spectral analysis.
4. **Zero Data Leakage**: All dataset splits must be strictly subject-independent. Reference ECG/PPG signals are treated as ground truth (never claim lower error than ground truth).
5. **Local-First Privacy**: Raw webcam video must never be transmitted over the network or written to disk unless the user explicitly enables local debug recording.
6. **Verify Before Finishing**: Every phase ends by running automated tests/scripts and reporting exact terminal outputs.