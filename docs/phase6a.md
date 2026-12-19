# Phase 6A · Face pulse desktop

This is a local wellness and research prototype. Do not use it for diagnosis or treatment. Live study collection is deferred under the [frozen Phase 6B protocol](phase6_webcam_protocol.md).

## Start

From the project root, use the environment described in the [quick start](../README.md).

```powershell
.\.venv\Scripts\python.exe -m app
```

Use `--camera 1` for a second OpenCV device. A fresh installation needs the `desktop` extra. The `onnx` extra is optional for scans and required to run all integration tests. Qt Widgets and the custom QPainter trace use PySide6 Essentials. The app makes no network requests and downloads no weights. Supply the verified Face Landmarker task locally as described in the [README](../README.md).

## Five-minute software check

1. Select **Start camera**. Check the actual FourCC and measured FPS. The app requests YUY2 then NV12, checking the driver readback after decoding. Windows first tries DirectShow YUY2 at 640×480 and 30 fps. Both format and decoded size must match. A request can fail or silently return MJPG. Check the selected device in the preview because backend indices may differ. Measured FPS takes precedence over reported FPS, which can be zero or misleading. It finally falls back to the default capture settings. MJPG and H264 show an amber compression caution. Unknown fields stay explicit. Friendly names are best effort when the Windows driver does not expose an unambiguous device name. Mirror Preview changes the display alone.
2. Tilt your head beyond 20° and briefly reduce the light. Open **Show all checks**. Verify roll and low-light guidance, then return to steady, even light. Multiple checks may fire.
3. Stay at rest. Wait for the 10 s POS buffer to fill. Count your wrist pulse for 60 s and compare informally with the live reading. Never log this manual count as benchmark evidence or use it to change defaults.
4. Choose **20 s** and select **Record paired scan**. Verify the local model path and SHA-256 against your trusted export before approving. Declining cancels the scan. Stay still for recording, then compare POS and EfficientPhys side by side. Prefer POS when the absolute difference exceeds 5.0 BPM. A refusal should explain the cause without leaving a neural number on its own.
5. Stop the camera and select **Export session CSV** before restarting or exiting. Inspect the metadata, both FPS fields, frame timestamps, live BPM and SQI, primary and complete reason codes, scan duration, both scan BPMs and the disagreement flag. A rejected scan has a reason in place of the pair. The CSV is a local measurement summary. It does not provide a synchronized reference.

## When the live pulse is hard to acquire

Camera quality (SQI) summarizes the current image and pose. Pulse SNR measures how concentrated the optical signal is around a candidate frequency over several seconds. A well-lit face can still yield a weak pulse. The live card shows the strongest measurable regional SNR from the last check. A dash means no measurement is available. A negative SNR is below the existing 0 dB requirement.

Start with POS in steady, diffuse front light. Center the camera at eye level, keep yaw close to 0° and let the 10 s buffer fill. The live panel compares the regional and averaged signals automatically. **REGIONAL** is the default display. The **AVERAGED** signal weights the three RGB means by their retained pixel counts before extraction. All three regions must be present. The export records each pixel count and the pooling policy. Averaging can reduce independent noise but can also spread motion artifacts. The two tracks share one camera and one landmark pass. The **Matched checks passed** counts show how often each produced an estimate on comparable windows. Overlapping checks are correlated and provide no evidence of BPM accuracy.

Select **Advanced / Experimental → Average three regions** to display the averaged track. The header confirms which track supplies BPM. Switching display does not reset the warmed buffers. Failure on the selected track still withholds the number, even when the other passes. An engine change, a new session or a paired scan boundary restarts the comparison. The regional track remains the default. The paired scan always uses regional POS and reports distinct errors for missing regions, timing gaps, flat signals, short windows and measurable low SNR.

**Show all checks** separates this frame from recent window history. A rejected pose can interrupt support even when the camera keeps delivering frames. `rejected_frame_gap` marks lost accepted samples while `clock_gap` marks a timing interruption. The CSV retains primary and complete reasons and adds separate frame and window reasons, pose angles, luminance, skin coverage, region mode, buffer length and measured SNRs. A repeated `snr_timestamp_sec` identifies the same spectral check across multiple frames. The CSV records both SNRs for matching checks regardless of the selected display. Count a matched check once where `timestamp_sec` equals `matched_snr_timestamp_sec`. The `region_mode` field identifies the selected display. The metadata includes an application source fingerprint so that local edits can be distinguished even with the same Git HEAD. No raw frames or regional RGB traces are exported.

## DirectShow controls and gate settings

The desktop warns below mean Y 60. The low-light rejection stays at 40. After 1.5 seconds of suitable light and passing frames, the desktop requests manual white balance and holds the reported exposure by writing it back. It restarts both optical buffers at this boundary. The worker skips changes during a recorded scan. `Worker(..., stabilize_isp=False)` disables this step. Closing the camera requests auto white balance again if the worker attempted the hold.

Use the session header to review `auto_wb`, `exposure`, `exposure_hold`, `auto_exposure_mode`, `isp_locked` and, after shutdown, `auto_wb_restored`. A DirectShow AE mode of −1 is inconclusive. Exposure and WB are checked independently. A partial lock means only one control was acknowledged. Even confirmed readbacks cannot prove physical stability. `mean_y_before_lock` and `mean_y_after_lock` describe individual frames.

Live face tracking now allows 28° of pitch and 20° each of yaw and roll. The optical gate remains 0 dB with two overlapping 80% Hann segments. Neither the alternative −1 dB threshold nor harmonic credit is enabled. The frozen benchmark uses separate settings.

## What runs

The camera worker uses MediaPipe Tasks VIDEO, native unmirrored frames, a skin mask, the existing live quality gate and dynamic SNR-weighted fusion. POS starts by default. CHROM and OMIT are live alternatives. An engine change resets its history. The first estimate needs at least 5 s. The 10 s rolling estimate updates every 0.5 s and uses the existing Kalman display smoother. Camera cadence is measured over up to 90 native readings as `(N - 1) / (t_last - t_first)`. The scope progressively reveals a recent filtered segment. Rejected windows retain their guidance between estimates.

Qt renders a single latest preview. A scan keeps 72×72 RGB crops or missing entries, supported regional means and acquisition timestamps. It never archives full frames. The camera worker pauses for confirmation and final analysis while the GUI stays responsive. Both estimates use the same half-open native window, with POS computed independently of the live engine and display smoother. Live and paired POS keep the generic 0 dB optical threshold. The Phase 6B validator uses the separate frozen benchmark settings.

The [Phase 5B.2 native scan](phase5b.md) uses the 0.5 s production capture and face-dropout limits, at least 180 frames and effective FPS ≥25.0. A 10 s scan is more sensitive to a 0.5 s gap. Capture interruptions, low signal support, model problems and poor tracking can prevent a pair. Recording ends once the selected interval elapses.

The desktop checks for a local `app/models/efficientphys_pure_fp32.onnx` and adjacent `.onnx.json`. ONNX Runtime loads only after an explicit scan request and approval. The manifest verifies file integrity. A third party could replace both files. Independently verify the digest against a trusted source. Approved hashes are stored in `trusted.json` under Qt’s Windows AppLocalDataLocation for Heart Project. Delete that local file while the app is closed to revoke approvals. A new digest requires new approval. The actual bytes used for the CPU session must match the approved digest. The graph is a non-commercial PURE derivative subject to the [local weights policy](LICENSES_AND_WEIGHTS.md).

The only persistent desktop records are that trust file and explicitly exported summaries. Restarting the camera replaces the in-memory session. Exported data may be sensitive. Save it to a private, local folder.

## Prior evidence

> On clean held-out video, EfficientPhys and POS are equivalent within the CI (-0.013 BPM, 95% CI [-0.246, +0.198], p = 0.68). On tuning data with synthetic compression, EfficientPhys is worse (-11.98 BPM, 8 subjects).

Phase 5A UBFC-rPPG held-out split, 20 s, ungated n = 34 and gated n = 27/34 with approximately 68% of windows retained. The compression observation used the separate eight-subject tuning split. Verdict B2 covers Phase 5A. All retired subjects remain sealed.

## Dormant validator

Future raw data must follow the [frozen schema](phase6_webcam_protocol.md). No camera is opened by the validator. To analyze compatible local session directories after study authorization, use the isolated benchmark environment.

```powershell
.\benchmark\.venv\Scripts\python.exe -m benchmark.phase6_validate <session-folder> <another-session-folder>
```

Optional `--approved-model-sha256` expects the full verified digest and native crops with tracking flags. It adds a separate paired comparison. Only the 10 s gated classical comparison can recommend promotion. The validator writes a new timestamped `summary.json` under `experiments/` with timestamps, reference and feature fingerprints, paired denominators, coverage, conditions, per-subject errors, statistical results and Git provenance. Confirm sensor identity and synchronization independently. A CSV cannot prove its contents are genuine.
