# Phase 6 webcam validation protocol

**Status: Frozen — Live Data Collection Deferred to Phase 6B (Pending Raw PPG/ECG Hardware or External Raw-Waveform Dataset)**

Freeze this document before implementing the desktop or collecting observations. Phase 6A covers software and synthetic verification only. Manual resting wrist-pulse counts are permitted solely as an informal software smoke check. Never report them as benchmark evidence or use them to select a default.

## Population and capture

Use a new, consented, subject-independent evaluation cohort or an external raw-waveform cohort with compatible synchronized data. Keep development and evaluation identities disjoint. The 34 retired UBFC-rPPG subjects remain sealed. UBFC-rPPG's approximately 95% light skin-tone composition limits generalization.

Recruit at least 20 distinct subjects with paired primary observations for formal promotion. Aim for balanced light, medium and dark strata. Record self-selected Monk Skin Tone (1–3, 4–7, 8–10) or separately reported Fitzpatrick group (I–II, III–IV, V–VI), scheme and stratum. The scales describe different attributes. Do not infer them from video. Report each stratum separately and require representation of all three for promotion. Preassign the split before scoring. Synthetic fixtures never qualify for promotion.

For each subject cross bright indoor, dim indoor and natural daylight with stationary rest and natural speech/movement. Keep distance, camera, framing and duration matched across conditions. Capture at least 20 s per condition after setup. Record the camera model and index, backend, requested and actual FourCC/codec, resolution, driver FPS, effective FPS `(N - 1) / (t_last - t_first)`, bitrate when available, lighting, motion, tone scheme and stratum. Use actual monotonic acquisition times. Keep all inference frames unmirrored. Record a high-quality or uncompressed stream alongside a realistic compressed stream, or matched sequential takes in the same conditions when hardware prevents simultaneous opens. Document pairing, capture order and any missing conditions. Keep streams local under explicit study consent.

## Reference and synchronization

Require a synchronized **raw contact PPG waveform or raw ECG waveform** at ≥25 Hz with finite, increasing timestamps, nonconstant values and documented units and clock alignment. An oximeter display, device HR series, manual counts and interpolated display readings are inadmissible. Confirm sensor provenance before enrollment. File shape and sampling rate alone cannot authenticate a physiological waveform. Use a common clock or recorded synchronization events to correct offset and clock drift before analysis. Never align by optimizing agreement with the candidate. Exclude unsupported reference windows and disclose coverage. Check raw ECG quality and harmonic ambiguity independently before enrollment. The endpoint below is a spectral rate for either waveform.

## Frozen analysis

Use complete, non-overlapping [start, end) camera windows of **10 s primary**, **20 s secondary** anchored at the first frame. Align raw reference and regional RGB traces independently to the same 30 Hz grid by linear interpolation inside each window. Exclude missing endpoint or interior support over 0.5 s. Count attempted complete camera windows even when reference or face support fails. Preserve the Phase 5A `bvp_welch_4096` endpoint for every pulse and reference. Linearly detrend, use fourth-order zero-phase 0.70–3.00 Hz Butterworth filtering and a full-window Hann Welch PSD with 4096 FFT points, selecting only in-band peaks. No display smoothing.

Compare POS, CHROM and OMIT on the same supported windows with the frozen gated dynamic SNR-weighted ROI pipeline. Pool ordinary capture conditions within subjects. Report codec and condition strata separately. Keep controlled roll trials outside engine selection. Optional EfficientPhys uses the local authorized FP32 native-frame recorded-scan path and production guards. Report its paired subset separately without changing the classical denominator.

1. Compute the mean absolute error against the synchronized reference within each subject. Average those subject MAEs with equal weight. Use the same paired subjects for each comparison.
2. For CHROM and OMIT define paired differences **candidate MAE minus POS MAE**. Run two-sided paired Wilcoxon signed-rank tests against zero, dropping zero differences, assigning p = 1 to an all-zero vector. Apply Holm correction across the two candidates separately per duration. Sort ascending, multiply by remaining hypotheses, take the cumulative maximum and cap at 1.
3. Draw 10,000 paired subject-cluster bootstrap samples with replacement using NumPy default_rng seed **62026**, subjects sorted by ID, same draws for both candidates. Retain each sampled subject's complete cluster. Report percentile 2.5% and 97.5% limits of the mean paired difference.
4. **Only the primary 10 s formal evaluation can recommend changing POS**. Require ≥20 paired subjects and all three tone strata. Require `MAE_POS - MAE_candidate >= max(0.35 BPM, 0.25 * MAE_POS)`, both candidate-minus-POS CI endpoints strictly below 0.0 BPM and Holm-adjusted p < 0.05. If both pass, choose lower MAE, breaking an exact tie in favor of CHROM. Otherwise retain POS. Secondary analyses cannot promote an engine. No script changes the runtime default.

Always print the split label, retained subjects n / total N, retained windows / total windows and coverage % beside every metric, including gated MAE, tests and intervals. Report exclusions and unscorable strata. Preserve commit, configuration and input fingerprints. Never pool synthetic and formal results.

## Controlled roll hypothesis

Run matched stationary, bright-indoor high-quality trials at absolute target roll **0°, 10°, 15°, 20°, 25°, 30°**, recording direction and actual per-frame roll. Hold other factors fixed. Log each frame's timestamp, gate decision, `primary_reason` and `all_reasons`. At each angle report exact subject-level MAE, support, and the count rejected solely by roll. Compare gated coverage and an exploratory ungated classical shadow estimate on the same recorded inputs by angle. The shadow analysis never alters the production 20° threshold. A sharp coverage loss alongside preserved ungated accuracy would support further independent calibration. Roll is a leading hypothesis for the historical 7/34 gated subject losses, not an established cause. Do not inspect retired videos.

## Phase 6B input contract

One local folder per take contains `session.json`, `reference.csv` and `frames.npz`. Timestamps are seconds on the same aligned clock. This is a future research format. Desktop summary exports cannot serve as raw references.

- UTF-8 reference CSV has exactly `timestamp_sec,ppg_or_ecg_value,signal_type`. Each row contains a real timestamp, raw numeric sample and one consistent lowercase `ppg` or `ecg`. No BPM or HR column.
- UTF-8 JSON identifies the subject, split (`evaluation` or `synthetic`), acquisition and reference. Use `trial` = `ordinary` or `roll`, `stream` = `high_quality` or `compressed`, `lighting` = `bright_indoor`, `dim_indoor` or `daylight` and `motion` = `stationary` or `speech_movement`. Use null for unavailable bitrate. Record alignment, units and any sequential-pair notes. Example schema follows.
- Numeric and Unicode NPZ arrays use no pickle. Include `t` (N native seconds), `regions` (N × 3 × 3 RGB means in forehead, left cheek, right cheek order, NaN for missing regions), `valid` (N Boolean), `roll_deg` (N measured angles), `primary_reason` (N strings, empty on acceptance), `all_reasons` (N pipe-delimited strings in gate order). Optional `crops` (N × 72 × 72 × 3 uint8 RGB) and `seen` (N Boolean) enable paired neural evaluation. Do not store full frames in this archive.

```json
{
  "subject_id": "participant-001", "split": "evaluation", "trial": "ordinary",
  "camera": "camera model", "camera_index": 0, "backend": "DSHOW",
  "requested_fourcc": "YUY2", "fourcc": "YUY2", "resolution": [640, 480],
  "reported_fps": 30, "effective_fps": 30, "bitrate": null, "stream": "high_quality",
  "skin_tone_scheme": "Monk", "skin_tone_stratum": "medium",
  "lighting": "bright_indoor", "motion": "stationary", "roll_angle": 0,
  "alignment": "shared acquisition clock", "units": "raw counts", "raw_reference": true
}
```

Run `python -m benchmark.phase6_validate SESSION_DIR [SESSION_DIR ...]` in the benchmark environment. Results belong in a new timestamped experiment. No Phase 6B data collection is authorized by this document.

## Prior evidence

> On clean held-out video, EfficientPhys and POS are equivalent within the CI (-0.013 BPM, 95% CI [-0.246, +0.198], p = 0.68). On tuning data with synthetic compression, EfficientPhys is worse (-11.98 BPM, 8 subjects).

Phase 5A UBFC-rPPG held-out split, 20 s, 34 ungated subjects and 27/34 gated with approximately 68% window coverage. The compression observation uses the eight tuning subjects. Verdict B2 remains tied to Phase 5A.
