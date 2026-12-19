# Live rPPG signal path

## From camera to RGB

1. `Camera.read()` samples `perf_counter()` immediately after each successful read. Reported FPS uses actual elapsed time over a recent deque of captures. The 30 Hz analysis grid is independent of the capture rate.
2. [MediaPipe Tasks Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker?tab=Python) runs synchronously in VIDEO mode. Integer millisecond timestamps advance strictly for the task. DSP retains the original floating-point seconds.
3. `measure_regions` constructs convex hulls for the forehead and two anatomical cheeks. It masks each local bounding box, measures BGR and returns RGB plus polygon vertices. The masked path drops individual clipped or undersized regions. The unmasked control keeps the original three-region geometry requirement. Losing the face resets tracking history.
4. The time-bounded deque keeps one extra sample to interpolate at the oldest boundary. A capture gap longer than 0.5 s resets it. Windows averaging 6 FPS or less cannot support the upper band edge and yield no estimate.
5. Linear interpolation uses a grid ending on the latest observed sample. Each extractor receives an N × 3 float array. The app keeps a maximum of 301 analysis points at the default duration, including both endpoints.

## Skin support and quality

The live mask subtracts the two eye and eyebrow hulls, two nostril hulls and the lip hull. OpenCV YCrCb uses the order Y, Cr, Cb. The default Cr bounds are 133–173 and Cb bounds are 77–127. A warm-pixel median below Y 120 permits bounded chroma expansion toward neutral. The mask excludes extreme luminance, very dark relative outliers and regions with fewer than 40 retained pixels. This low-light heuristic has synthetic coverage only. It does not infer a skin type or establish performance across Fitzpatrick groups.

The quality gate measures Laplacian variance on the face crop and the Y histogram on the original polygons, before removing highlights. It rejects variance below 25, mean Y below 40, more than 10% of pixels above 245, less than 35% retained support, an unavailable pose, absolute yaw or roll above 20 degrees, absolute live pitch above 28 degrees, and median landmark speed above 0.85 face widths per second. Pose uses the [Face Landmarker transformation matrix](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker?tab=Python) with scale removed. The minimum normalized margin determines the 0–100 quality score. These are initial engineering thresholds.

## Fusion and display

Each accepted frame contributes named RGB samples at the original acquisition time. Each eligible region must span the analysis window without a gap longer than 0.5 s. The three modes support equal RGB averaging, highest-SNR selection, and weighted pulse fusion. Both adaptive modes exclude flat traces and optical SNR below `min_roi_snr_db` (initially 0 dB). Dynamic fusion matches polarity to the best bandpassed pulse, scales each projection by its in-band standard deviation, and normalizes the linear power ratios 10^(SNR/10) into weights. If all regions fail, the estimate is unavailable.

Only the live BPM readout uses a scalar Kalman random walk. Higher SNR or quality reduces the measurement variance. Rejected frames cannot update the filter. The desktop blanks the readout on rejection. A gap over 0.5 s in accepted samples clears the buffer. Algorithm changes, lost faces and manual resets clear the filter. The raw estimate remains available as `Estimate.bpm`. No benchmark uses the stabilized value.

## Projections

| Method | Implementation |
| --- | --- |
| GREEN | Raw green channel |
| [CHROM](https://doi.org/10.1109/TBME.2013.2266196) | Normalize 1.6 s windows. Form two chrominance axes, bandpass each, subtract after standard-deviation matching and overlap-add with 50% Hann windows. Reflect the ends to retain incomplete tails. |
| [POS](https://doi.org/10.1109/TBME.2016.2609282) | Use normalized local RGB over 1.6 s to form G − B and G + B − 2R. Combine using their standard deviations, remove the local mean and overlap-add at one-sample hops. |
| [OMIT](https://github.com/ubicomplab/rPPG-Toolbox/blob/main/unsupervised_methods/methods/OMIT.py) | Reduced QR of the 3 × N colour matrix gives the first orthonormal direction. Project it out and keep the residual green component. |
| [LGI](https://github.com/ubicomplab/rPPG-Toolbox/blob/main/unsupervised_methods/methods/LGI.py) | Project out the leading left singular vector of the 3 × N colour matrix and keep the residual green component. |

## Spectrum and display

All methods feed linear detrending and a fourth-order Butterworth design applied forward and backward in second-order sections from 0.70 to 3.00 Hz. CHROM also filters its component axes before mixing. Welch estimation uses a 4096-point FFT and two overlapping Hann segments, each covering 80% of a normal analysis window. Longer segments help separate the target from nearby motion. Zero padding refines the sampled frequency grid. Physical resolution still depends on the observation duration.

BPM is 60 times the frequency of the strongest in-band bin. SNR in dB is 10 log10 of the summed in-band power within ±0.15 Hz of that bin divided by all other in-band power. Flat windows clear the reading. The raw BPM and SNR are preserved independently of display stabilization. The scope scrolls through up to four seconds of filtered samples with one update interval of display delay. Only its vertical scale is normalized for readability.

## Failure cases and evaluation

- Periodic head motion, flicker, glare or automatic exposure changes can dominate the spectrum. Strong SNR alone cannot identify a physiological source.
- Initial estimates have less frequency resolution. Sustained occlusion or face loss restarts warmup. Use R when switching people.
- The model tracks a single face. It performs no identity matching.
- Synthetic signals check implementation behavior only. Real accuracy still requires independent subjects and synchronized ECG or contact PPG in the offline track. The live SNR log is separate from scientific experiment artifacts.
