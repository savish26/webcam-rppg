# Dataset setup on Windows

Run the commands from the Heart Project root in PowerShell. The benchmark uses its own 64-bit Python 3.11 installation and a pinned checkout of the [rPPG-Toolbox evaluator](https://github.com/ubicomplab/rPPG-Toolbox/tree/b7500b848f84ad7f86e277b4612563b69f4f88f9/evaluation). Git and uv must be on PATH.

## 1. Prepare the environment

Review the [third-party terms](../docs/LICENSES_AND_WEIGHTS.md) before fetching the evaluator. For a fresh clone, run these commands once.

```powershell
if (-not (Test-Path benchmark/.venv/pyvenv.cfg)) {
    uv venv benchmark/.venv --python 3.11
}
$py = ".\benchmark\.venv\Scripts\python.exe"
uv pip sync --python $py benchmark/requirements.txt
& $py benchmark/setup_toolbox.py
```

Git Bash users can run `bash benchmark/setup_env.sh` instead. The setup downloads only the selected upstream source directories and the benchmark dependencies. All commands target `benchmark/.venv`. The root `.venv` is for the live app.

For a new PowerShell session set the interpreter again.

```powershell
$py = ".\benchmark\.venv\Scripts\python.exe"
```

The real-data path uses the app’s Face Landmarker. After placing the [Face Landmarker task](../README.md) locally, verify it with `& $py -m app.run_cli --smoke`. This uses blank frames. The synthetic fixture needs no face model.

## 2. Verify with the generated fixture

```powershell
& $py benchmark/tests/make_mock_ubfc.py
& $py benchmark/eval_app_pipeline.py --config benchmark/configs/mock_ubfc.yaml
& $py -m pytest benchmark/tests -v -rs
```

The generator produces `benchmark/tests/mock_ubfc/subject1/vid.avi`, `ground_truth.txt` and a fixture marker one directory above the recording. The video contains a colour patch with six programmed pulse rates. Only the mock config samples three colour strips without landmarks. Leave the face quality gate disabled for this flat test video. The independent acceptance check uses `known_signal_mae_bpm` against the programmed frequencies. The main `mae_bpm` uses the paired optical and PPG FFT peaks. Those peaks can coincide even when the programmed frequency lies between FFT bins.

## 3. Install real recordings

Obtain the datasets from their respective owners. Extract them locally, keeping the original recording names. The default roots below are ignored by Git. Use `--data-root "D:\Research\PURE"` or another absolute path to point at a separate disk. The path must be the directory containing the subject or recording folders.

### UBFC-rPPG

The study is closed. The public evaluator refuses the retired test split and accepts only the eight tuning IDs listed below. Keep all other recordings outside the input folder.

Use [UBFC-rPPG Dataset 2](https://sites.google.com/view/ybenezeth/ubfcrppg), the realistic subset. The adapter expects this layout.

```text
benchmark/data/UBFC-rPPG/DATASET_2/
  subject1/
    vid.avi
    ground_truth.txt
  subject3/
    vid.avi
    ground_truth.txt
  ...
```

The [three reference rows](https://github.com/ubicomplab/rPPG-Toolbox/issues/363) contain PPG, device HR and timestamps in seconds. The Toolbox derives reference HR from the PPG. For original frame-paired recordings with equal sample and frame counts, the third row is the shared acquisition clock. For other recordings, the adapter uses presentation timestamps decoded from the AVI. If these are missing, have a different origin, or represent a retimed export, place the original per-frame acquisition times in `subjectN/frame_times.txt`, one second value per frame on the PPG clock. This file takes precedence. The adapter never stretches the PPG to the video length. At repeated UBFC reference times it keeps the first sample, with its matching frame when paired. Backward timestamps fail. Dropped duplicate counts appear in `recordings.json`.

Run the [full Phase 4 tuning matrix](../docs/phase4.md) from the project root. The runner never selects the reserved test partition.

~~~powershell
.\benchmark\.venv\Scripts\python.exe .\benchmark\run_ablations.py
~~~

For one calibrated tuning run with the standalone adapter use the following command.

~~~powershell
.\benchmark\.venv\Scripts\python.exe .\benchmark\eval_app_pipeline.py --config .\benchmark\configs\ubfc_rppg.yaml --split tuning --window-sec 20 --roi-mode dynamic_snr_weighted --use-skin-mask --use-quality-gate
~~~

### PURE

Get the [TU Ilmenau PURE recordings](https://www.tu-ilmenau.de/en/university/departments/department-of-computer-science-and-automation/profile/institutes-and-groups/institute-of-computer-and-systems-engineering/group-for-neuroinformatics-and-cognitive-robotics/data-sets-code/pulse-rate-detection-dataset-pure). Extract each archive with its matching inner image folder.

```text
benchmark/data/PURE/
  01-01/
    01-01.json
    01-01/
      Image<timestamp_in_nanoseconds>.png
      ...
  01-02/
    01-02.json
    01-02/
      Image<timestamp_in_nanoseconds>.png
  ...
```

The first number is the subject and the second is the motion trial. The reader sorts image timestamps numerically and aligns them with `/FullPackage` entries containing `Timestamp` or `TimeStamp` and `Value.waveform`. It subtracts a single shared origin before converting nanoseconds to seconds. Retain the original timestamps.

```powershell
& $py benchmark/eval_app_pipeline.py --config benchmark/configs/pure.yaml --split tuning
& $py benchmark/eval_app_pipeline.py --config benchmark/configs/pure.yaml --split test
```

### MMPD, optional

Follow the [MMPD release and access instructions](https://github.com/THU-CS-PI/MMPD_rPPG_dataset). Place each MATLAB recording in its matching subject folder.

```text
benchmark/data/MMPD/
  subject1/
    p1_0.mat
    p1_0.frame_times.txt
    p1_0.ppg_times.txt
    p1_1.mat
    ...
  subject2/
    p2_0.mat
    ...
```

The reader supports classic MAT and MATLAB v7.3 HDF5 files containing `video` in time-first RGB order and `GT_ppg`. It accepts normalized floating point video or uint8 samples. The optional MMPD track stays disabled until `--enable-mmpd` is supplied. Its template opts into `allow_nominal_fps: true` for the [published 30 Hz paired format](https://pi.cs.tsinghua.edu.cn/wp-content/uploads/2024/05/%E9%80%9A%E8%AE%AF-EMBC2023-MMPD.pdf). Use `--no-allow-nominal-fps` to require recorded clocks. This exception is restricted to untimed, equal-length MMPD video and PPG.

- Supply recorded frame times in the MAT field `frame_times_s` or a sibling `p1_0.frame_times.txt`.
- For per-frame synchronized PPG with equal sample counts, the frame clock is shared. A separate reference clock can be supplied in `ppg_times_s` or `p1_0.ppg_times.txt`. It is required for unequal counts.
- Sidecars contain one strictly increasing timestamp in seconds per line, using the same origin. Recorded clocks take priority, including a paired reference clock. Invalid clocks and untimed unequal sample counts fail. If the opt-in fallback runs, the summary and recording metadata identify `timestamp_source: nominal_fps_dataset_spec`. Mixed runs show `mixed` plus a source list and each recording’s clock. The webcam, PURE and UBFC paths never use this fallback.

```powershell
& $py benchmark/eval_app_pipeline.py --config benchmark/configs/mmpd.yaml --enable-mmpd --split tuning
& $py benchmark/eval_app_pipeline.py --config benchmark/configs/mmpd.yaml --enable-mmpd --split test
```

## 4. Freeze the split before evaluating

The default real-data templates select tuning. Run the test command only after freezing the pipeline and analysis choices. The suggested subject IDs below are project defaults. They are not official dataset folds.

| Template | Tuning subject IDs | Held-out test |
| --- | --- | --- |
| UBFC-rPPG | 1, 3, 4, 5, 8, 9, 10, 11 | All other IDs |
| PURE | 1, 2 | All other IDs |
| MMPD | 1 through 6 | All other IDs |

For a new PURE or MMPD study, to predeclare a different split before the first run, edit `subjects.tuning` and `subjects.test`. Set `test: remaining` or supply an explicit complementary ID list. Each session for one subject stays in the same partition. A selected partition must contain at least one subject. If only a subset was downloaded, check the resolved IDs in `summary.json`. Preserve prior runs so the history check can detect reassignment. The evaluator can enforce IDs only as supplied by each dataset. Keep aliases and renamed copies out of the data root.

## 5. Read the results

The final console line identifies the new `experiments/<UTC timestamp>_<experiment_name>/` directory. Check `recordings.json` for coverage and input clocks and `windows.csv` for exclusions before comparing `summary.json` and `per_subject_metrics.csv`. The two PNG files use 300 DPI. See [the evaluation protocol](README.md) for definitions, statistical limitations, and replay commands.
