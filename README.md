# Driver Drowsiness Detection — Real-Time Camera Prototype

A computer-vision and machine-learning project for **binary driver drowsiness classification** using webcam-based facial behavioral features. It includes a trained Random Forest pipeline, facial landmark extraction via MediaPipe, live OpenCV visualization, and a separately logged experimental safety decision layer.

> **Project scope:** This is an experimental research prototype, not a production-ready vehicle safety device. It has not been validated as a safety-critical system in real driving conditions.

## Features

- Webcam-based facial landmark tracking using MediaPipe Face Landmarker.
- Five behavioral inputs: **PERCLOS**, **Blink Duration**, **Eye Velocity**, **Relative Pitch**, and **Blink Rate**.
- Saved **Random Forest** classification pipeline with median imputation, predicting `Alert` (class `0`) or `Drowsy` (class `10`).
- **20-second individual calibration** followed by a **30-second rolling feature window**; the complete RF pipeline begins at about 50 seconds and is designed to output approximately once per second.
- An experimental eye-closure-based early safety check starts after calibration; confirmation and cooldown logic are logged separately from the raw classifier prediction.
- Live camera overlay and a `live_drowsiness_log.csv` output file.

## Evaluation results

The accompanying project metadata records **video-level, leave-one-subject-out (LOSO)** evaluation over **25 subjects / 50 videos**.

| Metric | Random Forest result |
|---|---:|
| Video-balanced accuracy | **80%** |
| Video macro-F1 | **0.80** |
| Correctly classified videos | **40 / 50** |
| Alert recall | **84%** |
| Drowsy recall | **76%** |

The same metadata records comparison video-balanced accuracies of **78% for XGBoost** and **74% for LSTM**. These are **offline video-level evaluation results**, not measures of the real-time camera system's reliability on roads.

## Repository contents

```text
driver-drowsiness-detection/
├── final_implementation.py
├── driver_drowsiness_final_random_forest.joblib
├── driver_drowsiness_final_random_forest_metadata.json
├── download_face_model.py
├── verify_setup.py
├── requirements.txt
├── .gitignore
└── README.md
```

The model file comes from the original project and is renamed to match the filename expected by the application. The separate Google MediaPipe `face_landmarker.task` file is **not distributed in this repository**; download it using the provided helper before running.

## Quick start — Windows 10/11

**Prerequisites:** Windows with a functioning camera and **Python 3.11 (64-bit)**. The camera access code explicitly selects `cv2.CAP_DSHOW` (DirectShow), so Windows is the intended platform of this release.

From PowerShell, open the extracted project directory and run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python download_face_model.py
python verify_setup.py
python final_implementation.py
```

If PowerShell blocks virtual-environment activation, you can call `.venv\Scripts\python.exe` instead of `python` for subsequent steps without changing your system's execution policy.

**What happens during a run:**

1. Allow camera access when Windows requests it.
2. Look forward and blink normally during the **first 20 seconds of calibration**.
3. The next **30 seconds** build the initial feature window; an earlier closure-based rule can be active during this time.
4. Once the full window is ready, the app displays **ALERT** or **DROWSY** plus the features and raw RF prediction.
5. Press **Q** inside the camera window to stop. The log is written to `live_drowsiness_log.csv`.

For normal demo runs, keep `TRUE_STATE = "UNLABELED"`; setting a true state is intended only for controlled one-state tests. Don't use this application to make real driving decisions.

## Required files and compatibility

- The script expects the `.joblib` model, `.json` metadata, and `face_landmarker.task` in the **working directory**. Run the commands from the repository root.
- The serialized model was created using **scikit-learn 1.6.1**. Keep that version; the model is not guaranteed to load/predict correctly in newer versions. The dependency versions below are chosen for Python 3.11 on Windows but the full live system has not been re-tested in this packaging environment.
- Download the official face landmarker task using `python download_face_model.py`. Official Python guide: https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker/python
- Load `.joblib` files **only from trusted sources**: unpickling serialized models can execute code.

## Technical outline

```text
Webcam frames (OpenCV)
        ↓
MediaPipe face landmarks
        ↓
Eye aspect ratio + relative head pitch
        ↓
Rolling 30-second behavioral feature extraction
        ↓
Median imputation + Random Forest → raw prediction
        ↓
Experimental confirmation / safety rules → displayed system decision
        ↓
On-screen feedback + CSV log
```

At application startup, the saved feature order is checked against the metadata. The separate `verify_setup.py` script checks the model class labels and feature count, and runs a sample prediction. The safety rules do **not** retrain the Random Forest; their effect on the final decision is logged separately.

## Dataset and privacy

The project was developed using UTA-RLDD-related research data. This repository deliberately does **not** include the underlying videos, derived raw datasets, individual participant records, or session logs. Use datasets only as permitted by their own distribution terms. The live application logs observations locally; keep recordings or logs private unless participants consent.

## Limitations and future work

- Video-level LOSO test performance should not be interpreted as guaranteed performance on new live-camera environments.
- Lighting, occlusions, unusual poses, camera frame rates, and missing facial landmarks can affect feature quality.
- Current implementation uses Windows DirectShow and should be adapted and retested for other platforms.
- No audible or hardware-connected safety alarm is implemented; the alarm is displayed onscreen.
- Further live tests, quantitative safety-layer validation, improved edge-case handling, and a visual demo would be useful next steps.

## Third-party attribution

Face-landmark inference uses **Google MediaPipe**. The download helper fetches the official Google-hosted model rather than including a copy. OpenCV, scikit-learn, NumPy, and joblib are third-party dependencies. A repository license for the author's own source code has intentionally **not** been chosen yet.
