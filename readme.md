# SleepGuardian-AI

SleepGuardian-AI is a contactless sleep-posture monitoring research prototype. It provides a local Streamlit interface for reviewing still images and offline video, with posture estimates, pose visualizations, and time-based summaries.

> **Research use only:** This software is not a medical device and does not diagnose sleep disorders, apnea, or any other condition. Its scores are not calibrated clinical probabilities. Review the source frames and exported records; do not use the output for clinical or emergency decisions.

## What it does

- **Still images:** analyzes JPEG and PNG images, estimates posture, and can apply bounded night-scene enhancement to improve the displayed pose skeleton.
- **RGB video:** samples MP4, AVI, or MOV footage offline and presents posture estimates, temporally confirmed states and transitions, optical-flow movement candidates, and selected visual evidence.
- **Thermal workflows:** displays a thermal-only video or pairs thermal frames with RGB footage by an explicit elapsed-time offset. Thermal pixels are not used for posture, movement, breathing, or temperature inference.
- **Review and export:** shows posture timelines, duration and distribution summaries, transition records, frame-level CSV data, and transparent research-score components.
- **Motion candidates:** estimates torso-motion candidates from video. These are not clinical respiration measurements, and a pause candidate is not an apnea event.

The app is an **offline** analysis tool, not a real-time monitor. Video duration, frame count, dimensions, and upload size are bounded by application settings.

## Technology stack

| Area | Technologies | Role in this project |
| --- | --- | --- |
| Frontend and app runtime | Python, Streamlit | Renders the browser-based interface and handles user interactions in one local app process. |
| Backend and application logic | Python | Coordinates uploads, configuration, inference, video analysis, summaries, and exports. |
| Computer vision and pose | OpenCV (`opencv-contrib-python`), MediaPipe, Pillow, NumPy | Reads and prepares images/video, estimates pose landmarks, and performs image and motion processing. |
| Machine learning | PyTorch, TorchVision, scikit-learn, joblib | Loads and trains posture classifiers and supports model/data evaluation utilities. |
| Data handling and charts | pandas, Matplotlib | Organizes analysis records and produces plots and evaluation charts. |
| Database and persistence | No database | The app does not use SQL, NoSQL, or a separate database server. Models and metadata are local files; exports and generated reports are written as files. |

There is no separate JavaScript frontend, REST API service, or database tier in the current architecture. Streamlit serves the UI while the Python application performs the backend work in the same process.

## Model and assets

The application loads its active three-class posture classifier from `models/`:

- `posture_model.pth` — active checkpoint
- `posture_classes.json` — class names (`Supine`, `Left Side`, `Right Side`)
- `posture_preprocessing.json` — image preprocessing parameters
- `pose_landmarker_lite.task` — MediaPipe pose landmark model used for skeleton evidence

These files are included in the repository's `models/` directory. The active checkpoint is the preserved manually fine-tuned candidate. Its fit agreement was measured on frames used during training and is **not** evidence that it generalizes to new people, rooms, cameras, or recording conditions. The original checkpoint is retained under `models/original_before_manual_candidate_20261013/`.

## Requirements

- Windows 64-bit
- Python 3.11
- Dependencies listed in [`requirements.txt`](requirements.txt)

PyTorch may install a CPU or CUDA build depending on the environment. CUDA is optional; inference falls back to CPU when CUDA is unavailable.

## Install and run

From the repository directory, open PowerShell and run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local address printed by Streamlit. Keep the model checkpoint, class metadata, preprocessing metadata, and pose landmark asset together in the configured model directory.

## Using the app

1. Select **Image**, **Video**, or **Modality-aware video** in the sidebar.
2. Upload the relevant JPEG/PNG image or supported video. RGB video can include infrared night-vision footage.
3. For video, choose a sampling interval and run the analysis. Sampling is offline and may take time depending on the video and hardware.
4. Review the timeline, transitions, representative frames, and movement or respiratory-motion candidates alongside the source footage.
5. For paired RGB and thermal clips, set the elapsed-time offset carefully. Frames that cannot be matched are kept explicit rather than silently treated as synchronized.
6. Export records as needed, and interpret model confidence as a relative model score rather than a calibrated accuracy estimate.

## Configuration

The application defaults to paths inside this repository. Set these environment variables before launching to use alternate locations:

| Variable | Default | Purpose |
| --- | --- | --- |
| `MODEL_DIR` | `models/` | Model checkpoint, class metadata, preprocessing metadata, and pose task asset |
| `DATASET_DIR` | `data/dataset/` | Dataset location used by development and training utilities |
| `OUTPUT_DIR` | `outputs/` | Generated processed data and reports |

For example, in PowerShell:

```powershell
$env:MODEL_DIR = "D:\SleepGuardian\models"
$env:OUTPUT_DIR = "D:\SleepGuardian\outputs"
streamlit run app.py
```

When changing `MODEL_DIR`, provide the required model and pose asset files in that directory.

## Repository map

```text
app.py                  Streamlit application entry point
modules/                Image, video, posture, pose, motion, and visualization logic
utils/                  Configuration and shared utilities
models/                 Active models, metadata, and preserved model snapshots
training/               Dataset preparation, labeling, training, and evaluation scripts
data/                   Local dataset and sample-data location
outputs/                Generated reports and processed artifacts
requirements.txt        Python dependencies
```

Training and evaluation utilities are research workflows. Their results should be interpreted with attention to subject-level data leakage, label quality, and the difference between training-set fit and independent validation.

## Train and evaluate the posture model

Run these commands from the repository root, with the virtual environment activated. The current checkout contains the expected SLP folders under `dataset/SLP` and IEEE VIP splits under `dataset/IEEE VIP`.

Train a new candidate in a separate directory so the active checkpoint in `models/` remains available:

```powershell
python training/train_posture_model.py `
  --slp-root "dataset/SLP" `
  --vip-root "dataset/IEEE VIP" `
  --output-dir "models/retrained_candidate"
```

Evaluate the current model on the available splits:

```powershell
python -m training.evaluate_posture_model --split validation
python -m training.evaluate_posture_model --split test1
python -m training.evaluate_posture_model --split test2
```

Use `python -m` for the evaluator so the repository root is on Python's import path. Evaluation metrics and confusion-matrix images are written to `models/evaluation/`. The evaluator uses dataset pseudo-labels; these results are not an independent clinical validation.

Manual annotation fine-tuning is a separate workflow:

```powershell
python training/train_manual_posture_model.py
```

It reads `data/manual_posture_labels/labels.csv` and writes a candidate under `models/manual_candidate/`; inspect the CSV's image paths before running because some annotations may refer to files outside this checkout. Its fit report can be regenerated with `python training/evaluate_manual_posture_fit.py`, but fit on training annotations does not establish generalization.

## Limitations

- Performance can vary with occlusion, camera angle, bedding, lighting, clothing, body position, and recording quality.
- Posture labels and confidence scores do not establish clinical accuracy.
- Optical-flow and torso-motion outputs are image-derived candidates, not physiological sensor measurements.
- Thermal frames are for display and timestamp matching only; this project does not infer body temperature or physiology from them.
- The prototype has no continuous capture, alerting, or real-time monitoring capability.

Use only footage you are authorized to process, and handle uploads and exported records as sensitive data.
