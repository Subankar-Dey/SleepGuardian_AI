# SleepGuardian-AI

SleepGuardian-AI is a contactless sleep-posture monitoring research prototype. It now includes a React + TypeScript research dashboard served by Vite and a FastAPI service that calls the existing Python image, video, pose, and thermal-pairing modules. The original Streamlit application remains available during migration.

> **Research use only:** This software is not a medical device and does not diagnose sleep disorders, apnea, or any other condition. Its scores are not calibrated clinical probabilities. Review the source frames and exported records; do not use the output for clinical or emergency decisions.

## What it does

- **Still images:** analyzes JPEG and PNG images, estimates posture, and can apply bounded night-scene enhancement to improve the displayed pose skeleton.
- **RGB video:** samples MP4, AVI, or MOV footage offline and presents posture estimates, temporally confirmed states and transitions, optical-flow movement candidates, and selected visual evidence.
- **Thermal workflows:** displays a thermal-only video or pairs thermal frames with RGB footage by an explicit elapsed-time offset. Thermal pixels are not used for posture, movement, breathing, or temperature inference.
- **Review and export:** shows posture timelines, duration and distribution summaries, transition records, frame-level CSV data, and transparent research-score components.
- **AI summaries (optional):** can turn allowlisted result metrics into plain-language notes. Source images, video frames, filenames, and local paths are never sent to the summary service. Without credentials, results and exports remain available.
- **Motion candidates:** estimates torso-motion candidates from video. These are not clinical respiration measurements, and a pause candidate is not an apnea event.

Media analysis runs locally and offline; optional AI summaries require a configured network service. The app is not a real-time monitor. Video duration, frame count, dimensions, and upload size are bounded by application settings.

## Technology stack

| Area | Technologies | Role in this project |
| --- | --- | --- |
| Frontend | React, TypeScript, Tailwind CSS, Vite, React Router | Responsive research dashboard, upload workspaces, results, and navigation. |
| API and application logic | FastAPI, Python, Uvicorn | Validates uploads, manages analysis jobs, and adapts HTTP requests to existing modules. |
| Computer vision and pose | OpenCV (`opencv-contrib-python`), MediaPipe, Pillow, NumPy | Reads and prepares images/video, estimates pose landmarks, and performs image and motion processing. |
| Machine learning | PyTorch, TorchVision, scikit-learn, joblib | Loads and trains posture classifiers and supports model/data evaluation utilities. |
| Data handling and charts | pandas, Matplotlib, Recharts | Organizes analysis records, evaluation plots, and interactive frontend charts. |
| Database and persistence | No database | The app does not use SQL, NoSQL, or a separate database server. Models and metadata are local files; exports and generated reports are written as files. |

There is no database. FastAPI job state is held in memory and uses the existing local file configuration. The Streamlit interface remains as a fallback while the React interface uses the new API.

## Run the React + FastAPI application

Use two terminals from the repository root. Python 3.11 is supported.

```powershell
# Terminal 1: install Python dependencies in the project environment
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

```powershell
# Terminal 2: install frontend dependencies and start Vite
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. FastAPI health and API documentation are available at `http://127.0.0.1:8000/api/health` and `http://127.0.0.1:8000/docs`. Configure `VITE_API_BASE_URL` at frontend build time if the API is hosted elsewhere. For a non-local frontend origin, set `SLEEPGUARDIAN_CORS_ORIGINS` on the backend to an explicit comma-separated allowlist.

The API processes uploaded media in temporary files and removes them after the job. Video jobs run through a single worker to prevent overlapping mutable analysis state. Job results are in-memory and are cleared when the backend restarts; download CSVs before shutting it down. Uploaded media is not persisted as a study archive.

## Run the legacy Streamlit application

The existing Streamlit UI and workflows remain available during the React migration:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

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

For the React/FastAPI interface, start Uvicorn and Vite as described above instead of running Streamlit.

Open the local address printed by Streamlit. Keep the model checkpoint, class metadata, preprocessing metadata, and pose landmark asset together in the configured model directory.

## Using the app

1. Use the sidebar to move between **Overview**, **Analyze**, **Results**, **Models & data**, and **About**. Under Analyze, select **Image**, **Video**, or **RGB + thermal**.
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

### Optional AI summaries

Summaries use an OpenAI-compatible chat completions endpoint. For local development, copy `.env.example` to `.env`, then add the key and settings:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
streamlit run app.py
```

Put your provider key after `AI_API_KEY=` in `.env`. The `.env` file is ignored by Git; do not commit or share it. `AI_API_KEY` is required to generate a summary; the other values default to the OpenAI-compatible endpoint and `gpt-4o-mini`. Environment variables and Streamlit secrets are also supported. The app sends only posture class scores/counts, sample counts/spans, candidate counts, and paired-stream timing summaries as applicable. It does not send media, names, filenames, local paths, or other identifiers. Summaries are AI-generated explanations of research-model output, not medical assessments. If the key is missing or the service fails, the analysis and CSV exports continue to work.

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

## Project evaluation and viva

For the problem definition, literature survey, solution justification, architecture diagram, dataset descriptions, current evaluation results, limitations, and viva preparation, see [project_evaluation.md](project_evaluation.md). The report distinguishes project-computed pseudo-label agreement from independent or clinical validation; no sleep-quality rating or diagnosis is produced.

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

### Evaluate on a separate, newly recorded video

The dataset evaluator above does not accept video files. For a quantitative check on a new recording, sample and manually label frames from a video that was not used for training:

```powershell
python -m training.label_posture_frames "D:\SleepResearch\new_night.mp4" `
  --interval 2.0 `
  --output-dir "data/manual_posture_validation/new_night_frames" `
  --output-csv "data/manual_posture_validation/new_night_labels.csv"
```

In the labeling window, use **1** for Supine, **2** for Left Side, **3** for Right Side, **U** for Uncertain, **N** to leave a frame unlabeled, **B** to undo, and **Q** to save and exit. Review enough frames to represent all postures you expect; uncertain and blank labels are excluded from scoring.

Compare the active model with the manual candidate and save per-frame predictions:

```powershell
python -m training.evaluate_posture_validation `
  --labels-csv "data/manual_posture_validation/new_night_labels.csv" `
  --output-csv "outputs/manual_posture_validation/new_night_comparison.csv" `
  --training-labels-csv "data/manual_posture_labels/labels.csv" `
  --candidate-dir "models/manual_candidate"
```

The evaluator checks that the labeled source video does not overlap the training-label CSV and exits if it finds overlap. It reports frame-level posture agreement for the active checkpoint and candidate; it does not evaluate movement candidates, respiratory-motion candidates, or clinical outcomes. The comparison CSV includes the sampled source frame paths and predictions, so keep it private with the source footage. For a qualitative end-to-end check without ground-truth labels, upload the separate video on the app’s **Video analysis** page; that workflow does not calculate accuracy.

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
