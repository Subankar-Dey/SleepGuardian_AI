# AGENTS.md — SleepGuardian-AI

## Project identity

SleepGuardian-AI is a Python 3.11 and Streamlit research prototype for reviewing estimated sleep posture and video-derived movement in still images and recorded night-time footage. It is not a medical device and does not diagnose sleep disorders or recommend treatment.

## Technology stack

- Python 3.11 and Streamlit for the application and browser UI
- OpenCV, MediaPipe, Pillow, and NumPy for image, video, and pose processing
- PyTorch and TorchVision for the posture classifier
- Pandas and Matplotlib for result tables, timelines, and plots
- Scikit-learn and Joblib for training and evaluation utilities
- PyArrow is capped below 26 because this project pins NumPy 1.26.4 and MediaPipe requires NumPy below 2
- No database, separate REST backend, or JavaScript frontend is part of the current application

Use `requirements.txt` as the source of dependency constraints. Check compatibility with the pinned NumPy and MediaPipe versions before changing data-stack packages.

## Product objective

Build a polished, responsive dashboard for researchers first and caregivers second. Help reviewers find posture changes and video-derived movement candidates faster than scanning long recordings manually. Keep evidence, uncertainty, and limitations easy to understand.

The SLP and IEEE VIP datasets support in-bed posture and pose research. They are not apnea or sleep-quality ground truth. Check participant overlap and split provenance before describing evaluations as independent.

## UI direction

- Dark navy background: `#0B1120`
- Card background: `#151F32`
- Primary accent: `#38BDF8`
- Secondary accent: `#8B5CF6`
- Success: `#22C55E`
- Primary text: `#F8FAFC`
- Secondary text: `#94A3B8`
- Use Inter typography. Prefer a locally available or self-hosted font; avoid adding a remote font service dependency.
- Use consistent Lucide-style icons with one stroke treatment. Prefer locally bundled SVG assets or supported Streamlit icons; do not add a React frontend just to use an icon library.
- Use rounded surfaces, subtle borders, clear focus states, readable labels, and responsive layouts without horizontal overflow.
- Provide accessible, clickable dark/light theme control and clear loading, error, and empty states.
- Streamlit Components, Streamlit Gallery, shadcn/ui, Aceternity UI, and Lucide may guide visual decisions. Treat React-only examples as references unless a separate frontend is explicitly approved.

## Existing pages and workflows

Preserve the current working navigation and analysis behavior:

- Overview
- Analyze: still image, RGB video, and RGB + thermal workflows
- Results
- Models & data
- About

Preserve these capabilities:

- Still-image posture inference for Supine, Left Side, and Right Side
- PyTorch classifier and relative, uncalibrated class scores
- MediaPipe pose landmarks and skeleton visualization
- RGB/video sampling, temporal posture confirmation, posture periods, timelines, and transition records
- Optical-flow movement candidates for human review
- Torso-motion candidates only where valid analysis data exists
- RGB and thermal frame pairing using an explicit elapsed-time offset
- Thermal-only frame decoding/display and timestamp records, without thermal inference
- Representative visual evidence, result tables, CSV exports, and transparent research-score components
- Optional AI summaries through the existing OpenAI-compatible API helper

Important code locations:

- `app.py`: Streamlit entry point, navigation, image analysis, themes, and overview/about pages
- `modules/trained_posture.py`: posture-model loading and inference
- `modules/video_processing.py` and `modules/video_ui.py`: RGB video analysis and presentation
- `modules/modality_video_ui.py` and `modules/thermal_video.py`: thermal display and RGB/thermal matching
- `modules/pose_estimation.py`, `modules/motion.py`, and `modules/temporal_analysis.py`: pose and temporal evidence
- `modules/ai_summary.py`: optional summary configuration and API request
- `utils/config.py` and `utils/modality_config.py`: paths and processing configuration
- `training/`: data preparation, training, annotation, audits, and evaluation utilities
- `models/`: active model assets and evaluation artifacts

## Research language and limitations

- Describe posture as a model estimate. Confidence/class scores are relative and uncalibrated, not probabilities of correctness.
- Describe optical-flow and torso-motion output as candidates for human review, not abnormal behavior, measured respiration, or confirmed apnea.
- Never calculate or display AHI.
- Do not classify a night as good/bad sleep or provide a validated sleep-quality score, disorder risk, diagnosis, or treatment recommendation.
- A single image cannot provide duration, transitions, movement events, or respiratory-motion timelines. State “Not available from a single image.”
- Thermal-only processing decodes and displays frames. It does not infer posture, movement, breathing, or temperature from thermal pixels.
- Paired RGB/thermal records describe elapsed-time matching only. Do not imply physiological inference, spatial registration, or verified hardware synchronization.
- Keep research-only notices visible without making routine analysis difficult.
- Never invent model metrics, events, dataset results, or clinical evidence.

## AI summaries and secrets

- Keep analysis logic separate from presentation and reuse existing structured results.
- Summaries must use only the minimum allowlisted, non-identifying result facts. Never send uploaded images, video frames, names, local file paths, or personal identifiers to the AI provider.
- The local `.env` file is Git-ignored. Read `AI_API_KEY`, `AI_API_BASE_URL`, and `AI_MODEL` without printing or logging their values. `.env.example` may contain placeholders only.
- Environment variables and Streamlit secrets remain supported. Do not query missing Streamlit secrets files in a way that emits a “No secrets found” warning.
- Clearly label summaries as AI-generated explanations of research-model output, not medical assessments.
- Missing credentials and API failures must not block analysis or CSV exports. Do not fabricate a summary when the provider is unavailable.

## Critical implementation restrictions

1. Never replace actual model predictions or computed results with dummy data.
2. Do not remove working analysis, upload, visualization, pairing, or export functionality during a UI redesign.
3. Do not modify model checkpoints or training code for a UI-only task.
4. Do not change posture classes, classifier logic, preprocessing, temporal confirmation, or video-analysis behavior for a presentation-only change.
5. Preserve privacy and research-only restrictions above.
6. Do not add a database or separate JavaScript frontend without an explicit requirement.
7. Do not rename or move modules without tracing imports and dependencies.
8. Keep `.env`, datasets, private annotations, source recordings, and generated outputs out of public commits.

## Development workflow

Before implementation:

1. Read this file and inspect the relevant parts of `app.py`, modules, utilities, and configuration.
2. Prefer the codebase-memory graph tools for locating code definitions and call paths; use text search for literal strings, config values, and non-code files.
3. Trace the existing UI call flow, model-loading path, result structures, session-state keys, and export behavior before changing them.
4. Make a small implementation plan. Keep analysis and model logic unchanged for UI-only work.

After implementation, run appropriate checks and report exactly what was verified:

1. Check imports and Python syntax.
2. Check dependency compatibility, especially NumPy, MediaPipe, and PyArrow.
3. Launch with `streamlit run app.py` from the repository root.
4. Where practical, verify still-image and RGB-video analysis, RGB/thermal pairing, results, CSV exports, and optional AI configured/missing-key/service-failure states.
5. Confirm still images do not show invented time-based metrics, and thermal-only results do not imply thermal inference.
6. Do not claim a workflow works unless it was actually exercised. State any untested path or unavailable credential clearly.
