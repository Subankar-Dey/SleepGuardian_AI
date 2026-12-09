# SleepGuardian-AI UI implementation prompt

Use this prompt when continuing the dashboard work in this repository.

---

Act as a senior Python developer and Streamlit research dashboard designer. Before editing, inspect the repository, map the current app routes and structured result objects, and read the relevant analysis functions. Use the repository's codebase knowledge graph for code discovery when available. Preserve the current Python analysis backend and connect the UI to it; do not duplicate or replace inference logic.

## Product purpose

SleepGuardian-AI is a research prototype for reviewing posture and movement evidence in sampled nighttime video. Its practical goal is to help a researcher or caregiver find posture periods, transitions, and video-derived movement candidates without manually scanning every frame.

It is not a medical device. It does not diagnose sleep disorders, confirm apnea, calculate AHI, provide clinical recommendations, classify sleep as good or bad, or produce a validated sleep-quality score. SLP and IEEE VIP support in-bed pose and posture research; they do not validate apnea or sleep-quality claims. Do not claim independent evaluation unless subject overlap and split provenance have been checked.

## Required navigation

Build a persistent sidebar with these pages:

1. Overview
2. Image Analysis
3. Video Analysis
4. RGB + Thermal
5. Results
6. Models & Data
7. About & Limitations

Keep a visible dark/light theme toggle and a short research-only notice. Use the established navy/cyan/violet design direction in `AGENTS.md` and `PRODUCT.md`. Keep layouts responsive and avoid horizontal overflow.

## Required page behavior

### Overview

- Explain the project in plain language and show model/application availability based on real files and runtime state.
- Link directly to image, video, and paired RGB + thermal workflows.
- Show only results that exist in the current session; never invent recent activity or timestamps.
- Explain that session results are temporary unless the application implements persistence.
- Keep the research disclaimer visible.

### Image Analysis

- Accept JPEG and PNG, preview the image, and show dimensions.
- Run the existing three-class posture model only after an explicit Analyze action.
- Show Supine, Left Side, or Right Side and the returned relative, uncalibrated class scores.
- Show original image, pose skeleton, and existing pose diagnostics where available.
- Explain that night-time enhancement affects skeleton visualization only if that matches the existing pipeline.
- Show movement, respiratory-motion, duration, and transitions as “Not available from a single image.” Never fabricate time-based values.
- Generate optional AI text only from allowlisted structured result facts. Label it as an AI explanation of model output, not a medical assessment.

### Video Analysis

- Connect to the existing RGB video analysis workflow and supported MP4, AVI, and MOV formats.
- Preserve existing metadata, sampling controls, progress/error feedback, and inference functions.
- Present actual results in distinct sections: video information; posture counts/distribution and observed sample span; timeline and periods; confirmed transitions; movement candidates; respiratory-motion candidates only when valid data exists; representative evidence frames; frame records and CSV export.
- Clearly label movement and torso-motion outputs as candidates for human review. Torso-motion image proxies are not measured respiration or apnea events.
- Show empty states when analysis has not run. Summarize only structured metrics that exist, including data gaps.

### RGB + Thermal

- Preserve the existing RGB, thermal-only, and paired RGB + thermal workflows.
- Keep RGB posture inference separate from thermal decoded-frame display and timing alignment.
- For thermal-only video, state that the app decodes/samples frames but does not infer posture, movement, breathing, or temperature from thermal pixels.
- For paired videos, show the entered time offset and available matched/unmatched frame records and timing residuals.
- AI summaries may describe available synchronization metadata; never infer physiology from thermal images.

### Results

- Select only analyses that actually exist in session state.
- Reuse the existing video result renderer, result records, summaries, and CSV exports.
- Keep image, RGB video, thermal display, and paired results distinguishable.
- Do not imply results are persisted across sessions unless persistence is implemented.

### Models & Data

- Read active checkpoint, class names, preprocessing settings, pose asset, and evaluation records from actual project files.
- Display evaluation split, sample count, metrics, warnings, and confusion matrices only when present.
- Preserve warnings about pseudo-labels and subject-independent validation. Do not invent metrics or present pseudo-label agreement as clinical accuracy.
- Describe datasets according to their actual modalities and labels.

### About & Limitations

- Explain the actual Python/Streamlit/OpenCV/MediaPipe/PyTorch workflow and existing export behavior.
- State the intended research use, local media processing/privacy boundaries, AI summary data minimization, and limitations.
- Clearly state that no apnea diagnosis/AHI, clinical sleep quality, thermal physiology inference, or treatment advice is supported.

## AI API and privacy

- Read credentials only from server-side environment variables, `.env` using the existing loader, or Streamlit secrets as implemented in this repository.
- Never hard-code, display, log, or commit secrets.
- Send only the minimum structured non-identifying result data needed for a summary. Never send source media, frames, names, or local paths.
- Instruct the model to summarize supplied facts only. If the key is missing or the service fails, show a helpful message while preserving analysis and exports. Never substitute a fabricated summary.

## Engineering constraints

- Preserve model checkpoints, posture classification logic, video processing, and exports.
- Keep UI presentation separate from inference where practical, but avoid unnecessary file moves or architecture churn.
- Reuse existing result objects and functions; do not recalculate metrics in a second inference path.
- Do not add fake controls, fake recent analyses, fabricated data, or unsupported pages.
- Do not add a database or separate JavaScript frontend without a demonstrated requirement.
- After edits, run syntax/import checks and launch the Streamlit app. Exercise navigation, theme switching, image/video/paired flows, exports, and AI configured/unconfigured behavior where the environment allows. Report exactly what was and was not verified.

The most important workflow is RGB video review. Help a researcher quickly understand what was observed, what data is missing, and which timestamps merit human inspection.
