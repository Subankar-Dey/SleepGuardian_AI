# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Primary users are sleep researchers reviewing recorded overnight or in-bed footage. Caregivers are a secondary audience who may use the summaries to locate footage for human review.

## Product Purpose

SleepGuardian-AI is a local research dashboard that analyzes still images and recorded night-time video to summarize estimated sleep posture and video-derived movement. Its success is helping a reviewer find posture changes and candidate periods of movement more quickly than scanning a long recording manually.

## Positioning

The application combines three-class posture estimates with time-based video summaries and representative visual evidence in one review workflow. It is an assistive research prototype, not a sleep-disorder diagnostic or treatment system.

## Operating Context

The application runs locally as a Streamlit web app. Users can analyze JPEG/PNG images, offline MP4/AVI/MOV RGB or night-vision videos, thermal-only clips for display and timestamped sampling, and explicitly time-paired RGB plus thermal clips. Results are reviewed alongside the source media and can be exported as CSV.

## Capabilities and Constraints

- Current posture classes are Supine, Left Side, and Right Side.
- Still-image output includes a posture estimate, relative model score, and optional pose skeleton evidence. A still image cannot support duration, transition, movement-event, or respiratory-motion timelines.
- RGB video analysis provides sampled posture results, temporal confirmation, posture periods and transitions, optical-flow movement candidates, torso-motion candidates when valid, representative frames, and CSV records.
- Thermal-only processing decodes and displays sampled frames; thermal pixels are not used for posture, movement, breathing, or temperature inference.
- Paired RGB/thermal processing matches frames by elapsed timestamp and an explicit offset. It does not establish hardware synchronization or spatial registration.
- Confidence is not calibrated probability. Movement and respiratory-motion outputs are candidates for human review, not physiological measurements or diagnoses.
- Do not label a night good/bad or provide a validated sleep-quality score, disorder risk, apnea confirmation, AHI, or treatment advice. The current datasets and labels do not validate these outputs.
- SLP and IEEE VIP data support in-bed posture/pose research; they are not apnea or sleep-quality ground truth. Check participant overlap before describing evaluations as independent.
- AI summaries must be grounded in structured, non-identifying analysis results. Never send source images, video frames, local file paths, or personal identifiers to the summary service. Missing credentials or API failures must not block the analysis results or exports.
- Preserve existing Python models, computer-vision logic, video processing, model paths, and exports. No database or separate JavaScript frontend is required.

## Brand Commitments

Keep the SleepGuardian-AI name and research-only positioning. The current user-approved dashboard direction uses a dark navy foundation (`#0B1120`), card surfaces (`#151F32`), cyan and violet accents, Inter typography, Lucide-style icons, and dark/light themes.

## Evidence on Hand

The repository includes the Streamlit app, Python image/video/posture modules, posture model assets, SLP and IEEE VIP dataset folders in the local development checkout, and saved evaluation artifacts. The app's existing pipeline produces posture, movement, respiratory-motion candidate, thermal pairing, and CSV outputs described above. No independently confirmed apnea labels or validated sleep-quality labels are present in the application workflow.

## Product Principles

- Put evidence and source-frame review ahead of interpretation.
- Separate model estimates, movement candidates, and thermal display data.
- Use plain language that makes uncertainty understandable.
- Never imply clinical certainty unsupported by labels or validation.
- Keep the analysis workflow local and preserve existing outputs.

## Accessibility & Inclusion

Use readable labels, adequate contrast, responsive layouts, and clear loading, error, and empty states. No formal conformance level has been specified.
