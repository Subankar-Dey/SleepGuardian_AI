# SleepGuardian-AI

Contactless Sleep Monitoring

This system is an assistive research prototype and is not a medical
diagnostic device.

## Current scope: Checkpoint 2

Implemented:
- JPEG/PNG image preprocessing, pose, skeleton and conservative posture.
- Offline MP4/AVI/MOV decoding and sampled frame analysis.
- Timestamped posture results and per-frame pose-quality information.
- Video metadata, progress indicators and bounded representative frames.
- Posture timeline and sample distribution.
- Downloadable frame-level CSV.

Not implemented:
- Optical-flow motion calculation.
- Respiratory-motion analysis.
- Abnormal event detection.
- Sleep-quality scoring.
- Training or temporal deep-learning models.

This is not a real-time system. No clinical accuracy or diagnostic claims
are made.

## Windows installation

Use Python 3.11, 64-bit.

From the project directory:

```powershell
py -3.11 -m venv .venv
.\.
