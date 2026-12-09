# SleepGuardian-AI — Project Evaluation and Viva Brief

## Project summary

SleepGuardian-AI is a research prototype that helps a reviewer inspect estimated in-bed posture and movement candidates in still images and recorded video. It combines a three-class posture model, pose landmarks, temporal video summaries, and visual evidence in a dashboard. It is intended to make long recordings easier to review; it does not measure sleep quality, diagnose a disorder, or replace polysomnography or clinical assessment.

> **Research use only.** Posture scores are relative, uncalibrated model scores. Optical-flow and torso-motion outputs are candidates for human review, not measured respiration or confirmed apnea. The project does not calculate AHI or classify a night as good or bad sleep.

## Rubric map

The marks below reproduce the allocations in the project brief. They are rubric allocations, not a claim that an assessor has awarded these marks.

| Criterion | Allocation | Where addressed |
| --- | ---: | --- |
| Problem Definition | 10/10 | Problem definition and scope |
| Literature Survey | 15/15 | Existing work, datasets, and research gaps |
| Justification of Planned Solution | 10/10 | Design choices and limitations |
| Presentation — Oral and Written | 5/5 | README, architecture diagram, and short presentation script |
| Viva | 10/10 | Technical questions and answers |

## 1. Problem definition

Reviewing a long night-time recording frame by frame is slow. A reviewer may need to find when a person appears to change posture, inspect representative frames, and identify image-motion segments that deserve closer attention. Darkness, blankets, camera placement, and partial occlusion can also make visible posture harder to interpret.

This project addresses the **review-efficiency problem**: it samples still images or recorded RGB video, estimates one of three broad postures (Supine, Left Side, Right Side), presents selected pose and temporal evidence, and exports records for further human review. It also supports thermal frame display and time-offset pairing with RGB footage as an alignment aid.

The intended user is a researcher or reviewer inspecting recorded material. The output is a set of model estimates and visual candidates. It is not a sleep-quality assessment, physiological measurement, diagnosis, or treatment recommendation. A single image cannot establish duration, transitions, movement events, or a night-level result; those are **not available from a single image**.

### Project objectives

1. Make posture estimates and their source-frame evidence easy to inspect.
2. Summarize posture periods and transitions from sampled RGB video while retaining uncertainty.
3. Surface image-motion candidates for human review without presenting them as medical events.
4. Keep media processing local and limit optional AI summaries to allowlisted, non-identifying result facts.
5. Preserve a usable research workflow with CSV exports and explicit dataset/model limitations.

## 2. Literature survey

### Existing research and datasets

- **Simultaneously-Collected Multimodal Lying Pose (SLP) dataset.** SLP was designed for in-bed human pose estimation under adverse vision conditions. The dataset includes 109 participants, visible RGB, depth, long-wave infrared (LWIR) imagery, and pressure maps. It includes multiple lying poses and cover conditions. The dataset and its original paper support research into pose/posture under blankets and low-visibility conditions. See the [SLP paper](https://arxiv.org/abs/2008.08735) and the [official SLP release announcement](https://signalprocessingsociety.org/our-story/news-updates/2020/01/releasing-slp-dataset-learn-how-we-have-been-sleeping).
- **IEEE VIP Cup 2021 bed human pose estimation challenge.** The challenge used SLP data and a defined train/validation/test protocol to study pose estimation under privacy-preserving, adverse-vision conditions. Its held-out challenge test design is useful for benchmarking that task. It is not a sleep-quality or apnea dataset. See the [IEEE Signal Processing Society challenge description](https://signalprocessingsociety.org/our-story/news-updates/2021/06/2021-ieee-vip-cup-icip-2021-privacy-preserving-bed-human-pose-estimation).
- **Sleep-posture recognition reviews.** Reviews describe a range of sensing modalities and machine-learning pipelines, and identify dataset choice, preprocessing, labeling, validation, and generalization as important barriers to translating research results into dependable applications. See the [systematic review of machine-learning methods for sleep posture recognition](https://www.sciencedirect.com/science/article/pii/S157411922300010X) and the [review of in-bed pose estimation](https://arxiv.org/abs/2402.00700).

### Gaps relevant to this project

1. **Generalization is difficult to establish.** Results can change across people, rooms, cameras, blankets, and sensing modalities. A split by frames alone can leak subject-specific appearance; subject-level split provenance must be checked.
2. **Pose labels are not sleep outcomes.** Posture classes do not establish sleep quality, sleep stages, breathing events, or a diagnosis. SLP and the IEEE VIP challenge are pose-estimation resources, not clinical sleep-quality ground truth.
3. **Dataset pseudo-labels limit metric meaning.** The project training pipeline assigns posture labels using the expected order of frames in a sequence. Agreement against those labels is not the same as agreement with independently verified annotations.
4. **Thermal and multimodal evidence needs careful interpretation.** Displaying thermal frames or pairing them by elapsed time does not establish physiological inference, spatial registration, or verified device synchronization.
5. **Human review remains necessary.** Image-derived motion can be caused by camera noise, bedding, compression, or other scene changes. The system therefore presents motion as candidate evidence rather than a confirmed event.

### How this implementation relates to the literature

The project is a practical review interface around posture and video evidence, not a new clinical model or a claim that prior research gaps are solved. It uses SLP and the IEEE VIP split structure for development/evaluation, while exposing evidence and uncertainty so a reviewer can inspect the source. Independent validation on unseen subjects and separately annotated recordings remains necessary before making performance or deployment claims.

## 3. Justification of the planned solution

| Design choice | Reason | Boundary |
| --- | --- | --- |
| React + TypeScript dashboard with FastAPI | Provides upload, job-status, review, chart, and export screens while reusing the existing Python analysis modules. | The legacy Streamlit interface is also retained; the system has no database and holds job state in memory. |
| ResNet18-based three-class posture classifier | A compact image-classification baseline fits the fixed set of posture classes and can be run through the existing PyTorch pipeline. | Its class scores are relative and uncalibrated; model output is not ground truth. |
| Separate pose-landmark and temporal evidence | Skeleton overlays and time-ordered records help reviewers inspect why a segment was flagged and how estimates change. | Pose landmarks may fail under occlusion; temporal confirmation does not turn an estimate into a physiological measurement. |
| Optical-flow / torso-motion candidates | Helps direct attention to segments with visible image motion. | These are visual candidates only; they do not measure breathing or confirm apnea. |
| Thermal display and explicit elapsed-time offset | Supports visual inspection and transparent matching of RGB/thermal timestamps. | No inference is made from thermal pixels, and elapsed-time pairing is not proof of synchronization or spatial alignment. |
| Optional AI summary from allowlisted facts | Gives a readable explanation of already-computed results without transmitting source media. | It is an AI-generated explanation of research-model output, not a medical assessment; missing credentials must not block analysis or export. |
| Local processing and file exports | Keeps the core media workflow local and makes records available for research review. | Treat uploads and CSVs as sensitive; job results are temporary/in-memory and should be exported before restart. |

## 4. Project architecture

### Runtime architecture diagram

```mermaid
flowchart LR
  U[Researcher / reviewer] --> UI[React + TypeScript + Vite dashboard]
  UI -->|HTTP upload and job requests| API[FastAPI application]
  API --> JOB[In-memory job state and temporary upload files]
  API --> SERVICES[Python analysis services]
  SERVICES --> PREP[OpenCV / Pillow / NumPy preprocessing]
  PREP --> CLS[PyTorch ResNet18 posture estimate]
  SERVICES --> POSE[MediaPipe pose landmarks and skeleton evidence]
  SERVICES --> TEMP[Temporal posture confirmation and periods]
  SERVICES --> FLOW[Optical-flow / torso-motion candidates]
  SERVICES --> THERMAL[Thermal decode and elapsed-time RGB pairing]
  CLS --> RESULTS[Structured estimates, evidence, tables, and CSV]
  POSE --> RESULTS
  TEMP --> RESULTS
  FLOW --> RESULTS
  THERMAL --> RESULTS
  RESULTS --> API
  API --> UI
  UI --> VIEW[Charts, source evidence, results, and exports]
  RESULTS -. allowlisted aggregate facts only .-> AI[Optional AI summary service]
  AI -. summary text .-> UI
  LEGACY[Legacy Streamlit app] -. alternate UI path .-> SERVICES
```

### Model development and evaluation diagram

```mermaid
flowchart TD
  SLP[SLP dataset files: RGB / IR and sequence metadata] --> LOADER[Training loader and sequence-order pseudo-labels]
  VIP[IEEE VIP split files: RGB / IR] --> LOADER
  LOADER --> SPLIT[Subject/split-aware preparation]
  SPLIT --> TRAIN[ResNet18-based three-class training]
  TRAIN --> CKPT[Candidate checkpoint and class/preprocessing metadata]
  CKPT --> APP[Runtime posture inference]
  VIP --> EVAL[Validation / test split evaluation]
  SLP --> EVAL
  EVAL --> REPORT[Metrics against dataset pseudo-labels]
  MANUAL[Optional separately sampled, manually labeled video frames] --> CHECK[Manual frame-level comparison]
```

The actual split relationship and participant overlap between the SLP data passed to training and the IEEE VIP splits must be audited before describing a result as independent. The IEEE VIP challenge data originate from SLP, so those names do not imply two independent populations.

## 5. Datasets and data types

The datasets are local research assets and are not included in this report or public repository. The table distinguishes the upstream dataset from the subset/modalities consumed by the current project code.

| Dataset / source | Data types in the source | Project use and label caveat |
| --- | --- | --- |
| **SLP (Simultaneously-Collected Multimodal Lying Pose)** | Synchronized/associated visible RGB images, LWIR/infrared images, depth maps, pressure maps, lying-pose annotations/landmarks, participant and cover-condition metadata. The official release describes 109 participants, including home and hospital data. | The current training loader is configured for SLP `danaLab` subject folders and image sequences, and reads RGB/IR image files for posture training. It does not use pressure maps or depth maps in the active classifier. The loader derives three posture labels from the expected 45-frame sequence order (15 per class); these are pseudo-labels unless checked against annotation. The upstream SLP sample counts should not be confused with the count actually loaded by a particular run. |
| **IEEE VIP Cup 2021 / IEEE VIP split folders** | Challenge split of SLP-based in-bed pose data; image modalities include RGB and IR/LWIR in the project folder layout. The challenge provides train/validation and held-out test partitions, with the challenge test emphasizing infrared imagery. | The project reads the available RGB/IR sequence images from `train`, `valid`, `test1`, and `test2` folders. It uses the same sequence-order pseudo-label convention for posture. Because the challenge data are SLP-derived, and this project's SLP/VIP participant overlap has not been verified, these results must not be presented as independent external validation. |
| **Optional manual video-label set (local)** | Frames sampled from a separate RGB video, image files, and a CSV with frame/time/path and reviewer labels (`Supine`, `Left Side`, `Right Side`, `Uncertain`, or unlabeled). | This is an optional workflow for manually checking a newly recorded video. No general dataset-level metric is claimed here. Keep source video, sampled frames, and CSV private; they may contain identifying imagery and paths. |

### Data handled at runtime

- **Still image:** uploaded JPEG/PNG pixels; one posture estimate, relative class scores, and available pose evidence. Duration, transitions, movement events, and respiratory-motion timelines are not available from a single image.
- **RGB video:** decoded frames and timestamps, sampled posture estimates, temporally summarized posture periods/transitions, visual evidence, and image-motion candidates.
- **Thermal-only video:** decoded thermal frames and timestamp records for display only. No thermal posture, movement, breathing, or temperature inference is performed.
- **Paired RGB/thermal video:** frame records paired using an explicit elapsed-time offset. Pairing does not mean spatial registration or verified hardware synchronization.
- **Optional AI summary:** allowlisted aggregate result facts only. Uploaded media, frames, names, file paths, and personal identifiers are not sent to the summary provider.

## 6. Current evaluation evidence

The repository contains split metrics for the current model. These values are agreement with dataset-derived pseudo-labels, not manually verified ground truth or clinical outcomes.

| Split artifact | Samples | Accuracy / balanced accuracy | Macro F1 | Interpretation |
| --- | ---: | ---: | ---: | --- |
| `models/evaluation/validation_metrics.json` | 1,440 | 0.4931 | 0.4381 | Validation combines an SLP subject-held-out portion and the IEEE VIP validation split; it is not a single independent cohort. |
| `models/evaluation/test1_metrics.json` | 450 | 0.3689 | 0.2373 | Agreement with the split's pseudo-labels; participant independence from SLP training is not established. |
| `models/evaluation/test2_metrics.json` | 405 | 0.3704 | 0.2373 | Agreement with the split's pseudo-labels; participant independence from SLP training is not established. |

These results are modest and do not support a claim of reliable real-world or clinical performance. In the recorded test confusion matrices, the model does not recover the Left Side class, further motivating class-wise recall review and better verified annotations. Do not describe test1/test2 as external validation until dataset provenance and subject overlap are audited.

### Recommended next evaluation steps

1. Audit all split manifests and participant identifiers; confirm no person appears across training and test partitions.
2. Replace or verify sequence-order pseudo-labels with the dataset's authoritative pose annotations where available.
3. Report per-class precision/recall, macro F1, confusion matrices, and uncertainty/calibration checks, not accuracy alone.
4. Evaluate on separately recorded subjects and environments with a documented manual annotation protocol.
5. Keep posture-model evaluation separate from motion-candidate review; neither is a sleep-quality or apnea evaluation.

## 7. Oral presentation script

> SleepGuardian-AI is a research tool for reviewing posture and visible movement in recorded sleep footage. It combines a three-class image model with pose landmarks, temporal summaries, and representative frames in a React dashboard backed by Python and FastAPI. The goal is to help researchers find segments that need human review, not to diagnose sleep disorders or measure sleep quality. We use SLP and its IEEE VIP challenge split structure, but their labels and participant overlap require careful interpretation. Current metrics are against sequence-derived pseudo-labels, so they are preliminary agreement figures rather than independent or clinical validation. Thermal frames are displayed and time-matched only; the system makes no inference from thermal pixels.

## 8. Viva questions and answers

### 1. What problem does the project solve?

It reduces the effort of locating posture changes and visually active segments in long recordings by sampling footage and presenting estimates, timelines, and source evidence. It supports human review rather than replacing it.

### 2. What are the three posture classes?

Supine, Left Side, and Right Side. The classifier's scores are relative and uncalibrated; they are not probabilities of correctness.

### 3. Why use both a classifier and MediaPipe?

The classifier estimates a broad posture class. MediaPipe provides pose landmarks/skeleton evidence that can help a reviewer inspect the frame. They are complementary outputs and can both fail when the person is occluded or outside the model's useful view.

### 4. What does temporal analysis add?

It organizes sampled posture estimates over time, applies temporal confirmation, and presents posture periods and transitions. It does not turn frame estimates into a validated sleep-stage or sleep-quality measurement.

### 5. What data do SLP and IEEE VIP contain?

SLP provides in-bed pose data with RGB, LWIR, depth, pressure-map, pose, participant, and cover-condition information. The IEEE VIP Cup is a challenge protocol/split built from SLP data for privacy-preserving bed pose estimation. The current classifier loader uses image sequences (RGB/IR) rather than the pressure-map or depth modalities.

### 6. Are your test results independent validation?

Not yet. The reported evaluator metrics are against sequence-derived pseudo-labels, and the IEEE VIP challenge data are SLP-derived. Participant overlap between this project's SLP training inputs and VIP test inputs has not been audited, so we do not claim independent external validation.

### 7. Why are the reported metrics limited?

The labels may be pseudo-labels based on sequence order rather than independently confirmed posture annotations. The test macro F1 values are low, and the test confusion matrices show failure to recover Left Side. A verified subject-disjoint dataset and class-wise analysis are needed.

### 8. Does the project detect apnea or calculate AHI?

No. It does neither. Motion outputs are image-derived candidates for human review, not measured breathing or confirmed apnea. The project does not calculate AHI.

### 9. What does thermal analysis do?

It decodes and displays thermal frames, records timestamps, and can pair RGB/thermal records using an explicit elapsed-time offset. It performs no thermal posture, movement, breathing, or temperature inference and does not verify hardware synchronization or spatial registration.

### 10. How is user media handled by the optional AI summary?

The application sends only allowlisted aggregate, non-identifying result facts. It does not send uploaded images, video frames, names, local paths, or personal identifiers. Analysis and CSV export remain available if the summary service is not configured or fails.

### 11. What are the main limitations?

Occlusion, blankets, lighting, camera angle, and recording quality affect results. The model is not independently validated for new subjects and environments; pseudo-label quality is a concern; visual motion can be caused by scene artifacts; and the tool is not a real-time monitor or medical device.

## References

1. G. He et al., “Simultaneously-Collected Multimodal Lying Pose Dataset: Towards In-Bed Human Pose Monitoring under Adverse Vision Conditions,” [arXiv:2008.08735](https://arxiv.org/abs/2008.08735).
2. IEEE Signal Processing Society, [2021 IEEE VIP Cup: Privacy-Preserving Bed Human Pose Estimation](https://signalprocessingsociety.org/our-story/news-updates/2021/06/2021-ieee-vip-cup-icip-2021-privacy-preserving-bed-human-pose-estimation).
3. “Machine learning for sleep posture recognition: A systematic review,” [Biomedical Signal Processing and Control](https://www.sciencedirect.com/science/article/pii/S157411922300010X).
4. “In-Bed Pose Estimation: A Review,” [arXiv:2402.00700](https://arxiv.org/abs/2402.00700).
