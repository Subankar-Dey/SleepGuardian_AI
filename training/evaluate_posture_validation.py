"""Compare original and manual-candidate posture models on a genuinely held-out video.

Run from the SleepGuardian-AI project root:
  .\\.venv\\Scripts\\python.exe -m training.evaluate_posture_validation \\
    --labels-csv data/manual_posture_validation/labels.csv \\
    --output-csv data/manual_posture_validation/comparison_report.csv

This script refuses to evaluate on any video path also present in the training
annotation CSV (data/manual_posture_labels/labels.csv). Keep the validation
video separate from all videos used to fine-tune the candidate.
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from modules.trained_posture import TrainedPostureModel

CLASS_ORDER = ["Supine", "Left Side", "Right Side"]
CONFIRMED_LABELS = set(CLASS_ORDER)


def resolve_path(raw: str | Path, root: Path) -> Path:
    path = Path(str(raw).strip().strip('"')).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def normalized_video_key(raw: str, root: Path) -> str:
    if not raw:
        return ""
    try:
        return os.path.normcase(os.path.normpath(str(resolve_path(raw, root))))
    except (OSError, ValueError):
        return os.path.normcase(os.path.normpath(raw.strip()))


def compute_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    matrix = [[0 for _ in CLASS_ORDER] for _ in CLASS_ORDER]
    for truth, pred in zip(y_true, y_pred):
        matrix[CLASS_ORDER.index(truth)][CLASS_ORDER.index(pred)] += 1

    total = len(y_true)
    correct = sum(matrix[i][i] for i in range(len(CLASS_ORDER)))
    class_metrics = []
    recalls_for_present_classes = []
    f1s = []
    for index, label in enumerate(CLASS_ORDER):
        support = sum(matrix[index])
        predicted = sum(matrix[row][index] for row in range(len(CLASS_ORDER)))
        tp = matrix[index][index]
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if support:
            recalls_for_present_classes.append(recall)
        f1s.append(f1)
        class_metrics.append({
            "class": label,
            "support": support,
            "correct": tp,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })
    return {
        "count": total,
        "accuracy": correct / total if total else 0.0,
        "balanced_accuracy": sum(recalls_for_present_classes) / len(recalls_for_present_classes) if recalls_for_present_classes else 0.0,
        "macro_f1": sum(f1s) / len(f1s) if f1s else 0.0,
        "matrix": matrix,
        "per_class": class_metrics,
    }


def print_metrics(name: str, metrics: dict) -> None:
    print(f"\n{name}:")
    print(f"  Label agreement:      {metrics['accuracy']:.3f}")
    print(f"  Balanced agreement:   {metrics['balanced_accuracy']:.3f}")
    print(f"  Macro F1:             {metrics['macro_f1']:.3f}")
    print("  Per-class precision / recall / F1 (support):")
    for entry in metrics["per_class"]:
        print(
            f"    {entry['class']}: {entry['precision']:.3f} / "
            f"{entry['recall']:.3f} / {entry['f1']:.3f} "
            f"(n={entry['support']})"
        )
    print("  Confusion matrix (rows=true, columns=pred; order Supine, Left Side, Right Side):")
    for row in metrics["matrix"]:
        print("   ", row)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-csv", type=Path, required=True,
                        help="Labels made from a new video not used for training")
    parser.add_argument("--output-csv", type=Path,
                        default=Path("data/manual_posture_validation/comparison_report.csv"))
    parser.add_argument("--training-labels-csv", type=Path,
                        default=Path("data/manual_posture_labels/labels.csv"),
                        help="CSV used for fine-tuning; used to block source-video overlap")
    parser.add_argument("--candidate-dir", type=Path, default=Path("models/manual_candidate"))
    args = parser.parse_args()

    root = Path.cwd().resolve()
    labels_csv = resolve_path(args.labels_csv, root)
    output_csv = resolve_path(args.output_csv, root)
    training_csv = resolve_path(args.training_labels_csv, root)
    candidate_dir = resolve_path(args.candidate_dir, root)

    if not labels_csv.is_file():
        raise FileNotFoundError(f"Validation labels CSV not found: {labels_csv}")
    if not training_csv.is_file():
        raise FileNotFoundError(f"Training labels CSV not found: {training_csv}")

    with training_csv.open("r", newline="", encoding="utf-8-sig") as handle:
        training_reader = csv.DictReader(handle)
        if not training_reader.fieldnames or not {"source_video", "label"}.issubset(training_reader.fieldnames):
            raise ValueError(f"Training CSV needs source_video and label columns: {training_csv}")
        training_rows = list(training_reader)
    training_videos = {
        normalized_video_key(row.get("source_video", ""), root)
        for row in training_rows
        if row.get("label", "").strip() in CONFIRMED_LABELS
    }

    with labels_csv.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"image_path", "source_video", "frame_index", "timestamp_sec", "label"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Validation CSV must have columns {sorted(required)}; found {reader.fieldnames}")
        raw_rows = list(reader)

    used_videos = {
        normalized_video_key(row.get("source_video", ""), root)
        for row in raw_rows
        if row.get("label", "").strip() in CONFIRMED_LABELS
    }
    overlap = sorted(v for v in used_videos & training_videos if v)
    if overlap:
        print("ERROR: This is not a held-out video set. These video(s) also appear in training labels:")
        for video in overlap:
            print(f"  {video}")
        print("Label a separate source video and try again. Do not evaluate on training videos.")
        return 2

    records = []
    skipped_uncertain = 0
    for row in raw_rows:
        label = (row.get("label") or "").strip()
        if label not in CONFIRMED_LABELS:
            skipped_uncertain += 1
            continue
        image_path = resolve_path(row.get("image_path", ""), root)
        if not image_path.is_file():
            raise FileNotFoundError(f"Labeled frame image not found: {image_path}")
        records.append({
            "image_path": image_path,
            "source_video": row.get("source_video", ""),
            "frame_index": row.get("frame_index", ""),
            "timestamp_sec": row.get("timestamp_sec", ""),
            "label": label,
        })

    if not records:
        raise ValueError("No confirmed posture labels found in the validation CSV.")

    counts = Counter(record["label"] for record in records)
    missing_classes = [label for label in CLASS_ORDER if counts[label] == 0]
    if missing_classes:
        print("WARNING: validation set has no examples for:", ", ".join(missing_classes))
        print("Balanced agreement cannot assess missing classes; include all three postures if possible.")

    base_model = TrainedPostureModel(
        model_path=str(root / "models/posture_model.pth"),
        classes_path=str(root / "models/posture_classes.json"),
        preprocessing_path=str(root / "models/posture_preprocessing.json"),
    )
    candidate_model = TrainedPostureModel(
        model_path=str(candidate_dir / "posture_model.pth"),
        classes_path=str(candidate_dir / "posture_classes.json"),
        preprocessing_path=str(candidate_dir / "posture_preprocessing.json"),
    )

    base_true: list[str] = []
    base_pred: list[str] = []
    candidate_pred: list[str] = []
    report_rows = []
    print("=== HELD-OUT VIDEO VALIDATION ===")
    print("Training-video overlap check: passed")
    print(f"Validation CSV: {labels_csv}")
    print(f"Confirmed frames: {len(records)}; skipped uncertain/unlabeled: {skipped_uncertain}")
    print(f"Class counts: {dict(counts)}")
    print("Running original and candidate models...")

    for number, record in enumerate(records, start=1):
        with Image.open(record["image_path"]) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        base = base_model.predict(rgb)
        candidate = candidate_model.predict(rgb)
        label = record["label"]
        base_true.append(label)
        base_pred.append(base.posture)
        candidate_pred.append(candidate.posture)
        report_rows.append({
            "source_video": record["source_video"],
            "frame_index": record["frame_index"],
            "timestamp_sec": record["timestamp_sec"],
            "image_path": str(record["image_path"]),
            "manual_label": label,
            "original_prediction": base.posture,
            "original_confidence": f"{base.confidence:.6f}",
            "candidate_prediction": candidate.posture,
            "candidate_confidence": f"{candidate.confidence:.6f}",
            "original_matches_label": base.posture == label,
            "candidate_matches_label": candidate.posture == label,
        })
        if number % 25 == 0 or number == len(records):
            print(f"  Processed {number}/{len(records)}")

    base_metrics = compute_metrics(base_true, base_pred)
    candidate_metrics = compute_metrics(base_true, candidate_pred)
    print_metrics("Original model", base_metrics)
    print_metrics("Manual candidate", candidate_metrics)
    print("\nDifference (candidate minus original):")
    print(f"  Label agreement:    {candidate_metrics['accuracy'] - base_metrics['accuracy']:+.3f}")
    print(f"  Balanced agreement: {candidate_metrics['balanced_accuracy'] - base_metrics['balanced_accuracy']:+.3f}")
    print("\nInterpretation: these are estimates on the labeled held-out video(s), not clinical metrics.")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report_rows[0].keys()))
        writer.writeheader()
        writer.writerows(report_rows)
    print(f"Frame-by-frame comparison saved to: {output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
