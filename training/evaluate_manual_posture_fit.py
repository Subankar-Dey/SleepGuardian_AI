"""Check how the base and candidate models fit the manually labeled frames.

IMPORTANT: the candidate was trained on these same images, so this is an
in-sample fit check, NOT an unbiased accuracy evaluation or proof of improvement
on unseen videos.

Run from the SleepGuardian-AI project root:
  .\\.venv\\Scripts\\python.exe .\\training\\evaluate_manual_posture_fit.py
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from modules.trained_posture import TrainedPostureModel

CLASS_ORDER = ["Supine", "Left Side", "Right Side"]


def resolve_path(raw: str, root: Path) -> Path:
    p = Path((raw or "").strip().strip('"'))
    return p.resolve() if p.is_absolute() else (root / p).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-csv", type=Path, default=Path("data/manual_posture_labels/labels.csv"))
    parser.add_argument("--output-csv", type=Path, default=Path("data/manual_posture_labels/fit_check_report.csv"))
    parser.add_argument("--candidate-dir", type=Path, default=Path("models/manual_candidate"))
    return parser.parse_args()


def compute_metrics(y_true: list[int], y_pred: list[int]) -> dict:
    matrix = [[0 for _ in CLASS_ORDER] for _ in CLASS_ORDER]
    for truth, pred in zip(y_true, y_pred):
        matrix[truth][pred] += 1
    total = len(y_true)
    correct = sum(matrix[i][i] for i in range(len(CLASS_ORDER)))
    recalls = []
    f1s = []
    per_class = []
    for index, label in enumerate(CLASS_ORDER):
        support = sum(matrix[index])
        predicted = sum(matrix[row][index] for row in range(len(CLASS_ORDER)))
        tp = matrix[index][index]
        recall = tp / support if support else 0.0
        precision = tp / predicted if predicted else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if support:
            recalls.append(recall)
        f1s.append(f1)
        per_class.append({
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
        "balanced_accuracy": sum(recalls) / len(recalls) if recalls else 0.0,
        "macro_f1": sum(f1s) / len(f1s) if f1s else 0.0,
        "matrix": matrix,
        "per_class": per_class,
    }


def main() -> int:
    args = parse_args()
    root = Path.cwd().resolve()
    labels_csv = resolve_path(str(args.labels_csv), root)
    output_csv = resolve_path(str(args.output_csv), root)
    candidate_dir = resolve_path(str(args.candidate_dir), root)

    if not labels_csv.is_file():
        raise FileNotFoundError(f"Manual labels CSV not found: {labels_csv}")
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

    records = []
    with labels_csv.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"image_path", "source_video", "frame_index", "label"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Expected CSV columns {sorted(required)}; found {reader.fieldnames}")
        seen = set()
        for row_num, row in enumerate(reader, start=2):
            label = (row.get("label") or "").strip()
            if label not in CLASS_ORDER:
                continue
            key = ((row.get("source_video") or "").strip(), (row.get("frame_index") or "").strip())
            if key in seen:
                continue
            seen.add(key)
            image_path = resolve_path(row.get("image_path", ""), root)
            if not image_path.is_file():
                raise FileNotFoundError(f"Missing frame image at CSV row {row_num}: {image_path}")
            records.append({
                "image_path": image_path,
                "source_video": (row.get("source_video") or "").strip(),
                "frame_index": (row.get("frame_index") or "").strip(),
                "timestamp_sec": (row.get("timestamp_sec") or "").strip(),
                "label": label,
                "target": CLASS_ORDER.index(label),
            })

    if not records:
        raise ValueError("No confirmed manual labels found.")

    base_true, base_pred, candidate_true, candidate_pred = [], [], [], []
    report_rows = []
    print("Loading and predicting on manually labeled frames...")
    print(f"Frames to check: {len(records)}")
    for n, record in enumerate(records, start=1):
        with Image.open(record["image_path"]) as handle:
            rgb = np.asarray(handle.convert("RGB"), dtype=np.uint8)
        base = base_model.predict(rgb)
        candidate = candidate_model.predict(rgb)
        target = int(record["target"])
        base_id = CLASS_ORDER.index(base.posture)
        candidate_id = CLASS_ORDER.index(candidate.posture)
        base_true.append(target)
        base_pred.append(base_id)
        candidate_true.append(target)
        candidate_pred.append(candidate_id)
        report_rows.append({
            "source_video": record["source_video"],
            "frame_index": record["frame_index"],
            "timestamp_sec": record["timestamp_sec"],
            "image_path": str(record["image_path"]),
            "manual_label": record["label"],
            "base_prediction": base.posture,
            "base_confidence": f"{base.confidence:.6f}",
            "candidate_prediction": candidate.posture,
            "candidate_confidence": f"{candidate.confidence:.6f}",
            "base_matches_label": base.posture == record["label"],
            "candidate_matches_label": candidate.posture == record["label"],
        })
        if n % 25 == 0 or n == len(records):
            print(f"  Processed {n}/{len(records)}")

    base_metrics = compute_metrics(base_true, base_pred)
    candidate_metrics = compute_metrics(candidate_true, candidate_pred)
    print("\n=== IN-SAMPLE FIT CHECK ONLY ===")
    print("These frames were used to fine-tune the candidate. Scores here are NOT unseen-video accuracy.")
    for title, metrics in (("Original model", base_metrics), ("Manual candidate", candidate_metrics)):
        print(f"\n{title}:")
        print(f"  Label agreement:      {metrics['accuracy']:.3f}")
        print(f"  Balanced agreement:   {metrics['balanced_accuracy']:.3f}")
        print(f"  Macro F1:             {metrics['macro_f1']:.3f}")
        print("  Per-class recall:")
        for entry in metrics["per_class"]:
            print(f"    {entry['class']}: {entry['recall']:.3f} ({entry['correct']}/{entry['support']})")
        print("  Confusion matrix (rows=true, columns=pred; order Supine, Left Side, Right Side):")
        for row in metrics["matrix"]:
            print("   ", row)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report_rows[0].keys()))
        writer.writeheader()
        writer.writerows(report_rows)
    print(f"\nFrame-by-frame predictions saved to: {output_csv}")
    print("Do not treat candidate's in-sample score as accuracy; validate on newly labeled videos before promotion.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
