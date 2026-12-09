"""Fine-tune a candidate SleepGuardian-AI posture model from manually labeled frames.

Run from the SleepGuardian-AI project root:
  python -m training.train_manual_posture_model

The script deliberately saves to models/manual_candidate/ and never overwrites
models/posture_model.pth. It trains on confirmed labels only; Uncertain and blank
labels are skipped. Because these annotations currently come from only four
videos, including all side-posture examples from one video, it does not report a
validation accuracy. Evaluate the candidate on separately labeled footage before
using it in the app.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

CLASS_ORDER = ["Supine", "Left Side", "Right Side"]
LABEL_TO_ID = {name: index for index, name in enumerate(CLASS_ORDER)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune a separate candidate posture model using manual CSV labels."
    )
    parser.add_argument("--labels-csv", type=Path, default=Path("data/manual_posture_labels/labels.csv"))
    parser.add_argument("--base-model", type=Path, default=Path("models/posture_model.pth"))
    parser.add_argument("--classes-json", type=Path, default=Path("models/posture_classes.json"))
    parser.add_argument("--preprocessing-json", type=Path, default=Path("models/posture_preprocessing.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/manual_candidate"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate-backbone", type=float, default=1e-5)
    parser.add_argument("--learning-rate-head", type=float, default=5e-5)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_classes(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    classes = [data[str(i)] for i in range(len(data))]
    if classes != CLASS_ORDER:
        raise ValueError(
            f"Model class order is {classes}, but this trainer expects {CLASS_ORDER}. "
            "Do not train until the class order is reconciled."
        )
    return classes


def resolve_image_path(raw_path: str, project_root: Path) -> Path:
    path = Path(raw_path.strip().strip('"'))
    if path.is_absolute():
        return path
    return project_root / path


def load_manual_records(csv_path: Path, project_root: Path) -> tuple[list[dict[str, Any]], Counter, Counter]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Manual labels CSV not found: {csv_path}")

    records: list[dict[str, Any]] = []
    label_counts: Counter = Counter()
    video_class_counts: Counter = Counter()
    missing_images: list[str] = []

    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"image_path", "source_video", "label"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"CSV must contain columns {sorted(required)}; got {reader.fieldnames}."
            )

        seen: set[tuple[str, str]] = set()
        for row_number, row in enumerate(reader, start=2):
            label = (row.get("label") or "").strip()
            if label not in LABEL_TO_ID:
                # Blank, Uncertain, and other non-class labels are not training data.
                continue

            raw_image = (row.get("image_path") or "").strip()
            source_video = (row.get("source_video") or "").strip()
            frame_index = (row.get("frame_index") or "").strip()
            if not raw_image or not source_video:
                continue

            image_path = resolve_image_path(raw_image, project_root)
            if not image_path.is_file():
                missing_images.append(f"CSV row {row_number}: {image_path}")
                continue

            key = (source_video, frame_index or raw_image)
            if key in seen:
                continue
            seen.add(key)

            label_id = LABEL_TO_ID[label]
            records.append({
                "image": image_path,
                "label": label_id,
                "label_name": label,
                "source_video": source_video,
                "frame_index": frame_index,
            })
            label_counts[label] += 1
            video_class_counts[(Path(source_video).name, label)] += 1

    if missing_images:
        preview = "\n".join(missing_images[:10])
        extra = f"\n... and {len(missing_images) - 10} more" if len(missing_images) > 10 else ""
        raise FileNotFoundError(
            f"{len(missing_images)} labeled frame image(s) could not be found. "
            "Run from the project root or repair the image_path values.\n" + preview + extra
        )
    if not records:
        raise ValueError("No confirmed, readable posture labels were found in the CSV.")

    return records, label_counts, video_class_counts


class ManualPostureDataset(Dataset):
    def __init__(self, records: list[dict[str, Any]], transform) -> None:
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        with Image.open(record["image"]) as image_file:
            image = image_file.convert("RGB")
        return self.transform(image), int(record["label"])


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("epochs and batch-size must be positive; num-workers cannot be negative.")
    if args.learning_rate_backbone <= 0 or args.learning_rate_head <= 0:
        raise ValueError("Learning rates must be positive.")

    project_root = Path.cwd().resolve()
    labels_csv = args.labels_csv if args.labels_csv.is_absolute() else project_root / args.labels_csv
    base_model_path = args.base_model if args.base_model.is_absolute() else project_root / args.base_model
    classes_path = args.classes_json if args.classes_json.is_absolute() else project_root / args.classes_json
    preprocessing_path = args.preprocessing_json if args.preprocessing_json.is_absolute() else project_root / args.preprocessing_json
    output_dir = args.output_dir if args.output_dir.is_absolute() else project_root / args.output_dir

    if not base_model_path.is_file():
        raise FileNotFoundError(f"Base model not found: {base_model_path}")
    classes = load_classes(classes_path)
    with preprocessing_path.open("r", encoding="utf-8") as handle:
        preprocessing = json.load(handle)

    records, counts, video_class_counts = load_manual_records(labels_csv, project_root)
    if any(counts.get(name, 0) == 0 for name in CLASS_ORDER):
        missing_classes = [name for name in CLASS_ORDER if not counts.get(name, 0)]
        raise ValueError(f"No confirmed examples for class(es): {missing_classes}")

    videos_per_class: dict[str, int] = {}
    for label in CLASS_ORDER:
        videos_per_class[label] = len({
            record["source_video"] for record in records if record["label_name"] == label
        })

    print(f"Project root: {project_root}")
    print(f"Manual labels: {labels_csv}")
    print(f"Base model: {base_model_path}")
    print(f"Confirmed frames used: {len(records)}")
    print("Class counts:")
    for label in CLASS_ORDER:
        print(f"  {label}: {counts[label]} frames across {videos_per_class[label]} video(s)")
    print("\nWARNING: all Left Side and Right Side annotations currently come from the same video.")
    print("This is an experimental fine-tune, not an unbiased evaluation. Validate on separately labeled videos.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    image_size = tuple(preprocessing.get("size", [224, 224]))
    mean = preprocessing.get("mean", [0.485, 0.456, 0.406])
    std = preprocessing.get("std", [0.229, 0.224, 0.225])

    # No horizontal flip: it would swap the meaning of left-side and right-side labels.
    train_transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.RandomRotation(5),
        transforms.ColorJitter(brightness=0.10, contrast=0.10),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    dataset = ManualPostureDataset(records, train_transform)
    labels = np.asarray([record["label"] for record in records], dtype=np.int64)
    class_sample_counts = np.bincount(labels, minlength=3)
    sample_weights = torch.tensor(
        [1.0 / max(int(class_sample_counts[label]), 1) for label in labels],
        dtype=torch.double,
    )
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    checkpoint = torch.load(base_model_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state_dict)
    model.to(device)

    # Keep most of the backbone fixed; adapt the final feature block and classifier.
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True
    for parameter in model.fc.parameters():
        parameter.requires_grad = True

    optimizer = torch.optim.AdamW([
        {"params": model.layer4.parameters(), "lr": args.learning_rate_backbone},
        {"params": model.fc.parameters(), "lr": args.learning_rate_head},
    ], weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    patience = min(3, max(2, args.epochs // 3))

    for epoch in range(args.epochs):
        model.train()
        # The frozen base layers stay frozen, but their BatchNorm stats should not drift on a tiny dataset.
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        losses: list[float] = []
        for images, targets in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            targets = targets.to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))

        epoch_loss = float(np.mean(losses)) if losses else float("inf")
        print(f"Epoch {epoch + 1}/{args.epochs} | training_loss={epoch_loss:.4f}")
        if epoch_loss < best_loss - 1e-4:
            best_loss = epoch_loss
            best_epoch = epoch + 1
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            print("Training-loss plateau; stopping early.")
            break

    if best_state is None:
        raise RuntimeError("No candidate checkpoint was produced.")

    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_model = output_dir / "posture_model.pth"
    candidate_classes = output_dir / "posture_classes.json"
    candidate_preprocessing = output_dir / "posture_preprocessing.json"
    metadata_path = output_dir / "manual_training_metadata.json"

    torch.save({
        "model_state_dict": best_state,
        "architecture": "resnet18",
        "num_classes": 3,
        "training_source": "manual posture annotations",
        "manual_labels_csv": str(labels_csv),
        "epochs_requested": args.epochs,
        "best_epoch_by_training_loss": best_epoch,
        "warning": "Experimental candidate; training loss is not validation accuracy.",
    }, candidate_model)
    with candidate_classes.open("w", encoding="utf-8") as handle:
        json.dump({str(index): label for index, label in enumerate(classes)}, handle, indent=2)
    # Preserve the input preprocessing contract expected by TrainedPostureModel.
    with candidate_preprocessing.open("w", encoding="utf-8") as handle:
        json.dump(preprocessing, handle, indent=2)
    metadata = {
        "classes": CLASS_ORDER,
        "confirmed_frame_count": len(records),
        "class_counts": dict(counts),
        "videos_per_class": videos_per_class,
        "epochs_requested": args.epochs,
        "best_epoch_by_training_loss": best_epoch,
        "best_training_loss": best_loss,
        "base_model": str(base_model_path),
        "labels_csv": str(labels_csv),
        "validation_accuracy": None,
        "evaluation_note": (
            "No unbiased validation metric was computed. Left Side and Right Side labels come from one source video. "
            "Evaluate on independently labeled footage before promoting this candidate."
        ),
    }
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    print("\nCandidate training complete.")
    print(f"Candidate model: {candidate_model}")
    print(f"Candidate classes: {candidate_classes}")
    print(f"Candidate preprocessing: {candidate_preprocessing}")
    print(f"Metadata: {metadata_path}")
    print("Your existing models/posture_model.pth was not changed.")
    print("Do not promote this candidate until it is checked on separate, manually labeled videos.")


if __name__ == "__main__":
    main()
