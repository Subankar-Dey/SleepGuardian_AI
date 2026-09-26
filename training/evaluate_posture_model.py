from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torchvision import models, transforms

from training.train_posture_model import (
    CLASS_ORDER,
    discover_slp,
    discover_vip,
    split_slp_subjects,
)


WARNING = (
    "Evaluation is against pseudo-labels and does not represent "
    "verified clinical or ground-truth posture accuracy."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=[
            "validation",
            "test1",
            "test2",
            "all_test",
        ],
        required=True,
    )

    parser.add_argument(
        "--slp-root",
        type=Path,
        default=Path("dataset/SLP"),
    )

    parser.add_argument(
        "--vip-root",
        type=Path,
        default=Path("dataset/IEEE VIP"),
    )

    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models"),
    )

    return parser.parse_args()


def load_model(
    model_dir: Path,
):
    with (
        (model_dir / "posture_classes.json")
        .open("r", encoding="utf-8")
    ) as stream:
        classes = json.load(stream)

    with (
        (model_dir / "posture_preprocessing.json")
        .open("r", encoding="utf-8")
    ) as stream:
        preprocessing = json.load(stream)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(
        model.fc.in_features,
        len(classes),
    )

    checkpoint = torch.load(
        model_dir / "posture_model.pth",
        map_location=device,
    )

    model.load_state_dict(
        checkpoint.get(
            "model_state_dict",
            checkpoint,
        )
    )

    model.to(device)
    model.eval()

    transform = transforms.Compose(
        [
            transforms.Resize(
                tuple(preprocessing["size"])
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                preprocessing["mean"],
                preprocessing["std"],
            ),
        ]
    )

    return model, classes, transform, device


def main() -> None:
    args = parse_args()

    slp_records, _ = discover_slp(args.slp_root)
    vip_valid, _ = discover_vip(
        args.vip_root,
        "valid",
    )
    vip_test1, _ = discover_vip(
        args.vip_root,
        "test1",
    )
    vip_test2, _ = discover_vip(
        args.vip_root,
        "test2",
    )

    if args.split == "validation":
        _, slp_validation = split_slp_subjects(
            slp_records,
            seed=42,
        )
        records = slp_validation + vip_valid
    elif args.split == "test1":
        records = vip_test1
    elif args.split == "test2":
        records = vip_test2
    else:
        records = vip_test1 + vip_test2

    if not records:
        raise RuntimeError(
            f"No records found for split: {args.split}"
        )

    model, classes, transform, device = load_model(
        args.model_dir
    )

    predictions = []
    targets = []

    with torch.no_grad():
        for record in records:
            image = Image.open(
                record["image"]
            ).convert("RGB")

            tensor = transform(image).unsqueeze(0)
            tensor = tensor.to(device)

            with torch.cuda.amp.autocast(
                enabled=device.type == "cuda",
            ):
                logits = model(tensor)

            predictions.append(
                int(logits.argmax(dim=1).item())
            )
            targets.append(int(record["label"]))

    labels = list(range(len(classes)))

    metrics = {
        "split": args.split,
        "warning": WARNING,
        "samples": len(records),
        "accuracy": float(
            accuracy_score(targets, predictions)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(targets, predictions)
        ),
        "precision_macro": float(
            precision_score(
                targets,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "recall_macro": float(
            recall_score(
                targets,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "f1_macro": float(
            f1_score(
                targets,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "f1_weighted": float(
            f1_score(
                targets,
                predictions,
                average="weighted",
                zero_division=0,
            )
        ),
        "classification_report": classification_report(
            targets,
            predictions,
            labels=labels,
            target_names=classes,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            targets,
            predictions,
            labels=labels,
        ).tolist(),
        "classes": classes,
    }

    output_dir = args.model_dir / "evaluation"
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics_path = (
        output_dir
        / f"{args.split}_metrics.json"
    )

    matrix_path = (
        output_dir
        / f"{args.split}_confusion_matrix.png"
    )

    with metrics_path.open(
        "w",
        encoding="utf-8",
    ) as stream:
        json.dump(metrics, stream, indent=2)

    matrix = np.asarray(
        metrics["confusion_matrix"]
    )

    figure, axis = plt.subplots(figsize=(5, 4))
    image = axis.imshow(matrix, cmap="Blues")

    axis.set_xticks(range(len(classes)))
    axis.set_yticks(range(len(classes)))
    axis.set_xticklabels(classes, rotation=30)
    axis.set_yticklabels(classes)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    axis.set_title(
        f"{args.split} evaluation against pseudo-labels"
    )

    for row in range(len(classes)):
        for column in range(len(classes)):
            axis.text(
                column,
                row,
                int(matrix[row, column]),
                ha="center",
                va="center",
            )

    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(matrix_path, dpi=150)
    plt.close(figure)

    print(WARNING)
    print(f"Split: {args.split}")
    print(f"Samples: {len(records)}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(
        "Balanced accuracy: "
        f"{metrics['balanced_accuracy']:.4f}"
    )
    print(f"Macro F1: {metrics['f1_macro']:.4f}")
    print(
        "Weighted F1: "
        f"{metrics['f1_weighted']:.4f}"
    )
    print("\nPer-class metrics:")

    for class_name in classes:
        values = metrics["classification_report"].get(
            class_name,
            {},
        )

        print(
            f"{class_name}: "
            f"precision={values.get('precision', 0):.4f}, "
            f"recall={values.get('recall', 0):.4f}, "
            f"f1={values.get('f1-score', 0):.4f}, "
            f"support={values.get('support', 0)}"
        )

    print(f"\nMetrics saved to: {metrics_path}")
    print(f"Confusion matrix saved to: {matrix_path}")


if __name__ == "__main__":
    main()
