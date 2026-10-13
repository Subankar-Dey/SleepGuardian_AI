from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.utils.data import (
    DataLoader,
    Dataset,
    WeightedRandomSampler,
)
from torchvision import models, transforms


CLASS_ORDER = [
    "Supine",
    "Left Side",
    "Right Side",
]

PSEUDO_LABEL_NOTICE = (
    "Posture labels are based on the dataset's documented 15/15/15 "
    "posture organization; verify class ordering against representative "
    "images."
)

PSEUDO_LABEL_WARNING = (
    "Validation accuracy measures agreement with pseudo-labels, "
    "not verified posture accuracy."
)

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
}

MODALITIES = {"rgb", "ir"}
VIP_SPLITS = ("train", "valid", "test1", "test2")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--slp-root", type=Path, required=True)
    parser.add_argument("--vip-root", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models"),
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=4)

    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def is_image(path: Path) -> bool:
    return (
        path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def modality_from_path(path: Path) -> str | None:
    matches = [
        str(part).lower()
        for part in path.parts
        if str(part).lower() in MODALITIES
    ]

    if len(matches) != 1:
        return None

    return matches[0].upper()


def find_slp_subjects(root: Path) -> list[Path]:
    """Find numeric subject folders below SLP/danaLab."""
    dana_lab = root / "danaLab"

    if not dana_lab.is_dir():
        raise FileNotFoundError(
            f"SLP danaLab directory not found: {dana_lab}"
        )

    subjects = []

    for path in sorted(dana_lab.iterdir()):
        if not path.is_dir():
            continue

        if not path.name.isdigit():
            continue

        if any(
            part.name.isdigit()
            for part in path.parents
            if part != dana_lab
        ):
            continue

        subjects.append(path)

    return subjects


def vip_split_root(
    root: Path,
    split: str,
) -> Path | None:
    direct = root / split
    nested = direct / split

    if nested.is_dir():
        return nested

    if direct.is_dir():
        return direct

    return None


def find_vip_subjects(
    root: Path,
    split: str,
) -> list[Path]:
    split_root = vip_split_root(root, split)

    if split_root is None:
        return []

    subjects = []

    for path in sorted(split_root.iterdir()):
        if path.is_dir():
            subjects.append(path)

    return subjects


def find_sequences(
    subject_dir: Path,
) -> list[tuple[Path, str]]:
    """Find complete 45-image RGB/IR sequences only."""
    sequences = []

    directories = [
        subject_dir,
        *[
            path
            for path in subject_dir.rglob("*")
            if path.is_dir()
        ],
    ]

    for directory in directories:
        modality = modality_from_path(directory)

        if modality is None:
            continue

        images = sorted(
            path
            for path in directory.iterdir()
            if is_image(path)
        )

        if len(images) != 45:
            continue

        sequences.append((directory, modality))

    return sorted(set(sequences))


def build_records_for_subjects(
    subjects: list[Path],
    dataset_name: str,
    split: str,
    seen_paths: set[str],
) -> list[dict]:
    records = []

    for subject_dir in subjects:
        subject_id = subject_dir.name

        if dataset_name == "SLP":
            group = f"SLP:{subject_id}"
        else:
            group = (
                f"IEEE_VIP:{split}:{subject_id}"
            )

        for sequence_dir, modality in find_sequences(
            subject_dir
        ):
            images = sorted(
                path
                for path in sequence_dir.iterdir()
                if is_image(path)
            )

            if len(images) != 45:
                continue

            sequence_name = sequence_dir.name
            modality_index = next(
                (
                    index
                    for index, part in enumerate(sequence_dir.parts)
                    if str(part).lower() == modality.lower()
                ),
                None,
            )
            cover_condition = (
                sequence_dir.parts[modality_index + 1]
                if modality_index is not None
                and modality_index + 1 < len(sequence_dir.parts) - 1
                else ""
            )

            for index, image_path in enumerate(images):
                absolute_path = str(
                    image_path.resolve()
                )

                if absolute_path in seen_paths:
                    continue

                seen_paths.add(absolute_path)

                records.append(
                    {
                        "dataset": dataset_name,
                        "split": split,
                        "subject": subject_id,
                        "group": group,
                        "modality": modality,
                        "cover_condition": cover_condition,
                        "sequence": sequence_name,
                        "image": image_path,
                        "label": min(index // 15, 2),
                    }
                )

    return records


def discover_slp(
    root: Path,
) -> tuple[list[dict], list[Path]]:
    subjects = find_slp_subjects(root)
    seen_paths: set[str] = set()

    records = build_records_for_subjects(
        subjects=subjects,
        dataset_name="SLP",
        split="all",
        seen_paths=seen_paths,
    )

    return records, subjects


def discover_vip(
    root: Path,
    split: str,
) -> tuple[list[dict], list[Path]]:
    subjects = find_vip_subjects(root, split)
    seen_paths: set[str] = set()

    records = build_records_for_subjects(
        subjects=subjects,
        dataset_name="IEEE VIP",
        split=split,
        seen_paths=seen_paths,
    )

    return records, subjects


def print_dataset_summary(
    slp_records: list[dict],
    vip_train_records: list[dict],
    vip_valid_records: list[dict],
    vip_test1_records: list[dict],
    vip_test2_records: list[dict],
    slp_subjects: list[Path],
    vip_train_subjects: list[Path],
    vip_valid_subjects: list[Path],
    vip_test1_subjects: list[Path],
    vip_test2_subjects: list[Path],
) -> None:
    print("\nDataset: SLP")
    print(f"Subjects: {len(slp_subjects)}")
    print(f"Samples: {len(slp_records)}")

    print("\nDataset: IEEE VIP")
    print(
        f"Train subjects: {len(vip_train_subjects)}"
    )
    print(
        f"Train samples: {len(vip_train_records)}"
    )

    print("\nDataset: IEEE VIP")
    print(
        f"Validation subjects: {len(vip_valid_subjects)}"
    )
    print(
        f"Validation samples: {len(vip_valid_records)}"
    )

    print("\nDataset: IEEE VIP")
    print(
        f"Test1 subjects: {len(vip_test1_subjects)}"
    )
    print(
        f"Test1 samples: {len(vip_test1_records)}"
    )

    print("\nDataset: IEEE VIP")
    print(
        f"Test2 subjects: {len(vip_test2_subjects)}"
    )
    print(
        f"Test2 samples: {len(vip_test2_records)}"
    )


def validate_records(
    records: list[dict],
    name: str,
) -> None:
    if not records:
        raise RuntimeError(
            f"No valid records found for {name}."
        )

    if any(
        record["modality"] not in {"RGB", "IR"}
        for record in records
    ):
        raise RuntimeError(
            f"{name} contains a non-RGB/IR record."
        )

    if any(
        "depth" in str(record["image"]).lower()
        for record in records
    ):
        raise RuntimeError(
            f"{name} contains a depth image."
        )

    if any(
        len(
            [
                path
                for path in record["image"].parent.iterdir()
                if is_image(path)
            ]
        ) != 45
        for record in records
    ):
        raise RuntimeError(
            f"{name} contains a non-45-image sequence."
        )


def print_training_records(
    records: list[dict],
) -> None:
    print("\nFirst 20 discovered training records:")

    for record in records[:20]:
        print(
            f"dataset={record['dataset']} | "
            f"split={record['split']} | "
            f"subject={record['subject']} | "
            f"modality={record['modality']} | "
            f"sequence={record['sequence']} | "
            f"image={record['image']} | "
            f"pseudo-label="
            f"{CLASS_ORDER[record['label']]}"
        )


def print_counts(records: list[dict]) -> None:
    class_counts = np.bincount(
        [
            record["label"]
            for record in records
        ],
        minlength=3,
    )

    modality_counts: dict[str, int] = {}

    for record in records:
        modality = record["modality"]
        modality_counts[modality] = (
            modality_counts.get(modality, 0) + 1
        )

    print("\nSamples per class:")

    for index, name in enumerate(CLASS_ORDER):
        print(f"{name}: {int(class_counts[index])}")

    print("\nSamples per modality:")

    for modality, count in sorted(
        modality_counts.items()
    ):
        print(f"{modality}: {count}")


class PostureDataset(Dataset):
    def __init__(
        self,
        records: list[dict],
        transform,
    ):
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]

        image = Image.open(
            record["image"]
        ).convert("RGB")

        return (
            self.transform(image),
            record["label"],
        )


def split_slp_subjects(
    records: list[dict],
    seed: int,
) -> tuple[list[dict], list[dict]]:
    groups = np.asarray(
        [record["group"] for record in records]
    )

    if len(np.unique(groups)) < 2:
        raise RuntimeError(
            "SLP needs at least two subjects."
        )

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=seed,
    )

    train_index, validation_index = next(
        splitter.split(
            np.zeros(len(records)),
            groups=groups,
        )
    )

    return (
        [records[index] for index in train_index],
        [records[index] for index in validation_index],
    )


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()

    losses = []
    predictions = []
    targets = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(
                device,
                non_blocking=device.type == "cuda",
            )
            labels = labels.to(
                device,
                non_blocking=device.type == "cuda",
            )

            with torch.cuda.amp.autocast(
                enabled=device.type == "cuda",
            ):
                logits = model(images)
                loss = criterion(logits, labels)

            losses.append(float(loss.item()))
            predictions.extend(
                logits.argmax(dim=1)
                .cpu()
                .numpy()
            )
            targets.extend(
                labels.cpu()
                .numpy()
            )

    return (
        float(np.mean(losses)),
        float(
            accuracy_score(
                targets,
                predictions,
            )
        ),
    )


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    if args.epochs <= 0:
        raise ValueError("--epochs must be positive.")

    if args.batch_size <= 0:
        raise ValueError(
            "--batch-size must be positive."
        )

    if args.max_samples < 0:
        raise ValueError(
            "--max-samples cannot be negative."
        )

    if args.learning_rate <= 0:
        raise ValueError(
            "--learning-rate must be positive."
        )

    if args.num_workers < 0:
        raise ValueError(
            "--num-workers cannot be negative."
        )

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("Device: CUDA")
        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )
        print(
            f"CUDA version: {torch.version.cuda}"
        )
    else:
        device = torch.device("cpu")
        print("Device: CPU")
        print("GPU: unavailable")

    print(f"PyTorch version: {torch.__version__}")
    print(PSEUDO_LABEL_NOTICE)
    print(PSEUDO_LABEL_WARNING)

    slp_records, slp_subjects = discover_slp(
        args.slp_root
    )

    vip_train_records, vip_train_subjects = discover_vip(
        args.vip_root,
        "train",
    )

    vip_valid_records, vip_valid_subjects = discover_vip(
        args.vip_root,
        "valid",
    )

    vip_test1_records, vip_test1_subjects = discover_vip(
        args.vip_root,
        "test1",
    )

    vip_test2_records, vip_test2_subjects = discover_vip(
        args.vip_root,
        "test2",
    )

    print_dataset_summary(
        slp_records,
        vip_train_records,
        vip_valid_records,
        vip_test1_records,
        vip_test2_records,
        slp_subjects,
        vip_train_subjects,
        vip_valid_subjects,
        vip_test1_subjects,
        vip_test2_subjects,
    )

    validate_records(slp_records, "SLP")
    validate_records(vip_train_records, "IEEE VIP train")
    validate_records(vip_valid_records, "IEEE VIP valid")
    validate_records(vip_test1_records, "IEEE VIP test1")
    validate_records(vip_test2_records, "IEEE VIP test2")

    slp_train, slp_validation = split_slp_subjects(
        slp_records,
        args.seed,
    )

    train_records = (
        slp_train
        + vip_train_records
    )

    validation_records = (
        slp_validation
        + vip_valid_records
    )

    if args.max_samples > 0:
        train_records = train_records[
            :args.max_samples
        ]

    train_groups = {
        record["group"]
        for record in train_records
    }

    validation_groups = {
        record["group"]
        for record in validation_records
    }

    if train_groups & validation_groups:
        raise RuntimeError(
            "Training/validation subject overlap detected."
        )

    if len(train_groups) < 2:
        raise RuntimeError(
            "At least two training subjects are required."
        )

    if not validation_records:
        raise RuntimeError(
            "Validation records are required."
        )

    if {
        record["label"]
        for record in train_records
    } != {0, 1, 2}:
        raise RuntimeError(
            "All three training classes must be present."
        )

    print_training_records(train_records)
    print_counts(train_records)

    print(
        "\nTraining sources: SLP training subjects and "
        "IEEE VIP train subjects."
    )
    print(
        "Validation sources: SLP validation subjects and "
        "IEEE VIP valid subjects."
    )
    print(
        "IEEE VIP test1/test2 are reserved for final evaluation "
        "and are not used during training or validation."
    )

    print(
        "\nTotal training subjects:",
        len(train_groups),
    )
    print(
        "Total validation subjects:",
        len(validation_groups),
    )
    print(
        "Total training samples:",
        len(train_records),
    )
    print(
        "Total validation samples:",
        len(validation_records),
    )

    weights = models.ResNet18_Weights.DEFAULT

    train_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomRotation(8),
            transforms.ColorJitter(
                brightness=0.15,
                contrast=0.15,
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                weights.transforms().mean,
                weights.transforms().std,
            ),
        ]
    )

    validation_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                weights.transforms().mean,
                weights.transforms().std,
            ),
        ]
    )

    train_labels = np.asarray(
        [
            record["label"]
            for record in train_records
        ]
    )

    class_counts = np.bincount(
        train_labels,
        minlength=3,
    )

    train_dataset = PostureDataset(
        train_records,
        train_transform,
    )

    validation_dataset = PostureDataset(
        validation_records,
        validation_transform,
    )

    sample_weights = torch.tensor(
        [
            1.0 / max(
                class_counts[record["label"]],
                1,
            )
            for record in train_records
        ],
        dtype=torch.double,
    )

    sampler = WeightedRandomSampler(
        sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )

    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
    }

    train_loader = DataLoader(
        train_dataset,
        sampler=sampler,
        **loader_options,
    )

    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        **loader_options,
    )

    model = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    )

    model.fc = nn.Linear(
        model.fc.in_features,
        3,
    )

    model = model.to(device)

    for parameter in model.parameters():
        parameter.requires_grad = False

    for parameter in model.fc.parameters():
        parameter.requires_grad = True

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.fc.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-4,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=1,
    )

    scaler = torch.cuda.amp.GradScaler(
        enabled=device.type == "cuda"
    )

    best_loss = float("inf")
    best_accuracy = 0.0
    best_epoch = 0
    best_state = None
    stale_epochs = 0

    for epoch in range(args.epochs):
        model.train()

        losses = []
        predictions = []
        targets = []

        for images, labels in train_loader:
            images = images.to(
                device,
                non_blocking=device.type == "cuda",
            )
            labels = labels.to(
                device,
                non_blocking=device.type == "cuda",
            )

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(
                enabled=device.type == "cuda",
            ):
                logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            losses.append(float(loss.item()))
            predictions.extend(
                logits.argmax(dim=1)
                .detach()
                .cpu()
                .numpy()
            )
            targets.extend(
                labels.detach()
                .cpu()
                .numpy()
            )

        train_loss = float(np.mean(losses))
        train_accuracy = accuracy_score(
            targets,
            predictions,
        )

        validation_loss, validation_accuracy = evaluate(
            model,
            validation_loader,
            criterion,
            device,
        )

        scheduler.step(validation_loss)

        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"train_accuracy={train_accuracy:.4f} | "
            f"validation_loss={validation_loss:.4f} | "
            f"validation_accuracy={validation_accuracy:.4f}"
        )

        improved = (
            validation_loss < best_loss
            or validation_accuracy > best_accuracy
        )

        if improved:
            best_loss = validation_loss
            best_accuracy = validation_accuracy
            best_epoch = epoch + 1
            stale_epochs = 0

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            stale_epochs += 1

        if stale_epochs >= args.patience:
            print("Early stopping.")
            break

    if best_state is None:
        raise RuntimeError(
            "No best validation checkpoint was produced."
        )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path = (
        args.output_dir
        / "posture_model.pth"
    )

    classes_path = (
        args.output_dir
        / "posture_classes.json"
    )

    preprocessing_path = (
        args.output_dir
        / "posture_preprocessing.json"
    )

    torch.save(
        {
            "model_state_dict": best_state,
            "architecture": "resnet18",
            "num_classes": 3,
            "pseudo_label_notice": PSEUDO_LABEL_NOTICE,
        },
        model_path,
    )

    with classes_path.open(
        "w",
        encoding="utf-8",
    ) as stream:
        json.dump(
            {
                str(index): label
                for index, label in enumerate(CLASS_ORDER)
            },
            stream,
            indent=2,
        )

    with preprocessing_path.open(
        "w",
        encoding="utf-8",
    ) as stream:
        json.dump(
            {
                "size": [224, 224],
                "mean": list(weights.transforms().mean),
                "std": list(weights.transforms().std),
                "pseudo_label_notice": PSEUDO_LABEL_NOTICE,
            },
            stream,
            indent=2,
        )

    print(
        "\nBest validation accuracy:",
        f"{best_accuracy:.4f}",
    )
    print("Best epoch:", best_epoch)
    print("Model saved to:", model_path)
    print("Classes saved to:", classes_path)
    print(
        "Preprocessing saved to:",
        preprocessing_path,
    )


if __name__ == "__main__":
    main()
