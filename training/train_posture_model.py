from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("training/posture_dataset.npz"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models/posture_model"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.60)
    return parser.parse_args()


def split_groups(groups: np.ndarray, seed: int):
    first = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_index, other_index = next(first.split(groups, groups=groups))

    other_groups = groups[other_index]
    second = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    validation_relative, test_relative = next(
        second.split(other_index, groups=other_groups)
    )

    return (
        train_index,
        other_index[validation_relative],
        other_index[test_relative],
    )


def main() -> None:
    args = arguments()
    data = np.load(args.dataset, allow_pickle=False)

    X = data["X"]
    y = data["y"].astype(str)
    groups = data["subjects"].astype(str)

    train_index, validation_index, test_index = split_groups(groups, args.seed)

    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=args.seed,
        n_jobs=-1,
    )
    model.fit(X[train_index], y[train_index])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output_dir / "posture_random_forest.joblib")

    config = {
        "feature_version": int(data["feature_version"]),
        "abstention_threshold": args.threshold,
        "classes": model.classes_.tolist(),
        "train_subjects": sorted(set(groups[train_index])),
        "validation_subjects": sorted(set(groups[validation_index])),
        "test_subjects": sorted(set(groups[test_index])),
        "split_indices": {
            "train": train_index.tolist(),
            "validation": validation_index.tolist(),
            "test": test_index.tolist(),
        },
    }

    with (args.output_dir / "feature_config.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(config, stream, indent=2)

    np.savez_compressed(
        args.output_dir / "splits.npz",
        train=train_index,
        validation=validation_index,
        test=test_index,
    )

    print(f"Saved model to {args.output_dir}")
    print(f"Train samples: {len(train_index)}")
    print(f"Validation samples: {len(validation_index)}")
    print(f"Test samples: {len(test_index)}")
    print(f"Classes: {model.classes_.tolist()}")


if __name__ == "__main__":
    main()
