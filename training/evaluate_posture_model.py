from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("training/posture_dataset.npz"),
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models/posture_model"),
    )
    return parser.parse_args()


def main() -> None:
    args = arguments()
    data = np.load(args.dataset, allow_pickle=False)

    model = joblib.load(args.model_dir / "posture_random_forest.joblib")
    config_path = args.model_dir / "feature_config.json"

    with config_path.open("r", encoding="utf-8") as stream:
        config = json.load(stream)

    test_index = np.load(args.model_dir / "splits.npz")["test"]
    X = data["X"][test_index]
    y = data["y"][test_index].astype(str)

    probabilities = model.predict_proba(X)
    best_indices = np.argmax(probabilities, axis=1)
    confidence = probabilities[np.arange(len(X)), best_indices]
    predictions = model.classes_[best_indices].astype(str)

    threshold = float(config["abstention_threshold"])
    abstained = confidence < threshold
    predictions_with_unknown = predictions.copy()
    predictions_with_unknown[abstained] = "Unknown"

    labels = sorted(set(y) | set(model.classes_) | {"Unknown"})

    metrics = {
        "accuracy_excluding_abstention": float(
            accuracy_score(y[~abstained], predictions[~abstained])
        ) if np.any(~abstained) else None,
        "precision_macro_excluding_abstention": float(
            precision_score(
                y[~abstained],
                predictions[~abstained],
                average="macro",
                zero_division=0,
            )
        ) if np.any(~abstained) else None,
        "recall_macro_excluding_abstention": float(
            recall_score(
                y[~abstained],
                predictions[~abstained],
                average="macro",
                zero_division=0,
            )
        ) if np.any(~abstained) else None,
        "f1_macro_excluding_abstention": float(
            f1_score(
                y[~abstained],
                predictions[~abstained],
                average="macro",
                zero_division=0,
            )
        ) if np.any(~abstained) else None,
        "coverage": float(np.mean(~abstained)),
        "unknown_abstention_rate": float(np.mean(abstained)),
        "classification_report": classification_report(
            y,
            predictions_with_unknown,
            labels=labels,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix_labels": labels,
        "confusion_matrix": confusion_matrix(
            y,
            predictions_with_unknown,
            labels=labels,
        ).tolist(),
        "extraction_failure_rate": float(data["extraction_failure_rate"]),
        "test_samples": int(len(y)),
    }

    output_path = args.model_dir / "metrics.json"
    with output_path.open("w", encoding="utf-8") as stream:
        json.dump(metrics, stream, indent=2)

    print(json.dumps(metrics, indent=2))
    print(f"\nSaved metrics to {output_path}")


if __name__ == "__main__":
    main()
