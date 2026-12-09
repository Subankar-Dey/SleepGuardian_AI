from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms

from utils import config as cfg


@dataclass
class PosturePrediction:
    posture: str
    confidence: float
    probabilities: dict[str, float]


class TrainedPostureModel:
    def __init__(
        self,
        model_path: str | Path = "models/posture_model.pth",
        classes_path: str | Path = "models/posture_classes.json",
        preprocessing_path: str | Path = (
            "models/posture_preprocessing.json"
        ),
    ):
        model_path = Path(model_path)
        classes_path = Path(classes_path)
        preprocessing_path = Path(preprocessing_path)

        for path, label in (
            (model_path, "posture model"),
            (classes_path, "posture class mapping"),
            (preprocessing_path, "posture preprocessing configuration"),
        ):
            if not path.is_file():
                raise FileNotFoundError(
                    f"{label.capitalize()} not found: {path}"
                )

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        with Path(classes_path).open(
            "r",
            encoding="utf-8",
        ) as stream:
            class_data = json.load(stream)

        self.classes = [
            class_data[str(index)]
            for index in range(len(class_data))
        ]

        if tuple(self.classes) != tuple(cfg.POSTURE_CLASSES):
            raise ValueError(
                "Posture class mapping must remain exactly: "
                + ", ".join(cfg.POSTURE_CLASSES)
            )

        with preprocessing_path.open(
            "r",
            encoding="utf-8",
        ) as stream:
            preprocessing = json.load(stream)

        try:
            image_size = tuple(int(value) for value in preprocessing["size"])
            mean = tuple(float(value) for value in preprocessing["mean"])
            std = tuple(float(value) for value in preprocessing["std"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                "Posture preprocessing must define numeric size, mean, and std values."
            ) from error

        if (
            len(image_size) != 2
            or any(value <= 0 for value in image_size)
            or len(mean) != 3
            or len(std) != 3
            or not np.isfinite(mean).all()
            or not np.isfinite(std).all()
            or any(value <= 0 for value in std)
        ):
            raise ValueError(
                "Posture preprocessing has incompatible image size or normalization values."
            )

        self.transform = transforms.Compose(
            [
                transforms.Resize(
                    image_size
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=mean,
                    std=std,
                ),
            ]
        )

        self.model = models.resnet18(weights=None)
        self.model.fc = torch.nn.Linear(
            self.model.fc.in_features,
            len(self.classes),
        )

        checkpoint = torch.load(
            model_path,
            map_location=self.device,
        )

        state_dict = checkpoint.get(
            "model_state_dict",
            checkpoint,
        )

        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

    def predict(
        self,
        image_rgb: np.ndarray,
    ) -> PosturePrediction:
        if not isinstance(image_rgb, np.ndarray):
            raise TypeError("image_rgb must be a NumPy array.")

        if (
            image_rgb.ndim != 3
            or image_rgb.shape[2] != 3
            or image_rgb.dtype != np.uint8
        ):
            raise ValueError(
                "Expected RGB uint8 image with shape HxWx3."
            )

        image = Image.fromarray(image_rgb, mode="RGB")
        tensor = self.transform(image).unsqueeze(0)
        tensor = tensor.to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probabilities = torch.softmax(
                logits,
                dim=1,
            )[0].cpu().numpy()

        best_index = int(np.argmax(probabilities))
        confidence = float(probabilities[best_index])

        return PosturePrediction(
            posture=self.classes[best_index],
            confidence=confidence,
            probabilities={
                label: float(probabilities[index])
                for index, label in enumerate(self.classes)
            },
        )
