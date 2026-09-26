from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms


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

        with Path(preprocessing_path).open(
            "r",
            encoding="utf-8",
        ) as stream:
            preprocessing = json.load(stream)

        self.transform = transforms.Compose(
            [
                transforms.Resize(
                    tuple(preprocessing["size"])
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=preprocessing["mean"],
                    std=preprocessing["std"],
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
