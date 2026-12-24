from pathlib import Path
from typing import Dict

import cv2
import numpy as np


CLASS_NAMES = ("glioma", "meningioma", "notumor", "pituitary")
IMAGE_SIZE = 224
IMAGE_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGE_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def build_resnet50(pretrained: bool = False):
    from torchvision import models
    from torch import nn

    weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet50(weights=weights)
    model.fc = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(model.fc.in_features, len(CLASS_NAMES)),
    )
    return model


class BrainTumorClassifierInference:
    """Optional four-class MRI image classifier trained on labeled Kaggle folders."""

    def __init__(self, weights_path: Path):
        self.weights_path = Path(weights_path)
        self.device = None
        self.model = None
        self._torch = None
        self.weights_loaded = False

        if not self.weights_path.is_file():
            return

        import torch

        self._torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(self.weights_path, map_location=self.device, weights_only=True)
        checkpoint_classes = tuple(checkpoint.get("class_names", ()))
        if checkpoint_classes != CLASS_NAMES:
            raise ValueError(
                f"Classifier checkpoint classes {checkpoint_classes} do not match {CLASS_NAMES}"
            )

        self.model = build_resnet50(pretrained=False).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.weights_loaded = True

    def predict(self, image_path: Path) -> Dict:
        if not self.weights_loaded or self.model is None or self._torch is None:
            return {
                "available": False,
                "message": "Train the tumor classifier and place its checkpoint at the configured model path.",
            }

        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise ValueError(f"Unable to decode MRI image for classification: {image_path}")

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(image_rgb, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
        normalized = (resized.astype(np.float32) / 255.0 - IMAGE_MEAN) / IMAGE_STD
        tensor = self._torch.from_numpy(normalized.transpose(2, 0, 1).copy())
        tensor = tensor.unsqueeze(0).to(self.device)

        with self._torch.no_grad():
            scores = self._torch.softmax(self.model(tensor), dim=1).squeeze(0).cpu().numpy()

        predicted_index = int(np.argmax(scores))
        return {
            "available": True,
            "model": "ResNet50",
            "predicted_class": CLASS_NAMES[predicted_index],
            "model_score": round(float(scores[predicted_index]), 4),
            "class_scores": [
                {"class_name": name, "model_score": round(float(scores[index]), 4)}
                for index, name in enumerate(CLASS_NAMES)
            ],
            "disclaimer": "Research-only image classification; not a diagnosis or a substitute for clinical review.",
        }
