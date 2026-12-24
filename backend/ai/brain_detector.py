from pathlib import Path
from typing import Dict

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

DETECTOR_IMAGE_SIZE = 224
DETECTOR_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
DETECTOR_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def build_brain_detector(pretrained: bool = False) -> nn.Module:
    """Binary ResNet-18 classifier: index 0 = not_brain, index 1 = brain_mri."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(model.fc.in_features, 2),
    )
    return model


class BrainMRIDetector:
    """Two-stage Brain MRI gate combining grayscale/scanner checks and a trained ResNet-18 detector."""

    def __init__(self, weights_path: Path):
        self.weights_path = Path(weights_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.weights_loaded = False

        if self.weights_path.is_file():
            ckpt = torch.load(self.weights_path, map_location=self.device, weights_only=True)
            self.model = build_brain_detector(pretrained=False).to(self.device)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.model.eval()
            self.weights_loaded = True

    def check(self, image_path: Path, threshold: float = 0.65) -> Dict:
        raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            return {
                "is_brain_mri": False,
                "brain_probability": 0.0,
                "reason": "Unable to decode image file. Please upload a valid PNG, JPG, BMP, or TIFF brain MRI scan.",
            }

        h, w = raw.shape[:2]
        if min(h, w) < 64:
            return {
                "is_brain_mri": False,
                "brain_probability": 0.0,
                "reason": "Image resolution is too small. Please upload a clear brain MRI scan.",
            }

        if raw.ndim == 3 and raw.shape[2] >= 3:
            bgr = raw[:, :, :3].astype(np.float32)
            if raw.dtype == np.uint16:
                bgr = bgr / 256.0
            bgr_u8 = np.clip(bgr, 0, 255).astype(np.uint8)
            chroma = np.max(
                np.abs(np.stack([bgr[:, :, 0] - bgr[:, :, 1], bgr[:, :, 1] - bgr[:, :, 2], bgr[:, :, 0] - bgr[:, :, 2]])),
                axis=0,
            )
            if float(chroma.mean()) > 12.0 or float((chroma > 15.0).mean() * 100.0) > 12.0:
                return {
                    "is_brain_mri": False,
                    "brain_probability": 0.0,
                    "reason": "This is not a brain MRI scan (color photograph or screenshot detected). Please upload a grayscale brain MRI image.",
                }
            gray = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2GRAY)
        else:
            gray = raw.copy()
            if gray.dtype != np.uint8:
                g_min, g_max = float(gray.min()), float(gray.max())
                gray = (
                    ((gray.astype(np.float32) - g_min) / max(g_max - g_min, 1e-6) * 255.0).astype(np.uint8)
                )
            bgr_u8 = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        if float(gray.std()) < 10.0:
            return {
                "is_brain_mri": False,
                "brain_probability": 0.0,
                "reason": "This image appears blank or lacks anatomical contrast. Please upload a valid brain MRI scan.",
            }

        if float((gray > 235).mean() * 100.0) > 35.0:
            return {
                "is_brain_mri": False,
                "brain_probability": 0.0,
                "reason": "This is not a brain MRI scan (white/bright background detected). Please upload a grayscale brain MRI scan.",
            }

        if not self.weights_loaded or self.model is None:
            return {
                "is_brain_mri": True,
                "brain_probability": 1.0,
                "reason": "Brain MRI detector weights not loaded; passed basic grayscale checks.",
            }

        rgb = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (DETECTOR_IMAGE_SIZE, DETECTOR_IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
        norm = (resized.astype(np.float32) / 255.0 - DETECTOR_MEAN) / DETECTOR_STD
        tensor = torch.from_numpy(norm.transpose(2, 0, 1).copy()).unsqueeze(0).to(self.device)

        with torch.no_grad():
            probs = torch.softmax(self.model(tensor), dim=1).squeeze(0).cpu().numpy()

        brain_prob = float(probs[1])
        if brain_prob < threshold:
            return {
                "is_brain_mri": False,
                "brain_probability": round(brain_prob, 4),
                "reason": (
                    f"This image does not look like a brain MRI scan "
                    f"(brain MRI confidence: {round(brain_prob * 100, 1)}%). "
                    "Please upload an axial, coronal, or sagittal brain MRI image."
                ),
            }

        return {
            "is_brain_mri": True,
            "brain_probability": round(brain_prob, 4),
            "reason": "Verified brain MRI scan.",
        }
