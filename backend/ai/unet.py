import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEGMENT_CLASSES = {
    0: "Background",
    1: "CSF & Ventricles",
    2: "Gray Matter",
    3: "White Matter",
    4: "Suspicious ROI",
}


class DoubleConv2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet2D(nn.Module):
    """2D U-Net for axial/coronal/sagittal brain MRI anatomical and ROI segmentation."""

    def __init__(self, in_channels: int = 1, num_classes: int = 5, base_filters: int = 32):
        super().__init__()
        f = base_filters
        self.enc1 = DoubleConv2D(in_channels, f)
        self.enc2 = DoubleConv2D(f, f * 2)
        self.enc3 = DoubleConv2D(f * 2, f * 4)
        self.enc4 = DoubleConv2D(f * 4, f * 8)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottleneck = DoubleConv2D(f * 8, f * 16)

        self.up4 = nn.ConvTranspose2d(f * 16, f * 8, kernel_size=2, stride=2)
        self.dec4 = DoubleConv2D(f * 16, f * 8)

        self.up3 = nn.ConvTranspose2d(f * 8, f * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConv2D(f * 8, f * 4)

        self.up2 = nn.ConvTranspose2d(f * 4, f * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv2D(f * 4, f * 2)

        self.up1 = nn.ConvTranspose2d(f * 2, f, kernel_size=2, stride=2)
        self.dec1 = DoubleConv2D(f * 2, f)

        self.head = nn.Conv2d(f, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b)
        d4 = self.dec4(torch.cat([d4, e4], dim=1))

        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.head(d1)


class DoubleConv3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet3D(nn.Module):
    """3D U-Net architecture prepared for volumetric NIfTI (.nii/.nii.gz) MRI segmentation."""

    def __init__(self, in_channels: int = 1, num_classes: int = 5, base_filters: int = 16):
        super().__init__()
        f = base_filters
        self.enc1 = DoubleConv3D(in_channels, f)
        self.enc2 = DoubleConv3D(f, f * 2)
        self.enc3 = DoubleConv3D(f * 2, f * 4)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
        self.bottleneck = DoubleConv3D(f * 4, f * 8)

        self.up3 = nn.ConvTranspose3d(f * 8, f * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConv3D(f * 8, f * 4)
        self.up2 = nn.ConvTranspose3d(f * 4, f * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv3D(f * 4, f * 2)
        self.up1 = nn.ConvTranspose3d(f * 2, f, kernel_size=2, stride=2)
        self.dec1 = DoubleConv3D(f * 2, f)
        self.head = nn.Conv3d(f, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


class BrainUNetInference:
    """Singleton-style wrapper for PyTorch 2D U-Net inference."""

    def __init__(self, weights_path: Optional[Path] = None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = UNet2D(in_channels=1, num_classes=5, base_filters=32).to(self.device)
        self.model.eval()
        self.weights_loaded = False
        self.weights_path = weights_path

        if weights_path and Path(weights_path).exists():
            try:
                state = torch.load(weights_path, map_location=self.device, weights_only=True)
                self.model.load_state_dict(state)
                self.weights_loaded = True
            except Exception:
                self.weights_loaded = False

        self.param_count = sum(p.numel() for p in self.model.parameters())

    def predict(self, normalized_image: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """Run forward pass on a (H, W) float32 image normalized in [0, 1]."""
        t0 = time.perf_counter()
        tensor = torch.from_numpy(normalized_image.astype(np.float32)).unsqueeze(0).unsqueeze(0)
        tensor = tensor.to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        meta = {
            "architecture": "UNet2D (base_filters=32, 5 classes)",
            "volumetric_extension": "UNet3D available",
            "device": str(self.device),
            "parameters": self.param_count,
            "trained_weights_loaded": self.weights_loaded,
            "inference_time_ms": elapsed_ms,
        }
        return probs, meta
