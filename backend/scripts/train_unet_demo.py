import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from ai.unet import UNet2D
from scripts.generate_sample_mris import synthesize_brain_mri_slice


def build_synthetic_dataset(num_samples: int = 36):
    rng = np.random.default_rng(7)
    images = []
    masks = []
    for i in range(num_samples):
        v_scale = float(rng.uniform(0.9, 1.42))
        has_lesion = i % 2 == 1
        lx = int(rng.choice([-45, -35, 35, 45]))
        ly = int(rng.uniform(-32, 32))
        img_u8, gt_mask = synthesize_brain_mri_slice(
            size=256,
            ventricle_scale=v_scale,
            has_lesion=has_lesion,
            lesion_offset=(lx, ly),
            seed=1000 + i,
        )
        images.append((img_u8.astype(np.float32) / 255.0)[None, ...])
        masks.append(gt_mask.astype(np.int64))

    x_tensor = torch.from_numpy(np.stack(images))
    y_tensor = torch.from_numpy(np.stack(masks))
    return TensorDataset(x_tensor, y_tensor)


def train_demo_unet(epochs: int = 10):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = build_synthetic_dataset(num_samples=36)
    loader = DataLoader(dataset, batch_size=6, shuffle=True)

    model = UNet2D(in_channels=1, num_classes=5, base_filters=32).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    # Weight ROI class higher so sparse lesions are learned effectively
    class_weights = torch.tensor([0.3, 1.5, 1.0, 1.0, 3.5], device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
        print(f"Epoch {epoch:02d}/{epochs} - Loss: {total_loss / len(loader):.4f}")

    out_path = BACKEND_DIR / "models" / "unet_brain.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_path)
    print(f"Saved trained U-Net weights to {out_path}")


if __name__ == "__main__":
    train_demo_unet(epochs=10)
