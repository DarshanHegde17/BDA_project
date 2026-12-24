import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ai.brain_detector import DETECTOR_IMAGE_SIZE, DETECTOR_MEAN, DETECTOR_STD, build_brain_detector
from scripts.generate_sample_mris import synthesize_brain_mri_slice


def _generate_non_brain_image(idx: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize diverse non-brain images (houses, cars, landscapes, UIs, documents, textures) in RGB."""
    size = 256
    kind = idx % 6
    img = np.zeros((size, size, 3), dtype=np.uint8)

    if kind == 0:
        # House / building scene (both color and grayscale)
        sky = int(rng.integers(150, 240))
        img[:130, :] = (sky, int(sky * 0.85), int(sky * 0.7))
        img[130:, :] = (int(rng.integers(50, 110)), int(rng.integers(110, 180)), int(rng.integers(40, 90)))
        x1, x2 = int(rng.integers(40, 80)), int(rng.integers(175, 220))
        y1, y2 = int(rng.integers(95, 130)), int(rng.integers(190, 235))
        wall_col = tuple(int(v) for v in rng.integers(120, 230, size=3))
        roof_col = tuple(int(v) for v in rng.integers(40, 140, size=3))
        cv2.rectangle(img, (x1, y1), (x2, y2), wall_col, -1)
        pts = np.array([[x1 - 15, y1], [(x1 + x2) // 2, int(rng.integers(30, 80))], [x2 + 15, y1]])
        cv2.fillPoly(img, [pts], roof_col)
        cv2.rectangle(img, ((x1 + x2) // 2 - 14, y2 - 48), ((x1 + x2) // 2 + 14, y2), (50, 45, 40), -1)
        cv2.rectangle(img, (x1 + 14, y1 + 18), (x1 + 38, y1 + 42), (210, 230, 245), -1)

    elif kind == 1:
        # Car / road scene
        img[:145, :] = tuple(int(v) for v in rng.integers(140, 230, size=3))
        img[145:, :] = (int(rng.integers(40, 80)),) * 3
        cx = int(rng.integers(95, 160))
        cy = int(rng.integers(145, 175))
        body_col = tuple(int(v) for v in rng.integers(40, 220, size=3))
        cv2.rectangle(img, (cx - 65, cy - 22), (cx + 65, cy + 16), body_col, -1)
        cv2.rectangle(img, (cx - 38, cy - 48), (cx + 35, cy - 20), body_col, -1)
        cv2.circle(img, (cx - 38, cy + 18), 14, (20, 20, 20), -1)
        cv2.circle(img, (cx + 38, cy + 18), 14, (20, 20, 20), -1)

    elif kind == 2:
        # Dark or light website / dashboard UI screenshot with text-like bars & cards
        dark_mode = bool(idx % 2 == 0)
        bg = int(rng.integers(15, 35)) if dark_mode else int(rng.integers(225, 250))
        fg = int(rng.integers(180, 235)) if dark_mode else int(rng.integers(30, 75))
        card = int(rng.integers(35, 55)) if dark_mode else int(rng.integers(205, 225))
        img[:] = bg
        cv2.rectangle(img, (0, 0), (size, 34), card, -1)
        for row in range(52, 230, 32):
            cv2.rectangle(img, (16, row), (size - 16, row + 22), card, -1)
            cv2.line(img, (26, row + 11), (int(rng.integers(100, 210)), row + 11), (fg, fg, fg), 2)

    elif kind == 3:
        # White document / text page / chart
        img[:] = int(rng.integers(230, 255))
        for y in range(25, 235, 16):
            end_x = int(rng.integers(120, 240))
            cv2.line(img, (20, y), (end_x, y), (40, 40, 40), int(rng.integers(1, 3)))

    elif kind == 4:
        # Everyday geometric / gradient / checkerboard / outdoor texture
        yy, xx = np.mgrid[0:size, 0:size]
        freq = float(rng.uniform(0.03, 0.14))
        c1 = ((np.sin(xx * freq) + np.cos(yy * freq)) * 60 + 128).clip(0, 255)
        img[:, :, 0] = c1.astype(np.uint8)
        img[:, :, 1] = np.roll(c1, int(rng.integers(10, 60)), axis=0).astype(np.uint8)
        img[:, :, 2] = np.roll(c1, int(rng.integers(10, 60)), axis=1).astype(np.uint8)

    else:
        # Random indoor / abstract objects on non-black background
        bg_val = int(rng.integers(70, 210))
        img[:] = (bg_val, int(bg_val * 0.95), int(bg_val * 0.9))
        for _ in range(int(rng.integers(3, 8))):
            p1 = tuple(int(v) for v in rng.integers(10, 240, size=2))
            p2 = tuple(int(v) for v in rng.integers(10, 240, size=2))
            col = tuple(int(v) for v in rng.integers(20, 240, size=3))
            cv2.rectangle(img, p1, p2, col, -1)

    # Convert half of negative samples to grayscale too so detector learns shape, not just color!
    if idx % 2 == 1:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    noise = rng.normal(0, 4.0, size=img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


class BrainVsNonBrainDataset(Dataset):
    def __init__(self, items: List[Tuple[str, object]], labels: List[int], transform: transforms.Compose):
        self.items = items
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        kind, payload = self.items[idx]
        if kind == "path":
            with Image.open(payload) as im:
                rgb = im.convert("RGB")
        else:
            rgb = Image.fromarray(payload)
        return self.transform(rgb), self.labels[idx]


def train_detector(args: argparse.Namespace) -> Dict:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    rng = np.random.default_rng(args.seed)
    data_root = Path(args.data_dir)
    train_root = data_root / "Training"
    test_root = data_root / "Testing"

    # Collect positive Brain MRI samples from all 4 classes + synthetic samples
    pos_items: List[Tuple[str, object]] = []
    for cls_dir in sorted(train_root.iterdir()):
        if not cls_dir.is_dir():
            continue
        imgs = sorted(cls_dir.iterdir())
        random.shuffle(imgs)
        for p in imgs[: args.per_class]:
            pos_items.append(("path", p))

    for i in range(40):
        syn_img, _ = synthesize_brain_mri_slice(
            size=256,
            ventricle_scale=float(rng.uniform(0.9, 1.4)),
            has_lesion=(i % 2 == 0),
            seed=700 + i,
        )
        pos_items.append(("array", cv2.cvtColor(syn_img, cv2.COLOR_GRAY2RGB)))

    # Collect matching count of diverse non-brain images
    neg_items: List[Tuple[str, object]] = [
        ("array", _generate_non_brain_image(i, rng)) for i in range(len(pos_items))
    ]

    all_items = pos_items + neg_items
    all_labels = [1] * len(pos_items) + [0] * len(neg_items)

    tr_items, val_items, tr_labels, val_labels = train_test_split(
        all_items, all_labels, test_size=0.2, random_state=args.seed, stratify=all_labels
    )

    train_tf = transforms.Compose(
        [
            transforms.Resize((DETECTOR_IMAGE_SIZE, DETECTOR_IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(12),
            transforms.ToTensor(),
            transforms.Normalize(DETECTOR_MEAN.tolist(), DETECTOR_STD.tolist()),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((DETECTOR_IMAGE_SIZE, DETECTOR_IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(DETECTOR_MEAN.tolist(), DETECTOR_STD.tolist()),
        ]
    )

    train_loader = DataLoader(BrainVsNonBrainDataset(tr_items, tr_labels, train_tf), batch_size=32, shuffle=True)
    val_loader = DataLoader(BrainVsNonBrainDataset(val_items, val_labels, eval_tf), batch_size=32, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_brain_detector(pretrained=True).to(device)
    # Keep ImageNet general visual representations strong; fine-tune gently
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    criterion = torch.nn.CrossEntropyLoss()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_acc = -1.0

    print(f"Training Brain-vs-NotBrain ResNet18 on {len(tr_items)} train / {len(val_items)} val images (device={device})")
    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item()) * x.size(0)

        model.eval()
        preds, targs = [], []
        with torch.no_grad():
            for x, y in val_loader:
                logits = model(x.to(device))
                preds.extend(torch.argmax(logits, dim=1).cpu().tolist())
                targs.extend(y.tolist())

        val_acc = accuracy_score(targs, preds)
        print(f"Epoch {epoch:02d}/{args.epochs} | train_loss={tr_loss/len(tr_items):.4f} | val_acc={val_acc:.4f}")
        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "architecture": "ResNet18",
                    "classes": ["not_brain", "brain_mri"],
                    "model_state_dict": model.state_dict(),
                    "best_val_accuracy": round(float(best_acc), 4),
                },
                output_path,
            )

    # Evaluate on held-out Testing/ MRIs (50 per class = 200 MRIs) + 200 fresh non-brain images
    ckpt = torch.load(output_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    test_items: List[Tuple[str, object]] = []
    for cls_dir in sorted(test_root.iterdir()):
        if cls_dir.is_dir():
            for p in sorted(cls_dir.iterdir())[:50]:
                test_items.append(("path", p))
    test_neg = [("array", _generate_non_brain_image(5000 + i, rng)) for i in range(len(test_items))]
    test_labels = [1] * len(test_items) + [0] * len(test_neg)
    test_loader = DataLoader(
        BrainVsNonBrainDataset(test_items + test_neg, test_labels, eval_tf), batch_size=32, shuffle=False
    )

    t_preds, t_targs = [], []
    with torch.no_grad():
        for x, y in test_loader:
            t_preds.extend(torch.argmax(model(x.to(device)), dim=1).cpu().tolist())
            t_targs.extend(y.tolist())

    test_acc = round(float(accuracy_score(t_targs, t_preds)), 4)
    report = classification_report(
        t_targs, t_preds, target_names=["not_brain", "brain_mri"], output_dict=True
    )
    summary = {
        "architecture": "ResNet18",
        "best_val_accuracy": round(float(best_acc), 4),
        "held_out_test_accuracy": test_acc,
        "classification_report": report,
        "weights_path": str(output_path),
    }
    output_path.with_name("brain_detector_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved Brain MRI detector to {output_path} | Held-out test accuracy: {test_acc:.4f}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Brain MRI vs Not-Brain binary detector.")
    parser.add_argument("--data-dir", default=str(BACKEND_DIR.parent / "datasets" / "brain-tumor-mri-dataset"))
    parser.add_argument("--output", default=str(BACKEND_DIR / "models" / "brain_detector.pt"))
    parser.add_argument("--per-class", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    train_detector(parser.parse_args())
