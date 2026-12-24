import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ai.preprocessing import _pad_to_square, preprocess_mri_image
from ai.segmentation import _compute_anatomical_priors
from ai.unet import UNet2D

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def discover_image_mask_pairs(data_dir: Path) -> Tuple[List[Tuple[Path, Path]], List[Tuple[Path, Path]]]:
    """
    Discover (image_path, mask_path) pairs from common MRI segmentation layouts:
      1) Pre-split: train/images + train/masks and val/images + val/masks
      2) Flat pair folders: images/ + masks/
      3) Recursive Kaggle LGG style: <name>.tif + <name>_mask.tif
    Returns (train_pairs, val_pairs); val_pairs is empty when no explicit split exists.
    """
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")

    def pair_folders(img_dir: Path, mask_dir: Path) -> List[Tuple[Path, Path]]:
        masks_by_stem: Dict[str, Path] = {}
        for m in mask_dir.rglob("*"):
            if m.is_file() and m.suffix.lower() in IMAGE_EXTS:
                stem = m.stem.replace("_mask", "")
                masks_by_stem[stem] = m

        pairs: List[Tuple[Path, Path]] = []
        for img in sorted(img_dir.rglob("*")):
            if img.is_file() and img.suffix.lower() in IMAGE_EXTS:
                match = masks_by_stem.get(img.stem) or masks_by_stem.get(f"{img.stem}_mask")
                if match is not None:
                    pairs.append((img, match))
        return pairs

    # Layout 1: Pre-split train/ and val/
    train_img, train_mask = data_dir / "train" / "images", data_dir / "train" / "masks"
    val_img, val_mask = data_dir / "val" / "images", data_dir / "val" / "masks"
    if train_img.is_dir() and train_mask.is_dir() and val_img.is_dir() and val_mask.is_dir():
        return pair_folders(train_img, train_mask), pair_folders(val_img, val_mask)

    # Layout 2: Flat images/ and masks/
    flat_img, flat_mask = data_dir / "images", data_dir / "masks"
    if flat_img.is_dir() and flat_mask.is_dir():
        return pair_folders(flat_img, flat_mask), []

    # Layout 3: Recursive *_mask.<ext> alongside base MRI image
    pairs: List[Tuple[Path, Path]] = []
    for mask_path in sorted(data_dir.rglob("*")):
        if not (mask_path.is_file() and mask_path.suffix.lower() in IMAGE_EXTS):
            continue
        if not mask_path.stem.endswith("_mask"):
            continue
        base_stem = mask_path.stem[:-5]
        for ext in IMAGE_EXTS:
            candidate = mask_path.with_name(f"{base_stem}{ext}")
            if candidate.exists():
                pairs.append((candidate, mask_path))
                break

    if not pairs:
        raise ValueError(
            f"No image/mask pairs found in {data_dir}. Expected 'images/' + 'masks/', "
            "'train/images' + 'val/images', or '*_mask' paired files."
        )
    return pairs, []


def _load_standardized_mask(mask_path: Path, target_size: int) -> np.ndarray:
    raw_mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if raw_mask is None:
        raise ValueError(f"Unable to read mask: {mask_path}")
    if raw_mask.ndim == 3:
        raw_mask = raw_mask[:, :, 0]
    squared = _pad_to_square(raw_mask)
    return cv2.resize(squared, (target_size, target_size), interpolation=cv2.INTER_NEAREST)


def _detect_mask_mode(sample_pairs: List[Tuple[Path, Path]], target_size: int) -> str:
    unique_vals = set()
    for _, mask_path in sample_pairs[: min(12, len(sample_pairs))]:
        m = _load_standardized_mask(mask_path, target_size)
        unique_vals.update(int(v) for v in np.unique(m))
    if unique_vals.issubset({0, 1, 2, 3, 4}) and any(v in unique_vals for v in (2, 3, 4)):
        return "multiclass"
    return "binary_roi"


class BrainMRISegmentationDataset(Dataset):
    """PyTorch Dataset pairing standardized 2D MRI slices with 5-class anatomical/ROI masks."""

    def __init__(
        self,
        pairs: List[Tuple[Path, Path]],
        target_size: int = 256,
        mask_mode: str = "auto",
        sequence: str = "T1-Weighted",
        augment: bool = False,
    ):
        self.pairs = pairs
        self.target_size = target_size
        self.sequence = sequence
        self.augment = augment
        self.mask_mode = _detect_mask_mode(pairs, target_size) if mask_mode == "auto" else mask_mode

    def __len__(self) -> int:
        return len(self.pairs)

    def _build_target_mask(self, raw_mask: np.ndarray, preproc: Dict) -> np.ndarray:
        if self.mask_mode == "multiclass":
            return np.clip(raw_mask, 0, 4).astype(np.int64)

        # Binary ROI mask (e.g., Kaggle/BraTS lesion mask): populate classes 1..3 via priors, 4 for ROI
        priors = _compute_anatomical_priors(
            preproc["normalized_f32"],
            preproc["brain_mask"],
            sequence=self.sequence,
        )
        label_map = np.argmax(priors[:4], axis=0).astype(np.int64)
        label_map[preproc["brain_mask"] == 0] = 0
        roi_bool = raw_mask > 0
        label_map[roi_bool] = 4
        return label_map

    def _apply_augmentations(self, img: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if random.random() < 0.5:
            img = np.fliplr(img).copy()
            mask = np.fliplr(mask).copy()

        if random.random() < 0.5:
            angle = random.uniform(-12.0, 12.0)
            h, w = img.shape
            mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
            img = cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)
            mask = cv2.warpAffine(
                mask.astype(np.uint8),
                mat,
                (w, h),
                flags=cv2.INTER_NEAREST,
                borderValue=0,
            ).astype(np.int64)

        if random.random() < 0.5:
            gain = random.uniform(0.9, 1.1)
            bias = random.uniform(-0.04, 0.04)
            brain_pixels = img > 0
            img = np.where(brain_pixels, np.clip(img * gain + bias, 0.0, 1.0), 0.0).astype(np.float32)

        return img, mask

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path, mask_path = self.pairs[idx]
        preproc = preprocess_mri_image(img_path, target_size=self.target_size)
        img_f32 = preproc["normalized_f32"]

        raw_mask = _load_standardized_mask(mask_path, self.target_size)
        target_mask = self._build_target_mask(raw_mask, preproc)

        if self.augment:
            img_f32, target_mask = self._apply_augmentations(img_f32, target_mask)

        return (
            torch.from_numpy(img_f32.astype(np.float32)).unsqueeze(0),
            torch.from_numpy(target_mask.astype(np.int64)),
        )


class DiceCrossEntropyLoss(nn.Module):
    """Combined weighted Cross-Entropy + Soft Multi-Class Dice loss for imbalanced MRI classes."""

    def __init__(self, class_weights: torch.Tensor, ce_weight: float = 0.5, dice_weight: float = 0.5):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights)
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(logits, targets)
        probs = F.softmax(logits, dim=1)
        num_classes = logits.shape[1]
        one_hot = F.one_hot(targets, num_classes=num_classes).permute(0, 3, 1, 2).float()

        # Compute Dice over foreground anatomical & ROI classes (1..4)
        fg_probs = probs[:, 1:]
        fg_targets = one_hot[:, 1:]
        dims = (0, 2, 3)
        intersection = torch.sum(fg_probs * fg_targets, dim=dims)
        cardinality = torch.sum(fg_probs + fg_targets, dim=dims)
        dice_per_class = (2.0 * intersection + 1e-5) / (cardinality + 1e-5)
        dice_loss = 1.0 - dice_per_class.mean()
        return self.ce_weight * ce_loss + self.dice_weight * dice_loss


def compute_segmentation_metrics(preds: torch.Tensor, targets: torch.Tensor, num_classes: int = 5) -> Dict[str, float]:
    dice_scores: List[float] = []
    iou_scores: List[float] = []
    roi_dice: Optional[float] = None

    for cls_id in range(1, num_classes):
        pred_c = preds == cls_id
        targ_c = targets == cls_id
        inter = float((pred_c & targ_c).sum().item())
        pred_sum = float(pred_c.sum().item())
        targ_sum = float(targ_c.sum().item())
        union = pred_sum + targ_sum - inter

        if pred_sum + targ_sum == 0:
            continue

        dice = (2.0 * inter + 1e-6) / (pred_sum + targ_sum + 1e-6)
        iou = (inter + 1e-6) / (union + 1e-6)
        dice_scores.append(dice)
        iou_scores.append(iou)
        if cls_id == 4:
            roi_dice = dice

    return {
        "mean_dice": round(float(np.mean(dice_scores)) if dice_scores else 0.0, 4),
        "mean_iou": round(float(np.mean(iou_scores)) if iou_scores else 0.0, 4),
        "roi_dice": round(float(roi_dice), 4) if roi_dice is not None else None,
    }


def train_on_dataset(args: argparse.Namespace) -> Dict:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_pairs, val_pairs = discover_image_mask_pairs(Path(args.data_dir))
    if not val_pairs:
        shuffled = list(train_pairs)
        random.shuffle(shuffled)
        val_count = max(1, int(round(len(shuffled) * args.val_split)))
        if len(shuffled) == 1:
            val_pairs = shuffled
            train_pairs = shuffled
        else:
            val_pairs = shuffled[:val_count]
            train_pairs = shuffled[val_count:]

    train_ds = BrainMRISegmentationDataset(
        train_pairs,
        target_size=args.image_size,
        mask_mode=args.mask_mode,
        sequence=args.sequence,
        augment=not args.no_augment,
    )
    val_ds = BrainMRISegmentationDataset(
        val_pairs,
        target_size=args.image_size,
        mask_mode=train_ds.mask_mode,
        sequence=args.sequence,
        augment=False,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet2D(in_channels=1, num_classes=5, base_filters=32).to(device)

    if args.resume and Path(args.output).exists():
        state = torch.load(args.output, map_location=device, weights_only=True)
        model.load_state_dict(state)
        print(f"Resumed weights from {args.output}")

    class_weights = torch.tensor([0.25, 1.4, 1.0, 1.0, 3.5], device=device)
    criterion = DiceCrossEntropyLoss(class_weights=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    history_path = output_path.with_name("training_history.json")

    best_score = -1.0
    history: List[Dict] = []

    print(
        f"Training UNet2D on {len(train_ds)} train / {len(val_ds)} val slices "
        f"(mask_mode={train_ds.mask_mode}, device={device})"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item())
        scheduler.step()

        model.eval()
        val_loss = 0.0
        all_preds = []
        all_targets = []
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)
                logits = model(x_batch)
                val_loss += float(criterion(logits, y_batch).item())
                all_preds.append(torch.argmax(logits, dim=1).cpu())
                all_targets.append(y_batch.cpu())

        preds_cat = torch.cat(all_preds, dim=0)
        targets_cat = torch.cat(all_targets, dim=0)
        val_metrics = compute_segmentation_metrics(preds_cat, targets_cat)

        avg_train_loss = round(train_loss / max(len(train_loader), 1), 4)
        avg_val_loss = round(val_loss / max(len(val_loader), 1), 4)

        select_val = (
            val_metrics["roi_dice"]
            if args.select_metric == "roi_dice" and val_metrics["roi_dice"] is not None
            else val_metrics["mean_dice"]
        )

        saved_best = False
        if select_val >= best_score:
            best_score = select_val
            torch.save(model.state_dict(), output_path)
            saved_best = True

        epoch_record = {
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "val_mean_dice": val_metrics["mean_dice"],
            "val_mean_iou": val_metrics["mean_iou"],
            "val_roi_dice": val_metrics["roi_dice"],
            "saved_best": saved_best,
        }
        history.append(epoch_record)
        roi_str = f" | val_roi_dice={val_metrics['roi_dice']:.4f}" if val_metrics["roi_dice"] is not None else ""
        mark = " [BEST]" if saved_best else ""
        print(
            f"Epoch {epoch:02d}/{args.epochs} | train_loss={avg_train_loss:.4f} | "
            f"val_loss={avg_val_loss:.4f} | val_dice={val_metrics['mean_dice']:.4f} | "
            f"val_iou={val_metrics['mean_iou']:.4f}{roi_str}{mark}"
        )

    summary = {
        "data_dir": str(args.data_dir),
        "mask_mode": train_ds.mask_mode,
        "train_slices": len(train_ds),
        "val_slices": len(val_ds),
        "epochs": args.epochs,
        "best_score": best_score,
        "weights_path": str(output_path),
        "history": history,
    }
    history_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved best model to {output_path} and training history to {history_path}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PyTorch 2D U-Net on labeled brain MRI segmentation datasets.")
    parser.add_argument("--data-dir", required=True, help="Path to dataset directory containing MRI images and masks.")
    parser.add_argument(
        "--output",
        default=str(BACKEND_DIR / "models" / "unet_brain.pt"),
        help="Output checkpoint path (defaults to backend/models/unet_brain.pt).",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate.")
    parser.add_argument("--val-split", type=float, default=0.2, help="Validation split ratio if dataset is unsplit.")
    parser.add_argument("--image-size", type=int, default=256, help="Standardized square slice size.")
    parser.add_argument(
        "--mask-mode",
        choices=["auto", "multiclass", "binary_roi"],
        default="auto",
        help="Mask interpretation: 5-class (0..4) or binary lesion mask (0/255 or 0/1).",
    )
    parser.add_argument("--sequence", default="T1-Weighted", help="MRI sequence used when filling anatomical priors for binary masks.")
    parser.add_argument("--select-metric", choices=["mean_dice", "roi_dice"], default="mean_dice", help="Validation metric for best checkpoint.")
    parser.add_argument("--resume", action="store_true", help="Resume fine-tuning from existing --output checkpoint.")
    parser.add_argument("--no-augment", action="store_true", help="Disable training augmentations.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


if __name__ == "__main__":
    train_on_dataset(parse_args())
