import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ai.tumor_classifier import CLASS_NAMES, IMAGE_MEAN, IMAGE_SIZE, IMAGE_STD, build_resnet50

def _validate_dataset(dataset: datasets.ImageFolder, split_name: str) -> None:
    if tuple(dataset.classes) != CLASS_NAMES:
        raise ValueError(
            f"{split_name} classes must be ordered as {list(CLASS_NAMES)}; "
            f"found {dataset.classes}"
        )
    if not dataset.samples:
        raise ValueError(f"No supported images found in {split_name} dataset.")
    counts = np.bincount(dataset.targets, minlength=len(CLASS_NAMES))
    missing = [CLASS_NAMES[i] for i, count in enumerate(counts) if count == 0]
    if missing:
        raise ValueError(f"{split_name} dataset is missing images for: {', '.join(missing)}")
def _evaluate(model, loader: DataLoader, device: torch.device) -> Tuple[Dict, List[int], List[int]]:
    model.eval()
    targets: List[int] = []
    predictions: List[int] = []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            predictions.extend(torch.argmax(logits, dim=1).cpu().tolist())
            targets.extend(labels.tolist())

    metrics = {
        "accuracy": round(float(accuracy_score(targets, predictions)), 4),
        "macro_f1": round(float(f1_score(targets, predictions, average="macro", zero_division=0)), 4),
        "classification_report": classification_report(
            targets,
            predictions,
            labels=list(range(len(CLASS_NAMES))),
            target_names=list(CLASS_NAMES),
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            targets,
            predictions,
            labels=list(range(len(CLASS_NAMES))),
        ).tolist(),
    }
    return metrics, targets, predictions


def _resolve_split_dirs(data_dir: Path) -> Tuple[Path, Path]:
    for train_name, test_name in (("Training", "Testing"), ("train", "test")):
        train_dir = data_dir / train_name
        test_dir = data_dir / test_name
        if train_dir.is_dir() and test_dir.is_dir():
            return train_dir, test_dir
    raise FileNotFoundError(
        f"Expected Kaggle dataset folders ('Training'/'Testing' or 'train'/'test') inside {data_dir}."
    )


def train(args: argparse.Namespace) -> Dict:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    data_dir = Path(args.data_dir)
    train_dir, test_dir = _resolve_split_dirs(data_dir)

    train_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(IMAGE_MEAN.tolist(), IMAGE_STD.tolist()),
        ]
    )
    evaluation_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGE_MEAN.tolist(), IMAGE_STD.tolist()),
        ]
    )

    train_source = datasets.ImageFolder(str(train_dir))
    test_dataset = datasets.ImageFolder(str(test_dir), transform=evaluation_transform)
    _validate_dataset(train_source, "Training")
    _validate_dataset(test_dataset, "Test")
    if train_source.classes != test_dataset.classes:
        raise ValueError("Training and test folders must have identical class ordering.")

    indices = np.arange(len(train_source))
    train_indices, val_indices = train_test_split(
        indices,
        test_size=args.validation_split,
        random_state=args.seed,
        stratify=train_source.targets,
    )
    augmented_train = datasets.ImageFolder(str(train_dir), transform=train_transform)
    clean_train = datasets.ImageFolder(str(train_dir), transform=evaluation_transform)
    train_dataset = Subset(augmented_train, train_indices.tolist())
    val_dataset = Subset(clean_train, val_indices.tolist())

    use_cuda = torch.cuda.is_available()
    persistent = args.workers > 0
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=use_cuda,
        persistent_workers=persistent,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=use_cuda,
        persistent_workers=persistent,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=use_cuda,
        persistent_workers=persistent,
    )

    device = torch.device("cuda" if use_cuda else "cpu")
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    history = []
    best_val_f1 = -1.0
    best_epoch = 0

    if args.resume and output_path.is_file():
        model = build_resnet50(pretrained=False).to(device)
        resumed = torch.load(output_path, map_location=device, weights_only=True)
        model.load_state_dict(resumed["model_state_dict"])
        best_val_f1 = float(resumed.get("best_validation_macro_f1", -1.0))
        best_epoch = int(resumed.get("best_epoch", 0))
        print(
            f"Resuming ResNet50 from {output_path} "
            f"(prior best_val_macro_f1={best_val_f1:.4f} at epoch {best_epoch})"
        )
    else:
        model = build_resnet50(pretrained=args.pretrained).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    criterion = torch.nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    print(
        f"Training ResNet50 on {len(train_dataset)} train / {len(val_dataset)} validation / "
        f"{len(test_dataset)} test images (device={device})"
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=use_cuda)
            labels = labels.to(device, non_blocking=use_cuda)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_cuda):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item()) * images.size(0)

        val_metrics, _, _ = _evaluate(model, val_loader, device)
        scheduler.step(val_metrics["macro_f1"])
        train_loss = round(running_loss / max(len(train_dataset), 1), 4)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
            }
        )
        print(
            f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.4f} | "
            f"val_accuracy={val_metrics['accuracy']:.4f} | "
            f"val_macro_f1={val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            torch.save(
                {
                    "architecture": "ResNet50",
                    "class_names": list(CLASS_NAMES),
                    "model_state_dict": model.state_dict(),
                    "input_size": IMAGE_SIZE,
                    "normalization_mean": IMAGE_MEAN.tolist(),
                    "normalization_std": IMAGE_STD.tolist(),
                    "best_validation_macro_f1": best_val_f1,
                    "best_epoch": best_epoch,
                },
                output_path,
            )

    checkpoint = torch.load(output_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics, _, _ = _evaluate(model, test_loader, device)
    summary = {
        "architecture": "ResNet50",
        "data_dir": str(data_dir),
        "class_names": list(CLASS_NAMES),
        "train_images": len(train_dataset),
        "validation_images": len(val_dataset),
        "test_images": len(test_dataset),
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_val_f1,
        "test_metrics": test_metrics,
        "checkpoint": str(output_path),
        "history": history,
        "note": "Metrics are from this dataset split and are not clinical performance estimates.",
    }
    metrics_path = output_path.with_name("tumor_classifier_metrics.json")
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved checkpoint to {output_path}")
    print(f"Saved held-out test metrics to {metrics_path}")
    print(f"Test accuracy: {test_metrics['accuracy']:.4f}; macro-F1: {test_metrics['macro_f1']:.4f}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the Kaggle notebook's four-class ResNet50 MRI classifier."
    )
    parser.add_argument(
        "--data-dir",
        default=str(BACKEND_DIR.parent / "datasets" / "brain-tumor-mri-dataset"),
        help="Dataset root containing Training/ & Testing/ (or train/ & test/).",
    )
    parser.add_argument(
        "--output",
        default=str(BACKEND_DIR / "models" / "brain_tumor_resnet50.pt"),
        help="Checkpoint path used by the API.",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--validation-split", type=float, default=0.2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Initialize ResNet50 with ImageNet weights (requires download on first run).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from existing --output checkpoint if present.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
