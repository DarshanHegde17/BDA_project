from pathlib import Path
from typing import Dict

import cv2
import numpy as np


def _pad_to_square(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    size = max(h, w)
    top = (size - h) // 2
    bottom = size - h - top
    left = (size - w) // 2
    right = size - w - left
    return cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)


def _extract_brain_mask(gray_u8: np.ndarray) -> np.ndarray:
    """Extract intracranial tissue mask while suppressing background and thin outer skull rim."""
    blurred = cv2.GaussianBlur(gray_u8, (5, 5), 0)
    # Threshold above dark background noise
    nonzero = blurred[blurred > 8]
    if nonzero.size == 0:
        return np.zeros_like(gray_u8, dtype=np.uint8)

    otsu_val, _ = cv2.threshold(nonzero, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh_val = max(12, int(otsu_val * 0.55))
    binary = (blurred > thresh_val).astype(np.uint8)

    # Keep largest connected component (head/brain)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return binary

    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    head_mask = (labels == largest_label).astype(np.uint8)

    # Fill internal holes (e.g., dark ventricles)
    contours, _ = cv2.findContours(head_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(head_mask)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)

    # Slight morphological opening + erosion to trim thin bright outer scalp/skull rim if present
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    filled = cv2.morphologyEx(filled, cv2.MORPH_CLOSE, kernel_close)

    # Detect if there is a bright outer ring (skull/scalp on T1) and peel 2-3px
    dist = cv2.distanceTransform(filled, cv2.DIST_L2, 5)
    interior = (dist > 3.5).astype(np.uint8)
    if interior.sum() > 0.25 * filled.sum():
        return interior
    return filled


def validate_brain_mri_image(image_path: Path, target_size: int = 256) -> None:
    """
    Verify that an uploaded image resembles a grayscale brain MRI slice rather than
    an everyday color/bright photo (e.g., home, car, selfie, or document screenshot).
    Raises ValueError with a user-facing message if validation fails.
    """
    raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError("Unable to decode image file. Please upload a valid PNG, JPG, BMP, or TIFF brain MRI scan.")

    h, w = raw.shape[:2]
    if min(h, w) < 64:
        raise ValueError("Image resolution is too small. Please upload a clear brain MRI scan (at least 64x64 pixels).")

    if raw.ndim == 3 and raw.shape[2] >= 3:
        bgr = raw[:, :, :3].astype(np.float32)
        if raw.dtype == np.uint16:
            bgr = bgr / 256.0
        chroma = np.max(
            np.abs(np.stack([bgr[:, :, 0] - bgr[:, :, 1], bgr[:, :, 1] - bgr[:, :, 2], bgr[:, :, 0] - bgr[:, :, 2]])),
            axis=0,
        )
        mean_chroma = float(chroma.mean())
        pct_colorful = float((chroma > 15.0).mean() * 100.0)
        if mean_chroma > 12.0 or pct_colorful > 12.0:
            raise ValueError(
                "This does not appear to be a brain MRI scan (color photograph detected). "
                "Please upload a grayscale brain MRI image."
            )
        gray = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2GRAY)
    else:
        gray = raw.copy()

    if gray.dtype != np.uint8:
        g_min, g_max = float(gray.min()), float(gray.max())
        if g_max > g_min:
            gray = ((gray.astype(np.float32) - g_min) / (g_max - g_min) * 255.0).astype(np.uint8)
        else:
            gray = np.zeros_like(gray, dtype=np.uint8)

    if float(gray.std()) < 10.0:
        raise ValueError("Image appears blank or lacks anatomical contrast. Please upload a valid brain MRI scan.")

    pct_bright = float((gray > 235).mean() * 100.0)
    if pct_bright > 35.0:
        raise ValueError(
            "This does not appear to be a brain MRI scan (bright/white background detected). "
            "Please upload a brain MRI slice."
        )

    squared = _pad_to_square(gray)
    resized = cv2.resize(squared, (target_size, target_size), interpolation=cv2.INTER_AREA)
    denoised = cv2.GaussianBlur(resized, (3, 3), 0.6)
    brain_mask = _extract_brain_mask(denoised)
    brain_coverage_pct = float(brain_mask.mean() * 100.0)

    if brain_coverage_pct < 7.5 or brain_coverage_pct > 92.5:
        raise ValueError(
            "Could not detect a centered brain structure in this image. "
            "Please upload a valid brain MRI scan."
        )

    b = max(8, target_size // 16)
    corner_means = [
        float(resized[:b, :b].mean()),
        float(resized[:b, -b:].mean()),
        float(resized[-b:, :b].mean()),
        float(resized[-b:, -b:].mean()),
    ]
    border = np.concatenate(
        [resized[:b, :].ravel(), resized[-b:, :].ravel(), resized[:, :b].ravel(), resized[:, -b:].ravel()]
    )
    border_dark_pct = float((border < 45).mean() * 100.0)
    if min(corner_means) > 65.0 and border_dark_pct < 15.0:
        raise ValueError(
            "This does not appear to be a brain MRI scan (missing dark MRI scanner background). "
            "Please upload a brain MRI slice."
        )


def preprocess_mri_image(image_path: Path, target_size: int = 256) -> Dict:
    """Load, standardize, denoise, CLAHE-enhance, and skull-mask a 2D MRI slice."""
    raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"Unable to decode MRI image at {image_path}")

    orig_h, orig_w = raw.shape[:2]
    if raw.ndim == 3:
        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    else:
        gray = raw.copy()

    # Normalize 16-bit or arbitrary dynamic range to uint8
    if gray.dtype != np.uint8:
        g_min, g_max = float(gray.min()), float(gray.max())
        if g_max > g_min:
            gray = ((gray.astype(np.float32) - g_min) / (g_max - g_min) * 255.0).astype(np.uint8)
        else:
            gray = np.zeros_like(gray, dtype=np.uint8)

    squared = _pad_to_square(gray)
    resized = cv2.resize(squared, (target_size, target_size), interpolation=cv2.INTER_AREA)

    # Mild denoising preserving anatomical boundaries
    denoised = cv2.GaussianBlur(resized, (3, 3), 0.6)

    # Extract intracranial mask
    brain_mask = _extract_brain_mask(denoised)

    # Apply CLAHE inside image, then mask out background noise
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    brain_only_u8 = (enhanced * brain_mask).astype(np.uint8)

    # Z-normalized float image inside brain mask, mapped cleanly to [0, 1] for U-Net
    normalized = resized.astype(np.float32) / 255.0
    if brain_mask.sum() > 0:
        vals = enhanced[brain_mask > 0].astype(np.float32)
        p1, p99 = np.percentile(vals, [1, 99])
        if p99 > p1:
            stretched = np.clip((enhanced.astype(np.float32) - p1) / (p99 - p1), 0.0, 1.0)
        else:
            stretched = enhanced.astype(np.float32) / 255.0
        normalized = stretched * brain_mask.astype(np.float32)

    # Estimate SNR inside brain mask vs background corners
    bg_mask = 1 - cv2.dilate(brain_mask, np.ones((9, 9), np.uint8), iterations=1)
    bg_std = float(resized[bg_mask > 0].std()) if bg_mask.sum() > 20 else 1.0
    brain_mean = float(resized[brain_mask > 0].mean()) if brain_mask.sum() > 0 else 0.0
    snr_db = round(float(20.0 * np.log10(max(brain_mean, 1.0) / max(bg_std, 1.0))), 2)

    brain_coverage_pct = round(float(brain_mask.mean() * 100.0), 2)

    return {
        "original_u8": resized,
        "enhanced_u8": brain_only_u8,
        "normalized_f32": normalized.astype(np.float32),
        "brain_mask": brain_mask.astype(np.uint8),
        "telemetry": {
            "original_resolution": f"{orig_w}x{orig_h}",
            "standardized_resolution": f"{target_size}x{target_size}",
            "brain_coverage_pct": brain_coverage_pct,
            "estimated_snr_db": snr_db,
            "clahe_applied": True,
            "skull_background_suppressed": True,
        },
    }
