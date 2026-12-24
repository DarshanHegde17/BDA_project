from typing import Dict

import cv2
import numpy as np

from .unet import BrainUNetInference


def _compute_anatomical_priors(
    norm_img: np.ndarray,
    brain_mask: np.ndarray,
    sequence: str = "T1",
) -> np.ndarray:
    """
    Generate calibrated anatomical class probabilities (5, H, W) inside the brain mask:
    0: Background
    1: CSF & Ventricles
    2: Gray Matter
    3: White Matter
    4: Suspicious ROI (populated strongly during abnormality fusion)
    """
    h, w = norm_img.shape
    probs = np.zeros((5, h, w), dtype=np.float32)
    mask_bool = brain_mask > 0
    probs[0, ~mask_bool] = 1.0

    if mask_bool.sum() < 50:
        return probs

    # Compute center of brain and normalized radial distance from center
    ys, xs = np.where(mask_bool)
    cy, cx = float(ys.mean()), float(xs.mean())
    ry = max(float(ys.max() - ys.min()) * 0.5, 1.0)
    rx = max(float(xs.max() - xs.min()) * 0.5, 1.0)

    yy, xx = np.mgrid[0:h, 0:w]
    radial = np.sqrt(((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2)

    vals = norm_img[mask_bool]
    q15, q35, q55, q75, q92 = np.percentile(vals, [15, 35, 55, 75, 92])

    seq_upper = (sequence or "T1").upper()
    is_t2_like = "T2" in seq_upper or "FLAIR" in seq_upper

    # Central ventricular & sulcal CSF signature
    central_weight = np.exp(-((radial / 0.42) ** 2))
    outer_sulcal_weight = np.clip((radial - 0.72) / 0.28, 0.0, 1.0)

    if is_t2_like and "FLAIR" not in seq_upper:
        # On T2, CSF is bright
        csf_score = np.clip((norm_img - q75) / max(1.0 - q75, 0.08), 0.0, 1.0)
        csf_score = csf_score * (0.45 + 0.55 * np.maximum(central_weight, outer_sulcal_weight))
        # White matter is relatively darker than gray matter on T2
        wm_score = np.clip((q55 - norm_img) / max(q55 - q15, 0.08), 0.0, 1.0) * (1.0 - csf_score)
        gm_score = np.clip(1.0 - csf_score - wm_score, 0.0, 1.0)
    else:
        # On T1 / Contrast-Enhanced T1 / FLAIR, CSF/ventricles are dark
        csf_thresh = max(q35, 0.22)
        csf_raw = np.clip((csf_thresh - norm_img) / max(csf_thresh, 0.1), 0.0, 1.0)
        csf_score = np.clip(csf_raw * (0.35 + 0.85 * np.maximum(central_weight, outer_sulcal_weight)), 0.0, 1.0)

        # White matter is brighter inner parenchyma; Gray matter is intermediate cortical/deep nuclei
        wm_center = np.clip(1.0 - radial * 0.45, 0.35, 1.0)
        wm_score = np.clip((norm_img - q55) / max(q92 - q55, 0.08), 0.0, 1.0) * wm_center * (1.0 - csf_score)
        gm_score = np.clip(1.0 - csf_score - wm_score, 0.05, 1.0)

    probs[1, mask_bool] = csf_score[mask_bool]
    probs[2, mask_bool] = gm_score[mask_bool]
    probs[3, mask_bool] = wm_score[mask_bool]
    probs[4, mask_bool] = 0.02

    # Normalize class probabilities per pixel
    denom = np.maximum(probs.sum(axis=0, keepdims=True), 1e-6)
    return probs / denom


def segment_brain_structures(
    preprocessed: Dict,
    unet_runner: BrainUNetInference,
    sequence: str = "T1",
) -> Dict:
    """Segment brain structures via PyTorch U-Net fused with calibrated anatomical MRI priors."""
    norm_img = preprocessed["normalized_f32"]
    brain_mask = preprocessed["brain_mask"]

    unet_probs, model_meta = unet_runner.predict(norm_img)
    prior_probs = _compute_anatomical_priors(norm_img, brain_mask, sequence=sequence)

    if model_meta["trained_weights_loaded"]:
        # Fuse trained U-Net predictions with anatomical MRI priors
        fused_probs = 0.65 * unet_probs + 0.35 * prior_probs
    else:
        # Without clinical pretrained weights, rely primarily on calibrated priors + U-Net structural features
        fused_probs = 0.15 * unet_probs + 0.85 * prior_probs

    # Enforce background outside intracranial mask
    mask_bool = brain_mask > 0
    fused_probs[0, ~mask_bool] = 1.0
    fused_probs[1:, ~mask_bool] = 0.0
    fused_probs[0, mask_bool] = 0.0

    # Smooth segmentation labels slightly for clean anatomical boundaries
    for c in range(1, 5):
        fused_probs[c] = cv2.GaussianBlur(fused_probs[c], (3, 3), 0.6)

    label_map = np.argmax(fused_probs[:4], axis=0).astype(np.uint8)
    label_map[~mask_bool] = 0

    total_brain_px = max(int(mask_bool.sum()), 1)
    csf_px = int((label_map == 1).sum())
    gm_px = int((label_map == 2).sum())
    wm_px = int((label_map == 3).sum())

    csf_pct = round(csf_px / total_brain_px * 100.0, 2)
    gm_pct = round(gm_px / total_brain_px * 100.0, 2)
    wm_pct = round(wm_px / total_brain_px * 100.0, 2)
    parenchyma_px = gm_px + wm_px
    parenchyma_to_csf = round(parenchyma_px / max(csf_px, 1), 2)

    # Ventricular / CSF bilateral symmetry
    csf_mask = (label_map == 1).astype(np.float32)
    ys, xs = np.where(mask_bool)
    if xs.size > 0:
        mid_x = int(round(xs.mean()))
        left_csf = csf_mask[:, :mid_x].sum()
        right_csf = csf_mask[:, mid_x:].sum()
        denom_csf = max(left_csf + right_csf, 1.0)
        csf_symmetry = round(float(1.0 - abs(left_csf - right_csf) / denom_csf), 3)
    else:
        csf_symmetry = 1.0

    return {
        "label_map": label_map,
        "probabilities": fused_probs,
        "unet_probabilities": unet_probs,
        "model_metadata": model_meta,
        "metrics": {
            "intracranial_pixels": total_brain_px,
            "csf_ventricles_pct": csf_pct,
            "gray_matter_pct": gm_pct,
            "white_matter_pct": wm_pct,
            "parenchyma_pct": round(gm_pct + wm_pct, 2),
            "parenchyma_to_csf_ratio": parenchyma_to_csf,
            "csf_bilateral_symmetry": csf_symmetry,
        },
    }
