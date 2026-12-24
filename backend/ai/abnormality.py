from typing import Dict, List

import cv2
import numpy as np


def _anatomical_quadrant(cx: float, cy: float, brain_cx: float, brain_cy: float, plane: str) -> str:
    # Radiological axial convention: image-left corresponds to patient's right hemisphere
    if (plane or "Axial").lower() == "sagittal":
        horiz = "Anterior" if cx < brain_cx else "Posterior"
        vert = "Superior" if cy < brain_cy else "Inferior"
        return f"{vert} {horiz} Region"

    horiz = "Right Hemisphere (Image Left)" if cx < brain_cx else "Left Hemisphere (Image Right)"
    vert = "Anterior/Frontal" if cy < brain_cy else "Posterior/Occipital-Parietal"
    return f"{horiz}, {vert}"


def analyze_abnormalities(
    preprocessed: Dict,
    segmentation: Dict,
    plane: str = "Axial",
    sequence: str = "T1",
) -> Dict:
    """
    Analyze intracranial parenchyma for focal intensity/asymmetry anomalies.
    Produces an attention heatmap and candidate Regions of Interest (ROIs) for medical review.
    """
    norm_img = preprocessed["normalized_f32"]
    brain_mask = preprocessed["brain_mask"]
    label_map = segmentation["label_map"]
    unet_probs = segmentation["unet_probabilities"]
    weights_loaded = segmentation["model_metadata"]["trained_weights_loaded"]

    mask_bool = brain_mask > 0
    if mask_bool.sum() < 100:
        empty = np.zeros_like(norm_img, dtype=np.float32)
        return {
            "heatmap": empty,
            "roi_mask": np.zeros_like(brain_mask, dtype=np.uint8),
            "findings": [],
            "asymmetry_index": 0.0,
            "max_attention_score": 0.0,
            "attention_level": "Insufficient Intracranial Signal — Re-upload Recommended",
        }

    # Erode brain mask to avoid flagging thin outer cortical/skull rim transitions
    interior_mask = cv2.erode(brain_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1)
    if interior_mask.sum() < 50:
        interior_mask = brain_mask.copy()
    interior_bool = interior_mask > 0

    ys, xs = np.where(mask_bool)
    brain_cy, brain_cx = float(ys.mean()), float(xs.mean())

    # 1. Bilateral symmetry map around midsagittal axis (brain_cx)
    h, w = norm_img.shape
    shift_x = w / 2.0 - brain_cx
    m_shift = np.float32([[1, 0, shift_x], [0, 1, 0]])
    centered_img = cv2.warpAffine(norm_img, m_shift, (w, h), borderValue=0.0)
    centered_mask = cv2.warpAffine(brain_mask.astype(np.float32), m_shift, (w, h), borderValue=0.0) > 0.5

    mirrored_img = np.fliplr(centered_img)
    mirrored_mask = np.fliplr(centered_mask)
    valid_pair = centered_mask & mirrored_mask

    centered_asym = np.zeros_like(norm_img, dtype=np.float32)
    centered_asym[valid_pair] = np.abs(centered_img[valid_pair] - mirrored_img[valid_pair])
    # Shift asymmetry back to original coordinates
    m_unshit = np.float32([[1, 0, -shift_x], [0, 1, 0]])
    asym_map = cv2.warpAffine(centered_asym, m_unshit, (w, h), borderValue=0.0)
    asym_map = cv2.GaussianBlur(asym_map, (7, 7), 1.8) * interior_mask.astype(np.float32)

    global_asym_index = round(float(asym_map[interior_bool].mean()), 4)

    # 2. Parenchymal focal intensity deviation (z-score relative to healthy parenchyma)
    parenchyma_bool = interior_bool & ((label_map == 2) | (label_map == 3))
    if parenchyma_bool.sum() < 40:
        parenchyma_bool = interior_bool

    p_vals = norm_img[parenchyma_bool]
    p_median = float(np.median(p_vals))
    p_mad = float(np.median(np.abs(p_vals - p_median))) * 1.4826
    p_std = max(p_mad, float(p_vals.std()), 0.06)

    # Hyperintense deviation (e.g., contrast-enhancing lesion, edema on T2/FLAIR, bright mass)
    z_hyper = np.clip((norm_img - p_median) / p_std, 0.0, 6.0) / 6.0
    # Hypointense focal mass (excluding normal central CSF if bilateral/symmetric)
    z_hypo = np.clip((p_median - norm_img) / p_std, 0.0, 6.0) / 6.0
    # Suppress symmetric normal ventricles from hypointense focal scoring
    non_csf_weight = np.where(label_map == 1, 0.25, 1.0).astype(np.float32)
    z_focal = np.maximum(z_hyper, z_hypo * non_csf_weight)
    z_focal = cv2.GaussianBlur(z_focal, (5, 5), 1.2) * interior_mask.astype(np.float32)

    # 3. Combine bilateral asymmetry + focal deviation + U-Net ROI prob (class 4)
    asym_norm = np.clip(asym_map / 0.28, 0.0, 1.0)
    combined_score = 0.55 * asym_norm + 0.45 * z_focal
    if weights_loaded:
        unet_roi = cv2.GaussianBlur(unet_probs[4], (5, 5), 1.0) * interior_mask.astype(np.float32)
        combined_score = 0.50 * unet_roi + 0.30 * asym_norm + 0.20 * z_focal

    # Amplify co-occurring focal + asymmetric anomalies, suppress low-level background variation
    attention = np.clip((combined_score - 0.24) / 0.60, 0.0, 1.0)
    attention = cv2.GaussianBlur(attention, (5, 5), 1.0) * interior_mask.astype(np.float32)

    # Threshold candidate abnormal regions
    candidate_mask = ((attention > 0.48) & interior_bool).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    candidate_mask = cv2.morphologyEx(candidate_mask, cv2.MORPH_OPEN, kernel)
    candidate_mask = cv2.morphologyEx(candidate_mask, cv2.MORPH_CLOSE, kernel)

    num_labels, comp_labels, stats, centroids = cv2.connectedComponentsWithStats(candidate_mask, connectivity=8)

    total_brain_px = max(int(mask_bool.sum()), 1)
    min_roi_area = max(35, int(total_brain_px * 0.0035))  # at least 0.35% of brain slice

    findings: List[Dict] = []
    roi_mask = np.zeros_like(brain_mask, dtype=np.uint8)

    for idx in range(1, num_labels):
        area_px = int(stats[idx, cv2.CC_STAT_AREA])
        if area_px < min_roi_area:
            continue

        comp_bool = comp_labels == idx
        peak_score = float(attention[comp_bool].max())
        mean_score = float(attention[comp_bool].mean())
        if peak_score < 0.54:
            continue

        roi_mask[comp_bool] = 1
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        cx, cy = float(centroids[idx][0]), float(centroids[idx][1])

        mean_intensity = float(norm_img[comp_bool].mean())
        intensity_profile = (
            "Hyperintense relative to parenchyma"
            if mean_intensity >= p_median + 0.08
            else "Hypointense / heterogeneous relative to parenchyma"
        )

        area_pct = round(area_px / total_brain_px * 100.0, 2)
        findings.append(
            {
                "roi_id": f"ROI-{len(findings) + 1}",
                "location": _anatomical_quadrant(cx, cy, brain_cx, brain_cy, plane),
                "area_pixels": area_px,
                "area_pct_of_brain": area_pct,
                "bounding_box": {"x": x, "y": y, "width": bw, "height": bh},
                "centroid": {"x": round(cx, 1), "y": round(cy, 1)},
                "peak_attention_score": round(peak_score, 3),
                "mean_attention_score": round(mean_score, 3),
                "signal_characteristics": intensity_profile,
                "review_note": (
                    "Asymmetric focal signal pattern flagged for qualified medical review; "
                    "correlate with multi-slice volume and clinical context."
                ),
            }
        )

    findings.sort(key=lambda f: f["peak_attention_score"], reverse=True)
    for i, item in enumerate(findings, start=1):
        item["roi_id"] = f"ROI-{i}"

    max_attention = round(float(attention.max()), 3)
    if len(findings) > 0:
        attention_level = "Focal Region(s) Flagged — Medical Professional Review Recommended"
    elif global_asym_index > 0.085 or max_attention > 0.44:
        attention_level = "Mild Asymmetry Noted — Routine Clinical Correlation"
    else:
        attention_level = "No Focal Abnormality Pattern Detected (Normal Appearance)"

    return {
        "heatmap": attention.astype(np.float32),
        "roi_mask": roi_mask,
        "findings": findings,
        "asymmetry_index": global_asym_index,
        "max_attention_score": max_attention,
        "attention_level": attention_level,
    }
