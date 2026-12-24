from pathlib import Path
from typing import Dict

import cv2
import numpy as np


# BGR colors for OpenCV visualization
CLASS_COLORS_BGR = {
    1: np.array([235, 206, 56], dtype=np.float32),   # Cyan-Blue: CSF & Ventricles
    2: np.array([150, 210, 60], dtype=np.float32),   # Emerald-Green: Gray Matter
    3: np.array([215, 130, 95], dtype=np.float32),   # Indigo-Slate: White Matter
    4: np.array([92, 68, 245], dtype=np.float32),    # Rose-Red: Flagged ROI
}


def generate_visualizations(
    scan_id: str,
    preprocessed: Dict,
    segmentation: Dict,
    abnormality: Dict,
    output_dir: Path,
) -> Dict[str, str]:
    """Generate and persist original, preprocessed, segmentation overlay, and abnormality heatmap PNGs."""
    scan_dir = output_dir / scan_id
    scan_dir.mkdir(parents=True, exist_ok=True)

    orig_u8 = preprocessed["original_u8"]
    enhanced_u8 = preprocessed["enhanced_u8"]
    label_map = segmentation["label_map"]
    heatmap = abnormality["heatmap"]
    roi_mask = abnormality["roi_mask"]
    findings = abnormality["findings"]

    orig_bgr = cv2.cvtColor(orig_u8, cv2.COLOR_GRAY2BGR)
    enhanced_bgr = cv2.cvtColor(enhanced_u8, cv2.COLOR_GRAY2BGR)

    # 1. Anatomical Segmentation Overlay
    seg_canvas = orig_bgr.astype(np.float32).copy()
    alpha_mask = np.zeros(label_map.shape, dtype=np.float32)

    for cls_id in [1, 2, 3]:
        cls_bool = label_map == cls_id
        if cls_bool.any():
            seg_canvas[cls_bool] = 0.58 * seg_canvas[cls_bool] + 0.42 * CLASS_COLORS_BGR[cls_id]
            alpha_mask[cls_bool] = 1.0

    # Overlay flagged ROIs prominently in rose-red
    roi_bool = roi_mask > 0
    if roi_bool.any():
        seg_canvas[roi_bool] = 0.35 * seg_canvas[roi_bool] + 0.65 * CLASS_COLORS_BGR[4]

    seg_overlay_u8 = np.clip(seg_canvas, 0, 255).astype(np.uint8)
    # Draw crisp contours around flagged ROIs
    if roi_bool.any():
        contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(seg_overlay_u8, contours, -1, (80, 90, 255), 2)

    # 2. Abnormality Attention Heatmap + Bounding Boxes
    heat_u8 = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_INFERNO)

    # Blend heatmap proportionally to attention intensity so normal regions stay crisp grayscale MRI
    blend_weight = np.clip(heatmap * 1.15, 0.0, 0.78)[..., None]
    heat_overlay = orig_bgr.astype(np.float32) * (1.0 - blend_weight) + heat_color.astype(np.float32) * blend_weight
    heat_overlay_u8 = np.clip(heat_overlay, 0, 255).astype(np.uint8)

    for finding in findings:
        bb = finding["bounding_box"]
        x, y, w, h = bb["x"], bb["y"], bb["width"], bb["height"]
        cv2.rectangle(heat_overlay_u8, (x - 2, y - 2), (x + w + 2, y + h + 2), (56, 215, 255), 1)
        label_y = max(y - 6, 12)
        cv2.putText(
            heat_overlay_u8,
            f"{finding['roi_id']} ({int(finding['peak_attention_score'] * 100)}%)",
            (x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (56, 215, 255),
            1,
            cv2.LINE_AA,
        )

    files = {
        "original": scan_dir / "original.png",
        "preprocessed": scan_dir / "preprocessed.png",
        "segmentation_overlay": scan_dir / "segmentation_overlay.png",
        "abnormality_heatmap": scan_dir / "abnormality_heatmap.png",
    }

    cv2.imwrite(str(files["original"]), orig_bgr)
    cv2.imwrite(str(files["preprocessed"]), enhanced_bgr)
    cv2.imwrite(str(files["segmentation_overlay"]), seg_overlay_u8)
    cv2.imwrite(str(files["abnormality_heatmap"]), heat_overlay_u8)

    return {k: f"/api/scans/{scan_id}/image/{k}" for k in files}
