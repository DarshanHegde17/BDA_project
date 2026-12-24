from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


def synthesize_brain_mri_slice(
    size: int = 256,
    ventricle_scale: float = 1.0,
    has_lesion: bool = False,
    lesion_offset: Tuple[int, int] = (46, -24),
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a realistic 2D axial T1-like brain MRI phantom and its 5-class ground-truth mask:
    0=Background, 1=CSF/Ventricles, 2=Gray Matter, 3=White Matter, 4=Suspicious ROI.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = size / 2.0, size / 2.0

    # Cranial ellipse
    rx, ry = size * 0.34, size * 0.41
    norm_r = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2

    skull_outer = (norm_r <= 1.06) & (norm_r >= 0.97)
    brain_mask = norm_r < 0.96

    # Cortical gray matter ribbon + subtle gyral undulation
    angle = np.arctan2(yy - cy, xx - cx)
    gyri = 0.03 * np.sin(14 * angle) + 0.015 * np.cos(23 * angle)
    gm_inner_r = 0.78 + gyri
    gray_matter = brain_mask & (norm_r >= gm_inner_r)
    white_matter = brain_mask & (norm_r < gm_inner_r)

    # Butterfly-shaped lateral ventricles (bilateral symmetry)
    v_scale = ventricle_scale
    left_vent = (
        ((xx - (cx - 14 * v_scale)) / (11.5 * v_scale)) ** 2
        + ((yy - (cy - 4)) / (24.0 * v_scale)) ** 2
    ) < 1.0
    right_vent = (
        ((xx - (cx + 14 * v_scale)) / (11.5 * v_scale)) ** 2
        + ((yy - (cy - 4)) / (24.0 * v_scale)) ** 2
    ) < 1.0
    vent_bridge = (
        ((xx - cx) / (13 * v_scale)) ** 2 + ((yy - (cy - 6)) / (6 * v_scale)) ** 2
    ) < 1.0
    csf_mask = brain_mask & (left_vent | right_vent | vent_bridge)

    # Deep gray nuclei (thalami / basal ganglia)
    left_nuc = (((xx - (cx - 23)) / 10.0) ** 2 + ((yy - (cy + 5)) / 14.0) ** 2) < 1.0
    right_nuc = (((xx - (cx + 23)) / 10.0) ** 2 + ((yy - (cy + 5)) / 14.0) ** 2) < 1.0
    gray_matter = (gray_matter | (brain_mask & (left_nuc | right_nuc))) & (~csf_mask)
    white_matter = white_matter & (~gray_matter) & (~csf_mask)

    # Build MRI intensities
    img = np.zeros((size, size), dtype=np.float32)
    img[skull_outer] = 155.0
    img[white_matter] = 178.0
    img[gray_matter] = 128.0
    img[csf_mask] = 28.0

    # Sulcal CSF fissures for aging scans
    if ventricle_scale > 1.15:
        sulci = brain_mask & (norm_r >= 0.89) & (np.sin(14 * angle) > 0.72)
        csf_mask = csf_mask | sulci
        gray_matter = gray_matter & (~csf_mask)
        img[sulci] = 35.0

    gt_mask = np.zeros((size, size), dtype=np.uint8)
    gt_mask[csf_mask] = 1
    gt_mask[gray_matter] = 2
    gt_mask[white_matter] = 3

    if has_lesion:
        lx = cx + lesion_offset[0]
        ly = cy + lesion_offset[1]
        lesion_dist = ((xx - lx) / 17.0) ** 2 + ((yy - ly) / 14.0) ** 2
        edema_ring = brain_mask & (lesion_dist < 1.55) & (lesion_dist >= 0.75)
        lesion_core = brain_mask & (lesion_dist < 0.75)

        img[edema_ring] = 205.0
        img[lesion_core] = 242.0
        gt_mask[edema_ring | lesion_core] = 4

    # Smooth anatomy slightly + add realistic Rician-like MRI noise
    img = cv2.GaussianBlur(img, (5, 5), 1.1)
    noise = rng.normal(0.0, 4.5, size=(size, size)).astype(np.float32)
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    return img, gt_mask


SAMPLE_DEFINITIONS: List[Dict] = [
    {
        "sample_id": "normal-contrast-t1",
        "filename": "normal_brain_t1.png",
        "title": "Normal Contrast-Enhanced Brain MRI",
        "description": "Clear symmetric ventricles and balanced gray/white matter with no focal abnormalities.",
        "sequence": "Contrast-Enhanced T1",
        "plane": "Axial",
        "age_group": "30-50",
        "ventricle_scale": 1.0,
        "has_lesion": False,
        "lesion_offset": (0, 0),
        "seed": 101,
    },
    {
        "sample_id": "aging-csf-expansion",
        "filename": "aging_ventricle_expansion.png",
        "title": "Aging-Related Ventricular & CSF Volume Change",
        "description": "Prominent symmetric lateral ventricles and widened cortical sulci reflecting aging-related CSF changes.",
        "sequence": "T1-Weighted",
        "plane": "Axial",
        "age_group": "70+",
        "ventricle_scale": 1.38,
        "has_lesion": False,
        "lesion_offset": (0, 0),
        "seed": 202,
    },
    {
        "sample_id": "focal-hyperintense-roi",
        "filename": "focal_hyperintense_roi.png",
        "title": "Focal Asymmetric Hyperintense Region",
        "description": "Unilateral hyperintense parenchymal region requiring medical professional review.",
        "sequence": "Contrast-Enhanced T1",
        "plane": "Axial",
        "age_group": "51-70",
        "ventricle_scale": 1.05,
        "has_lesion": True,
        "lesion_offset": (44, -22),
        "seed": 303,
    },
]


def ensure_sample_mris(sample_dir: Path) -> List[Dict]:
    sample_dir = Path(sample_dir)
    sample_dir.mkdir(parents=True, exist_ok=True)
    catalog = []
    for item in SAMPLE_DEFINITIONS:
        out_path = sample_dir / item["filename"]
        if not out_path.exists():
            img, _ = synthesize_brain_mri_slice(
                size=256,
                ventricle_scale=item["ventricle_scale"],
                has_lesion=item["has_lesion"],
                lesion_offset=item["lesion_offset"],
                seed=item["seed"],
            )
            cv2.imwrite(str(out_path), img)
        catalog.append(
            {
                "sample_id": item["sample_id"],
                "filename": item["filename"],
                "title": item["title"],
                "description": item["description"],
                "sequence": item["sequence"],
                "plane": item["plane"],
                "age_group": item["age_group"],
                "path": str(out_path),
            }
        )
    return catalog


if __name__ == "__main__":
    target = Path(__file__).resolve().parent.parent / "data" / "sample_mris"
    created = ensure_sample_mris(target)
    print(f"Generated {len(created)} sample MRI slices in {target}")
