from datetime import datetime, timezone
from typing import Dict


DISCLAIMER_TEXT = (
    "ASSISTIVE RESEARCH PROTOTYPE — NOT A DIAGNOSTIC TOOL. "
    "This automated MRI analysis is designed solely to assist qualified medical professionals "
    "with anatomical visualization and region-of-interest highlighting. It must not be used "
    "to independently diagnose tumors, rule out neurological disease, or replace radiological evaluation."
)


def generate_medical_review_report(
    scan_id: str,
    metadata: Dict,
    preprocessed: Dict,
    segmentation: Dict,
    abnormality: Dict,
) -> Dict:
    """Create a structured, patient-independent report for qualified medical professional review."""
    seg_metrics = segmentation["metrics"]
    findings = abnormality["findings"]
    csf_pct = seg_metrics["csf_ventricles_pct"]
    csf_sym = seg_metrics["csf_bilateral_symmetry"]
    asym_idx = abnormality["asymmetry_index"]

    # Interpret ventricular / CSF observations conservatively
    if csf_pct > 26.0:
        ventricle_note = (
            f"CSF & ventricular space occupies {csf_pct}% of the segmented intracranial slice, "
            "which is relatively prominent (may reflect age-related volume changes or ventricular expansion; "
            "correlate with patient age and full 3D series)."
        )
    else:
        ventricle_note = (
            f"Ventricles and CSF spaces appear well-defined ({csf_pct}% of intracranial slice) "
            f"with bilateral symmetry index of {csf_sym}."
        )

    if len(findings) == 0:
        abnormality_summary = (
            "No discrete focal hyperintense or asymmetric parenchymal anomalies exceeded the review threshold. "
            f"Surrounding gray matter ({seg_metrics['gray_matter_pct']}%) and white matter "
            f"({seg_metrics['white_matter_pct']}%) demonstrate balanced distribution "
            f"(global asymmetry index: {asym_idx})."
        )
        priority = "Routine Review"
    else:
        top = findings[0]
        abnormality_summary = (
            f"{len(findings)} focal region(s) of interest flagged for medical attention. "
            f"Primary region ({top['roi_id']}) is localized in the {top['location']}, covering "
            f"{top['area_pct_of_brain']}% of the intracranial slice with a peak attention score of "
            f"{round(top['peak_attention_score'] * 100, 1)}% ({top['signal_characteristics']})."
        )
        priority = "Priority Medical Review"

    checklist = [
        "Confirm slice orientation, MRI sequence weighting, and clinical indication.",
        "Review original 2D slice alongside full multi-slice 3D DICOM/NIfTI series before drawing conclusions.",
        "Correlate ventricular/CSF proportion with age-normative neuroanatomical references.",
    ]
    if findings:
        checklist.insert(
            0,
            "Inspect flagged ROI(s) on T1-contrast, T2, FLAIR, and DWI sequences to evaluate true tissue pathology.",
        )

    return {
        "report_id": f"RPT-{scan_id[:8].upper()}",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "disclaimer": DISCLAIMER_TEXT,
        "review_priority": priority,
        "attention_status": abnormality["attention_level"],
        "patient_independent_metadata": {
            "scan_id": scan_id,
            "sequence": metadata.get("sequence", "T1-Weighted"),
            "plane": metadata.get("plane", "Axial"),
            "age_group": metadata.get("age_group", "Unspecified"),
            "source_filename": metadata.get("filename", "uploaded_mri.png"),
        },
        "preprocessing_summary": preprocessed["telemetry"],
        "model_summary": segmentation["model_metadata"],
        "anatomical_measurements": seg_metrics,
        "abnormality_metrics": {
            "global_asymmetry_index": asym_idx,
            "max_attention_score": abnormality["max_attention_score"],
            "flagged_roi_count": len(findings),
        },
        "flagged_regions": findings,
        "clinical_review_narrative": {
            "ventricular_and_csf_assessment": ventricle_note,
            "parenchymal_and_anomaly_assessment": abnormality_summary,
            "overall_impression_note": (
                "Assistive AI summary only. Final radiological interpretation rests strictly "
                "with a qualified radiologist or neurologist."
            ),
        },
        "clinician_review_checklist": checklist,
    }
