from datetime import datetime, timezone
from typing import Dict, List, Optional


DISCLAIMER_TEXT = (
    "ASSISTIVE RESEARCH PROTOTYPE — NOT A DIAGNOSTIC TOOL. "
    "This automated MRI analysis is designed solely to assist qualified medical professionals "
    "with anatomical visualization and region-of-interest highlighting. It must not be used "
    "to independently diagnose tumors, rule out neurological disease, or replace radiological evaluation."
)


def _build_guided_summary(
    seg_metrics: Dict,
    abnormality: Dict,
    tumor_classification: Optional[Dict],
) -> Dict:
    findings = abnormality["findings"]
    csf_pct = seg_metrics["csf_ventricles_pct"]
    csf_sym = seg_metrics["csf_bilateral_symmetry"]
    top_pattern = None
    top_score_pct = 0
    if tumor_classification and tumor_classification.get("available"):
        top_pattern = tumor_classification.get("predicted_class")
        top_score_pct = round(float(tumor_classification.get("model_score", 0.0)) * 100)

    has_attention = len(findings) > 0 or (top_pattern is not None and top_pattern != "notumor")

    # 1. What is happening
    if len(findings) > 0:
        top = findings[0]
        happening_parts = [
            f"The AI highlighted {len(findings)} region(s) of interest inside the brain slice "
            f"(strongest signal in the {top['location']} with {round(top['peak_attention_score'] * 100)}% attention)."
        ]
    else:
        happening_parts = [
            "No focal asymmetric spot crossed the AI highlight threshold on this single slice."
        ]

    if top_pattern == "notumor":
        happening_parts.append(
            f"The ResNet-50 research classifier matched a 'notumor' appearance ({top_score_pct}% model score)."
        )
    elif top_pattern:
        happening_parts.append(
            f"The ResNet-50 research classifier noted an imaging pattern resembling '{top_pattern}' "
            f"({top_score_pct}% model score). Only a qualified doctor can confirm whether a real lesion is present."
        )

    # 2. About this report
    about_report = (
        f"This report summarizes one 2D MRI slice: CSF & ventricles occupy {csf_pct}% (symmetry {csf_sym}), "
        f"gray matter {seg_metrics['gray_matter_pct']}%, and white matter {seg_metrics['white_matter_pct']}%. "
        "Highlighted areas and model scores are automated visual aids for doctor review — not a final diagnosis."
    )

    # 3. What to check next
    what_to_check: List[str] = [
        "Have a radiologist review the full multi-slice 3D MRI study (DICOM/CD), not just a single exported image.",
        "Compare findings across T1-contrast, T2, FLAIR, and DWI sequences.",
        "Share any prior brain scans so a doctor can check if anything changed over time.",
    ]
    if has_attention:
        what_to_check.append(
            "Correlate the highlighted region(s) with symptoms such as headaches, vision changes, seizures, or weakness."
        )

    # 4. General care & precautions
    general_care: List[str] = [
        "Bring your original MRI scan files/CD and written radiology report to your medical appointment.",
        "Do not start, stop, or change any medication without speaking to a doctor first.",
        "Seek urgent emergency care right away if sudden severe headache, seizure, fainting, confusion, sudden vision loss, or limb weakness occurs.",
    ]
    if has_attention:
        general_care.insert(
            1,
            "Book a prompt specialist appointment rather than waiting, while keeping calm until a formal radiologist report confirms the scan.",
        )

    # 5. Which doctor / specialist to consult
    specialists: List[Dict[str, str]] = [
        {
            "doctor": "Radiologist / Neuroradiologist",
            "reason": "Provides the official medical interpretation of the full brain MRI series.",
        },
        {
            "doctor": "Neurologist",
            "reason": "Evaluates neurological symptoms, orders follow-up scans if needed, and guides medical care.",
        },
    ]
    if top_pattern in ("meningioma", "glioma") or len(findings) > 0:
        specialists.append(
            {
                "doctor": "Neurosurgeon / Neuro-Oncologist",
                "reason": "Consulted if a focal mass or tumor-like lesion is confirmed on the formal radiology report.",
            }
        )
    elif top_pattern == "pituitary":
        specialists.extend(
            [
                {
                    "doctor": "Endocrinologist",
                    "reason": "Evaluates pituitary hormone levels if a pituitary-region finding is confirmed.",
                },
                {
                    "doctor": "Neurosurgeon",
                    "reason": "Assesses sellar/pituitary-region imaging when specialist surgical evaluation is needed.",
                },
            ]
        )

    return {
        "what_is_happening": " ".join(happening_parts),
        "about_this_report": about_report,
        "what_to_check": what_to_check,
        "general_care": general_care,
        "specialists_to_consult": specialists,
    }


def generate_medical_review_report(
    scan_id: str,
    metadata: Dict,
    preprocessed: Dict,
    segmentation: Dict,
    abnormality: Dict,
    tumor_classification: Optional[Dict] = None,
) -> Dict:
    """Create a structured, patient-independent report for qualified medical professional review."""
    seg_metrics = segmentation["metrics"]
    findings = abnormality["findings"]
    csf_pct = seg_metrics["csf_ventricles_pct"]
    csf_sym = seg_metrics["csf_bilateral_symmetry"]
    asym_idx = abnormality["asymmetry_index"]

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

    guided_summary = _build_guided_summary(
        seg_metrics=seg_metrics,
        abnormality=abnormality,
        tumor_classification=tumor_classification,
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
        "guided_explanation": guided_summary,
        "clinician_review_checklist": checklist,
    }
