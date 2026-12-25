import React, { useEffect, useState } from "react";
import { AlertCircle, ArrowLeft, Check, Copy, Download, FileText, PlusCircle, Printer, ShieldAlert } from "lucide-react";

export default function ReportPanel({ scan, onBackToViewer, onStartNewScan }) {
  const [checkedItems, setCheckedItems] = useState({});
  const [reviewerName, setReviewerName] = useState("");
  const [reviewStatus, setReviewStatus] = useState("Pending Medical Review");
  const [clinicianNotes, setClinicianNotes] = useState("");
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    setCheckedItems({});
    setClinicianNotes("");
    setReviewStatus("Pending Medical Review");
  }, [scan?.scan_id]);

  if (!scan || !scan.report) {
    return null;
  }

  const { report } = scan;
  const metrics = report.anatomical_measurements || {};
  const abn = report.abnormality_metrics || {};
  const findings = report.flagged_regions || [];
  const narrative = report.clinical_review_narrative || {};
  const guided = report.guided_explanation;
  const images = scan.images || {};
  const hasFlagged = findings.length > 0;
  const tumorClassification = report.tumor_classification;
  const checklist = report.clinician_review_checklist || [];

  const toggleChecklist = (idx) => {
    setCheckedItems((prev) => ({ ...prev, [idx]: !prev[idx] }));
  };

  const handleDownloadJson = () => {
    const exportPayload = {
      ...report,
      clinician_signoff: {
        reviewer_name: reviewerName || "Unspecified",
        review_status: reviewStatus,
        clinician_notes: clinicianNotes,
        checklist_completed: checklist.map((item, idx) => ({
          item,
          checked: Boolean(checkedItems[idx]),
        })),
      },
    };
    const blob = new Blob([JSON.stringify(exportPayload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${report.report_id}_${scan.scan_id}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleCopySummary = async () => {
    const g = report.guided_explanation || {};
    const doctors = (g.specialists_to_consult || []).map((d) => `- ${d.doctor}: ${d.reason}`).join("\n");
    const text = [
      `NeuroAssist AI — Medical Review Report (${report.report_id})`,
      `Scan: ${report.patient_independent_metadata?.source_filename} | ${report.patient_independent_metadata?.sequence} | ${report.patient_independent_metadata?.plane}`,
      `Priority: ${report.review_priority}`,
      `Structures: CSF ${metrics.csf_ventricles_pct}%, Gray Matter ${metrics.gray_matter_pct}%, White Matter ${metrics.white_matter_pct}%`,
      tumorClassification?.available
        ? `ResNet-50 Pattern (Research Only): ${tumorClassification.predicted_class} (${Math.round(tumorClassification.model_score * 100)}%)`
        : "",
      g.what_is_happening ? `\nWhat Is Happening:\n${g.what_is_happening}` : "",
      doctors ? `\nRecommended Doctors to Consult:\n${doctors}` : "",
      clinicianNotes ? `\nClinician Notes (${reviewerName || "Reviewer"}): ${clinicianNotes}` : "",
      `\nNote: ${report.disclaimer}`,
    ]
      .filter(Boolean)
      .join("\n");

    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // ignore if clipboard blocked
    }
  };

  return (
    <section className="panel">
      <div className="panel-header">
        <div>
          <h2 className="panel-title">
            <FileText size={18} color="#34d399" />
            Step 3: Medical Review Report ({report.report_id})
          </h2>
          <div style={{ fontSize: 12.5, color: "#94a3b8", marginTop: 4 }}>
            {report.patient_independent_metadata?.source_filename} •{" "}
            {report.patient_independent_metadata?.sequence} •{" "}
            {report.patient_independent_metadata?.plane} • Age{" "}
            {report.patient_independent_metadata?.age_group}
          </div>
        </div>

        <div className="no-print" style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <span className={`badge ${hasFlagged ? "alert" : "normal"}`}>
            {hasFlagged ? <AlertCircle size={13} /> : null}
            {report.review_priority}
          </span>
          <button type="button" className="btn-secondary" onClick={handleCopySummary}>
            {copied ? <Check size={14} color="#34d399" /> : <Copy size={14} />}
            {copied ? "Copied!" : "Copy Summary"}
          </button>
          <button type="button" className="btn-secondary" onClick={handleDownloadJson}>
            <Download size={14} />
            Export JSON
          </button>
          <button type="button" className="btn-secondary" onClick={() => window.print()}>
            <Printer size={14} />
            Print / PDF
          </button>
        </div>
      </div>

      {images.original && (
        <div className="report-thumbs">
          <div className="report-thumb-card">
            <img src={images.original} alt="Original MRI" />
            <div className="report-thumb-label">Original MRI</div>
          </div>
          <div className="report-thumb-card">
            <img src={images.segmentation_overlay} alt="Brain Segmentation Overlay" />
            <div className="report-thumb-label">Brain Segmentation</div>
          </div>
          <div className="report-thumb-card">
            <img src={images.abnormality_heatmap} alt="Abnormality Heatmap" />
            <div className="report-thumb-label">Abnormality Attention</div>
          </div>
        </div>
      )}

      <div className="report-grid">
        <div className="subcard">
          <h3 className="subcard-title">Brain Structure Breakdown</h3>

          <div className="metric-bar-row">
            <div className="metric-bar-head">
              <span>CSF &amp; Ventricles</span>
              <strong>{metrics.csf_ventricles_pct}%</strong>
            </div>
            <div className="metric-track">
              <div
                className="metric-fill"
                style={{ width: `${Math.min(metrics.csf_ventricles_pct || 0, 100)}%`, background: "#38bdf8" }}
              />
            </div>
          </div>

          <div className="metric-bar-row">
            <div className="metric-bar-head">
              <span>Gray Matter</span>
              <strong>{metrics.gray_matter_pct}%</strong>
            </div>
            <div className="metric-track">
              <div
                className="metric-fill"
                style={{ width: `${Math.min(metrics.gray_matter_pct || 0, 100)}%`, background: "#34d399" }}
              />
            </div>
          </div>

          <div className="metric-bar-row">
            <div className="metric-bar-head">
              <span>White Matter</span>
              <strong>{metrics.white_matter_pct}%</strong>
            </div>
            <div className="metric-track">
              <div
                className="metric-fill"
                style={{ width: `${Math.min(metrics.white_matter_pct || 0, 100)}%`, background: "#818cf8" }}
              />
            </div>
          </div>

          <div className="report-stat-strip">
            <div className="report-stat-box">
              <div style={{ color: "#94a3b8", fontSize: 11 }}>Parenchyma / CSF</div>
              <strong>{metrics.parenchyma_to_csf_ratio}x</strong>
            </div>
            <div className="report-stat-box">
              <div style={{ color: "#94a3b8", fontSize: 11 }}>CSF Symmetry</div>
              <strong>{metrics.csf_bilateral_symmetry}</strong>
            </div>
            <div className="report-stat-box">
              <div style={{ color: "#94a3b8", fontSize: 11 }}>Asymmetry Index</div>
              <strong>{abn.global_asymmetry_index}</strong>
            </div>
          </div>

          {tumorClassification?.available && (
            <div style={{ marginTop: 14, paddingTop: 12, borderTop: "1px solid #24324a" }}>
              <div style={{ fontSize: 12, fontWeight: 700, color: "#94a3b8", marginBottom: 6 }}>
                RESNET-50 IMAGING PATTERN (RESEARCH ONLY)
              </div>
              <div style={{ fontSize: 13.5, color: "#dbeafe", marginBottom: 6 }}>
                Top Match: <strong>{tumorClassification.predicted_class}</strong> (
                {Math.round(tumorClassification.model_score * 100)}%)
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 4, fontSize: 12, color: "#94a3b8" }}>
                {(tumorClassification.class_scores || []).map((item) => (
                  <div key={item.class_name}>
                    {item.class_name}: {Math.round(item.model_score * 100)}%
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        <div className="subcard">
          <h3 className="subcard-title">Clinical Review Notes</h3>
          <p style={{ margin: "0 0 10px", fontSize: 13, lineHeight: 1.5, color: "#dbeafe" }}>
            {narrative.ventricular_and_csf_assessment}
          </p>
          <p style={{ margin: "0 0 14px", fontSize: 13, lineHeight: 1.5, color: "#e2e8f0" }}>
            {narrative.parenchymal_and_anomaly_assessment}
          </p>

          {findings.length > 0 && (
            <div style={{ marginBottom: 14 }}>
              <div style={{ fontSize: 12, fontWeight: 700, color: "#fda4af", marginBottom: 6 }}>
                FLAGGED REGIONS ({findings.length})
              </div>
              {findings.map((roi) => (
                <div key={roi.roi_id} className="roi-card">
                  <strong>
                    {roi.roi_id}: {roi.location}
                  </strong>{" "}
                  ({Math.round(roi.peak_attention_score * 100)}% attention, {roi.area_pct_of_brain}% area)
                </div>
              ))}
            </div>
          )}

          <div style={{ fontSize: 12, fontWeight: 700, color: "#94a3b8", marginBottom: 6 }}>
            REVIEWER CHECKLIST
          </div>
          {checklist.map((item, idx) => (
            <label
              key={idx}
              style={{
                display: "flex",
                alignItems: "flex-start",
                gap: 8,
                fontSize: 12.5,
                color: "#cbd5e1",
                marginBottom: 7,
                cursor: "pointer",
              }}
            >
              <input
                type="checkbox"
                checked={Boolean(checkedItems[idx])}
                onChange={() => toggleChecklist(idx)}
                style={{ marginTop: 3 }}
              />
              <span style={{ textDecoration: checkedItems[idx] ? "line-through" : "none", opacity: checkedItems[idx] ? 0.7 : 1 }}>
                {item}
              </span>
            </label>
          ))}
        </div>
      </div>

      {guided && (
        <div className="subcard" style={{ marginTop: 16 }}>
          <h3 className="subcard-title">Easy-to-Read Report Guide &amp; Next Steps</h3>
          <div className="report-grid" style={{ gap: 14 }}>
            <div>
              <div className="guide-block" style={{ borderLeft: "3px solid #38bdf8" }}>
                <div style={{ fontSize: 12.5, fontWeight: 700, color: "#7dd3fc", marginBottom: 4 }}>
                  1. What Is Happening
                </div>
                <p style={{ margin: 0, fontSize: 13, lineHeight: 1.55, color: "#e2e8f0" }}>
                  {guided.what_is_happening}
                </p>
              </div>

              <div className="guide-block" style={{ borderLeft: "3px solid #38bdf8" }}>
                <div style={{ fontSize: 12.5, fontWeight: 700, color: "#7dd3fc", marginBottom: 4 }}>
                  2. About This Report
                </div>
                <p style={{ margin: 0, fontSize: 13, lineHeight: 1.55, color: "#cbd5e1" }}>
                  {guided.about_this_report}
                </p>
              </div>

              <div className="guide-block" style={{ borderLeft: "3px solid #34d399", marginBottom: 0 }}>
                <div style={{ fontSize: 12.5, fontWeight: 700, color: "#34d399", marginBottom: 5 }}>
                  3. What to Check Next
                </div>
                <ul style={{ margin: 0, paddingLeft: 18, fontSize: 12.5, lineHeight: 1.55, color: "#cbd5e1" }}>
                  {(guided.what_to_check || []).map((item, idx) => (
                    <li key={idx}>{item}</li>
                  ))}
                </ul>
              </div>
            </div>

            <div>
              <div className="guide-block" style={{ borderLeft: "3px solid #fbbf24" }}>
                <div style={{ fontSize: 12.5, fontWeight: 700, color: "#fbbf24", marginBottom: 5 }}>
                  4. Care &amp; Precautions
                </div>
                <ul style={{ margin: 0, paddingLeft: 18, fontSize: 12.5, lineHeight: 1.55, color: "#cbd5e1" }}>
                  {(guided.general_care || []).map((item, idx) => (
                    <li key={idx}>{item}</li>
                  ))}
                </ul>
              </div>

              <div className="guide-block" style={{ borderLeft: "3px solid #818cf8", marginBottom: 0 }}>
                <div style={{ fontSize: 12.5, fontWeight: 700, color: "#a5b4fc", marginBottom: 8 }}>
                  5. Which Doctor to Consult
                </div>
                <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                  {(guided.specialists_to_consult || []).map((doc, idx) => (
                    <div
                      key={idx}
                      style={{
                        background: "rgba(6, 10, 19, 0.7)",
                        border: "1px solid rgba(148, 163, 184, 0.16)",
                        borderRadius: 8,
                        padding: "8px 10px",
                        fontSize: 12.5,
                      }}
                    >
                      <strong style={{ color: "#e0e7ff" }}>{doc.doctor}</strong>
                      <div style={{ color: "#94a3b8", marginTop: 2 }}>{doc.reason}</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      <div className="subcard" style={{ marginTop: 16 }}>
        <h3 className="subcard-title">Clinician Review Notes &amp; Sign-Off</h3>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12, marginBottom: 10 }}>
          <div className="form-field">
            <label>Reviewer Name / Role</label>
            <input
              type="text"
              className="review-input"
              placeholder="e.g., Dr. A. Sharma, Radiologist"
              value={reviewerName}
              onChange={(e) => setReviewerName(e.target.value)}
            />
          </div>
          <div className="form-field">
            <label>Review Status</label>
            <select
              className="review-input"
              value={reviewStatus}
              onChange={(e) => setReviewStatus(e.target.value)}
            >
              <option value="Pending Medical Review">Pending Medical Review</option>
              <option value="Reviewed — Correlate Clinically">Reviewed — Correlate Clinically</option>
              <option value="Reviewed — No Urgent Findings">Reviewed — No Urgent Findings</option>
            </select>
          </div>
        </div>
        <div className="form-field">
          <label>Clinician Impression / Notes (included in Print &amp; JSON Export)</label>
          <textarea
            className="review-textarea"
            placeholder="Enter radiological observations or follow-up recommendations..."
            value={clinicianNotes}
            onChange={(e) => setClinicianNotes(e.target.value)}
          />
        </div>
      </div>

      <div className="disclaimer-box">
        <div style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 700, marginBottom: 4 }}>
          <ShieldAlert size={14} />
          Important Clinical Safety Notice
        </div>
        {report.disclaimer}
      </div>

      <div className="page-footer-nav no-print">
        <button type="button" className="btn-secondary" onClick={onBackToViewer}>
          <ArrowLeft size={15} />
          Back to Scan Viewer
        </button>
        <button type="button" className="btn-primary" onClick={onStartNewScan}>
          <PlusCircle size={15} />
          Start New Scan
        </button>
      </div>
    </section>
  );
}
