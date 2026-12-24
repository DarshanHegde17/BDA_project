import React from "react";
import { AlertCircle, ArrowLeft, CheckSquare, Download, FileText, Printer, ShieldAlert } from "lucide-react";

export default function ReportPanel({ scan, onBackToViewer }) {
  if (!scan || !scan.report) {
    return null;
  }

  const { report } = scan;
  const metrics = report.anatomical_measurements || {};
  const findings = report.flagged_regions || [];
  const narrative = report.clinical_review_narrative || {};
  const hasFlagged = findings.length > 0;
  const tumorClassification = report.tumor_classification;

  const handleDownloadJson = () => {
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${report.report_id}_${scan.scan_id}.json`;
    a.click();
    URL.revokeObjectURL(url);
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
            {report.patient_independent_metadata?.plane}
          </div>
        </div>

        <div className="no-print" style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <span className={`badge ${hasFlagged ? "alert" : "normal"}`}>
            {hasFlagged ? <AlertCircle size={13} /> : null}
            {report.review_priority}
          </span>
          <button type="button" className="btn-secondary" onClick={handleDownloadJson}>
            <Download size={14} />
            Export JSON
          </button>
          <button type="button" className="btn-secondary" onClick={() => window.print()}>
            <Printer size={14} />
            Print
          </button>
        </div>
      </div>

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
          {(report.clinician_review_checklist || []).map((item, idx) => (
            <div
              key={idx}
              style={{
                display: "flex",
                alignItems: "flex-start",
                gap: 7,
                fontSize: 12.5,
                color: "#cbd5e1",
                marginBottom: 6,
              }}
            >
              <CheckSquare size={14} color="#34d399" style={{ flexShrink: 0, marginTop: 2 }} />
              <span>{item}</span>
            </div>
          ))}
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
      </div>
    </section>
  );
}
