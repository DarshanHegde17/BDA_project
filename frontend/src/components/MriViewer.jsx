import React, { useState } from "react";
import { ArrowLeft, ArrowRight, Eye, ZoomIn, ZoomOut } from "lucide-react";

const OVERLAY_OPTIONS = [
  { id: "segmentation_overlay", label: "Brain Segmentation" },
  { id: "abnormality_heatmap", label: "Abnormality Heatmap" },
  { id: "preprocessed", label: "Enhanced View" },
];

export default function MriViewer({ scan, onBackToUpload, onNextToReport }) {
  const [overlayLayer, setOverlayLayer] = useState("segmentation_overlay");
  const [blendMode, setBlendMode] = useState(false);
  const [opacity, setOpacity] = useState(0.8);
  const [zoomed, setZoomed] = useState(false);

  if (!scan) {
    return null;
  }

  const images = scan.images || {};
  const flaggedCount = scan.abnormality_summary?.flagged_roi_count || 0;
  const tc = scan.tumor_classification;
  const zoomStyle = {
    transform: zoomed ? "scale(1.35)" : "scale(1)",
    transition: "transform 0.2s ease",
  };

  return (
    <section className="panel">
      <div className="panel-header">
        <h2 className="panel-title">
          <Eye size={18} color="#38bdf8" />
          Step 2: MRI Scan &amp; AI Overlay
        </h2>
        <button type="button" className="btn-secondary" onClick={() => setZoomed((z) => !z)}>
          {zoomed ? <ZoomOut size={14} /> : <ZoomIn size={14} />}
          {zoomed ? "Reset Zoom" : "Zoom"}
        </button>
      </div>

      <div className="viewer-summary-banner">
        <div>
          <div style={{ fontSize: 13.5, fontWeight: 600 }}>
            {scan.metadata?.filename || scan.scan_id}
          </div>
          <div style={{ fontSize: 12, color: "#94a3b8", marginTop: 2 }}>
            {scan.abnormality_summary?.attention_level}
          </div>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          {tc?.available && (
            <span className="badge normal" style={{ background: "rgba(56, 189, 248, 0.14)", color: "#7dd3fc", borderColor: "rgba(56, 189, 248, 0.35)" }}>
              Pattern: {tc.predicted_class} ({Math.round(tc.model_score * 100)}%)
            </span>
          )}
          <span className={`badge ${flaggedCount > 0 ? "alert" : "normal"}`}>
            {flaggedCount > 0 ? `${flaggedCount} Region(s) Flagged` : "Normal Appearance"}
          </span>
        </div>
      </div>

      <div className="viewer-toolbar">
        <div className="mode-pills">
          {OVERLAY_OPTIONS.map((opt) => (
            <button
              key={opt.id}
              type="button"
              className={`mode-pill ${overlayLayer === opt.id ? "active" : ""}`}
              onClick={() => setOverlayLayer(opt.id)}
            >
              {opt.label}
            </button>
          ))}
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 12, fontSize: 12.5 }}>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
            <input
              type="checkbox"
              checked={blendMode}
              onChange={(e) => setBlendMode(e.target.checked)}
            />
            Single-view opacity blend
          </label>
          {blendMode && (
            <input
              type="range"
              min="0"
              max="1"
              step="0.05"
              value={opacity}
              onChange={(e) => setOpacity(parseFloat(e.target.value))}
            />
          )}
        </div>
      </div>

      <div className="viewer-stage">
        {blendMode ? (
          <div className="mri-frame">
            <span className="mri-frame-label">Original + AI Overlay ({Math.round(opacity * 100)}%)</span>
            <div className="mri-canvas-box">
              <img src={images.original} alt="Original MRI" style={zoomStyle} />
              <img
                src={images[overlayLayer]}
                alt="AI Overlay"
                style={{ position: "absolute", inset: 0, opacity, ...zoomStyle }}
              />
            </div>
          </div>
        ) : (
          <div className="compare-grid">
            <div className="mri-frame">
              <span className="mri-frame-label">Original MRI</span>
              <div className="mri-canvas-box">
                <img src={images.original} alt="Original MRI" style={zoomStyle} />
              </div>
            </div>
            <div className="mri-frame">
              <span className="mri-frame-label">
                {OVERLAY_OPTIONS.find((o) => o.id === overlayLayer)?.label}
              </span>
              <div className="mri-canvas-box">
                <img src={images[overlayLayer]} alt="AI Overlay" style={zoomStyle} />
              </div>
            </div>
          </div>
        )}
      </div>

      <div className="legend-row">
        <span className="legend-item">
          <span className="swatch" style={{ background: "#38ceeb" }} /> CSF &amp; Ventricles
        </span>
        <span className="legend-item">
          <span className="swatch" style={{ background: "#3cd296" }} /> Gray Matter
        </span>
        <span className="legend-item">
          <span className="swatch" style={{ background: "#5f82d7" }} /> White Matter
        </span>
        <span className="legend-item">
          <span className="swatch" style={{ background: "#f5445c" }} /> Flagged Region
        </span>
      </div>

      <div className="page-footer-nav">
        <button type="button" className="btn-secondary" onClick={onBackToUpload}>
          <ArrowLeft size={15} />
          Upload Another Scan
        </button>
        <button type="button" className="btn-primary" onClick={onNextToReport}>
          Next: View Medical Report
          <ArrowRight size={15} />
        </button>
      </div>
    </section>
  );
}
