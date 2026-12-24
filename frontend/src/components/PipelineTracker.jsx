import React from "react";
import { CheckCircle2, Loader2 } from "lucide-react";

const STAGES = [
  { id: "upload", label: "1. Upload", desc: "HDFS / Mirror" },
  { id: "preprocess", label: "2. Preprocess", desc: "CLAHE & Mask" },
  { id: "segment", label: "3. Segment", desc: "PyTorch U-Net" },
  { id: "abnormality", label: "4. Abnormality", desc: "Symmetry & ROI" },
  { id: "visualize", label: "5. Visualize", desc: "AI Overlays" },
  { id: "report", label: "6. Report", desc: "MongoDB & Review" },
];

export default function PipelineTracker({ scan, loading }) {
  const hasScan = Boolean(scan);

  return (
    <section className="panel" style={{ marginBottom: 14 }}>
      <div className="panel-header" style={{ marginBottom: 10 }}>
        <h2 className="panel-title">Processing Pipeline &amp; Kafka Event Trace</h2>
        {scan && (
          <span style={{ fontSize: 11.5, color: "#94a3b8" }}>
            Scan ID: <strong style={{ color: "#e6edf7" }}>{scan.scan_id}</strong> • Inference{" "}
            {scan.model?.inference_time_ms} ms
          </span>
        )}
      </div>

      <div className="pipeline-steps">
        {STAGES.map((stage) => {
          const stateClass = loading ? "running" : hasScan ? "done" : "";
          return (
            <div key={stage.id} className={`step-card ${stateClass}`}>
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 4 }}>
                <strong style={{ fontSize: 11.5 }}>{stage.label}</strong>
                {loading ? (
                  <Loader2 size={13} color="#38bdf8" />
                ) : hasScan ? (
                  <CheckCircle2 size={13} color="#34d399" />
                ) : null}
              </div>
              <div style={{ color: "#94a3b8", marginTop: 3 }}>{stage.desc}</div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
