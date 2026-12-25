import React from "react";
import { AlertTriangle, BarChart3, Brain, Check, Eye, FileText, Upload } from "lucide-react";

export default function HeaderBar({ activePage, setActivePage, hasScan }) {
  const steps = [
    { id: "upload", num: 1, label: "Upload Scan", icon: Upload, disabled: false },
    { id: "viewer", num: 2, label: "Scan & AI View", icon: Eye, disabled: !hasScan },
    { id: "report", num: 3, label: "Medical Report", icon: FileText, disabled: !hasScan },
    { id: "history", num: 4, label: "History & Cohort", icon: BarChart3, disabled: false },
  ];

  const activeIdx = steps.findIndex((s) => s.id === activePage);

  return (
    <>
      <header className="topbar">
        <div className="brand-group">
          <div className="brand-icon">
            <Brain size={22} />
          </div>
          <div>
            <h1 className="brand-title">NeuroAssist AI</h1>
            <p className="brand-subtitle">Brain MRI Analysis &amp; Review Assistant</p>
          </div>
        </div>

        <div className="disclaimer-pill">
          <AlertTriangle size={14} />
          <span>Assistive Research Prototype — Not a Diagnostic Tool</span>
        </div>
      </header>

      <nav className="nav-steps" aria-label="Dashboard Steps">
        {steps.map((step, idx) => {
          const Icon = step.icon;
          const isCompleted = hasScan && idx < activeIdx && step.id !== "history";
          return (
            <button
              key={step.id}
              type="button"
              disabled={step.disabled}
              className={`nav-tab ${activePage === step.id ? "active" : ""} ${isCompleted ? "completed" : ""}`}
              onClick={() => setActivePage(step.id)}
            >
              <span className="step-num">
                {isCompleted ? <Check size={12} /> : step.num}
              </span>
              <Icon size={15} />
              {step.label}
            </button>
          );
        })}
      </nav>
    </>
  );
}
