import React from "react";
import { AlertTriangle, BarChart3, Brain, Eye, FileText, Upload } from "lucide-react";

export default function HeaderBar({ activePage, setActivePage, hasScan }) {
  const steps = [
    { id: "upload", label: "1. Upload Scan", icon: Upload, disabled: false },
    { id: "viewer", label: "2. Scan & AI View", icon: Eye, disabled: !hasScan },
    { id: "report", label: "3. Medical Report", icon: FileText, disabled: !hasScan },
    { id: "history", label: "4. History & Cohort", icon: BarChart3, disabled: false },
  ];

  return (
    <>
      <header className="topbar">
        <div className="brand-group">
          <div className="brand-icon">
            <Brain size={21} />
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
        {steps.map((step) => {
          const Icon = step.icon;
          return (
            <button
              key={step.id}
              type="button"
              disabled={step.disabled}
              className={`nav-tab ${activePage === step.id ? "active" : ""}`}
              onClick={() => setActivePage(step.id)}
            >
              <Icon size={15} />
              {step.label}
            </button>
          );
        })}
      </nav>
    </>
  );
}
