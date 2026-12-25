import React, { useEffect, useState } from "react";
import { AlertTriangle, X } from "lucide-react";
import { analyzeUploadedMri, fetchHealth, fetchSamples, fetchScans } from "./api/client";
import CohortAnalytics from "./components/CohortAnalytics";
import HeaderBar from "./components/HeaderBar";
import MriViewer from "./components/MriViewer";
import ReportPanel from "./components/ReportPanel";
import UploadPanel from "./components/UploadPanel";

export default function App() {
  const [activePage, setActivePage] = useState("upload");
  const [health, setHealth] = useState(null);
  const [samples, setSamples] = useState([]);
  const [scans, setScans] = useState([]);
  const [selectedScan, setSelectedScan] = useState(null);
  const [loading, setLoading] = useState(false);
  const [connecting, setConnecting] = useState(true);
  const [error, setError] = useState("");
  const [popupMessage, setPopupMessage] = useState("");

  useEffect(() => {
    let cancelled = false;
    let timerId = null;

    const loadInitialData = async (attempt = 0) => {
      try {
        const [h, smp, scn] = await Promise.all([
          fetchHealth(),
          fetchSamples(),
          fetchScans(),
        ]);
        if (cancelled) return;
        setHealth(h);
        setSamples(smp.samples || []);
        const scanList = scn.scans || [];
        setScans(scanList);
        if (scanList.length > 0) {
          setSelectedScan(scanList[0]);
        }
        setConnecting(false);
        setError("");
      } catch {
        if (cancelled) return;
        if (attempt < 15) {
          setConnecting(true);
          timerId = setTimeout(() => loadInitialData(attempt + 1), 2000);
        } else {
          setConnecting(false);
          setError("Backend API unreachable. Run 'npm start' in d:\\BDA and wait ~10 seconds for Flask to start.");
        }
      }
    };

    loadInitialData(0);
    return () => {
      cancelled = true;
      if (timerId) clearTimeout(timerId);
    };
  }, []);

  const handleAnalyzeFile = async ({ file, sequence, plane, ageGroup }) => {
    setLoading(true);
    setError("");
    setPopupMessage("");
    try {
      const result = await analyzeUploadedMri({ file, sequence, plane, ageGroup });
      setSelectedScan(result);
      setScans((prev) => [result, ...prev.filter((s) => s.scan_id !== result.scan_id)]);
      setActivePage("viewer");
    } catch (err) {
      setPopupMessage(err.message || "This image is not a valid brain MRI scan.");
    } finally {
      setLoading(false);
    }
  };

  const handleAnalyzeSample = async (sampleId) => {
    setLoading(true);
    setError("");
    setPopupMessage("");
    try {
      const result = await analyzeUploadedMri({
        sampleId,
        sequence: "T1-Weighted",
        plane: "Axial",
        ageGroup: "30-50",
      });
      setSelectedScan(result);
      setScans((prev) => [result, ...prev.filter((s) => s.scan_id !== result.scan_id)]);
      setActivePage("viewer");
    } catch (err) {
      setPopupMessage(err.message || "Unable to analyze sample scan.");
    } finally {
      setLoading(false);
    }
  };

  const handleOpenScan = (scan) => {
    setSelectedScan(scan);
    setActivePage("viewer");
  };

  return (
    <div className="app-shell">
      <HeaderBar
        activePage={activePage}
        setActivePage={setActivePage}
        hasScan={Boolean(selectedScan)}
      />

      <main className="main-content">
        {connecting && !error && (
          <div
            style={{
              marginBottom: 16,
              padding: "12px 14px",
              borderRadius: 9,
              background: "rgba(56, 189, 248, 0.12)",
              border: "1px solid rgba(56, 189, 248, 0.35)",
              color: "#bae6fd",
              fontSize: 13,
            }}
          >
            Connecting to AI backend (loading PyTorch models)... this takes a few seconds after startup.
          </div>
        )}

        {error && (
          <div
            style={{
              marginBottom: 16,
              padding: "12px 14px",
              borderRadius: 9,
              background: "rgba(251, 113, 133, 0.14)",
              border: "1px solid rgba(251, 113, 133, 0.4)",
              color: "#fda4af",
              fontSize: 13,
            }}
          >
            {error}
          </div>
        )}

        {activePage === "upload" && (
          <UploadPanel
            samples={samples}
            onAnalyzeFile={handleAnalyzeFile}
            onAnalyzeSample={handleAnalyzeSample}
            loading={loading}
          />
        )}

        {activePage === "viewer" && (
          <MriViewer
            scan={selectedScan}
            onBackToUpload={() => setActivePage("upload")}
            onNextToReport={() => setActivePage("report")}
          />
        )}

        {activePage === "report" && (
          <ReportPanel
            scan={selectedScan}
            onBackToViewer={() => setActivePage("viewer")}
            onStartNewScan={() => setActivePage("upload")}
          />
        )}

        {activePage === "history" && (
          <CohortAnalytics
            scans={scans}
            health={health}
            onOpenScan={handleOpenScan}
          />
        )}
      </main>

      {popupMessage && (
        <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="not-brain-title">
          <div className="modal-card">
            <div style={{ display: "flex", justifyContent: "flex-end" }}>
              <button
                type="button"
                aria-label="Close"
                onClick={() => setPopupMessage("")}
                style={{
                  background: "transparent",
                  border: "none",
                  color: "#94a3b8",
                  cursor: "pointer",
                  padding: 4,
                }}
              >
                <X size={18} />
              </button>
            </div>
            <div className="modal-icon">
              <AlertTriangle size={26} />
            </div>
            <h2 id="not-brain-title" style={{ margin: "0 0 8px", fontSize: 18 }}>
              Not a Brain MRI Scan
            </h2>
            <p style={{ margin: "0 0 20px", fontSize: 13.5, color: "#cbd5e1", lineHeight: 1.55 }}>
              {popupMessage}
            </p>
            <button
              type="button"
              className="btn-primary"
              style={{ width: "100%" }}
              onClick={() => setPopupMessage("")}
            >
              OK, Upload Another Image
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
