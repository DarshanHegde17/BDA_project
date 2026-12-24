import React, { useRef, useState } from "react";
import { ArrowRight, FileImage, Sparkles, Upload } from "lucide-react";

export default function UploadPanel({
  samples,
  onAnalyzeFile,
  onAnalyzeSample,
  loading,
}) {
  const fileInputRef = useRef(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [sequence, setSequence] = useState("Contrast-Enhanced T1");
  const [plane, setPlane] = useState("Axial");
  const [ageGroup, setAgeGroup] = useState("30-50");

  const handleDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) setSelectedFile(file);
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!selectedFile || loading) return;
    onAnalyzeFile({ file: selectedFile, sequence, plane, ageGroup });
  };

  return (
    <div className="upload-layout">
      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">
            <Upload size={18} color="#38bdf8" />
            Upload Brain MRI Scan
          </h2>
        </div>
        <p className="page-subtitle">
          Select a 2D brain MRI image (PNG, JPG, BMP, or TIFF). Once you click analyze, you will
          automatically move to the AI visualization page.
        </p>

        <form onSubmit={handleSubmit}>
          <div
            className={`upload-dropzone ${dragging ? "dragging" : ""}`}
            onClick={() => fileInputRef.current?.click()}
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={handleDrop}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".png,.jpg,.jpeg,.bmp,.tif,.tiff"
              style={{ display: "none" }}
              onChange={(e) => setSelectedFile(e.target.files?.[0] || null)}
            />
            <FileImage size={34} color="#38bdf8" style={{ marginBottom: 8 }} />
            <div style={{ fontSize: 14.5, fontWeight: 600 }}>
              {selectedFile ? selectedFile.name : "Click to browse or drop a brain MRI image here"}
            </div>
            <div style={{ fontSize: 12, color: "#94a3b8", marginTop: 6 }}>
              Patient-independent research analysis
            </div>
          </div>

          <div className="form-grid">
            <div className="form-field">
              <label>MRI Sequence</label>
              <select value={sequence} onChange={(e) => setSequence(e.target.value)}>
                <option value="Contrast-Enhanced T1">Contrast-Enhanced T1</option>
                <option value="T1-Weighted">T1-Weighted</option>
                <option value="T2-Weighted">T2-Weighted</option>
                <option value="FLAIR">FLAIR</option>
              </select>
            </div>
            <div className="form-field">
              <label>Plane</label>
              <select value={plane} onChange={(e) => setPlane(e.target.value)}>
                <option value="Axial">Axial</option>
                <option value="Coronal">Coronal</option>
                <option value="Sagittal">Sagittal</option>
              </select>
            </div>
            <div className="form-field">
              <label>Age Group</label>
              <select value={ageGroup} onChange={(e) => setAgeGroup(e.target.value)}>
                <option value="<30">&lt;30</option>
                <option value="30-50">30-50</option>
                <option value="51-70">51-70</option>
                <option value="70+">70+</option>
                <option value="Unspecified">Unspecified</option>
              </select>
            </div>
          </div>

          <button
            type="submit"
            className="btn-primary"
            style={{ width: "100%", marginTop: 18 }}
            disabled={!selectedFile || loading}
          >
            {loading ? "Analyzing MRI Scan..." : "Analyze MRI & View Results"}
            <ArrowRight size={16} />
          </button>
        </form>
      </section>

      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">
            <Sparkles size={18} color="#34d399" />
            Or Try a Demo MRI Scan
          </h2>
        </div>
        <p className="page-subtitle">
          Click any sample below to run an instant demonstration without uploading a file.
        </p>

        <div className="sample-list">
          {samples.map((sample) => (
            <button
              key={sample.sample_id}
              type="button"
              className="sample-card"
              disabled={loading}
              onClick={() => onAnalyzeSample(sample.sample_id)}
            >
              <img src={sample.preview_url} alt={sample.title} className="sample-thumb" />
              <div style={{ minWidth: 0, flex: 1 }}>
                <div style={{ fontSize: 13.5, fontWeight: 600 }}>{sample.title}</div>
                <div style={{ fontSize: 12, color: "#94a3b8", marginTop: 3 }}>
                  {sample.sequence} • Age {sample.age_group}
                </div>
              </div>
              <ArrowRight size={16} color="#94a3b8" />
            </button>
          ))}
        </div>
      </section>
    </div>
  );
}
