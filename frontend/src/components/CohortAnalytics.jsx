import React, { useEffect, useState } from "react";
import { BarChart3, Clock, RefreshCw, Server } from "lucide-react";
import { fetchCohortAnalytics } from "../api/client";

export default function CohortAnalytics({ scans, health, onOpenScan }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);

  const loadAnalytics = async () => {
    setLoading(true);
    try {
      const res = await fetchCohortAnalytics();
      setData(res);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadAnalytics();
  }, []);

  const services = health?.services || {};
  const servicePills = [
    { key: "flask_api", label: "Flask API" },
    { key: "brain_detector", label: "Brain Gate" },
    { key: "pytorch_unet", label: "PyTorch U-Net" },
    { key: "tumor_classifier", label: "ResNet-50" },
    { key: "mongodb", label: "MongoDB" },
    { key: "spark", label: "Apache Spark" },
    { key: "kafka", label: "Apache Kafka" },
    { key: "hdfs", label: "Hadoop HDFS" },
  ];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">
            <Clock size={18} color="#818cf8" />
            Recent Scans ({scans.length})
          </h2>
        </div>
        {scans.length === 0 ? (
          <div style={{ fontSize: 13, color: "#94a3b8" }}>
            No scans analyzed yet. Upload a scan on Page 1 to see history here.
          </div>
        ) : (
          <div style={{ overflowX: "auto" }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>File</th>
                  <th>Sequence</th>
                  <th>CSF %</th>
                  <th>Pattern</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {scans.slice(0, 10).map((scan) => {
                  const flagged = (scan.abnormality_summary?.flagged_roi_count || 0) > 0;
                  const tc = scan.tumor_classification;
                  return (
                    <tr
                      key={scan.scan_id}
                      className="clickable-row"
                      onClick={() => onOpenScan(scan)}
                    >
                      <td>
                        <strong>{scan.metadata?.filename || scan.scan_id}</strong>
                      </td>
                      <td>{scan.metadata?.sequence}</td>
                      <td>{scan.segmentation_metrics?.csf_ventricles_pct}%</td>
                      <td>{tc?.available ? tc.predicted_class : "—"}</td>
                      <td>
                        <span className={`badge ${flagged ? "alert" : "normal"}`}>
                          {flagged ? `${scan.abnormality_summary.flagged_roi_count} Flagged` : "Normal"}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">
            <BarChart3 size={18} color="#38bdf8" />
            Cohort Analytics (Apache Spark)
          </h2>
          <button type="button" className="btn-secondary" onClick={loadAnalytics} disabled={loading}>
            <RefreshCw size={13} />
            {loading ? "Refreshing..." : "Refresh"}
          </button>
        </div>

        <div className="analytics-grid">
          <div className="kpi-card">
            <div className="kpi-label">Total Scans</div>
            <div className="kpi-value">{data?.total_scans_processed ?? 0}</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Scans With Flagged ROIs</div>
            <div className="kpi-value" style={{ color: "#fda4af" }}>
              {data?.flagged_scans_total ?? 0}
            </div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Analytics Engine</div>
            <div style={{ fontSize: 15, fontWeight: 700, marginTop: 8, color: "#38bdf8" }}>
              {data?.engine || "Loading..."}
            </div>
          </div>
        </div>

        {data?.by_age_group?.length > 0 && (
          <table className="data-table">
            <thead>
              <tr>
                <th>Age Group</th>
                <th>Scans</th>
                <th>Avg CSF %</th>
                <th>Avg Parenchyma %</th>
                <th>Flagged</th>
              </tr>
            </thead>
            <tbody>
              {data.by_age_group.map((row) => (
                <tr key={row.age_group}>
                  <td>
                    <strong>{row.age_group}</strong>
                  </td>
                  <td>{row.scan_count}</td>
                  <td>{row.avg_csf_ventricles_pct}%</td>
                  <td>{row.avg_parenchyma_pct}%</td>
                  <td>{row.flagged_scan_count}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>

      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">
            <Server size={17} color="#34d399" />
            Connected Services
          </h2>
        </div>
        <div className="service-pills-wrap">
          {servicePills.map((svc) => {
            const info = services[svc.key];
            const isLive = Boolean(info?.connected);
            return (
              <span key={svc.key} className="service-pill">
                <span className={`dot ${isLive ? "live" : "fallback"}`} />
                <strong>{svc.label}:</strong>
                <span>{info?.mode || "Checking..."}</span>
              </span>
            );
          })}
        </div>
      </section>
    </div>
  );
}
