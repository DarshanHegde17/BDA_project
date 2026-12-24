const API_BASE = "";

async function handleJson(res) {
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.error || `Request failed (${res.status})`);
  }
  return data;
}

export async function fetchHealth() {
  const res = await fetch(`${API_BASE}/api/health`);
  return handleJson(res);
}

export async function fetchSamples() {
  const res = await fetch(`${API_BASE}/api/samples`);
  return handleJson(res);
}

export async function fetchScans() {
  const res = await fetch(`${API_BASE}/api/scans`);
  return handleJson(res);
}

export async function analyzeUploadedMri({ file, sampleId, sequence, plane, ageGroup }) {
  const formData = new FormData();
  if (file) {
    formData.append("file", file);
  }
  if (sampleId) {
    formData.append("sample_id", sampleId);
  }
  formData.append("sequence", sequence);
  formData.append("plane", plane);
  formData.append("age_group", ageGroup);

  const res = await fetch(`${API_BASE}/api/scans/analyze`, {
    method: "POST",
    body: formData,
  });
  return handleJson(res);
}

export async function fetchEvents(scanId = null) {
  const q = scanId ? `?scan_id=${encodeURIComponent(scanId)}` : "";
  const res = await fetch(`${API_BASE}/api/events${q}`);
  return handleJson(res);
}

export async function fetchCohortAnalytics() {
  const res = await fetch(`${API_BASE}/api/analytics/cohort`);
  return handleJson(res);
}
