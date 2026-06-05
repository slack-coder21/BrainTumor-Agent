const API_BASE = import.meta.env.VITE_API_BASE || "http://127.0.0.1:8000";

async function parseResponse(response) {
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.detail || data.message || "Request failed");
  }
  return data;
}

function withLang(path, lang) {
  const separator = path.includes("?") ? "&" : "?";
  return `${path}${separator}lang=${encodeURIComponent(lang || "en")}`;
}

export async function analyzeImage(file, lang) {
  const formData = new FormData();
  formData.append("file", file);
  const response = await request(`${API_BASE}${withLang("/api/analyze", lang)}`, {
    method: "POST",
    body: formData,
  });
  return parseResponse(response);
}

export async function sendChat(message, lang) {
  const response = await request(`${API_BASE}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, lang }),
  });
  return parseResponse(response);
}

export async function saveCase(lang) {
  const response = await request(`${API_BASE}${withLang("/api/cases/save", lang)}`, { method: "POST" });
  return parseResponse(response);
}

export async function fetchCases() {
  const response = await request(`${API_BASE}/api/cases`);
  return parseResponse(response);
}

export async function fetchModelMetrics(lang) {
  const response = await request(`${API_BASE}${withLang("/api/model/metrics", lang)}`);
  return parseResponse(response);
}

async function request(url, options) {
  try {
    return await fetch(url, options);
  } catch (error) {
    throw new Error(
      `Cannot connect to FastAPI backend at ${API_BASE}. Start it with: uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload`
    );
  }
}
