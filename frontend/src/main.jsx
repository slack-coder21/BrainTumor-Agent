import React, { useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  Database,
  FileText,
  MessageSquare,
  Save,
  Search,
  Upload,
} from "lucide-react";
import {
  analyzeImage,
  fetchCases,
  fetchModelMetrics,
  saveCase,
  sendChat,
} from "./api";
import "./styles.css";

const COPY = {
  en: {
    subtitle: "YOLOv8 vision tool + FastAPI + React multi-tool assistant",
    status: "Agent Web v2",
    imaging: "Imaging",
    upload: "Upload",
    original: "Original",
    detection: "Detection",
    noImage: "No image",
    noResult: "No result",
    chooseImage: "Choose an MRI image first.",
    analyzing: "Analyzing...",
    runAnalysis: "Run Agent Analysis",
    structuredResult: "Structured Result",
    save: "Save",
    targets: "Targets",
    type: "Type",
    confidence: "Confidence",
    box: "Box",
    maskArea: "Mask area",
    maskRatio: "Mask ratio",
    recentCases: "Recent Cases",
    id: "ID",
    conf: "Conf.",
    time: "Time",
    noSavedCases: "No saved cases",
    agent: "Agent",
    metrics: "Metrics",
    report: "Report",
    modelMetrics: "Model metrics",
    user: "User",
    placeholder: "Ask for report, recent cases, model metrics...",
    send: "Send",
  },
  zh: {
    subtitle: "YOLOv8 视觉工具 + FastAPI + React 多工具智能体",
    status: "智能体 Web v2",
    imaging: "影像分析",
    upload: "上传",
    original: "原始图像",
    detection: "检测结果",
    noImage: "未选择图像",
    noResult: "暂无结果",
    chooseImage: "请先选择一张 MRI 图像。",
    analyzing: "分析中...",
    runAnalysis: "运行智能体分析",
    structuredResult: "结构化结果",
    save: "保存",
    targets: "目标数量",
    type: "类别",
    confidence: "置信度",
    box: "坐标框",
    maskArea: "分割面积",
    maskRatio: "分割占比",
    recentCases: "最近病例",
    id: "编号",
    conf: "置信度",
    time: "时间",
    noSavedCases: "暂无保存病例",
    agent: "智能体",
    metrics: "指标",
    report: "报告",
    modelMetrics: "模型指标",
    user: "用户",
    placeholder: "询问报告、最近病例或模型指标...",
    send: "发送",
  },
};

function formatPercent(value) {
  return typeof value === "number" ? `${(value * 100).toFixed(2)}%` : "-";
}

function App() {
  const [lang, setLang] = useState("en");
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [result, setResult] = useState(null);
  const [cases, setCases] = useState([]);
  const [message, setMessage] = useState("");
  const [chatLog, setChatLog] = useState([]);
  const [metricsText, setMetricsText] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const t = COPY[lang];

  const firstDetection = useMemo(() => {
    return result?.metrics?.detections?.[0] || null;
  }, [result]);

  useEffect(() => {
    document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
  }, [lang]);

  useEffect(() => {
    refreshCases();
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  function handleFileChange(event) {
    const selected = event.target.files?.[0];
    setFile(selected || null);
    setResult(null);
    setError("");
    setPreviewUrl(selected ? URL.createObjectURL(selected) : "");
  }

  async function handleAnalyze() {
    if (!file) {
      setError(t.chooseImage);
      return;
    }
    setLoading(true);
    setError("");
    try {
      const data = await analyzeImage(file, lang);
      setResult(data);
      setChatLog((prev) => [...prev, { role: "agent", text: data.message }]);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function handleSend() {
    const text = message.trim();
    if (!text) return;
    setMessage("");
    setChatLog((prev) => [...prev, { role: "user", text }]);
    try {
      const data = await sendChat(text, lang);
      setChatLog((prev) => [...prev, { role: "agent", text: data.message }]);
    } catch (err) {
      setError(err.message);
    }
  }

  async function handleSaveCase() {
    try {
      const data = await saveCase(lang);
      setChatLog((prev) => [...prev, { role: "agent", text: data.message }]);
      await refreshCases();
    } catch (err) {
      setError(err.message);
    }
  }

  async function refreshCases() {
    try {
      const data = await fetchCases();
      setCases(data.cases || []);
    } catch {
      setCases([]);
    }
  }

  async function handleMetrics() {
    try {
      const data = await fetchModelMetrics(lang);
      setMetricsText(data.message);
    } catch (err) {
      setError(err.message);
    }
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div>
          <h1>BrainTumor-Agent</h1>
          <p>{t.subtitle}</p>
        </div>
        <div className="topbar-actions">
          <div className="language-toggle" aria-label="Language switch">
            <button className={lang === "en" ? "active" : ""} onClick={() => setLang("en")}>
              EN
            </button>
            <button className={lang === "zh" ? "active" : ""} onClick={() => setLang("zh")}>
              中文
            </button>
          </div>
          <div className="status-pill">
            <Activity size={16} />
            {t.status}
          </div>
        </div>
      </header>

      {error && <div className="error-banner">{error}</div>}

      <main className="workspace">
        <section className="panel image-panel">
          <div className="panel-header">
            <h2>{t.imaging}</h2>
            <label className="icon-button">
              <Upload size={17} />
              <span>{t.upload}</span>
              <input type="file" accept="image/*" onChange={handleFileChange} />
            </label>
          </div>

          <div className="image-grid">
            <div className="image-box">
              <span>{t.original}</span>
              {previewUrl ? <img src={previewUrl} alt={t.original} /> : <div className="empty">{t.noImage}</div>}
            </div>
            <div className="image-box">
              <span>{t.detection}</span>
              {result?.image_base64 ? (
                <img src={`data:image/png;base64,${result.image_base64}`} alt={t.detection} />
              ) : (
                <div className="empty">{t.noResult}</div>
              )}
            </div>
          </div>

          <button className="primary-button" onClick={handleAnalyze} disabled={loading}>
            <Search size={18} />
            {loading ? t.analyzing : t.runAnalysis}
          </button>
        </section>

        <section className="panel metrics-panel">
          <div className="panel-header">
            <h2>{t.structuredResult}</h2>
            <button className="icon-button plain" onClick={handleSaveCase}>
              <Save size={17} />
              <span>{t.save}</span>
            </button>
          </div>

          <dl className="metric-list">
            <div><dt>{t.targets}</dt><dd>{result?.metrics?.count ?? "-"}</dd></div>
            <div><dt>{t.type}</dt><dd>{firstDetection?.label || "-"}</dd></div>
            <div><dt>{t.confidence}</dt><dd>{formatPercent(firstDetection?.confidence)}</dd></div>
            <div><dt>{t.box}</dt><dd>{firstDetection?.box ? firstDetection.box.join(", ") : "-"}</dd></div>
            <div><dt>{t.maskArea}</dt><dd>{firstDetection?.mask_area ?? "-"}</dd></div>
            <div><dt>{t.maskRatio}</dt><dd>{formatPercent(firstDetection?.mask_ratio)}</dd></div>
          </dl>

          <div className="subheader">
            <Database size={17} />
            <span>{t.recentCases}</span>
          </div>
          <div className="case-table-wrap">
            <table>
              <thead>
                <tr>
                  <th>{t.id}</th>
                  <th>{t.type}</th>
                  <th>{t.conf}</th>
                  <th>{t.time}</th>
                </tr>
              </thead>
              <tbody>
                {cases.map((item) => (
                  <tr key={item.id}>
                    <td>{item.id}</td>
                    <td>{item.tumor_type || "-"}</td>
                    <td>{formatPercent(item.confidence)}</td>
                    <td>{item.created_at}</td>
                  </tr>
                ))}
                {!cases.length && (
                  <tr>
                    <td colSpan="4">{t.noSavedCases}</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </section>

        <section className="panel chat-panel">
          <div className="panel-header">
            <h2>{t.agent}</h2>
            <button className="icon-button plain" onClick={handleMetrics}>
              <FileText size={17} />
              <span>{t.metrics}</span>
            </button>
          </div>

          <div className="chat-log">
            {result?.report && (
              <div className="message agent">
                <strong>{t.report}</strong>
                <pre>{result.report}</pre>
              </div>
            )}
            {metricsText && (
              <div className="message agent">
                <strong>{t.modelMetrics}</strong>
                <pre>{metricsText}</pre>
              </div>
            )}
            {chatLog.map((entry, index) => (
              <div className={`message ${entry.role}`} key={`${entry.role}-${index}`}>
                <strong>{entry.role === "user" ? t.user : t.agent}</strong>
                <pre>{entry.text}</pre>
              </div>
            ))}
          </div>

          <div className="chat-input">
            <MessageSquare size={18} />
            <input
              value={message}
              onChange={(event) => setMessage(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter") handleSend();
              }}
              placeholder={t.placeholder}
            />
            <button onClick={handleSend}>{t.send}</button>
          </div>
        </section>
      </main>
    </div>
  );
}

createRoot(document.getElementById("root")).render(<App />);
