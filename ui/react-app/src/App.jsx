import React, { useState } from "react";
import { createRoot } from "react-dom/client";

const API_BASE = "http://localhost:8000";

export default function App() {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [age, setAge] = useState(58);
  const [sex, setSex] = useState("male");
  const [localization, setLocalization] = useState("back");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [segData, setSegData] = useState(null);
  const [predData, setPredData] = useState(null);
  const [expData, setExpData] = useState(null);

  const handleFileChange = (e) => {
    const selected = e.target.files?.[0];
    if (selected) {
      setFile(selected);
      setPreviewUrl(URL.createObjectURL(selected));
      setError(null);
    }
  };

  const runAnalysis = async () => {
    if (!file) {
      setError("Please select a dermoscopic or clinical lesion image first.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const form1 = new FormData();
      form1.append("image", file);
      const segRes = await fetch(`${API_BASE}/segment`, { method: "POST", body: form1 });
      if (!segRes.ok) throw new Error(`Segmentation failed: ${segRes.statusText}`);
      setSegData(await segRes.json());

      const form2 = new FormData();
      form2.append("image", file);
      form2.append("age", String(age));
      form2.append("sex", sex);
      form2.append("localization", localization);
      const predRes = await fetch(`${API_BASE}/predict`, { method: "POST", body: form2 });
      if (!predRes.ok) throw new Error(`Prediction failed: ${predRes.statusText}`);
      setPredData(await predRes.json());

      const form3 = new FormData();
      form3.append("image", file);
      form3.append("age", String(age));
      form3.append("sex", sex);
      form3.append("localization", localization);
      const expRes = await fetch(`${API_BASE}/explain`, { method: "POST", body: form3 });
      if (!expRes.ok) throw new Error(`Explainability failed: ${expRes.statusText}`);
      setExpData(await expRes.json());
    } catch (err) {
      setError(err.message || "Inference error communicating with FastAPI backend.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ maxWidth: 1280, margin: "0 auto", padding: "24px" }}>
      <header style={{ marginBottom: 18 }}>
        <h1 style={{ margin: 0, fontSize: "1.9rem", color: "#38BDF8" }}>
          🔬 Skin Cancer CDSS — Research Decision Support Prototype
        </h1>
        <div
          style={{
            marginTop: 10,
            padding: "10px 14px",
            background: "#1E293B",
            borderLeft: "5px solid #F59E0B",
            borderRadius: 6,
            fontSize: "0.9rem",
          }}
        >
          <strong>Research Decision Support Prototype — Not for Unsupervised Diagnostic Use.</strong>{" "}
          Outputs are probabilistic research candidates and never replace a dermatologist or biopsy.
        </div>
      </header>

      <div style={{ display: "grid", gridTemplateColumns: "320px 1fr", gap: 24 }}>
        <aside style={{ background: "#1E293B", padding: 18, borderRadius: 10 }}>
          <h3>1. Upload Image & Metadata</h3>
          <input type="file" accept="image/*" onChange={handleFileChange} style={{ marginBottom: 14 }} />
          <div style={{ marginBottom: 10 }}>
            <label>Age (Years): {age}</label>
            <input
              type="range"
              min="1"
              max="100"
              value={age}
              onChange={(e) => setAge(Number(e.target.value))}
              style={{ width: "100%" }}
            />
          </div>
          <div style={{ marginBottom: 10 }}>
            <label>Sex: </label>
            <select value={sex} onChange={(e) => setSex(e.target.value)} style={{ width: "100%", padding: 6 }}>
              <option value="male">male</option>
              <option value="female">female</option>
              <option value="unknown">unknown</option>
            </select>
          </div>
          <div style={{ marginBottom: 16 }}>
            <label>Anatomical Site: </label>
            <select value={localization} onChange={(e) => setLocalization(e.target.value)} style={{ width: "100%", padding: 6 }}>
              {["back", "lower extremity", "trunk", "upper extremity", "abdomen", "face", "chest", "foot", "unknown"].map((loc) => (
                <option key={loc} value={loc}>{loc}</option>
              ))}
            </select>
          </div>
          <button
            onClick={runAnalysis}
            disabled={loading}
            style={{
              width: "100%",
              padding: "10px 14px",
              background: "#2563EB",
              color: "#fff",
              border: "none",
              borderRadius: 6,
              fontWeight: 700,
              cursor: "pointer",
            }}
          >
            {loading ? "Running 6-Stage Pipeline..." : "Run Multimodal Analysis"}
          </button>
          {error && <p style={{ color: "#F87171", marginTop: 12 }}>{error}</p>}
        </aside>

        <main>
          {predData && (
            <div>
              <div
                style={{
                  padding: 16,
                  borderRadius: 8,
                  marginBottom: 16,
                  background: predData.clinical_decision_support.refer_to_specialist ? "#451A03" : "#064E3B",
                  borderLeft: "6px solid #F59E0B",
                }}
              >
                <h3 style={{ margin: "0 0 6px 0" }}>{predData.clinical_decision_support.recommended_action}</h3>
                <div>
                  <strong>TOP-1 Prediction:</strong> {predData.top1.class_name} ({(predData.top1.probability * 100).toFixed(1)}%) |{" "}
                  <strong>Margin_12:</strong> {(predData.uncertainty.margin_12 * 100).toFixed(1)}% |{" "}
                  <strong>Entropy:</strong> {predData.uncertainty.predictive_entropy.toFixed(3)} nats
                </div>
              </div>

              <h3>TOP-3 Differential Candidates</h3>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 12, marginBottom: 20 }}>
                {predData.top3.map((cand) => (
                  <div key={cand.rank} style={{ background: "#1E293B", padding: 14, borderRadius: 8 }}>
                    <div style={{ fontSize: "0.85rem", color: "#94A3B8" }}>Rank #{cand.rank} ({cand.class_code.toUpperCase()})</div>
                    <div style={{ fontWeight: 700, margin: "4px 0" }}>{cand.class_name}</div>
                    <div style={{ fontSize: "1.3rem", color: "#38BDF8", fontWeight: 800 }}>
                      {(cand.probability * 100).toFixed(1)}%
                    </div>
                  </div>
                ))}
              </div>

              <h3>Stage Visualizations (Original → Boundary → Masked ROI → Grad-CAM → Score-CAM)</h3>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(5, 1fr)", gap: 10 }}>
                {previewUrl && (
                  <div>
                    <div style={{ fontSize: "0.85rem", marginBottom: 4 }}>1. Original Image</div>
                    <img src={previewUrl} alt="Original" style={{ width: "100%", borderRadius: 6 }} />
                  </div>
                )}
                {segData && (
                  <>
                    <div>
                      <div style={{ fontSize: "0.85rem", marginBottom: 4 }}>2. Segmentation Boundary</div>
                      <img src={`data:image/jpeg;base64,${segData.overlay_b64}`} alt="Boundary" style={{ width: "100%", borderRadius: 6 }} />
                    </div>
                    <div>
                      <div style={{ fontSize: "0.85rem", marginBottom: 4 }}>3. Masked ROI</div>
                      <img src={`data:image/jpeg;base64,${segData.masked_roi_b64}`} alt="ROI" style={{ width: "100%", borderRadius: 6 }} />
                    </div>
                  </>
                )}
                {expData && (
                  <>
                    <div>
                      <div style={{ fontSize: "0.85rem", marginBottom: 4 }}>4. Grad-CAM Overlay</div>
                      <img src={`data:image/jpeg;base64,${expData.gradcam_overlay_b64}`} alt="GradCAM" style={{ width: "100%", borderRadius: 6 }} />
                    </div>
                    <div>
                      <div style={{ fontSize: "0.85rem", marginBottom: 4 }}>5. Score-CAM Overlay</div>
                      <img src={`data:image/jpeg;base64,${expData.scorecam_overlay_b64}`} alt="ScoreCAM" style={{ width: "100%", borderRadius: 6 }} />
                    </div>
                  </>
                )}
              </div>
            </div>
          )}
        </main>
      </div>
    </div>
  );
}

const rootElem = document.getElementById("root");
if (rootElem) {
  createRoot(rootElem).render(<App />);
}
