import { useEffect, useState } from "react";
import axios from "axios";
import "./App.css";

function App() {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const isImage = file?.type.startsWith("image/");

  useEffect(() => {
    if (!file) {
      setPreviewUrl(null);
      return;
    }

    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const handleUpload = async () => {
    if (!file) {
      setError("Please choose a file first.");
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const formData = new FormData();
      formData.append("file", file);

      const res = await axios.post("http://127.0.0.1:5000/detect", formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });

      setResult(res.data);
    } catch (err) {
      const serverError = err.response?.data;
      const message = serverError?.details
        ? `${serverError.error}: ${serverError.details}`
        : serverError?.error || err.message ||
          "Unable to process the file. Please try again.";
      setError(message);
      console.error("Upload error:", serverError || err.message, err);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app-shell">
      <div className="hero-card">
        <div className="hero-header">
          <div>
            <p className="eyebrow">AI-powered Media Analysis</p>
            <h1>Deepfake Detection</h1>
            <p className="subtitle">
              Upload an image or video clip and get an instant fake-content prediction.
            </p>
          </div>
          <div className="hero-badge">Realtime</div>
        </div>

        <div className="upload-panel">
          <label className="file-picker" htmlFor="media-upload">
            <span>{file ? file.name : "Choose an image or video file"}</span>
            <input
              id="media-upload"
              type="file"
              accept="image/*,video/*"
              onChange={(e) => {
                setFile(e.target.files[0]);
                setResult(null);
                setError(null);
              }}
            />
          </label>

          <button
            className="primary-button"
            onClick={handleUpload}
            disabled={!file || loading}
          >
            {loading ? "Detecting..." : "Run Detection"}
          </button>
        </div>

        {previewUrl && isImage && (
          <div className="preview-card">
            <span className="preview-label">Preview</span>
            <img src={previewUrl} alt="Selected preview" />
          </div>
        )}

        {error && <div className="toast error">{error}</div>}

        {result && (
          <section className="result-card">
            <div className="result-header">
              <div>
                <p className="result-label">Prediction</p>
                <h2>{result.prediction}</h2>
              </div>
              <span
                className={`result-pill ${
                  result.prediction === "REAL" ? "real" : "fake"
                }`}
              >
                {result.prediction}
              </span>
            </div>

            <div className="stats-grid">
              <div className="stat-item">
                <p className="stat-title">Final Score</p>
                <strong>{(result.final_score ?? 0).toFixed(3)}</strong>
              </div>
              <div className="stat-item">
                <p className="stat-title">Visual Score</p>
                <strong>{(result.visual_score ?? 0).toFixed(3)}</strong>
              </div>
            </div>
          </section>
        )}
      </div>
    </div>
  );
}

export default App;
