import React, { useRef, useState, useEffect } from "react";
import "./App.css";

function App() {
  const canvasRef = useRef(null);
  const [digit, setDigit] = useState(null);
  const [confidence, setConfidence] = useState(null);
  const [probabilities, setProbabilities] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [preprocessedImg, setPreprocessedImg] = useState(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "black";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }, []);

  const startDrawing = (e) => {
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");
    ctx.beginPath();
    ctx.moveTo(e.nativeEvent.offsetX, e.nativeEvent.offsetY);
    canvas.isDrawing = true;
  };

  const draw = (e) => {
    if (!canvasRef.current.isDrawing) return;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");

    ctx.lineWidth = 20;
    ctx.lineCap = "round";
    ctx.strokeStyle = "white";

    ctx.lineTo(e.nativeEvent.offsetX, e.nativeEvent.offsetY);
    ctx.stroke();
  };

  const stopDrawing = () => {
    canvasRef.current.isDrawing = false;
  };

  const clearCanvas = () => {
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "black";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    setDigit(null);
    setConfidence(null);
    setProbabilities(null);
    setError(null);
    setLoading(false);
    setPreprocessedImg(null);
  };

  const predictDigit = async () => {
    try {
      setLoading(true);
      setError(null);
      
      const canvas = canvasRef.current;

      const blob = await new Promise((resolve) =>
        canvas.toBlob(resolve, "image/png")
      );

      const formData = new FormData();
      formData.append("image", blob);

      const response = await fetch("http://localhost:5000/predict", {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        throw new Error(`Server error: ${response.status}`);
      }

      const data = await response.json();
      
      if (data.error) {
        throw new Error(data.error);
      }
      
      setDigit(data.digit);
      setConfidence(data.confidence);
      setProbabilities(data.probabilities);
      setPreprocessedImg(data.preprocessed);
    } catch (err) {
      setError(err.message || "Failed to predict. Make sure the backend is running.");
      console.error("Prediction error:", err);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="container">
      <h1>🎯 MNIST Digit Classifier</h1>
      <p className="tips">💡 Draw a digit clearly in the center of the canvas</p>

      <canvas
        ref={canvasRef}
        width={280}
        height={280}
        onMouseDown={startDrawing}
        onMouseMove={draw}
        onMouseUp={stopDrawing}
        onMouseLeave={stopDrawing}
      />

      <div className="buttons">
        <button onClick={predictDigit} disabled={loading} className="btn-primary">
          {loading ? "🔄 Predicting..." : "🎯 Predict"}
        </button>
        <button onClick={clearCanvas} disabled={loading} className="btn-secondary">
          🗑️ Clear
        </button>
      </div>

      {error && (
        <div className="error">
          <p>❌ {error}</p>
        </div>
      )}

      {digit !== null && !error && (
        <div className="result">
          <h2>Predicted Digit: <span className="result-digit">{digit}</span></h2>
          <p className={confidence >= 90 ? "high-confidence" : confidence >= 70 ? "medium-confidence" : "low-confidence"}>
            Confidence: {confidence}%
            {confidence < 70 && " ⚠️ Low confidence - try redrawing"}
          </p>
          
          {preprocessedImg && (
            <div className="preprocessed">
              <h4>What the model sees (28×28):</h4>
              <img 
                src={`data:image/png;base64,${preprocessedImg}`} 
                alt="Preprocessed" 
                className="preprocessed-img"
              />
            </div>
          )}
          
          {probabilities && (
            <div className="probabilities">
              <h3>All Probabilities:</h3>
              <div className="prob-grid">
                {probabilities.map((prob, idx) => (
                  <div key={idx} className={`prob-item ${idx === digit ? 'predicted' : ''}`}>
                    <span className="digit-label">{idx}:</span>
                    <span className="prob-value">{prob}%</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default App;
