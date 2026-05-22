import React, { useRef, useState, useEffect } from 'react';
import './index.css';

function App() {
  const canvasRef = useRef(null);
  const [isDrawing, setIsDrawing] = useState(false);
  const [prediction, setPrediction] = useState(null);
  const [confidence, setConfidence] = useState(0);
  const [probabilities, setProbabilities] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  // Initialize canvas with black background
  useEffect(() => {
    const canvas = canvasRef.current;
    if (canvas) {
      const ctx = canvas.getContext('2d');
      ctx.fillStyle = 'black';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.strokeStyle = 'white';
      ctx.lineWidth = 16;
    }
  }, []);

  const startDrawing = (e) => {
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX || (e.touches && e.touches[0].clientX);
    const y = e.clientY || (e.touches && e.touches[0].clientY);
    
    ctx.beginPath();
    ctx.moveTo(x - rect.left, y - rect.top);
    setIsDrawing(true);
  };

  const draw = (e) => {
    if (!isDrawing) return;
    e.preventDefault(); // prevent scrolling on touch
    
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX || (e.touches && e.touches[0].clientX);
    const y = e.clientY || (e.touches && e.touches[0].clientY);

    ctx.lineTo(x - rect.left, y - rect.top);
    ctx.stroke();
  };

  const stopDrawing = () => {
    if (isDrawing) {
      setIsDrawing(false);
    }
  };

  const clearCanvas = () => {
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = 'black';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    setPrediction(null);
    setConfidence(0);
    setProbabilities([]);
    setError(null);
  };

  const predictImage = async () => {
    setLoading(true);
    setError(null);
    try {
      const canvas = canvasRef.current;
      // Convert canvas to blob
      canvas.toBlob(async (blob) => {
        const formData = new FormData();
        formData.append('file', blob, 'digit.png');

        const response = await fetch('http://localhost:8000/predict', {
          method: 'POST',
          body: formData,
        });

        if (!response.ok) {
          throw new Error('Prediction failed. Is the backend running?');
        }

        const data = await response.json();
        setPrediction(data.prediction);
        setConfidence(data.confidence);
        setProbabilities(data.probabilities);
      }, 'image/png');
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleFileUpload = (e) => {
    const file = e.target.files[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = (event) => {
      const img = new Image();
      img.onload = () => {
        const canvas = canvasRef.current;
        const ctx = canvas.getContext('2d');
        // Clear canvas
        ctx.fillStyle = 'black';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        // Draw uploaded image
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
        // Predict immediately
        predictImage();
      };
      img.src = event.target.result;
    };
    reader.readAsDataURL(file);
  };

  return (
    <div className="app-container">
      <header>
        <h1>Neural Vision</h1>
        <p className="subtitle">Real-time CNN Digit Classification</p>
      </header>

      <div className="main-content">
        <div className="glass-panel">
          <h2 style={{ marginBottom: '1.5rem', color: 'var(--text-muted)' }}>Draw a Digit</h2>
          
          <div className="canvas-container">
            <canvas
              ref={canvasRef}
              width={280}
              height={280}
              onMouseDown={startDrawing}
              onMouseMove={draw}
              onMouseUp={stopDrawing}
              onMouseLeave={stopDrawing}
              onTouchStart={startDrawing}
              onTouchMove={draw}
              onTouchEnd={stopDrawing}
            />
          </div>

          <div className="button-group">
            <button onClick={clearCanvas}>Clear</button>
            <button className="primary" onClick={predictImage} disabled={loading}>
              Predict
            </button>
            <div className="file-upload-wrapper">
              <button>Upload</button>
              <input type="file" accept="image/*" onChange={handleFileUpload} />
            </div>
          </div>
        </div>

        <div className="glass-panel">
          <h2 style={{ marginBottom: '1.5rem', color: 'var(--text-muted)' }}>Prediction</h2>
          
          <div className="prediction-result">
            {loading ? (
              <div>
                <div className="loader"></div>
                <p>Analyzing image...</p>
              </div>
            ) : error ? (
              <p style={{ color: '#ef4444' }}>{error}</p>
            ) : prediction !== null ? (
              <>
                <div className="digit-display">{prediction}</div>
                <p>Confidence</p>
                <div className="confidence-bar">
                  <div 
                    className="confidence-fill" 
                    style={{ width: `${confidence * 100}%` }}
                  ></div>
                </div>
                <p style={{ fontWeight: 600 }}>{(confidence * 100).toFixed(2)}%</p>
                
                <div className="bar-chart" style={{ marginTop: '1.5rem' }}>
                  {probabilities.map((prob, idx) => (
                    <div className="bar-row" key={idx}>
                      <div className="bar-label">{idx}</div>
                      <div className="bar-track">
                        <div 
                          className="bar-value" 
                          style={{ width: `${prob * 100}%`, opacity: prob > 0.1 ? 1 : 0.3 }}
                        ></div>
                      </div>
                    </div>
                  ))}
                </div>
              </>
            ) : (
              <p style={{ color: 'var(--text-muted)' }}>Waiting for input...</p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

export default App;
