import React, { useEffect, useRef, useState } from "react";
import axios from "axios";

const API = "http://localhost:5000/api";
const SESSION_ID = "demo-session-" + Math.random().toString(36).slice(2, 8);

export default function App() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const [running, setRunning] = useState(false);
  const [current, setCurrent] = useState(null);
  const [chatMsg, setChatMsg] = useState("");
  const intervalRef = useRef(null);

  const startCamera = async () => {
    const stream = await navigator.mediaDevices.getUserMedia({ video: true });
    videoRef.current.srcObject = stream;
    setRunning(true);
    intervalRef.current = setInterval(captureFrame, 3000); // sample every 3s
  };

  const stopCamera = () => {
    clearInterval(intervalRef.current);
    videoRef.current.srcObject?.getTracks().forEach((t) => t.stop());
    setRunning(false);
  };

  const captureFrame = async () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas) return;
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);
    const image = canvas.toDataURL("image/jpeg", 0.7);

    const res = await axios.post(`${API}/analyze-frame`, { session_id: SESSION_ID, image });
    if (res.data.status === "analyzed") setCurrent(res.data);
  };

  const sendChat = async (e) => {
    e.preventDefault();
    if (!chatMsg.trim()) return;
    await axios.post(`${API}/analyze-chat`, { session_id: SESSION_ID, message: chatMsg });
    setChatMsg("");
  };

  useEffect(() => () => clearInterval(intervalRef.current), []);

  const emotionColor = { focused: "#10b981", confused: "#f59e0b", bored: "#94a3b8", frustrated: "#ef4444" };

  return (
    <div className="app">
      <header>
        <h1>Emotion-Aware Study Companion</h1>
        <p>Monitors learner engagement during online lessons</p>
      </header>

      <div className="video-panel">
        <video ref={videoRef} autoPlay muted playsInline />
        <canvas ref={canvasRef} style={{ display: "none" }} />
      </div>

      <div className="controls">
        {!running ? <button onClick={startCamera}>Start Session</button> : <button onClick={stopCamera}>Stop Session</button>}
      </div>

      {current && (
        <div className="status-card" style={{ borderColor: emotionColor[current.emotion] }}>
          <strong style={{ color: emotionColor[current.emotion] }}>{current.emotion.toUpperCase()}</strong>
          <span>{(current.confidence * 100).toFixed(0)}% confidence</span>
          {current.suggested_intervention && <p className="intervention">{current.suggested_intervention}</p>}
        </div>
      )}

      <form onSubmit={sendChat} className="chat-form">
        <input value={chatMsg} onChange={(e) => setChatMsg(e.target.value)} placeholder="Ask a question in the class chat..." />
        <button type="submit">Send</button>
      </form>
    </div>
  );
}
