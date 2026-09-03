"""
Emotion-Aware Study Companion

Monitors learner engagement during online classes via webcam-based facial
expression analysis, combines it with NLP sentiment analysis of chat
questions, and logs timestamped engagement data for instructor-facing
analytics -- flagging moments where the class collectively lost engagement.
"""
import os
from datetime import datetime
import torch
from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy

from utils.face_detect import decode_base64_image, detect_and_crop_face
from utils.nlp_signals import detect_confusion_signal
from model.cnn_model import EmotionCNN, EMOTION_CLASSES

app = Flask(__name__)
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///engagement.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
db = SQLAlchemy(app)
CORS(app)

MODEL_PATH = os.path.join("model", "emotion_model.pt")
_model = None
_classes = None


def get_model():
    global _model, _classes
    if _model is None:
        if os.path.exists(MODEL_PATH):
            checkpoint = torch.load(MODEL_PATH, map_location="cpu")
            _classes = checkpoint["classes"]
            _model = EmotionCNN(num_classes=len(_classes))
            _model.load_state_dict(checkpoint["model_state"])
            _model.eval()
        else:
            # Falls back to an untrained model so the API still runs end-to-end
            # for demo purposes before a dataset has been collected
            _classes = EMOTION_CLASSES
            _model = EmotionCNN(num_classes=len(_classes))
            _model.eval()
    return _model, _classes


class EngagementLog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(db.String(64))
    emotion = db.Column(db.String(20))
    confidence = db.Column(db.Float)
    source = db.Column(db.String(10))  # "visual" or "chat"
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            "id": self.id, "session_id": self.session_id, "emotion": self.emotion,
            "confidence": self.confidence, "source": self.source,
            "created_at": self.created_at.isoformat(),
        }


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/api/analyze-frame", methods=["POST"])
def analyze_frame():
    data = request.get_json()
    session_id = data.get("session_id", "default")
    image_data_url = data.get("image")

    frame = decode_base64_image(image_data_url)
    face_tensor = detect_and_crop_face(frame)
    if face_tensor is None:
        return jsonify({"status": "no_face_detected"})

    model, classes = get_model()
    with torch.no_grad():
        logits = model(face_tensor)
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(torch.argmax(probs))
        confidence = float(probs[pred_idx])

    emotion = classes[pred_idx]
    log = EngagementLog(session_id=session_id, emotion=emotion, confidence=confidence, source="visual")
    db.session.add(log)
    db.session.commit()

    intervention = None
    if emotion in ("confused", "bored", "frustrated") and confidence > 0.6:
        intervention = {
            "confused": "Consider offering a simplified explanation or an example.",
            "bored": "Consider a short interactive break or a change of pace.",
            "frustrated": "Consider checking in directly or offering a hint.",
        }[emotion]

    return jsonify({"status": "analyzed", "emotion": emotion, "confidence": round(confidence, 3), "suggested_intervention": intervention})


@app.route("/api/analyze-chat", methods=["POST"])
def analyze_chat():
    data = request.get_json()
    session_id = data.get("session_id", "default")
    message = data.get("message", "")

    signal = detect_confusion_signal(message)
    if signal["is_confused"]:
        log = EngagementLog(session_id=session_id, emotion="confused", confidence=1.0, source="chat")
        db.session.add(log)
        db.session.commit()

    return jsonify(signal)


@app.route("/api/session-summary/<session_id>", methods=["GET"])
def session_summary(session_id):
    logs = EngagementLog.query.filter_by(session_id=session_id).order_by(EngagementLog.created_at).all()
    timeline = [l.to_dict() for l in logs]

    dip_points = [
        l["created_at"] for l in timeline
        if l["emotion"] in ("confused", "bored", "frustrated")
    ]

    return jsonify({"timeline": timeline, "engagement_dip_timestamps": dip_points, "total_events": len(timeline)})


if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=True, port=5000)
