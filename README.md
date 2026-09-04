# Emotion-Aware Study Companion

An AI companion that monitors learner engagement during online classes via
webcam-based facial expression analysis, combined with NLP sentiment analysis
of chat questions, to help instructors spot disengagement and confusion as
it happens rather than after a student has already dropped off.

Tech Stack: Python, OpenCV, PyTorch, NLP (TextBlob), Flask, React.js

## Features
- A CNN (trained in PyTorch) classifies real-time facial expressions into
 four engagement-relevant states: focused, confused, bored, frustrated
- OpenCV Haar cascade face detection crops and preprocesses the largest
 detected face before classification, matching FER-style 48x48 grayscale input
- Visual signals are combined with NLP sentiment analysis of learner chat
 questions -- a question phrased with confusion markers ("I don't understand",
 "can you explain") is treated as a confusion signal even if the learner's
 face looks neutral
- Suggested interventions (simplify explanation, take a short break, check in
 directly) are generated automatically when a negative state is detected with high confidence
- Session summaries log timestamped engagement events, so instructors can see
 exactly when the class collectively lost engagement during a recorded lecture

## How It Works
1. The browser samples a webcam frame every few seconds and sends it to the backend
2. `utils/face_detect.py` detects and crops the largest face, converting it to
 the grayscale 48x48 format the CNN expects
3. `model/cnn_model.py` defines a 3-block convolutional network; `model/train.py`
 trains it on a labeled face-crop dataset with flip and rotation augmentation
4. Separately, `utils/nlp_signals.py` scans chat messages for confusion
 markers and sentiment polarity
5. Both signal sources write to a shared engagement log, queryable per session for instructor-facing analytics

## Screenshots

Add your own screenshots here once you run the app locally - for example,
the main dashboard view and one key interaction (e.g. a completed action or
a filled-in result). Save images under an `images/` folder and reference them
like: `![Dashboard](images/dashboard.png)`

## Getting Started

### Backend
```
cd backend
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
# optional: collect a labeled face dataset and run model/train.py
# the API runs with an untrained model out of the box for demo purposes
python app.py
```
Server runs on http://localhost:5000

### Frontend
```
cd frontend
npm install
npm run dev
```
App runs on http://localhost:5173 (browser will ask for camera permission)

## API
| Method | Endpoint | Description |
|--------|-------------------------------------|----------------------------------------------------------|
| POST | /api/analyze-frame | Send one webcam frame -- returns detected emotion + suggested intervention |
| POST | /api/analyze-chat | Send a chat message -- returns confusion signal detection |
| GET | /api/session-summary/<session_id> | Full engagement timeline + dip timestamps for a session |

## Roadmap
- Aggregate class-wide dashboards (not just per-learner) for live lectures
- Export session summaries as instructor-facing PDF reports
- Fine-tune the CNN on a public FER2013-style dataset before self-collected data is available

---
Built by Anusha V - https://www.linkedin.com/in/anushav20
