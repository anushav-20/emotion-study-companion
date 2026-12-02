# Emotion-Aware Study Companion — Engagement Monitoring for Online Classes

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white) ![Flask](https://img.shields.io/badge/Flask-000000?logo=flask&logoColor=white) ![React](https://img.shields.io/badge/React-61DAFB?logo=react&logoColor=white)

An AI companion that estimates learner engagement during online classes by combining webcam facial-expression analysis with NLP sentiment analysis of chat questions, so instructors can spot confusion or disengagement as it happens.

> **Stack:** Python · PyTorch · OpenCV (Haar cascades) · TextBlob · Flask · React · Vite

---

## Contents

- [Why I built this](#why-i-built-this)
- [Screenshots](#screenshots)
- [Features](#features)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [API](#api)
- [Scripts](#scripts)
- [Project structure](#project-structure)
- [Architecture](#architecture)
- [Testing](#testing)
- [Security](#security)
- [Deployment](#deployment)
- [Configuration](#configuration)
- [Extending the project](#extending-the-project)
- [Future improvements](#future-improvements)
- [Further documentation](#further-documentation)

---

## Why I built this

The problem this project addresses, and the approach it takes:

- **Two signals:** a face classifier and a text-confusion detector, so a neutral face with a confused question still counts as confusion.
- **Actionable:** negative states with high confidence produce a suggested intervention (simplify, take a break, check in).
- **Reviewable:** every event is logged with a timestamp so a session can be reviewed afterwards.

## Screenshots

No screenshots have been added yet. The app needs camera permission; see [Quick start](#quick-start).

## Features

| Area | What it does |
| --- | --- |
| **Face classifier** | A 3-block CNN (PyTorch) classifies expressions into four states: focused, confused, bored, frustrated |
| **Face detection** | OpenCV Haar cascade finds the largest face, crops it and converts it to 48x48 grayscale (FER-style input) |
| **Chat signals** | TextBlob sentiment plus confusion markers ("I don't understand", "can you explain") in learner questions |
| **Interventions** | Suggested actions when a negative state is detected with high confidence |
| **Session log** | Timestamped engagement events per session, with dip timestamps in the summary |

## How it works

Two signal sources write to one engagement log that the summary endpoint reads.

```mermaid
flowchart LR
    CAM([Webcam frame every few seconds]) --> FD[face_detect.py<br/>crop 48x48 grayscale]
    FD --> CNN[cnn_model.py<br/>focused / confused / bored / frustrated]
    CHAT([Chat message]) --> NLP[nlp_signals.py<br/>sentiment + confusion markers]
    CNN --> LOG[(Session engagement log)]
    NLP --> LOG
    LOG --> SUM([Session summary + interventions])
```

1. The browser samples a webcam frame every few seconds and sends it to the backend.
2. `utils/face_detect.py` detects and crops the largest face and converts it to the grayscale 48x48 format the CNN expects.
3. `model/cnn_model.py` defines the CNN; `model/train.py` trains it on a labelled face-crop dataset with flip and rotation augmentation.
4. Separately, `utils/nlp_signals.py` scans chat messages for confusion markers and sentiment polarity.
5. Both sources write to a shared engagement log that is queryable per session.

## Quick start

Requires **Python 3** and **Node.js**.

### Backend

```bash
cd backend
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
# optional: collect a labelled face dataset and run model/train.py
# without a trained model the API still runs, but predictions are not meaningful
python app.py
```

Server runs on `http://localhost:5000`.

### Frontend

```bash
cd frontend
npm install
npm run dev
```

App runs on `http://localhost:5173`.

(The browser asks for camera permission.)

## API

Base URL `http://localhost:5000`.

| Method | Endpoint | Description |
| --- | --- | --- |
| POST | `/api/analyze-frame` | Send one webcam frame. Returns the detected emotion and a suggested intervention |
| POST | `/api/analyze-chat` | Send a chat message. Returns the confusion-signal detection |
| GET | `/api/session-summary/<session_id>` | Engagement timeline and dip timestamps for a session |
| GET | `/api/health` | Health check |

## Scripts

| Command | Description |
| --- | --- |
| `python app.py` (in `backend/`) | Start the Flask API on port 5000 |
| `npm run dev` (in `frontend/`) | Start the Vite dev server with hot reload on port 5173 |
| `npm run build` (in `frontend/`) | Production build of the frontend into `frontend/dist/` |
| `npm run preview` (in `frontend/`) | Serve the production build locally |
| `python model/train.py` (in `backend/`) | Train the CNN on your own labelled face-crop dataset |

## Project structure

```
emotion-study-companion/
├── backend/
│   ├── model/
│   │   ├── cnn_model.py          # 3-block CNN
│   │   └── train.py              # Training with augmentation
│   ├── utils/
│   │   ├── face_detect.py        # Haar cascade crop to 48x48
│   │   └── nlp_signals.py        # Sentiment and confusion markers
│   ├── app.py                    # Flask app, routes, session log
│   └── requirements.txt
└── frontend/
    ├── src/
    │   ├── App.jsx               # Webcam capture and dashboard
    │   ├── index.css
    │   └── main.jsx
    ├── index.html
    ├── package.json
    └── vite.config.js
```

## Architecture

- Model code (`model/`), image preprocessing (`utils/face_detect.py`) and text analysis (`utils/nlp_signals.py`) are separate modules; `app.py` only wires them to HTTP.
- The face and text paths are independent and meet only in the session log.
- The repository ships the architecture and training script but **no trained weights**.

More detail in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Testing

There are **no automated tests yet**. The project was checked by running it and exercising the endpoints by hand. `utils/nlp_signals.py` is kept free of Flask code so it can be unit tested directly with pytest; adding that test suite is the first item under [Future improvements](#future-improvements).

## Security

This project is a portfolio demo. What the code does and does not do:

- There is **no authentication**: every endpoint is open to anyone who can reach the server. It is a local demo, not a hardened service.
- `app.run(debug=True)` is used, which exposes the Werkzeug debugger. Never run it that way on a reachable host; use a production WSGI server instead.
- CORS is enabled for all origins (`CORS(app)`).
- Webcam frames contain biometric data. This demo has no consent flow, retention policy or authentication, so it must not be used on real learners as is.

## Deployment

Not deployed anywhere. It runs locally with the Flask development server and the Vite dev server (see [Quick start](#quick-start)). For a real deployment I would serve the API with a production WSGI server (for example gunicorn) behind a reverse proxy, build the frontend with `npm run build`, set an explicit CORS allow-list, turn off debug mode and add authentication.

## Configuration

There are no environment variables. Ports are set in `backend/app.py` (5000) and Vite (5173). Model hyper-parameters live in `backend/model/train.py`.

## Extending the project

- **Different emotion classes:** change the label list in `model/cnn_model.py` and retrain.
- **New chat signals:** add markers in `utils/nlp_signals.py`.
- **Another model:** swap the classifier behind the function `app.py` calls for frames.

## Future improvements

What I'd build next, roughly in priority order:

1. Train and report accuracy on a public FER2013-style dataset (no accuracy is claimed today).
2. Unit tests for the NLP signals and the face-crop preprocessing.
3. Class-wide dashboards for live lectures.
4. Export session summaries as instructor-facing PDF reports.
5. Consent and retention controls for webcam data.

## Further documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): modules, data flow and the reasoning behind the main pieces
- [`CONTRIBUTING.md`](CONTRIBUTING.md): workflow, conventions and the pull request checklist
- [`CHANGELOG.md`](CHANGELOG.md)

---

Built by Anusha V · https://www.linkedin.com/in/anushav20
