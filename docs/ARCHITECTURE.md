# Architecture

This document explains how Emotion-Aware Study Companion is put together. The [README](../README.md) gives the overview.

## 1. Goals

- Combine a visual and a text signal into one engagement estimate.
- Keep each stage a separate, replaceable module.

## 2. Modules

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

## 3. Flow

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

## 4. Design notes

- Chat confusion markers can override a neutral face, which is the main reason to use two signals.
- Input is 48x48 grayscale to match FER-style datasets.

## 5. Known limitations

- No pretrained weights or reported accuracy.
- Single-face assumption (the largest face is used).
- Haar cascades are weak on poor lighting or non-frontal faces.
