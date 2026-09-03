"""
NLP-based confusion detection from learner chat questions, complementing the
visual engagement signal. A question phrased with hedging or explicit
confusion markers is treated as a confusion signal even if the learner's
facial expression looks neutral.
"""
import re
from textblob import TextBlob

CONFUSION_MARKERS = [
    "don't understand", "confused", "what does", "can you explain", "not clear",
    "lost", "i don't get", "why does", "how does this work",
]


def detect_confusion_signal(chat_message: str) -> dict:
    text_lower = chat_message.lower()
    marker_hits = [m for m in CONFUSION_MARKERS if m in text_lower]
    sentiment = TextBlob(chat_message).sentiment.polarity

    is_confused = len(marker_hits) > 0 or sentiment < -0.2
    return {
        "is_confused": is_confused,
        "matched_markers": marker_hits,
        "sentiment_polarity": round(sentiment, 3),
    }
