"""
CNN for classifying learner emotional state from a cropped grayscale face
image, into four engagement-relevant categories: focused, confused, bored,
frustrated. Architecture follows a standard small-image CNN pattern
(similar in spirit to models trained on FER2013-style datasets).
"""
import torch
import torch.nn as nn

EMOTION_CLASSES = ["focused", "confused", "bored", "frustrated"]
IMAGE_SIZE = 48  # standard grayscale face-crop size used by FER-style datasets


class EmotionCNN(nn.Module):
    def __init__(self, num_classes=len(EMOTION_CLASSES)):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        # After 3 pooling layers: 48 -> 24 -> 12 -> 6
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)
