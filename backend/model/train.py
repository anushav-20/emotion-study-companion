"""
Trains EmotionCNN on a labeled face-crop dataset.

Expected dataset layout:
    dataset/
        focused/*.jpg
        confused/*.jpg
        bored/*.jpg
        frustrated/*.jpg

Images are converted to 48x48 grayscale, matching the FER-style preprocessing
convention, with standard augmentation (flips, slight rotation) to reduce
overfitting on a typically small self-collected dataset.
"""
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from cnn_model import EmotionCNN, IMAGE_SIZE

DATASET_DIR = "dataset"

transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
])


def main():
    dataset = datasets.ImageFolder(DATASET_DIR, transform=transform)
    train_len = int(0.85 * len(dataset))
    train_set, val_set = random_split(dataset, [train_len, len(dataset) - train_len])

    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=32)

    model = EmotionCNN(num_classes=len(dataset.classes))
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(25):
        model.train()
        total_loss = 0
        for images, labels in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                preds = model(images).argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        print(f"Epoch {epoch+1}: loss={total_loss/len(train_loader):.4f}, val_acc={correct/total:.4f}")

    torch.save({"model_state": model.state_dict(), "classes": dataset.classes}, "model/emotion_model.pt")
    print("Saved model to model/emotion_model.pt")


if __name__ == "__main__":
    main()
