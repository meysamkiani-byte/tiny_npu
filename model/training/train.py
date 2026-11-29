import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd

from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

from lenet5 import LeNet5


# ==========================================
# Configuration
# ==========================================

SEED = 42
EPOCHS = 10
BATCH_SIZE = 128
LEARNING_RATE = 0.001

DEVICE = torch.device("cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "datasets"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)


# ==========================================
# Dataset
# ==========================================

transform = transforms.Compose([
    transforms.Pad(2),
    transforms.ToTensor()
])

train_dataset = datasets.MNIST(
    root=DATA_DIR,
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.MNIST(
    root=DATA_DIR,
    train=False,
    download=True,
    transform=transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ==========================================
# Model
# ==========================================

model = LeNet5().to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

history = []


# ==========================================
# Training
# ==========================================

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(
        train_loader,
        desc=f"Epoch {epoch + 1}/{EPOCHS}"
    )

    for images, labels in progress:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)

        predictions = outputs.argmax(dim=1)

        total += labels.size(0)

        correct += (
            predictions == labels
        ).sum().item()

        progress.set_postfix(
            loss=f"{running_loss / total:.4f}",
            accuracy=f"{100 * correct / total:.2f}%"
        )

    train_loss = running_loss / total
    train_accuracy = 100 * correct / total

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy
    })

    print(
        f"Epoch {epoch + 1}: "
        f"Loss={train_loss:.4f}, "
        f"Accuracy={train_accuracy:.2f}%"
    )


# ==========================================
# Final Evaluation
# ==========================================

model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        total += labels.size(0)

        correct += (
            predictions == labels
        ).sum().item()

test_accuracy = 100 * correct / total

print("\n================================")
print("Training Completed")
print(f"Test Samples: {total}")
print(f"Correct Predictions: {correct}")
print(f"Test Accuracy: {test_accuracy:.2f}%")
print("================================")


# ==========================================
# Save Model and Results
# ==========================================

torch.save(
    model.state_dict(),
    MODEL_DIR / "lenet5_fp32.pth"
)

pd.DataFrame(history).to_csv(
    RESULT_DIR / "training_history.csv",
    index=False
)

pd.DataFrame([{
    "test_samples": total,
    "correct_predictions": correct,
    "test_accuracy": test_accuracy
}]).to_csv(
    RESULT_DIR / "test_accuracy.csv",
    index=False
)

print("Model and results saved successfully.")
