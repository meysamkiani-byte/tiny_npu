import sys
import json
import torch

from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm


# ==========================================
# Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
TRAIN_DIR = BASE_DIR.parent / "01_model_training"

sys.path.insert(0, str(TRAIN_DIR))

from lenet5 import LeNet5

CALIBRATION_SAMPLES = 1000
BATCH_SIZE = 64
SEED = 42
QMAX = 127

MODEL_PATH = TRAIN_DIR / "models/lenet5_fp32.pth"

RESULT_DIR = BASE_DIR / "results"
RESULT_DIR.mkdir(exist_ok=True)


# ==========================================
# Load FP32 Model
# ==========================================

model = LeNet5()

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )
)

model.eval()


# ==========================================
# Calibration Dataset
# ==========================================

transform = transforms.Compose([
    transforms.Pad(2),
    transforms.ToTensor()
])

dataset = datasets.MNIST(
    root=TRAIN_DIR / "datasets",
    train=True,
    download=False,
    transform=transform
)

generator = torch.Generator().manual_seed(SEED)

indices = torch.randperm(
    len(dataset),
    generator=generator
)[:CALIBRATION_SAMPLES].tolist()

calibration_dataset = Subset(dataset, indices)

loader = DataLoader(
    calibration_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ==========================================
# Activation Statistics
# ==========================================

layer_names = [
    "input",
    "conv1",
    "conv2",
    "fc1",
    "fc2",
    "fc3"
]

stats = {
    name: {
        "min": float("inf"),
        "max": float("-inf")
    }
    for name in layer_names
}


def update_stats(name, x):

    stats[name]["min"] = min(
        stats[name]["min"],
        x.min().item()
    )

    stats[name]["max"] = max(
        stats[name]["max"],
        x.max().item()
    )


# ==========================================
# Calibration
# ==========================================

with torch.no_grad():

    for images, labels in tqdm(
        loader,
        desc="Calibration"
    ):

        x = images
        update_stats("input", x)

        x = model.relu(model.conv1(x))
        x = model.pool(x)
        update_stats("conv1", x)

        x = model.relu(model.conv2(x))
        x = model.pool(x)
        update_stats("conv2", x)

        x = torch.flatten(x, 1)

        x = model.relu(model.fc1(x))
        update_stats("fc1", x)

        x = model.relu(model.fc2(x))
        update_stats("fc2", x)

        x = model.fc3(x)
        update_stats("fc3", x)


# ==========================================
# Calculate Activation Scales
# ==========================================

print("\nActivation Calibration Results")
print("=" * 65)

for name, values in stats.items():

    max_abs = max(
        abs(values["min"]),
        abs(values["max"])
    )

    scale = max_abs / QMAX if max_abs > 0 else 1.0

    # Input pixels are guaranteed to be in [0, 1]
    if name == "input":
        scale = 1.0 / QMAX

    values["scale"] = scale

    print(
        f"{name:8s} | "
        f"Min: {values['min']:10.5f} | "
        f"Max: {values['max']:10.5f} | "
        f"Scale: {scale:.8f}"
    )


# ==========================================
# Save Calibration Results
# ==========================================

output = {
    "method": "symmetric_minmax",
    "samples": CALIBRATION_SAMPLES,
    "seed": SEED,
    "indices": indices,
    "qmin": -127,
    "qmax": 127,
    "activations": stats
}

with open(
    RESULT_DIR / "calibration.json",
    "w"
) as f:

    json.dump(output, f, indent=4)

print("\nCalibration completed successfully.")
print("Saved: results/calibration.json")
