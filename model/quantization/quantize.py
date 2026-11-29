import sys
import json
import torch
import numpy as np

from pathlib import Path
from torchvision import datasets, transforms

from quant_utils import calculate_scale, quantize_int8


# ==========================================
# Paths
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
TRAIN_DIR = BASE_DIR.parent / "01_model_training"

sys.path.insert(0, str(TRAIN_DIR))

from lenet5 import LeNet5

MODEL_DIR = BASE_DIR / "models"
EXPORT_DIR = BASE_DIR / "exported"

MODEL_DIR.mkdir(exist_ok=True)
EXPORT_DIR.mkdir(exist_ok=True)


# ==========================================
# Load FP32 Model
# ==========================================

model = LeNet5()

model.load_state_dict(
    torch.load(
        TRAIN_DIR / "models/lenet5_fp32.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()


# ==========================================
# Weight Quantization
# ==========================================

quantized_weights = {}
weight_scales = {}

layers = ["conv1", "conv2", "fc1", "fc2", "fc3"]

print("\nWeight Quantization")
print("=" * 60)

for name in layers:

    layer = getattr(model, name)

    weight = layer.weight.detach()

    scale = calculate_scale(weight)

    weight_q = quantize_int8(weight, scale)

    quantized_weights[name] = weight_q
    weight_scales[name] = scale

    np.save(
        EXPORT_DIR / f"{name}_weights_int8.npy",
        weight_q.numpy()
    )

    print(
        f"{name:6s} | "
        f"Shape: {str(list(weight_q.shape)):20s} | "
        f"Min: {weight_q.min().item():4d} | "
        f"Max: {weight_q.max().item():4d}"
    )


torch.save(
    quantized_weights,
    MODEL_DIR / "weights_int8.pth"
)


# ==========================================
# Load MNIST Test Dataset
# ==========================================

transform = transforms.Compose([
    transforms.Pad(2),
    transforms.ToTensor()
])

test_dataset = datasets.MNIST(
    root=TRAIN_DIR / "datasets",
    train=False,
    download=False,
    transform=transform
)


# ==========================================
# Input Quantization
# ==========================================

input_scale = 1.0 / 127.0

images_int8 = []
true_labels = []
fp32_predictions = []

with torch.no_grad():

    for image, label in test_dataset:

        image_q = quantize_int8(
            image,
            input_scale
        )

        images_int8.append(image_q)

        true_labels.append(label)

        prediction = model(
            image.unsqueeze(0)
        ).argmax(dim=1).item()

        fp32_predictions.append(prediction)


images_int8 = torch.stack(images_int8)

true_labels = np.array(
    true_labels,
    dtype=np.uint8
)

fp32_predictions = np.array(
    fp32_predictions,
    dtype=np.uint8
)


# ==========================================
# Export Test Data
# ==========================================

np.save(
    EXPORT_DIR / "test_images_int8.npy",
    images_int8.numpy()
)

np.save(
    EXPORT_DIR / "true_labels.npy",
    true_labels
)

np.save(
    EXPORT_DIR / "fp32_predictions.npy",
    fp32_predictions
)


# ==========================================
# Save Scales
# ==========================================

metadata = {
    "input_scale": input_scale,
    "weight_scales": weight_scales,
    "data_type": "signed_int8",
    "qmin": -127,
    "qmax": 127
}

with open(
    MODEL_DIR / "int8_scales.json",
    "w"
) as f:

    json.dump(metadata, f, indent=4)


# ==========================================
# Report
# ==========================================

print("\n" + "=" * 60)
print("Quantization Completed")
print("=" * 60)

print("Images Shape:", images_int8.shape)
print("Images Type:", images_int8.dtype)
print("Images Min:", images_int8.min().item())
print("Images Max:", images_int8.max().item())

print("True Labels:", len(true_labels))
print("FP32 Predictions:", len(fp32_predictions))

print(
    "FP32 Accuracy:",
    100 * np.mean(
        true_labels == fp32_predictions
    )
)

print("All files saved successfully.")
