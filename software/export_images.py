
import struct
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "model/datasets/MNIST/raw"

OUT_DIR = PROJECT_ROOT / "software/data"

COUNT = 10000
INPUT_BITS = 6

# Read raw MNIST files
with open(RAW_DIR / "t10k-images-idx3-ubyte", "rb") as f:
    magic, n_images, rows, cols = struct.unpack(">IIII", f.read(16))
    images = f.read()

with open(RAW_DIR / "t10k-labels-idx1-ubyte", "rb") as f:
    magic_labels, n_labels = struct.unpack(">II", f.read(8))
    labels = f.read()

assert magic == 2051
assert magic_labels == 2049
assert rows == 28 and cols == 28
assert n_images == n_labels
assert len(images) == n_images * rows * cols
assert len(labels) == n_labels

count = min(COUNT, n_images)

# Fixed-point quantization: Q6
lut = [
    f"{round(p * (2 ** INPUT_BITS) / 255):02x}\n"
    for p in range(256)
]

OUT_DIR.mkdir(parents=True, exist_ok=True)

images_tmp = OUT_DIR / "images.hex.tmp"
labels_tmp = OUT_DIR / "labels.hex.tmp"

print(f"Exporting {count} MNIST images...")

with open(images_tmp, "w") as fi, \
     open(labels_tmp, "w") as fl:

    for i in range(count):

        offset = i * 28 * 28
        raw = images[offset:offset + 784]

        # Zero padding: 28x28 -> 32x32
        padded = bytearray(32 * 32)

        for row in range(28):
            src = row * 28
            dst = (row + 2) * 32 + 2

            padded[dst:dst + 28] = raw[src:src + 28]

        # Export quantized pixels
        fi.write("".join(lut[p] for p in padded))

        # Export true label
        fl.write(f"{labels[i]:x}\n")

        if (i + 1) % 1000 == 0:
            print(f"Exported {i + 1}/{count}")

# Verify compatibility with the previous dataset
for name in ("images.hex", "labels.hex"):
    old = OUT_DIR / name
    new = OUT_DIR / (name + ".tmp")

    if old.exists():
        with open(old) as a, open(new) as b:
            for line_no, line in enumerate(a, 1):
                other = b.readline()
                if not other or int(line.strip(), 16) != int(other.strip(), 16):
                    raise ValueError(
                        f"Mismatch in {name}, line {line_no}. "
                        "Original files preserved."
                    )

        print(f"Compatibility check PASS: {name}")

# Replace files only after successful verification
images_tmp.replace(OUT_DIR / "images.hex")
labels_tmp.replace(OUT_DIR / "labels.hex")

print("\nExport completed successfully!")
print(f"Images: {count}")
print(f"Pixels: {count * 1024}")
print(f"Labels: {count}")
print(f"Output directory: {OUT_DIR}")
