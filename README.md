# TinyNPU Studio

**A compact FPGA-based neural processing unit for fixed-point LeNet-5 inference.**

![Verilog](https://img.shields.io/badge/HDL-Verilog-blue)
![FPGA](https://img.shields.io/badge/FPGA-Spartan--6-orange)
![Python](https://img.shields.io/badge/Python-3.x-blue)
![Board](https://img.shields.io/badge/Board-AX309-teal)

## Overview

TinyNPU is a lightweight neural network accelerator designed for resource-constrained FPGAs. It implements a hardware-friendly LeNet-5 network using a 2 × 2 output-stationary systolic array, fixed-point arithmetic, and external SDRAM for weight storage.

TinyNPU Studio provides a desktop interface for running MNIST inference on the physical FPGA, monitoring classification accuracy and hardware performance, and exporting experimental results.

## Hardware specifications

| Parameter | Specification |
|---|---|
| FPGA board | AX309 |
| FPGA device | Xilinx Spartan-6 XC6SLX9-2FTG256 |
| System clock | 50 MHz |
| Neural network | Hardware-friendly LeNet-5 |
| Input | 32 × 32 grayscale image |
| Processing array | 2 × 2 output-stationary systolic array |
| Multiplication | Signed 8 × 8-bit |
| Accumulator | 16-bit, wrap-around arithmetic |
| Activation storage | 8-bit fixed-point |
| Weight storage | External 32 MiB SDRAM |
| Weight buffer | 800 bytes |
| Host communication | UART, 115200 baud, 8N1 |
| FPGA toolchain | Xilinx ISE 14.7 |

## System architecture

```mermaid
flowchart TD
    PC[TinyNPU Studio] <-->|UART| UART[UART Interface]
    UART <--> CTRL[LeNet-5 Controller]
    UART --> SDRAM[External SDRAM]
    SDRAM --> BUF[Weight Buffer]
    BUF --> PE[2 x 2 Systolic Array]
    CTRL <--> PE
    CTRL <--> FM[Feature Map Memory]
    PE --> POST[Bias / Shift / ReLU / Pooling]
    POST --> FM
```

The same processing array is reused across convolutional and fully connected layers. Network weights are uploaded from the host to SDRAM, then loaded into a small on-chip buffer as required. Intermediate feature maps are stored on-chip.

## Network architecture

| Layer | Output shape |
|---|---|
| Input | 1 × 32 × 32 |
| Conv1 + ReLU | 6 × 28 × 28 |
| MaxPool1 | 6 × 14 × 14 |
| Conv2 + ReLU | 16 × 10 × 10 |
| MaxPool2 | 16 × 5 × 5 |
| FC1 + ReLU | 120 |
| FC2 + ReLU | 84 |
| FC3 | 10 |
| Argmax | Predicted digit |

The network contains 61,470 weights and 236 biases, with 416,520 multiply-accumulate operations per image. The implementation uses power-of-two scaling, integer shifts and saturation to convert accumulated values to 8-bit outputs.

## TinyNPU Studio

The graphical interface includes:

- Custom chip-inspired logo, window icon and dark theme.
- Serial port discovery and configurable dataset size.
- Automatic weight upload and progress monitoring.
- Live MNIST image visualization and true/predicted labels.
- Running accuracy, clock cycles, inference latency and compute FPS.
- Running accuracy chart and 10 × 10 confusion matrix.
- Correct/incorrect prediction counts and estimated remaining time.
- Safe stop after weight upload or the current inference transaction.
- CSV export for experimental analysis.

## Repository structure

```text
tiny_npu/
├── hardware/
│   ├── rtl/                  # Verilog and AX309 constraints
│   └── ise/                  # Xilinx ISE project
├── software/
│   ├── data/                 # Quantized model parameters
│   ├── python/
│   │   └── TinyNPU_Studio.py
│   ├── export_images.py
│   └── requirements.txt
├── model/                    # Training, quantization and checkpoint
├── results/                  # Experimental and implementation reports
├── bitstream/                # FPGA programming file
└── README.md
```

## Getting started

### 1. Install software dependencies

Install Python 3 with Tkinter support. From the repository root:

```powershell
python -m pip install -r software/requirements.txt
```

The GUI requires `pyserial`. PyTorch is not required for hardware inference or raw MNIST image export.

### 2. Prepare MNIST test data

Download the MNIST test images and labels (for example, using torchvision's MNIST dataset downloader) and place the extracted IDX files in:

```text
model/datasets/MNIST/raw/
    t10k-images-idx3-ubyte
    t10k-labels-idx1-ubyte
```

Run:

```powershell
python software/export_images.py
```

The exporter pads images from 28 × 28 to 32 × 32 and quantizes pixels using six fractional bits: `round(pixel * 64 / 255)`. The complete test set contains 10,000 images. Generated `images.hex` and `labels.hex` are excluded from Git.

### 3. Program the FPGA

Use Xilinx iMPACT to program `bitstream/uart_lenet_top.bit` over JTAG. Connect the board's UART interface to the host computer.

To rebuild the design, open `hardware/ise/P2.xise` in Xilinx ISE 14.7 and run synthesis, translate, map and place-and-route. If GUI bitstream generation fails, run the following from an ISE command prompt after successful implementation:

```powershell
cd hardware/ise
bitgen -w uart_lenet_top.ncd
```

### 4. Run TinyNPU Studio

From the repository root:

```powershell
python software/python/TinyNPU_Studio.py
```

Reset the FPGA before each new test. Select the correct serial port, verify the data directory, enter the number of images (up to the available dataset size), choose a CSV output path and click **Start inference**.

The GUI uploads 61,470 weight bytes before inference. Biases and shifts are initialized in the FPGA design during synthesis.

## UART protocol

| Operation | Host request | FPGA response |
|---|---|---|
| Upload weights | `B0` + 61,470 weight bytes | `B1` |
| Run inference | `A5` + 1,024 image bytes | `5A` + predicted digit + 4-byte cycle count |

The cycle count is transmitted in big-endian order. All command values above are hexadecimal.

## Experimental results

| Metric | Measured result |
|---|---:|
| FP32 MNIST test accuracy | 98.86% (9,886 / 10,000) |
| Initial FPGA validation accuracy | 100% (10 / 10) |
| Mean FPGA inference cycles | 695,256.5 |
| Mean compute latency at 50 MHz | 13.905 ms |
| Compute throughput | Approximately 71.9 images/s |

FPGA latency and throughput are based on the initial ten-image hardware test and exclude UART transfer time, weight upload and host-side overhead. The ten-image accuracy is a functional validation result, not a full-dataset accuracy measurement.

### CSV output

```text
image,label,prediction,cycles,latency_ms,correct
```

Image indices are zero-based. `correct` is 1 for a correct prediction and 0 otherwise. The GUI reports per-image latency and compute FPS using the 50 MHz clock; running accuracy is calculated over completed images.

## Reproducibility

The repository includes the RTL design, FPGA constraints, trained model checkpoint, quantized parameters, host software and experimental reports. The training and quantization scripts document the model development workflow; their relocated paths should be checked before retraining or regenerating weights.

## Acknowledgments

The neural network is based on the LeNet-5 architecture and evaluated using the MNIST handwritten digit dataset.
