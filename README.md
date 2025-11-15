# Computer Vision Assignment 3

This repository contains three computer vision tasks implemented in Jupyter notebooks using PyTorch and OpenCV.

## Prerequisites

- Python 3.11 or higher
- Poetry (Python dependency management tool)

## Installation Instructions

### 1. Install Poetry (if not already installed)

```bash
pip install poetry
```

Verify installation:
```bash
poetry --version
```

### 2. Set Up the Project Environment

Activate the Poetry shell:
```bash
poetry env activate
```
### copy the source and paste in the terminal, it will lead you to poetry shell

Install/update all dependencies:
```bash
poetry update
```

This will install all required packages including:
- PyTorch & TorchVision
- OpenCV (opencv-contrib-python)
- Ultralytics (YOLO)
- Matplotlib, NumPy, Pandas
- pycocotools

## Task Overview

### Task 1: Graph Cut Segmentation (`graph_cut_segmentation.ipynb`)

**Objective:** Implement graph-based image segmentation using deep learning object detection and GrabCut algorithm.

**What it does:**
- Uses YOLOv8 to detect persons in two images (`asm-1.jpg`, `asm-2.jpg`)
- Generates bounding boxes around detected persons
- Applies OpenCV's `cv2.grabCut()` for segmentation
- Runs GrabCut for 1, 3, and 5 iterations
- Visualizes results with masks, foreground extraction, and overlays
- Computes metrics (foreground pixels, coverage %, IoU)

**Key Features:**
- Pre-trained YOLOv8n model for object detection
- Iterative refinement analysis
- Comprehensive visualization and metrics

---

### Task 2: Fully Convolutional Network (FCN) for Semantic Segmentation (`fcn.ipynb`)

**Objective:** Implement an FCN for semantic segmentation with comparison of upsampling methods.

**What it does:**
- Uses COCO dataset (validation split) with 5 categories: person, bicycle, car, dog, cat
- Implements ResNet18-based encoder with custom FCN decoder
- Compares two upsampling methods:
  1. **Transpose Convolution** (learnable upsampling)
  2. **Bilinear Interpolation** (fixed upsampling)
- Trains both models for 20 epochs
- Evaluates using mIoU (mean Intersection over Union) and pixel accuracy
- Visualizes training curves and test predictions

**Dataset Setup:**
The COCO dataset will need to be downloaded manually (due to size):
```bash
# Download COCO val2017 images (777MB)
cd data
mkdir -p coco
cd coco
curl -O http://images.cocodataset.org/zips/val2017.zip
unzip val2017.zip

# Download COCO annotations (241MB)
curl -O http://images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip annotations_trainval2017.zip
```

Or download directly from [COCO Dataset](https://cocodataset.org/#download) and extract to:
- Images: `data/coco/val2017/`
- Annotations: `data/coco/annotations/`

---

### Task 3: Variational Autoencoder (VAE) (`vae.ipynb`)

**Objective:** Implement a VAE to learn latent representations of MNIST digits with different latent dimensionalities.

**What it does:**
- Trains VAEs on MNIST dataset with latent dimensions of **128** and **256**
- Uses convolutional encoder and transpose-convolutional decoder
- Loss function: Binary Cross-Entropy (reconstruction) + KL Divergence (regularization)
- Trains for 50 epochs per model
- Generates three types of visualizations:
  1. **Reconstructions:** Original vs reconstructed test images
  2. **Random Samples:** Novel digits generated from random latent vectors
  3. **Latent Interpolation:** Smooth morphing between two digits
- Compares quality and behavior across latent dimensions

**Dataset:**
- MNIST will auto-download on first run to `data/MNIST/`

---

## Project Structure

```
task3/
├── README.md                          # This file
├── pyproject.toml                     # Poetry dependencies
├── graph_cut_segmentation.ipynb       # Task 1: Graph Cut
├── fcn.ipynb                          # Task 2: FCN Segmentation
├── vae.ipynb                          # Task 3: VAE
├── yolov8n.pt                         # Pre-trained YOLO model
├── assets/                            # Input images for Task 1
│   ├── asm-1.jpg
│   └── asm-2.jpg
└── data/
    ├── coco/                          # COCO dataset (Task 2)
    │   ├── val2017/                   # Validation images
    │   └── annotations/               # JSON annotations
    └── MNIST/                         # MNIST dataset (Task 3, auto-downloaded)
```

## Troubleshooting

**Issue: Poetry not found after installation**
- Restart your terminal
- Check if `~/.local/bin` (Linux/macOS) is in your PATH

**Issue: Kernel not connecting in Jupyter**
- Make sure you're in the Poetry shell
- Choose poetry kernel 

**Issue: CUDA/GPU not available**
- The code automatically falls back to CPU
- Training will be slower but functional

**Issue: Missing COCO data**
- Ensure `data/coco/val2017/` and `data/coco/annotations/` exist
- Re-download if needed (links provided in `fcn.ipynb`)



## Requirements

Key dependencies (managed by Poetry):
- `torch >= 2.0`
- `torchvision >= 0.15`
- `opencv-contrib-python == 4.12.0.88`
- `numpy >= 2.0, < 2.3`
- `matplotlib >= 3.10`
- `ultralytics >= 8.2`
- `pycocotools >= 2.0.8`

Full dependency list available in `pyproject.toml`.

---

**Author:** Wai Yan Aung  
**Course:** Computer Vision 2025  
**Assignment:** Task 3 - Segmentation and Generative Models
