<div align="center">

# Underwater Image Enhancement and Object Detection

**CLAHE Contrast Enhancement • Bilateral Filtering • YOLO Detection**

![Language](https://img.shields.io/badge/Language-Python-blue)
![Imaging](https://img.shields.io/badge/Imaging-OpenCV-green)
![Model](https://img.shields.io/badge/Detector-Ultralytics%20YOLO-orange)
![GUI](https://img.shields.io/badge/GUI-Tkinter-lightgrey)
![Status](https://img.shields.io/badge/Status-Educational%20Prototype-brightgreen)

[Getting Started](#getting-started) · [Block Diagram](#system-block-diagram) · [Workflow](#operating-workflow) · [Troubleshooting](#troubleshooting)

</div>

---

A Python desktop application that enhances an underwater image and runs a trained YOLO detector on the result. It comes with a batch preprocessing script and a model training script.

> **Note:** This is an educational prototype. The repository does not include trained weights, a dataset or evaluation metrics, so detection accuracy is not established here.

## Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [Requirements](#requirements)
- [System Block Diagram](#system-block-diagram)
- [Getting Started](#getting-started)
- [Code Architecture](#code-architecture)
- [Operating Workflow](#operating-workflow)
- [Test Checklist](#test-checklist)
- [Troubleshooting](#troubleshooting)
- [Output Photos](#output-photos)
- [Project Structure](#project-structure)
- [Technical Specifications](#technical-specifications)
- [Limitations and Future Work](#limitations-and-future-work)
- [Third-Party Code](#third-party-code)
- [Author](#author)

## Project Overview

Underwater photographs often have low contrast and noise. This project raises local contrast and smooths noise while keeping edges, then passes the processed image to an object detector.

| Part | Purpose |
|---|---|
| Desktop application | Load an image, view the enhanced version and run detection |
| Batch preprocessing | Enhance the images of a dataset split into train, valid and test |
| Training script | Train a detector starting from `yolo12n.pt` |

## Features

- Loads JPG, JPEG, PNG and BMP images through a file picker.
- Applies CLAHE to the lightness channel in LAB colour space.
- Applies bilateral filtering to reduce noise while retaining edges.
- Runs an Ultralytics YOLO model on the processed image.
- Shows the enhanced image and the annotated detection side by side.
- Processes whole dataset folders in one run.

## Requirements

| Software | Purpose |
|---|---|
| Python 3 | Runs all scripts |
| Tkinter | Desktop interface (a separate system package on some Linux distributions) |
| OpenCV, NumPy | Image processing |
| Pillow, ttkthemes | Image display and dark theme |
| Ultralytics (with PyTorch) | Detection and training |

You also need:

| Asset | Used by | Included |
|---|---|---|
| `best.pt` (trained weights) | `src/app.py` | No |
| Image dataset | `src/preprocessing.py`, `src/training.py` | No |
| `data.yaml` (dataset configuration) | `src/training.py` | No |

## System Block Diagram

```mermaid
flowchart LR
    IMG[Input image] --> LAB[BGR to LAB]
    LAB --> CLAHE[CLAHE on L channel]
    CLAHE --> BGR[LAB to BGR]
    BGR --> BF[Bilateral filter]
    BF --> YOLO[YOLO detector: best.pt]:::model
    BF --> LEFT[Left panel: enhanced image]
    YOLO --> RIGHT[Right panel: detections]
    classDef enhance fill:#e1f5ee,stroke:#0f6e56,color:#085041
    classDef model fill:#eeedfe,stroke:#534ab7,color:#3c3489
    class LAB,CLAHE,BGR,BF enhance
```

## Getting Started

Run every command from the repository root, because the scripts look for files relative to the current folder.

### 1. Clone and install

```bash
git clone https://github.com/Sarma-Doranala/Underwater-Image-Processing.git
cd Underwater-Image-Processing
python -m pip install -r requirements.txt
```

### 2. Run the desktop application

Place your trained `best.pt` in the repository root, then run:

```bash
python src/app.py
```

### 3. Preprocess a dataset

1. Arrange images in `train/images`, `valid/images` and `test/images`.
2. If the dataset is elsewhere, set `base_dir` in `src/preprocessing.py`.
3. Run the script. Results are written to the matching `images2` folders.

```bash
python src/preprocessing.py
```

### 4. Train a model

Put `data.yaml` in the repository root and check its paths and class names. To train on enhanced images, point it at the `images2` folders; check how your label folders map to them first, since the script copies images only.

```bash
python src/training.py
```

The script downloads `yolo12n.pt` if it is not already present. Copy the resulting `best.pt` from the training run folder to the repository root.

## Code Architecture

| File | Responsibility |
|---|---|
| `src/app.py` | `ObjectDetectionApp`: interface, preprocessing, detection and display |
| `src/preprocessing.py` | `enhance_image()` and `process_folder()` for batch enhancement |
| `src/training.py` | Copy of Ultralytics network block definitions, followed by the training call |

The block definitions at the top of `src/training.py` are not passed to the training call, which uses the installed `ultralytics` package.

## Operating Workflow

```mermaid
flowchart TD
    A[Start application] --> B[Load best.pt]
    B --> C[Load Image]
    C --> D[Resize to 600x600]
    D --> E[Enhance and show on left]
    E --> F[Detect]
    F --> G[Show annotated result on right]
    G --> C
```

## Test Checklist

Record the actual result of each test before describing it as passed.

| ID | Test | Expected result |
|---|---|---|
| T01 | Start the application with `best.pt` present | Window opens |
| T02 | Load a JPG or PNG image | Enhanced image appears on the left |
| T03 | Press Detect after loading | Annotated image appears on the right |
| T04 | Press Detect before loading | Nothing happens |
| T05 | Cancel the file picker | Application stays unchanged |
| T06 | Run preprocessing on a small dataset | Files appear in `images2` |
| T07 | Run preprocessing with an empty folder | "No images found" is printed |

## Troubleshooting

| Symptom | Checks |
|---|---|
| Application fails at start-up | Confirm `best.pt` is in the folder you run the command from |
| `No module named tkinter` | Install your system's Tkinter package |
| Left panel shows red and blue swapped | Known issue, see below |
| Error when loading an image | Check the file is a valid image; try a path with only English characters |
| "No images found" | Check `base_dir` and the folder layout |
| Training cannot find data | Check `data.yaml` and its paths |

## Output Photos

Photos of real runs belong in [`Output_Photos/`](Output_Photos/README.md). None have been added yet.

## Project Structure

```text
.
├── src/
│   ├── app.py
│   ├── preprocessing.py
│   └── training.py
├── Output_Photos/
│   ├── Original_Images/
│   ├── Enhanced_Images/
│   ├── Detection_Results/
│   ├── Application_Window/
│   └── README.md
├── requirements.txt
└── README.md
```

## Technical Specifications

| Parameter | Application | Batch script |
|---|---|---|
| CLAHE clip limit | 3.0 | 2.0 |
| CLAHE tile grid | 8 × 8 | 8 × 8 |
| Bilateral diameter | 15 | 7 |
| Sigma colour / space | 75 / 75 | 75 / 75 |
| Working size | 600 × 600, shown at 350 × 350 | Original size |

| Training setting | Value |
|---|---|
| Base checkpoint | `yolo12n.pt` |
| Epochs | 50 |
| Image size | 100 |
| Device | CPU |

## Limitations and Future Work

### Known limitations

- The left panel displays BGR data as RGB, so red and blue appear swapped. Detection input is not affected.
- The application and the batch script use different filter settings, so a model trained on batch output sees slightly different images in the application.
- Resizing to a square changes the aspect ratio.
- A training image size of 100 is small and may miss small objects.
- Dependency versions are not pinned.

### Future enhancements

- Share one enhancement function between the application and the batch script
- Pin tested dependency versions
- Show a clear message when weights or images cannot be loaded
- Add sample outputs and evaluation metrics from reproducible runs

## Third-Party Code

`src/training.py` contains code from [Ultralytics](https://github.com/ultralytics/ultralytics), marked AGPL-3.0 in the file. Review those licence terms before reusing or distributing it.

## Author

**Sarma Doranala**  
GitHub: [@Sarma-Doranala](https://github.com/Sarma-Doranala)

---

*This repository documents an educational prototype. Validate the model and processing results on your own data before any demonstration.*
