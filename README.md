# Underwater Image Enhancement and Object Detection

A Python desktop application for enhancing underwater images and running object detection with a trained YOLO model. The repository also includes a batch image-preprocessing script and a model-training script.

## Overview

The application applies contrast enhancement and edge-preserving filtering before passing an image to an Ultralytics YOLO detector. Its Tkinter interface lets a user select an image, view the enhanced result, and display detection output alongside it.

## Features

- Load JPG, JPEG, PNG, or BMP images through a file picker.
- Convert BGR images to LAB and apply CLAHE to the lightness channel.
- Apply bilateral filtering to reduce noise while retaining edges.
- Run the processed image through an Ultralytics YOLO model.
- Display the enhanced image and annotated detection result side by side.
- Batch-process dataset images using `preprocessing.py`.
- Train a model using the setup in `training.py`.

## Processing pipeline

```text
Input image
    |
    v
BGR to LAB conversion
    |
    v
CLAHE on L channel
    |
    v
Convert back to BGR
    |
    v
Bilateral filtering
    |
    v
Enhanced image -> YOLO detection -> Annotated output
```

## Technologies

- Python, OpenCV, NumPy, Pillow
- Tkinter and ttk themes
- Ultralytics YOLO

## Project structure

```text
Underwater-Image-Processing/
├── app.py
├── preprocessing.py
├── training.py
└── README.md
```

## Requirements

Install the packages used by the desktop application and preprocessing code:

```bash
python -m pip install numpy opencv-python pillow ultralytics ttkthemes
```

Tkinter is included with many standard Python installations. On some Linux distributions it must be installed separately through the system package manager.

## Run the desktop application

```bash
git clone https://github.com/Sarma-Doranala/Underwater-Image-Processing.git
cd Underwater-Image-Processing
python app.py
```

Before launching, place compatible trained weights named `best.pt` in the repository directory. The current `app.py` loads the model using `YOLO("best.pt")`. This weights file is referenced by the application but is not included in the repository's current root files.

## Batch image preprocessing

`preprocessing.py` processes JPG, JPEG, and PNG images from `train/images`, `valid/images`, and `test/images`, and writes results to the corresponding `images2` folders.

1. Place the dataset in the expected folder structure.
2. Set `base_dir` in `preprocessing.py` to the dataset's parent directory.
3. Run:

```bash
python preprocessing.py
```

The standalone preprocessing function uses CLAHE with a clip limit of 2.0 and an 8 × 8 tile grid, followed by bilateral filtering with diameter 7 and sigma values of 75. The GUI implementation in `app.py` uses different filter parameters, so the two processing paths are similar but not identical.

## Model training

The training section in `training.py` loads the Ultralytics `yolo12n.pt` checkpoint and starts training with `data.yaml`. Prepare the dataset and configuration file, check that the dataset paths and class names are correct, and install compatible Ultralytics/PyTorch dependencies before running:

```bash
python training.py
```

The dataset configuration and model assets are not listed among the repository's current root files.

## Possible improvements

- Add a requirements file with tested dependency versions.
- Include sample input/output images and a short demo.
- Validate missing or incompatible model weights before starting the interface.
- Move dataset paths and training parameters into a configuration file.
- Document evaluation steps and include metrics only with reproducible evaluation details.
