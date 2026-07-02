# RoboCup Vision: Image Classification and Object Localization

This project develops a lightweight computer vision pipeline for autonomous agents operating in a RoboCup-like environment.

Given a raw RGB image, the system predicts both:

- the semantic class of the object;
- the normalized object center coordinates `(x, y)`.

The project is based on the SPQR dataset and was developed as an academic Machine Learning assignment.

## Overview

The task is divided into two supervised learning problems:

1. **Image classification**: classify cropped objects into one of five object categories.
2. **Object localization**: predict the normalized center of the object in the full image.

The localization model uses a late-fusion strategy: visual features extracted from the image are combined with semantic class information before predicting coordinates.

## Repository Structure

```text
robocup-vision-localization/
├── dataset.py
├── model1.py
├── model2.py
├── train_classification.py
├── train_regression.py
├── train_complete.py
├── visualize.py
├── classification_model.pth
├── regression_model.pth
├── reports/
│   └── image_classification_localization_report.pdf
├── Dockerfile
├── requirements.txt
├── .gitignore
└── README.md
```

## Methods

- Custom PyTorch `Dataset` class for CSV-based annotations
- CNN classifier on 64 x 64 cropped images
- CNN regressor on 128 x 128 full images
- Batch normalization in the final architecture
- Late fusion between image features and one-hot semantic class information
- Cross Entropy loss for classification
- Smooth L1 / MSE-style regression training for localization
- Docker-based execution environment

## Results

| Task | Epochs | Final Loss | Performance | Training Time |
|---|---:|---:|---:|---:|
| Classification | 5 | 0.5147 Cross Entropy | 83.02% accuracy | 1 min 7 s |
| Localization | 10 | 0.0383 MSE | 0.0383 MSE | 5 min 42 s |

The classification model learned the five object categories effectively after only a few epochs. The localization model achieved a low error on normalized coordinates, showing that the late-fusion architecture can estimate object centers with reasonable accuracy.

## Files

- `dataset.py`: custom dataset loader for classification and regression modes.
- `model1.py`: initial CNN architectures.
- `model2.py`: final CNN architectures with batch normalization and late fusion.
- `train_classification.py`: trains the classification model.
- `train_regression.py`: trains the localization model.
- `train_complete.py`: trains both models in sequence.
- `visualize.py`: generates qualitative visualizations using the trained models.
- `classification_model.pth`, `regression_model.pth`: trained model weights.

## Running the Project

Install dependencies:

```bash
pip install -r requirements.txt
```

Expected dataset layout:

```text
spqr_dataset/
├── raw/
│   └── bbx_annotations.csv
└── images/
```

Train the classifier:

```bash
python train_classification.py
```

Train the regressor:

```bash
python train_regression.py
```

Run both training steps:

```bash
python train_complete.py
```

Generate visual examples:

```bash
python visualize.py
```

## Report

The full project report is available in [`reports/image_classification_localization_report.pdf`](reports/image_classification_localization_report.pdf).

## Notes

The dataset is not included in this repository because it is large and course-provided. The trained model weights are included because they are small enough for GitHub and make the project easier to inspect.
