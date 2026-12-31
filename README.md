# Poker Card Recognition

Computer vision system for automatic poker card recognition using
classical machine learning and deep learning techniques.

Developed as part of the Computer Vision course of the Bachelor's
Degree in Industrial Informatics and Robotics Engineering at the
Universitat Politecnica de Valencia (UPV).

## Project Demo

![Poker card recognition demo](assets/demo.png)

> **Portfolio repository:** This repository showcases the technical implementation and experimental results of an academic computer vision project. The original course dataset, supporting teaching files and trained model weights are not included. Therefore, the repository is not a standalone executable distribution.

## Overview

The system detects poker cards in images, identifies their individual
symbols and predicts the rank and suit of each card, regardless of
its orientation in the tested scenarios.

## Computer Vision Pipeline

1. Image preprocessing
2. Card segmentation using global thresholding
3. Connected component analysis
4. Card orientation correction using affine transformations
5. Symbol segmentation
6. Geometric and colour feature extraction
7. Classification
8. Complete card recognition

## Technologies

- Python
- OpenCV
- NumPy
- TensorFlow and Keras
- Scikit-learn
- Matplotlib
- Pillow

## Machine Learning Models

Four classification approaches were implemented and compared:

- K-Nearest Neighbours (kNN)
- Support Vector Machine (SVM)
- Custom Convolutional Neural Network (CNN)
- VGG16 with ImageNet pretrained weights

## Dataset

| Dataset | Cards | Symbols |
|---|---:|---:|
| Training | 55 | 519 |
| Test | 103 | 946 |
| Total | 158 | 1465 |

Data augmentation through image rotations was used to increase
the number of samples available for the convolutional networks.

## Experimental Results

| Model | Symbol Accuracy | Card Accuracy | MCC |
|---|---:|---:|---:|
| kNN | 85.94% | 65.05% | 0.8373 |
| SVM | 87.53% | 68.93% | 0.8559 |
| Custom CNN | 88.90% | 70.87% | 0.8715 |
| **VGG16** | **93.23%** | **92.23%** | **0.9223** |

VGG16 achieved the best experimental results, correctly identifying
95 out of 103 complete test cards.

## Final Application

The application allows users to select an image and automatically
identify the poker cards present in it.

Optional ground-truth labels enable visual evaluation:

- Green: correct prediction
- Red: incorrect prediction
- Blue: prediction without ground truth

## Installation

The project was developed using Python 3.10.

```bash
pip install -r requirements.txt
```

The original course dataset, teaching materials and trained model
weights are not distributed in this repository.

The complete application requires these additional local resources.
Once available, the application can be launched with:

```bash
python adivinar_carta.py
```

## Limitations and Future Work

- Limited number of training samples.
- Classification ambiguity between visually similar ranks.
- Training and validation images share original sources in the CNN experiments.
- Card recognition rules were refined using observed test errors.
- Future work includes independent validation and larger datasets.

## Author

Tessa Martinez Botella

Industrial Informatics and Robotics Engineering - UPV

## Acknowledgements

Developed using concepts and supporting materials from the
Computer Vision course at UPV.

