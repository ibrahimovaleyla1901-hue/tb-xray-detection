---
title: TB Detection from Chest X-ray
emoji: 🫁
colorFrom: blue
colorTo: red
sdk: gradio
app_file: app.py
pinned: false
license: mit
---

# 🫁 Tuberculosis Detection

This app detects Tuberculosis (TB) from chest X-ray images using a deep learning model (DenseNet121).

## Features
- Binary classification: TB vs NON_TB
- Transfer learning with DenseNet121
- Optimized for high recall (medical priority)
- Grad-CAM visualization used during development

## Usage
Upload a chest X-ray image and the model will predict:
- TB probability
- NON_TB probability

## Disclaimer
This model is for research purposes only and should not be used for medical diagnosis.

## Tech Stack
Python, PyTorch, Torchvision, Gradio, OpenCV

## Results
- Accuracy: 94%
- ROC-AUC: 0.98

## Run

```bash
python app.py
