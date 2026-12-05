
# CSC173 Deep Computer Vision Project Proposal
**Student:** Adrian Raye A. Tan, 2021-0870 
**Date:** 12-04-2026

## 1. Project Title 
Leakage-Aware Evaluation and Local Adaptation of Image-Based Air Quality Estimation: A Philippine Test Set with Confidence-Based Abstention

## 2. Problem Statement
Most areas, including many parts of the Philippines, have few or no air quality monitoring stations, so people often have no local reading of how polluted the air is. Image-based air quality estimation offers a low-cost alternative, since haze, visibility, and sky color in an ordinary outdoor photo are linked to pollutant levels. However, existing public image datasets for this task were collected in other countries (for example India and Nepal), and models trained on them may not hold up under Philippine conditions such as high humidity, frequent cloud cover, rain, and a very different skyline. Their reported accuracy may also be inflated: the dataset contains many near-duplicate images, so a random train/test split can place almost identical photos in both sets. In addition, current models always output an air quality class, even for cloudy, rainy, or dark images where the sky gives little reliable information.

This project addresses these gaps by (1) building a deduplicated, leakage-free evaluation of an existing image-based AQI dataset, (2) collecting a small local test set with matched air quality readings, (3) measuring how well a model trained on the source data transfers to local images and how much a small amount of local fine-tuning helps, and (4) adding a confidence-based abstention step so the model can decline to estimate when an image is unreliable.

## 3. Objectives
- Implement a reproducible end-to-end computer vision pipeline in PyTorch covering perceptual-hash deduplication, group-aware splitting by location and date to avoid leakage, haze-preserving preprocessing, training, validation, and evaluation.
- Train and benchmark a standard transfer-learning baseline (cross-entropy classification) against an ordinal-aware model, since AQI classes are ordered and a one-class error is less serious than a four-class error.
- Quantify the performance drop between a naive random split and a leakage-free split on the source dataset.
- Build a local Philippine test set of outdoor photos with matched AQI or PM2.5 readings, and measure the gap between source-domain and local performance.
- Test whether fine-tuning with a small number of local images reduces that gap, and report how many local images are needed.
- Add confidence-based abstention (selective prediction) and show the trade-off between coverage and accuracy, especially on cloudy, rainy, and low-light images.
- Integrate Grad-CAM visual explainability to check that predictions rely on sky and haze cues rather than on shortcuts such as buildings, landmarks, or location-specific backgrounds.

Evaluation metrics will include accuracy, macro F1-score, mean absolute class error (ordinal distance), within-one-class accuracy, and quadratic weighted kappa. Numeric targets will be set after the initial data profiling.

## 4. Dataset Plan
- Source: [Air Pollution Image Dataset from India and Nepal](https://www.kaggle.com/datasets/adarshrouniyar/air-pollution-image-dataset-from-india-and-nepal) on Kaggle. It lists 12,240 outdoor images at 224x224 resolution, with metadata for location, date and time, AQI, PM2.5, PM10, O3, CO, SO2, NO2, and an AQI class label. The exact class counts and the number of truly distinct images will be profiled during initial EDA, because the nominal image count is expected to include many near-duplicates.
- Classes: Six AQI classes, ordered from least to most polluted: Good (AQI 0-50); Moderate (AQI 51-100); Unhealthy for Sensitive; Groups (AQI 101-150); Unhealthy (AQI 151-200); Very Unhealthy (AQI 201-300); Hazardous (AQI 301-500)
The per-class image counts will be profiled during initial EDA. If some classes turn out to be too sparse after deduplication, adjacent classes will be merged and reported clearly. Local Philippine readings will be mapped to these same six classes so that source and local results can be compared directly.
- Local test set (own data collection): Outdoor sky and skyline photos taken with a phone at fixed locations and times of day across different weather and air quality conditions. Each photo will be labeled using readings from the nearest available public air quality source or a low-cost PM2.5 sensor. The target size is a few hundred images, to be finalized based on what can be collected and labeled reliably. Photos will avoid faces and license plates for privacy.
- Acquisition: Programmatic download inside Google Colab via the Kaggle API (`kagglehub` / Kaggle CLI), followed by perceptual-hash (`imagehash`) deduplication before constructing leakage-free `train`, `validation`, and `test` splits grouped by location and date.

## 5. Technical Approach
- Architecture Sketch:
  1. Input & Preprocessing:Resize RGB images to `224x224`; apply mild geometric augmentations (small crops, horizontal flips) without hue, brightness, contrast, or blur jitter, since color cast and haze are the signal.
  2. Feature Extraction & Classification: Pre-trained CNN backbone (`EfficientNet-B0` / `MobileNetV3-Large`) -> Global Average Pooling -> Dropout + head for AQI class prediction (standard classification head compared against an ordinal head).
  3. Fairness & Explainability Layer: Softmax-confidence or entropy threshold for abstention, risk-coverage analysis, and Grad-CAM heatmaps to inspect what the model attends to.
- Experiments:
  1. Random split vs. leakage-free split on the source data.
  2. Cross-entropy vs. ordinal loss.
  3. Zero-shot transfer to the local test set vs. few-shot fine-tuning on local images vs. local-only training.
  4. Accuracy with and without abstention, broken down by cloudy, rainy, and low-light images.
- Model: Fine-tuned `EfficientNet-B0` (primary) compared against `MobileNetV3-Large` (lightweight baseline) using ImageNet-pretrained weights. Model size and inference time will be reported to show whether the approach is feasible on a phone.
- Framework: PyTorch
- Hardware: Google Colab

## 6. Expected Challenges & Mitigations
- Challenge: Heavy duplication in the source dataset, causing train/test leakage and inflated results.
- Solution: Cluster and deduplicate images using perceptual hashing (`imagehash`), then split by location and date so near-identical images stay within a single split.

- Challenge: Class imbalance or sparse AQI classes after deduplication.
- Solution: Use class-weighted sampling and loss, merge adjacent sparse classes where needed, and report macro metrics alongside accuracy.

- Challenge: Domain shift between India/Nepal images and Philippine conditions (humidity, cloud cover, rain, different backgrounds).
- Solution: Evaluate on a local test set, run few-shot fine-tuning experiments, and inspect Grad-CAM maps for location-specific shortcuts.

- Challenge: Getting reliable ground-truth readings for local photos, since monitoring stations may be far away or sparse.
- Solution: Confirm station availability early, record the distance and time gap for every label, and use a low-cost PM2.5 sensor as a backup if no suitable public source exists.

- Challenge: Cloud, rain, and night conditions that hide haze cues and may skew results.
- Solution: Record weather conditions with each photo, evaluate each condition separately, and use confidence-based abstention for unreliable images.

- Challenge: Google Colab free-tier session limits and idle disconnections interrupting training runs.
- Solution: Use compact, fast-converging backbones (`EfficientNet-B0` and `MobileNetV3-Large`) with FP16 mixed precision, and mount Google Drive to save best checkpoints and training logs after every epoch.
