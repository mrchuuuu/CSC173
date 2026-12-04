
# CSC173 Deep Computer Vision Project Proposal
**Student:** Adrian Raye A. Tan, 2021-0870 
**Date:** 12-04-2026

## 1. Project Title 
Fairness-Aware Classification of Common Skin Rashes Across Diverse Skin Tones Using Deep Learning and Subgroup Mitigation

## 2. Problem Statement
Automated dermatology screening models frequently suffer accuracy drops on brown and dark skin tones because public training benchmarks heavily overrepresent lighter skin and pigmented cancer lesions rather than everyday rashes. Common skin conditions—specifically fungal ringworm, eczema, and dermatitis—occur widely and exhibit overlapping visual textures whose erythema and scaling appear differently across skin pigmentations. Misclassifying fungal ringworm as inflammatory eczema or dermatitis risks inappropriate self-care, such as applying topical steroids that worsen fungal spread, while biased models leave darker-skinned users underserved. This project addresses subgroup performance disparity in multi-class skin rash classification by building and auditing a fairness-aware deep learning pre-screener evaluated across Fair, Brown, and Black skin tones.

## 3. Objectives
- Implement a reproducible end-to-end computer vision pipeline in PyTorch covering perceptual-hash deduplication, leakage-free stratified splitting, tone-preserving preprocessing, training, validation, and subgroup evaluation.
- Train and benchmark a standard transfer-learning baseline against a fairness-mitigated model using inverse-frequency `(skin_tone x class)` weighted sampling and balanced loss functions.
- Achieve strong overall and subgroup classification performance (targeting at least 80% macro F1-score while minimizing Equal Opportunity Difference and maximizing worst-group recall across `Fair`, `Brown`, and `Black` skin tones).
- Integrate Grad-CAM visual explainability to verify that model predictions focus on lesion morphology rather than background skin pigmentation.

## 4. Dataset Plan
- Source: [Comprehensive Skin Rash Image Dataset](https://www.kaggle.com/datasets/haonanchn2323/skinrash) on Kaggle (exact image count and per-subgroup totals to be profiled during initial EDA).
- Classes: 3 target rash classes (`Dermatitis`, `Eczema`, `Ringworm`) stratified across 3 skin-tone groups (`Fair`, `Brown`, `Black`), creating 9 `(Skin Tone x Condition)` evaluation subgroups.
- Acquisition: Programmatic download inside Google Colab via the Kaggle API (`kagglehub` / Kaggle CLI), followed by perceptual-hash (`imagehash`) deduplication before constructing leakage-free `train`, `validation`, and `test` splits.

## 5. Technical Approach
- Architecture Sketch:
  1. Input & Preprocessing: Resize RGB images to `224x224`; apply tone-preserving geometric augmentations (random flips, rotations, affine crops) without hue or brightness jitter.
  2. Feature Extraction & Classification: Pre-trained CNN backbone (`EfficientNet-B0` / `MobileNetV3-Large`) -> Global Average Pooling -> Dropout + Linear 3-class head (`Dermatitis`, `Eczema`, `Ringworm`).
  3. Fairness & Explainability Layer: Inverse-frequency subgroup sampler + Focal/Weighted Cross-Entropy loss during training -> per-skin-tone Recall, Equal Opportunity Difference (EOD), and Grad-CAM heatmaps during evaluation.
- Model: Fine-tuned `EfficientNet-B0` (primary) compared against `MobileNetV3-Large` (lightweight baseline) using ImageNet-pretrained weights.
- Framework: PyTorch
- Hardware: Google Colab

## 6. Expected Challenges & Mitigations
- Challenge: Small or imbalanced subgroup sample counts across the 9 `(Skin Tone x Condition)` combinations.
- Solution: Apply tone-preserving geometric data augmentation, transfer learning from ImageNet weights, and inverse-frequency subgroup sampling to prevent majority skin tones from dominating gradient updates.

- Challenge: Near-duplicate images across aggregated public dermatology sources causing train/test leakage.
- Solution: Cluster and deduplicate images using perceptual hashing (`imagehash`) prior to splitting so duplicate or near-identical crops remain strictly inside a single split.

- Challenge: Standard color augmentations distorting melanin and redness cues needed to distinguish rashes on darker skin.  
- Solution: Disable aggressive color/hue jittering and inspect Grad-CAM saliency maps across all three skin tones to confirm the model attends to lesion borders and texture.

- Challenge: Google Colab free-tier session limits and idle disconnections interrupting training runs.
- Solution: Use compact, fast-converging backbones (`EfficientNet-B0` and `MobileNetV3-Large`) with FP16 mixed precision and mount Google Drive to save best checkpoints and training logs after every epoch.