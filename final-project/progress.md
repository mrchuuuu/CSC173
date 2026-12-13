# CSC173 Deep Computer Vision Project Progress Report
**Student:** Adrian Raye A., 2021-0870  
**Date:** 12-13-2026  
**Repository:** https://github.com/mrchuuuu/CSC173/tree/main/final-project


## 📊 Current Status
| Milestone | Status | Notes |
|-----------|--------|-------|
| Dataset Preparation | ✅ Completed | 11,700 images checked, near-duplicates grouped (2,652 distinct groups), leakage-free splits built |
| Hand Detection Check | ✅ Completed | MediaPipe found the hand in 99.6% of sampled dataset images (with padding); video crop scale calibrated to 1.38 |
| Initial Training | ✅ Completed | 3 runs trained with early stopping (10, 10 and 12 epochs) |
| Baseline Evaluation | ✅ Completed | Kaggle grouped test: 0.9975 accuracy for both backbones (398 of 399 images) |
| Model Export | ✅ Completed | Primary model (EfficientNet-B0) exported with its class list, crop calibration and decoder settings |
| Video Pipeline and Decoding | ✅ Completed | Video inference runs at 8 analysed frames per second; all 10 decoder unit tests passed |
| Own Video Evaluation | ⏳ In Progress | First 3 self-recorded clips (2 signers) evaluated; more clips needed and the text-clip results need a re-run (see Challenges) |
| Grad-CAM and Speed | ✅ Completed | Grad-CAM focuses on the hand; 13.6 FPS on CPU, 24.5 FPS on GPU |
| Fingerspelling App | ✅ Completed | App built on top of the fingerspelling detector (see section 4) |

## 1. Dataset Progress
- **Source:** [Filipino Sign Language Dataset](https://www.kaggle.com/datasets/japorton/fsl-dataset) on Kaggle
- **Total images:** 11,700 (450 per letter)
- **Augmented copies:** 3,168 files (27%) have Roboflow-style `_jpg.rf.` names
- **Truly distinct images:** 2,652 duplicate groups at a pHash Hamming distance of 6 or less (out of 11,700 files). Distinct groups per letter range from 35 (D) to 191 (Q), median 98.

**Duplicate threshold sweep:**
| pHash distance | Distinct groups | Fewest per letter | Median per letter | Most per letter |
|---|---|---|---|---|
| 0 | 8,475 | 238 | 328 | 413 |
| 2 | 5,317 | 99 | 200 | 347 |
| 4 | 3,723 | 47 | 143 | 249 |
| 6 (used) | 2,652 | 35 | 98 | 191 |
| 8 | 1,829 | 22 | 67 | 154 |
| 10 | 1,144 | 19 | 40 | 105 |

- **Train/Val/Test split:** 70%/15%/15% of the duplicate groups within each letter, so copies of the same photo never appear in two splits.
  - Grouped split: 8,057 training images, 399 validation images, 399 test images (validation and test keep one image per group).
  - Naive random split (for the leakage comparison only): 8,190 / 1,755 / 1,755 images. 85.4% of its test images have a near-duplicate in its training set.
- **Classes implemented:** 26 classes, the letters A to Z. The smallest grouped test letter is D with 5 images; the largest is Q with 29.
- **Image sizes:** mixed; most common are 224x224 (3,198 images), 300x300 (1,298) and 299x300 (705). Widths range from 101 to 318 pixels.
- **Cross-letter check:** 874 pairs of images with different letters are within pHash distance 6, mostly V/W (248), B/F (206), M/N (183) and R/U (127). None have identical hashes, so there is no sign of mislabeled duplicates; these are look-alike hand shapes.
- **Preprocessing applied:** Resize to 224x224, ImageNet normalization. Training augmentation: random resized crop (scale 0.75 to 1.0), rotation up to 12 degrees, color jitter (brightness, contrast, saturation, hue), Gaussian blur (30% of images), JPEG compression (40% of images). Horizontal flip is off.

**Sample data preview:**
![Dataset Sample](images/dataset_sample.png)

**Files vs truly distinct images per letter:**
![Distinct Groups](images/distinct_groups.png)

**Hand detection (for cropping video frames):**
- Detection rate on 520 dataset images (20 per letter): 89.6% raw, 99.6% with a 50% padded border. The lowest raw rates were M and S (55%), which padding raised to 100%.
- Video crop scale calibrated from the dataset: 1.38. Blur threshold set automatically to 8.7 (dataset median 43.0).

![Hand Detection](images/hand_detection.png)

**Self-recorded videos (own test data):**
| Clip | Type | Text | Signer | Split |
|------|------|------|--------|-------|
| `signer1_A.mp4` | letter | A | signer1 | test |
| `signer1_hello.mp4` | text | HELLO | signer1 | test |
| `signer2_salamat_po.mp4` | text | SALAMAT PO | signer2 | dev |

The dev clip (signer2) is used only to tune the decoder; the test clips (signer1) are scored once. The two groups use different signers.

## 2. Training Progress

All runs used ImageNet-pretrained weights, AdamW (learning rate 3e-4), cosine schedule, batch size 64, mixed precision on a Tesla T4, label smoothing 0.1, class-weighted cross-entropy, and early stopping on validation macro-F1 (patience 5, maximum 20 epochs). Each epoch took about 73 to 81 seconds. All layers were fine-tuned (none frozen).

**Training Curves**
![Training Curves](images/training_curves.png)

**Current Metrics (best saved epoch of each run):**
| Run | Epochs run | Best epoch | Train loss | Val accuracy | Val macro-F1 | Test accuracy | Test macro-F1 |
|-----|-----------|-----------|-----------|--------------|--------------|---------------|---------------|
| MobileNetV3-Large, grouped split | 10 | 5 | 0.658 | 0.987 | 0.9888 | 0.9975 | 0.9982 |
| EfficientNet-B0, grouped split | 10 | 5 | 0.660 | 0.995 | 0.9949 | 0.9975 | 0.9972 |
| MobileNetV3-Large, naive split | 12 | 7 | 0.642 | 0.999 | 0.9994 | 0.9989 | 0.9989 |

The training loss levels off around 0.63 to 0.66 instead of going to zero because of label smoothing.

**Model size:** MobileNetV3-Large 4.24 M parameters (17.2 MB); EfficientNet-B0 4.04 M parameters (16.5 MB).

**Leakage comparison (MobileNetV3-Large):**
| Split | Test accuracy | Test macro-F1 |
|-------|---------------|---------------|
| Naive random split | 0.9989 | 0.9989 |
| Duplicate-aware grouped split | 0.9975 | 0.9982 |
| Inflation | +0.0014 | +0.0007 |

Even though 85.4% of the naive test images have a near-copy in training, the score only rises by 0.14 points, because the model is already close to 100% on unseen images.

**Primary model:** EfficientNet-B0 (selected automatically by the best validation macro-F1). Exported to `export/best.pt` with `classes.json`, `model_info.json`, `calibration.json` and `decoder.json`.

**Per-letter results (EfficientNet-B0, grouped test):** 24 of 26 letters scored 1.000 precision and recall. Macro precision 0.9968 and macro recall 0.9978 (averaged from the per-letter table).
| Letter | Precision | Recall | F1 | Support |
|--------|-----------|--------|----|---------|
| M | 0.917 | 1.000 | 0.957 | 11 |
| J | 1.000 | 0.944 | 0.971 | 18 |
| All other letters | 1.000 | 1.000 | 1.000 | 5 to 29 |

**Confusion matrix:**
![Confusion Matrix](images/confusion_matrix.png)

The only error on the grouped test split was one J predicted as M:

![Misclassified](images/misclassified.png)

**Grad-CAM (EfficientNet-B0):** on the sampled test images, the heatmaps concentrate on the fingers and knuckles rather than the background, including on the one misclassified J. (The four correct examples shown are all the letter A, so this is a small check, not a full analysis.)

![Grad-CAM](images/gradcam.png)

## 3. Video Pipeline, Decoding and Own-Video Results

**Video inference:** OpenCV reads each clip at 8 analysed frames per second. MediaPipe finds the hand, the frame is cropped with the calibrated scale (1.38), blurry crops are skipped, and EfficientNet-B0 predicts the letter and its confidence.

**Decoder unit tests:** all 10 passed (two letters, flicker, long hold, double letter after a short drop, drop too short to repeat, transition frames, too few frames, word pause, sentence pause, low confidence).

**Dictionary correction (`wordfreq`, English + Filipino):** examples from the notebook: `SALAMT → SALAMAT`, `MAGANDNG → MAGANDANG`, `KUMUSTA` and `MAHAL` kept, `PO` kept (short words are never changed), `XQZW` kept (nothing close). `HELO → HELP` because HELP and HELLO are both one edit away and HELP is more frequent.

**Decoder tuning on the dev clip (signer2, SALAMAT PO):**
- Chosen settings: 4 stable frames, confidence threshold 0.4, word pause 0.75 s, sentence pause 2.0 s, repeat gap 0.25 s.
- Best dev CER before correction: 0.7. Several settings tied at 0.7.
- Vocabulary size: 5,000, 10,000 and 20,000 words per language all gave dev CER 0.7 after correction; 5,000 per language was kept (8,669 words in total).

**Letter clip (signer1, A):**
| Input | Hand found | Frame-level accuracy | Clip-level accuracy |
|-------|-----------|----------------------|---------------------|
| Hand crop | 52% of analysed frames | 0.846 | 1.0 |
| Full frame | 52% of analysed frames | 0.077 | 0.0 |

The hand is only in view for part of the clip, which is why it is found in 52% of frames. Cropping the hand is what makes the video frames usable: without it, frame accuracy drops from 0.846 to 0.077.

**Text clip (signer1, HELLO):**
| Output | Text | CER | WER |
|--------|------|-----|-----|
| Results table (cell 10e) | `H E O` | 0.6 | 3.0 |
| Annotated video (cell 10f) | `H E L L O` | — | — |

The two cells disagree on the same clip, so the results table needs to be re-run (see Challenges). In both, a space was added between every letter, which is why WER is 3.0. Dictionary correction did not change the output, and hand crop vs full frame gave the same CER on this clip.

![Annotated HELLO clip](images/annotated_hello.png)

**Kaggle vs own video:**
| Level | Accuracy |
|-------|----------|
| Kaggle grouped test (single images) | 0.9975 |
| Own video: frame-level letter accuracy | 0.8462 |
| Own video: clip-level letter accuracy | 1.0000 |
| Own video: 1 − CER (corrected text) | 0.4000 |

These video numbers come from only one letter clip and one text clip, so they show that the pipeline works but are not yet reliable results.

**Speed (EfficientNet-B0 + MediaPipe):**
| Device | Hand detection | Classification | Total per frame | FPS |
|--------|---------------|----------------|-----------------|-----|
| GPU (Tesla T4) | 24.96 ms | 15.88 ms | 40.84 ms | 24.5 |
| CPU | 24.20 ms | 49.57 ms | 73.77 ms | 13.6 |

At 13.6 FPS on CPU, the system is fast enough to analyse the 8 frames per second the pipeline uses.

## 4. Fingerspelling App
I built an app that uses the fingerspelling detector.

The notebook's export step (section 12a) produced the files the app runs on: `best.pt`, `classes.json`, `model_info.json`, `calibration.json`, `decoder.json`, `fsl_core.py`, `hand_landmarker.task`, `app.py` and `requirements.txt`.

[Add: how the app works, how to run it, and a screenshot]

## 5. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| Many near-duplicate images (27% augmented copies; 85.4% of a random split's test set has a near-copy in training) | ✅ Fixed | Grouped images by perceptual hash and assigned whole groups to one split; kept a naive split only to measure leakage |
| Uneven number of distinct images per letter (35 groups for D vs 191 for Q) | ⏳ Ongoing | Class-weighted loss, macro-F1, and per-letter support reported next to each score (D has only 5 test images) |
| Look-alike letters (V/W, B/F, M/N, R/U) have very similar image hashes | ✅ Checked | No identical cross-letter hashes; the model made no errors on these pairs in the test split |
| MediaPipe missed the hand in some close-up images (raw detection 89.6%; 55% for M and S) | ✅ Fixed | Added a padded border before detection, raising the rate to 99.6% |
| Newer MediaPipe (1.3.0) no longer includes the old `mp.solutions.hands` interface | ✅ Fixed | Used the Tasks API (`HandLandmarker`) with the downloaded `hand_landmarker.task` model |
| Kaggle test is saturated (398 of 399 correct), so it cannot tell the two backbones apart or show real-world performance | ⏳ Ongoing | Testing on self-recorded videos from new signers (section 10) |
| Full video frames are classified poorly (frame accuracy 0.077 on the A clip) | ✅ Fixed | Hand crop with the calibrated scale raises it to 0.846 |
| The results table and the annotated video disagree on the HELLO clip (`H E O` vs `H E L L O`) | ⏳ Ongoing | Likely stale saved predictions from an earlier version of the clip; delete `cache/frames/` and re-run section 10 |
| A space is added between every letter in text clips (WER 3.0 on HELLO) | ⏳ Ongoing | The hand leaves the frame between letters, longer than the 0.75 s word pause; re-record keeping the hand in view, or tune with longer word pauses |
| Too few own videos (1 letter clip, 1 test text clip, 1 dev clip) | ⏳ Ongoing | Record more letter and word/sentence clips from more signers |
| Colab disconnected and the free T4 GPU usage limit was reached | ✅ Handled | Checkpoints were saved to Google Drive every epoch, so all three runs are kept; the remaining steps do not need training and can run on CPU |

## 6. Next Steps (Before Final Submission)
- [x] Export the primary model (section 7c)
- [x] Run the video pipeline and the decoder tests (sections 8 and 9)
- [x] Grad-CAM and speed measurement (section 11)
- [x] Export the local webcam app and results (section 12)
- [x] Build an app that uses the fingerspelling detector
- [ ] Decide the primary model: EfficientNet-B0 (chosen by validation macro-F1) or MobileNetV3-Large (named in the proposal); both scored 0.9975 on the test split
- [ ] Delete `cache/frames/` and re-run section 10 so the HELLO results match the annotated video
- [ ] Fix the word-break issue (re-record with the hand kept in view, or tune with longer word pauses)
- [ ] Record more clips: letter clips for all 26 letters and about 10 to 20 word/sentence clips from 2 or more signers, plus separate dev clips
- [ ] Re-run section 10 for final frame-level and clip-level accuracy, CER and WER, with and without correction and hand cropping
- [ ] Record 5-min demo video
- [ ] Write complete README.md with results
