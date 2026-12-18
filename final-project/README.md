# FSL Spell: Converting Filipino Sign Language Fingerspelling into Text from Video

**CSC173 Deep Computer Vision · Final Project**  
**Author:** Adrian Raye A. Tan, 2021-0870  
**Notebook:** `FSL_Spell.ipynb` (Google Colab)

**Presentation Link:** https://drive.google.com/file/d/1yuJh728lhm-Vy9zZu_sZEbZyyC9-RYO7/view?usp=sharing

FSL Spell reads Filipino Sign Language (FSL) fingerspelling from video and turns it into text. It finds the hand in each frame with MediaPipe, classifies the letter with a fine-tuned EfficientNet-B0, joins stable letters into words and sentences, and fixes misread words with an English + Filipino dictionary.

## Results at a glance

| Result | Value |
|---|---|
| Kaggle test accuracy (duplicate-aware split, EfficientNet-B0) | **0.9975** (398 of 399) |
| Kaggle test macro-F1 | 0.9972 |
| Naive-split test images with a near-copy in training | 85.4% |
| Accuracy gained from that leakage | +0.14 points (0.9989 vs 0.9975) |
| Own video, letter clip: frame accuracy with hand crop | **0.846** |
| Same clip on the full frame (no crop) | 0.077 |
| Speed (MediaPipe + classifier) | 13.6 FPS on CPU, 24.5 FPS on a T4 GPU |

The Kaggle test is nearly solved, so the real test is self-recorded video. Only three clips have been recorded so far, so the video numbers are a pipeline check, not final results.

## Pipeline

| Step | Notebook section | What happens |
|---|---|---|
| 1 | §2 | Load the Kaggle zip from Drive, index and check 11,700 images |
| 2 | §3 | Perceptual-hash deduplication and a split by duplicate group |
| 3 | §4 | MediaPipe hand detection study and crop calibration |
| 4 | §5–6 | Augment and fine-tune MobileNetV3-Large and EfficientNet-B0 |
| 5 | §7 | Evaluate on the Kaggle test split and export the primary model |
| 6 | §8 | Video: OpenCV frames → hand crop → letter + confidence |
| 7 | §9 | Decoder: letters → words → sentences, plus dictionary correction |
| 8 | §10 | Evaluate on self-recorded videos |
| 9 | §11–12 | Grad-CAM, speed, export and the local app |

## Dataset

- **Source:** [FSL Dataset](https://www.kaggle.com/datasets/japorton/fsl-dataset) on Kaggle: 11,700 JPEG images, 26 letters (A–Z), exactly 450 per letter.
- **Augmented copies:** 3,168 files (27%) have Roboflow-style `_jpg.rf.` names.
- **Image sizes:** mixed; most common 224×224 (3,198), 300×300 (1,298), 299×300 (705); widths 101–318 px.

![One sample per letter](images/dataset_sample.png)

### Near-duplicates

Every image gets a 64-bit perceptual hash (pHash). Images of the same letter within a Hamming distance of 6 form one duplicate group.

| pHash distance | Distinct groups | Fewest per letter | Median | Most |
|---|---|---|---|---|
| 0 | 8,475 | 238 | 328 | 413 |
| 2 | 5,317 | 99 | 200 | 347 |
| 4 | 3,723 | 47 | 143 | 249 |
| **6 (used)** | **2,652** | **35 (D)** | **98** | **191 (Q)** |
| 8 | 1,829 | 22 | 67 | 154 |
| 10 | 1,144 | 19 | 40 | 105 |

![Files vs distinct images per letter](images/distinct_groups.png)

Across letters, 874 pairs are within distance 6, mostly V/W (248), B/F (206), M/N (183) and R/U (127). None have identical hashes, so these are look-alike hand shapes, not mislabelled files.

### Splits

| Split | Train | Val | Test |
|---|---|---|---|
| Grouped (main) | 8,057 | 399 | 399 |
| Naive random (leakage check only) | 8,190 | 1,755 | 1,755 |

The grouped split assigns whole duplicate groups (70/15/15% per letter) to one split; validation and test keep one image per group. Every letter appears in every split; the smallest test letter is D with 5 images.

### Hand detection

MediaPipe Hand Landmarker (Tasks API, MediaPipe 1.3.0) on 520 dataset images (20 per letter):

- Detection rate: 89.6% raw, **99.6%** with a 50% padded border (M and S: 55% → 100%).
- Video crop scale calibrated from the dataset: **1.38**.
- Blur threshold: 8.7 (Laplacian variance; dataset median 43.0).

![Hand detection examples](images/hand_detection.png)

## Training

- **Backbones:** MobileNetV3-Large and EfficientNet-B0, ImageNet-pretrained, fully fine-tuned, dropout 0.3 + 26-way head.
- **Augmentation:** random resized crop (75–100%), rotation ±12°, colour jitter, Gaussian blur (30%), JPEG compression (40%). Horizontal flip off.
- **Optimisation:** AdamW (lr 3e-4, weight decay 1e-4), cosine schedule, class-weighted cross-entropy with label smoothing 0.1, batch 64, 224×224, mixed precision on a Tesla T4.
- **Early stopping:** validation macro-F1, patience 5, maximum 20 epochs. Checkpoints saved to Google Drive every epoch.

![Training curves](images/training_curves.png)

| Run | Epochs run | Best epoch | Val acc | Val macro-F1 | Test acc | Test macro-F1 | Size |
|---|---|---|---|---|---|---|---|
| MobileNetV3-Large, grouped | 10 | 5 | 0.987 | 0.9888 | 0.9975 | 0.9982 | 17.2 MB |
| **EfficientNet-B0, grouped (primary)** | 10 | 5 | 0.995 | 0.9949 | **0.9975** | 0.9972 | 16.5 MB |
| MobileNetV3-Large, naive | 12 | 7 | 0.999 | 0.9994 | 0.9989 | 0.9989 | 17.2 MB |

The primary model was chosen by validation macro-F1. Both backbones made exactly one test error.

## Results on the Kaggle test split

### Leakage

| Split (MobileNetV3-Large) | Test acc | Test macro-F1 |
|---|---|---|
| Naive random split | 0.9989 | 0.9989 |
| Duplicate-aware grouped split | 0.9975 | 0.9982 |
| Inflation | +0.0014 | +0.0007 |

85.4% of the naive test images have a near-copy in training, yet accuracy rises only 0.14 points: a ceiling effect. The benchmark is saturated, so it can't separate the backbones or show performance on new signers.

### Per-letter (EfficientNet-B0)

24 of 26 letters scored 1.000 precision and recall.

| Letter | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| M | 0.917 | 1.000 | 0.957 | 11 |
| J | 1.000 | 0.944 | 0.971 | 18 |
| Other 24 letters | 1.000 | 1.000 | 1.000 | 5–29 |

![Confusion matrix](images/confusion_matrix.png)

The only error was one J predicted as M:

![Misclassified test image](images/misclassified.png)

## Video pipeline and decoding

- **Frames:** OpenCV keeps about 8 frames per second.
- **Per frame:** MediaPipe finds the hand → square crop at scale 1.38 → skip if blurrier than 8.7 → EfficientNet-B0 returns letter, confidence and top 3.
- **Decoder rules:** a letter is committed after N stable frames above a confidence threshold; the same letter repeats only after the hand drops ≥ 0.25 s; no hand for the word pause adds a space; 2 s ends the sentence.
- **Decoder unit tests:** all 10 passed (two letters, flicker, long hold, double letter, short drop, transitions, too few frames, word pause, sentence pause, low confidence).
- **Dictionary correction:** [wordfreq](https://pypi.org/project/wordfreq/) English + Filipino, top 5,000 words each (8,669 words, A–Z only). Words of 3–5 letters are corrected within 1 edit, longer ones within 2; 1–2 letter words are never changed.

| Decoded | Corrected | Note |
|---|---|---|
| SALAMT | SALAMAT | one deletion |
| MAGANDNG | MAGANDANG | one deletion |
| KUMUSTA, MAHAL | unchanged | already words |
| PO | PO | short words untouched |
| XQZW | XQZW | nothing close |
| HELO | HELP | tie with HELLO; more frequent word wins |

## Results on self-recorded videos

| Clip | Type | Text | Signer | Split |
|---|---|---|---|---|
| `signer1_A.mp4` | letter | A | signer1 | test |
| `signer1_hello.mp4` | text | HELLO | signer1 | test |
| `signer2_salamat_po.mp4` | text | SALAMAT PO | signer2 | dev |

**Letter clip (A):**

| Input | Hand found | Frame accuracy | Clip accuracy |
|---|---|---|---|
| Hand crop | 52% of 25 analysed frames | 0.846 | 1.0 |
| Full frame | 52% of 25 analysed frames | 0.077 | 0.0 |

**Decoder tuning (dev clip):** 4 stable frames, confidence 0.4, word pause 0.75 s, sentence pause 2.0 s, repeat gap 0.25 s, 5,000 words per language. Best dev CER 0.7, with many settings tied.

**Text clip (HELLO):**

| Output | Decoded | CER | WER |
|---|---|---|---|
| Results table (§10e) | `H E O` | 0.6 | 3.0 |
| Annotated video (§10f) | `H E L L O` | — | — |

![Annotated HELLO clip](images/annotated_hello.png)

In the annotated video every letter is read (H 0.93, E 0.94, L 0.79, L 0.82, O 0.87), including the double L. A space was added after every letter because the hand left the frame for longer than the 0.75 s word pause. The two cells disagree on the same clip, most likely because §10e used stale cached frames from an earlier recording.

**Kaggle vs own video:**

| Level | Score |
|---|---|
| Kaggle grouped test (single images) | 0.9975 |
| Own video: frame-level letter accuracy | 0.8462 |
| Own video: clip-level letter accuracy | 1.0000 |
| Own video: 1 − CER (corrected text) | 0.4000 |

## Grad-CAM and speed

![Grad-CAM](images/gradcam.png)

Grad-CAM heatmaps concentrate on the fingers and knuckles, including on the misclassified J, so predictions rely on hand shape rather than background. (Spot check: the correct examples shown are all the letter A.)

| Device | Hand detection | Classification | Total per frame | FPS |
|---|---|---|---|---|
| GPU (Tesla T4) | 24.96 ms | 15.88 ms | 40.84 ms | 24.5 |
| CPU (Colab runtime) | 24.20 ms | 49.57 ms | 73.77 ms | 13.6 |

Both are above the 8 frames per second the pipeline analyses. EfficientNet-B0 has 4.04 M parameters (16.5 MB).

## App

I built an app that uses the fingerspelling detector. It runs on the files exported in §12a.

[Add: how the app works, how to run it, and a screenshot.]

Exported files (`MyDrive/fsl_project/export/`): `best.pt`, `classes.json`, `model_info.json`, `calibration.json`, `decoder.json`, `fsl_core.py`, `hand_landmarker.task`, `app.py`, `requirements.txt`.

To run the exported webcam app locally:

```bash
pip install -r requirements.txt
python app.py            # --mirror if your webcam flips the image; q = quit, c = clear
```

## How to run the notebook

1. Open `FSL_Spell.ipynb` in Google Colab and choose **Runtime → Change runtime type → T4 GPU** (training only; everything after training also runs on CPU).
2. Download the [FSL Dataset](https://www.kaggle.com/datasets/japorton/fsl-dataset) and put the zip at `MyDrive/fsl_project/fsl_dataset.zip`. If it's missing, §2 tries `kagglehub` and saves a zip to Drive.
3. Run all cells. Checkpoints, hashes and per-frame predictions are cached in Drive, so a rerun after a disconnect skips finished work.
4. For your own videos, put the clips in `MyDrive/fsl_project/videos/` with a `labels.csv`:

```
filename,type,text,signer,split
signer1_A.mp4,letter,A,signer1,test
signer1_hello.mp4,text,HELLO,signer1,test
signer2_salamat_po.mp4,text,SALAMAT PO,signer2,dev
```

`type` is `letter` (one held letter) or `text` (a word or sentence); `split` is `dev` (decoder tuning only) or `test` (scored once). Without `labels.csv`, §10 runs on synthetic clips as a pipeline check.

Drive layout created by the notebook:

```
MyDrive/fsl_project/
  fsl_dataset.zip
  videos/        your clips + labels.csv
  cache/  ckpt/  best/  results/  figs/  export/  models/
```

The dataset zip (about 140 MB) is not stored in this repository because it is over GitHub's 100 MB file limit.

## Limitations

- **Few own videos:** one letter clip, one test text clip and one dev clip.
- **Word spacing:** gaps between letters longer than the 0.75 s word pause become spaces (WER 3.0 on HELLO).
- **Stale cache:** the §10e HELLO table disagrees with the §10f video; delete `cache/frames/` and rerun §10.
- **Saturated benchmark:** 398 of 399 on Kaggle; some letters have only 5 test images.
- **Dictionary trade-off:** names and rare words can be "fixed" wrongly (HELO → HELP).
- **Alphabet only:** no whole FSL signs, grammar or facial expressions.

## Next steps

- Delete `cache/frames/` and rerun §10.
- Re-record with the hand kept in view between letters, or tune longer word pauses.
- Record all 26 letters and 10–20 words from 2 or more signers, plus separate dev clips.
- Report final frame/clip accuracy and CER/WER with and without correction and cropping.

## Acknowledgements

- Dataset: [FSL Dataset](https://www.kaggle.com/datasets/japorton/fsl-dataset) on Kaggle.
- Hand detection: [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker).
- Word lists: [wordfreq](https://pypi.org/project/wordfreq/).
- Models: torchvision MobileNetV3-Large and EfficientNet-B0 with ImageNet weights.
