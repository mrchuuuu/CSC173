
# CSC173 Deep Computer Vision Project Proposal
**Student:** Adrian Raye A. Tan, 2021-0870 
**Date:** 12-09-2026

## 1. Project Title 
FSL Spell: A Deep Learning System for Converting Filipino Sign Language Fingerspelling into Text from Video

## 2. Problem Statement
Many Deaf and hard-of-hearing Filipinos communicate in Filipino Sign Language (FSL), but most hearing people, including many service staff, teachers, and classmates, do not know it. Fingerspelling, where each letter of the alphabet is signed with the hand, is often used to spell names, places, and words that have no sign. A tool that reads fingerspelling from a phone or laptop camera and turns it into text could make these short exchanges easier without needing an interpreter.

Most public work on sign alphabet recognition stops at classifying one still image of one letter. That is not enough for real use, for three reasons. First, a person fingerspelling produces a continuous stream of hand shapes, so the system must decide when a letter has actually been signed, ignoring the transition frames between letters and handling repeated letters such as the "LL" in "HELLO". Second, individual letters will sometimes be misread, and a system that outputs raw letters gives text with errors that a reader has to fix by hand. Third, accuracy on the images of a public dataset is often optimistic. The dataset used here lists 11,700 images, but profiling shows that many of them are near-copies of the same photo (augmented versions and, likely, neighboring frames of the same recording), so a random train/test split puts almost identical images in both sets and inflates the score. The photos also come from a limited set of people, backgrounds, and cameras, so the reported score may not hold for new people recording video with their own phones.

This project addresses these gaps by (1) training an FSL alphabet classifier on a public Kaggle dataset with a duplicate-aware, leakage-free evaluation, (2) building a video pipeline that detects the hand, classifies frames, commits letters only when they are stable, and separates words and sentences using pauses, (3) adding dictionary-based word correction to repair misread letters, and (4) testing the whole system on a small set of self-recorded videos from signers not used in training, so the reported result reflects real use and not only the original dataset.

## 3. Objectives
- Implement a reproducible end-to-end computer vision pipeline in PyTorch covering dataset checking (class counts, near-duplicate detection), duplicate-aware splitting, hand cropping for video frames, training, validation, and evaluation.
- Quantify how much a naive random split inflates accuracy compared with a duplicate-aware split on the Kaggle dataset.
- Train and benchmark a transfer-learning classifier for the 26 FSL alphabet letters, comparing a lightweight backbone (`MobileNetV3-Large`) with `EfficientNet-B0`.
- Use hand detection (MediaPipe) to crop the hand in video frames so that they resemble the close-up hand images of the training set, and measure how much cropping helps compared with feeding the full frame.
- Build a video inference pipeline that reads a clip, classifies the hand in each frame, and commits a letter only when the same prediction stays stable over several frames with sufficient confidence.
- Convert the stream of letters into words and sentences using pause-based boundaries (no hand detected for a set time means a word break or sentence end) and a rule for repeated letters.
- Add dictionary-based word correction (edit distance against a Filipino and English word list) and measure its effect with an ablation (with and without correction).
- Record a small test set of videos from several signers, kept out of training and out of all tuning, plus a few separate development clips used to set the segmentation settings, and measure the gap between performance on the Kaggle test split and on the self-recorded test videos.
- Report the processing speed (frames per second and milliseconds per frame) to show whether the system is fast enough to run in real time on a laptop.
- Use Grad-CAM to check that predictions rely on the hand shape and not on background or other shortcuts.
- (Optional, time permitting) Provide a demo using a Gradio upload app or a local webcam app that loads the trained model.

Evaluation metrics will include accuracy and macro F1-score with a confusion matrix on the Kaggle test split; frame-level and clip-level letter accuracy on the self-recorded videos; character error rate (CER) and word error rate (WER) for the decoded text; and processing speed in FPS. Numeric targets will be set after the initial data profiling.

## 4. Dataset Plan
- Source: [FSL Dataset](https://www.kaggle.com/datasets/japorton/fsl-dataset) on Kaggle (downloaded as `fsl_dataset.zip`, about 140 MB). It contains 11,700 JPEG images of Filipino Sign Language alphabet hand signs in one folder (`Collated`) with one subfolder per letter. Initial profiling of the downloaded copy found:
  - **Balanced on paper:** exactly 450 images in each of the 26 letter folders.
  - **Heavy duplication:** 3,168 file names carry a `_jpg.rf.<hash>` suffix, which is the naming pattern of augmented copies exported by Roboflow. Perceptual hashing (64-bit pHash, grouped within each class) gives about 3,700 groups at a Hamming distance of 4 and about 2,650 groups at a distance of 6, out of 11,700 files. So the number of truly distinct images is likely around 2,600 to 3,700 (roughly 100 to 140 per letter), not 11,700. The final threshold will be chosen by visually checking merged groups.
  - **Close-up hand images with mixed quality:** images are mostly tight crops of one hand, with different skin tones, backgrounds, and lighting, and some blur that looks like webcam frames. Image sizes vary (in a random sample of 300 files, about a quarter were 224x224, about a fifth were around 300x300, and the rest were smaller or irregular). The number of distinct signers is not given in the dataset and will be estimated from the backgrounds and the duplicate groups.
  - **Uneven distinct images per class:** after grouping at distance 6, some letters have far fewer distinct images than others (for example D has about 35 groups and E about 56, while Q has about 190 and Z about 170), so the real class balance is much worse than the 450 per class suggests.
- Classes: 26 classes, the letters A to Z. In a small visual check of sample images, J and Z appear as single still poses in this dataset, so they can be classified from a single frame, but they may not match how the letters are signed with motion. This will be checked against the confusion matrix and stated in the results. If any letter proves too sparse after deduplication, it will be reported separately with its limitations, and class-weighted loss and macro metrics will be used.
- Own test data (self-recorded videos): Short phone videos of several signers fingerspelling a fixed script of about 20 words and 5 to 10 short sentences, using common Filipino and English words. Recording will vary lighting, background, and distance. Each clip will be labeled with its ground-truth text and a signer ID. A few extra development clips, recorded separately from the test clips, are used to set the segmentation settings. The test videos will never be used for training or for tuning settings, so they serve as the real-world test. All signers will give consent, and recordings will be framed on the hands and upper body where possible to avoid collecting identifiable faces.
- Word list: A Filipino and English word list used for dictionary correction. The vocabulary comes from the `wordfreq` Python package, using the English (`en`) and Filipino (`fil`) frequency lists, truncated to the top 10,000 words of each language and merged into one set. The size of the cutoff will be tuned on the development clips, since a larger list gives more wrong "corrections". The test script will be built from words that appear in the list. A separate check will use words that are not in the list, to show how the correction step behaves on out-of-vocabulary words.
- Acquisition: The Kaggle dataset is kept as a zip file (`fsl_dataset.zip`) in Google Drive. At the start of each Colab session, the zip is copied to local disk and extracted, because reading thousands of small files directly from Drive is slow. The dataset is not stored in the code repository (the zip is over GitHub's 100 MB file limit); the repository only contains code, small result tables, figures, and a README with the Kaggle link and setup steps.

## 5. Technical Approach
- Pipeline Sketch:
  1. **Data check and preparation:** count images per class, view samples of every letter, and find near-duplicates with perceptual hashing (`imagehash`). Images are grouped by hash distance within each class, and whole groups are assigned to one split only (stratified, grouped train/validation/test), so that augmented copies and neighboring frames of the same photo never appear in both training and testing. A naive random split is also run to measure how much it inflates accuracy. Because the dataset images are already close-ups of a hand, the hand detector's detection rate on them will be checked (with padding around the image if needed); the detector is mainly needed to crop the video frames so that they resemble the training images.
  2. **Training the letter classifier:** `MobileNetV3-Large` and `EfficientNet-B0` with ImageNet-pretrained weights, Global Average Pooling, and a dropout and linear head for 26 letters. Augmentation includes small rotation, scale, brightness change, blur, and JPEG compression to mimic video frames. Horizontal flip is only used if it does not change the meaning of a letter. Training uses AdamW with a cosine schedule, FP16 mixed precision, early stopping, and checkpoints saved to Drive after every epoch.
  3. **Video inference:** read the clip with OpenCV at about 5 to 10 frames per second, detect and crop the hand, classify the crop, and keep the letter and its confidence. Frames with no hand, low confidence, or heavy motion blur are skipped.
  4. **Letter segmentation:** a letter is committed only when the same prediction holds for N consecutive frames above a confidence threshold. Repeated letters require a brief drop or pause of the hand between them. N and the threshold are chosen using the small set of development clips, never the final test videos. The classifier's own settings (learning rate, epochs, augmentation) are tuned on the Kaggle validation split only.
  5. **Word and sentence construction:** no hand detected for about 1 second marks a word break, and a longer pause (about 2 seconds) marks the end of a sentence.
  6. **Word correction:** each decoded word is compared with the word list by edit distance, and replaced with the closest word only if the distance is below a threshold.
  7. **Output:** an annotated video with the predicted letter on each frame and the final decoded text.
  8. **Explainability:** Grad-CAM heatmaps on correct and incorrect frames, to check that the model looks at the hand shape and not at the background.
- Experiments:
  1. Naive random split vs duplicate-aware grouped split on the Kaggle data (how much accuracy is inflated by leakage).
  2. `MobileNetV3-Large` vs `EfficientNet-B0` on the grouped test split, and full-frame vs hand-cropped input for video frames.
  3. Kaggle test split accuracy vs frame-level and clip-level accuracy on the self-recorded videos, per signer.
  4. Decoded text with and without dictionary correction, measured by CER and WER, including out-of-vocabulary words.
  5. Effect of the stability window N and confidence threshold on CER.
  6. (Optional) Fine-tuning on a few signers' videos and testing on held-out signers, to see how much a small amount of local data reduces the domain gap.
- Model: `MobileNetV3-Large` (primary, for speed and later live use) compared against `EfficientNet-B0`. Model size and inference time per frame will be reported.
- Framework: PyTorch, OpenCV, MediaPipe
- Hardware: Google Colab for training and evaluation; optionally a local laptop for the live demo.

## 6. Expected Challenges & Mitigations
- Challenge: The 11,700 images contain many augmented copies and near-identical frames, so a random split likely leaks test images into training and inflates accuracy. Only about 2,600 to 3,700 images are truly distinct, with some letters much smaller than others.
- Solution: Cluster near-duplicates with perceptual hashing and assign whole groups to one split, report the naive-split score only to show the inflation, use class-weighted loss and macro metrics, and report per-letter results so weak letters are visible.

- Challenge: The Kaggle images come from a limited number of people, backgrounds, and cameras, so test accuracy on the dataset may not transfer to new people.
- Solution: Report a separate test on self-recorded videos from other signers, and use augmentation and hand cropping to reduce dependence on the background.

- Challenge: Domain gap between still photos and video frames (motion blur, compression, different cameras and lighting).
- Solution: Crop the hand in video frames so they resemble the close-up training images, augment training images with blur and compression, skip blurry frames, and report frame-level and clip-level accuracy separately.

- Challenge: Some letters may need motion, or look very similar to other letters, so a single-frame classifier cannot get them right.
- Solution: Check the dataset and confusion matrix early, exclude or separately report motion-based letters, and describe which letter pairs are confused and why.

- Challenge: Fingerspelling has no clear separator between letters or words, and repeated letters look like one long held sign.
- Solution: Use a stability window with a confidence threshold, a pause rule for repeated letters, and no-hand pauses for word and sentence breaks. Tell test signers to follow the pause rule, and report the limitation.

- Challenge: Misread letters produce wrong words.
- Solution: Use dictionary-based correction with a conservative edit-distance threshold, and show with an ablation whether it helps or hurts, including on words not in the list.

- Challenge: Recording and labeling enough test videos in a short time.
- Solution: Start recording on day one, use a fixed short script, label each clip as it is recorded with the text and signer ID, and keep the number of signers and words small but varied.

- Challenge: Live webcam use is hard to run in Colab and has no ground truth for measurement.
- Solution: Make recorded-video evaluation the core result and report FPS to support a "real-time capable" claim. A local webcam or Gradio demo is optional and does not affect the main results.

- Challenge: Google Colab free-tier session limits and idle disconnections interrupting training runs.
- Solution: Use compact, fast-converging backbones with FP16 mixed precision, keep the dataset as a zip in Drive and extract it to local disk each session, and save the best checkpoints and training logs to Drive after every epoch.

## 7. Scope and Limitations
- The system recognizes the FSL fingerspelling alphabet only. It does not recognize whole FSL signs, grammar, or facial expressions, so it is not a full FSL translator and does not replace interpreters or learning FSL.
- Fingerspelling is slow compared with normal signing, so the system is best suited to spelling names, places, and words.
- Results from a small number of recorded signers may not represent all signers, hand sizes, skin tones, and recording conditions. This will be stated in the results.
