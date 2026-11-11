# Industrial Surface Defect Segmentation: Progress Report

Derek | DL/GenAI Project | 5 November 2026

## 1. Task and goal

I am building a segmentation model for grayscale steel-strip images of 128 x 800 pixels with four defect classes (defect\_a to defect\_d). Masks are run-length encoded (1-based, column-major). The competition score is 0.70 x ForegroundDice + 0.20 x FalsePositiveScore + 0.10 x EmptyAccuracy, and my target is 0.65 or higher. A model that predicts nothing for every image scores exactly 0.30, so I use that as the floor.

## 2. What I learned from the data

- The training set has 11,393 images and 45,572 rows (one per image and class). About 84% of image-class pairs are empty.
- Images per class: defect\_c 4,100, defect\_d 1,707, defect\_a 1,081 and defect\_b 313 (2.75%).
- 1,198 images contain more than one class. After decoding the masks I found zero overlapping pixels, so the classes are spatially exclusive.
- I checked the RLE decoding: the longest run ends at pixel 102,395 (canvas size 102,400), and the decoded pixel total matches the RLE length total (10,072,778).
- Cohen's d between each defect and its local background is 0.32 (a), 0.53 (b), 0.37 (c) and -0.05 (d). defect\_d is almost the same brightness as its background, so intensity thresholding cannot find it and texture features are needed.

## 3. Early experiments

**Threshold sweep (5 epochs, ResNet-34 U-Net).** A higher threshold reduced false positives on empty pairs but also reduced foreground Dice. Naive mean Dice kept rising with the threshold (best at 0.9), while the official score fell (best at 0.3, score 0.565). Naive Dice is dominated by the many empty pairs, whereas the official score puts 70% of its weight on foreground Dice.

**Pretrained vs scratch (same settings).** The pretrained model had higher foreground Dice in epoch 1 (0.359 vs 0.241), a lower epoch-5 validation loss (0.134 vs 0.166) and a higher best official score (0.626 at epoch 2 vs 0.471 at epoch 4). Both models later collapsed to almost-empty masks, because my per-image Dice loss rewards empty predictions on empty images. The validation loss kept falling while the score dropped, so I now choose checkpoints by the competition score, not by loss.

**Model size.** The ResNet-34 U-Net has 24,430,532 parameters and the EfficientNet-B0 U-Net has 6,251,328, which is 18,179,204 fewer. Freezing the ResNet-34 encoder leaves 12.9% of the parameters trainable.

## 4. Commits 1 and 2

My first baseline scored 0.329 on the leaderboard, close to the 0.30 all-empty score. For the second commit I trained a pretrained ResNet-34 U-Net with batch-level Dice, score-based checkpointing and a tuned threshold and minimum area, and I expected a score of about 0.55.

A per-class check showed where the score was lost:

| Class | Foreground Dice | Empty accuracy |
| --- | --- | --- |
| defect\_a | 0.00 | 1.00 |
| defect\_b | 0.00 | 1.00 |
| defect\_c | 0.50 | 0.63 |
| defect\_d | 0.51 | 0.86 |

The model never predicted defect\_a or defect\_b. Its highest probability on the validation set was 0.0003 for defect\_a and 0.00006 for defect\_b, so no threshold could recover them. The cause was my Dice term: for a class that is absent from a batch, the loss can only be lowered by predicting nothing, and plain BCE is dominated by background pixels.

## 5. Current model (WandB run: r34-fixed-loss)

I changed the following:

- Dice is computed only for classes present in the batch, and BCE uses a positive-pixel weight of 10, 10, 1 and 3 for classes a to d.
- Images that contain defect\_a or defect\_b are sampled three times as often.
- Training runs for 20 epochs with a cosine learning-rate schedule, and the best checkpoint is chosen by official score.
- Each class gets its own threshold and minimum-area filter, tuned on the validation split.
- Every epoch logs the official score, pixel F1, pixel accuracy, pair F1 and pair accuracy to WandB.

The best epoch was 19 of 20. With the tuned post-processing, the validation results are:

| Metric | Value |
| --- | --- |
| Official score | 0.6701 |
| Pixel F1 | 0.7026 |
| Pixel accuracy | 0.9952 |
| Pair F1 | 0.7462 |
| Pair accuracy | 0.9139 |

Foreground Dice per class is 0.352 (a), 0.365 (b), 0.546 (c) and 0.669 (d), so the two classes that were at zero now work. Some observations:

- Pixel accuracy is misleading here, because over 97% of pixels are background.
- All four classes chose the lowest threshold I offered (0.1), so the best value is probably lower. Low thresholds help because false positives only cost the mean pixel fraction, which is small.
- defect\_c makes up about 57% of the positive pairs, so improving it moves the score the most.
- The score was still improving at epoch 19, so more epochs should help.

## 6. Gap between validation and leaderboard

My validation score is 0.67, but the submission I uploaded scored 0.60. Possible causes are that the thresholds and checkpoint were tuned on the same validation split, that the very low thresholds produce false positives on clean test images, or that the test images differ from the training images. To check, I will compare the share of empty masks in my submission with the roughly 84% empty share in the training data.

## 7. Next steps

1. Extend the tuning grid to lower thresholds (down to 0.02) and smaller minimum areas, then re-check the empty share of the submission.
2. Add test-time flip averaging, which needs no retraining.
3. Train Run 2 (EfficientNet-B0) and Run 3 (a stronger encoder or a from-scratch ResNet-34) with identical settings, and compare the three WandB runs on official score, pixel F1, pair F1 and both accuracies. Then average the probabilities of the checkpoints as an ensemble.
4. Only Run 1 is logged to WandB so far. I will report the earlier experiments in a short table, since they were not logged.
