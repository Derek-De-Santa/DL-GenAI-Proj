# Industrial Surface Defect Detection and Pixel-Level Segmentation: Final Project Report

**Author:** Divyansh Verma
**Course:** Deep Learning & Generative AI Project  
**Competition:** Industrial Surface Defect Detection (Kaggle)  
**Date:** 19 November 2026  

---

## ABSTRACT

This project builds an automatic inspection system for industrial surface images. For every image it must find anomalies of four types (defect_a to defect_d) and mark the exact pixels each one covers. Submissions are scored by a weighted metric: 70% foreground Dice, 20% false positive score and 10% empty prediction accuracy. I compare three U-Net style segmentation models on one validation split that keeps near-duplicate images together. The first is a small U-Net trained from scratch. The second uses a pretrained EfficientNet-B3 encoder with an extra presence head. The third is my own design: a pretrained ResNet-34 encoder, scSE attention in the decoder and a loss that computes Dice per image-class pair, as the metric does. Each decision rule (presence gate, pixel threshold, minimum mask size) is tuned per class, and predictions use flip test-time augmentation. On validation the official score was 0.692 for the scratch model, 0.738 for the pretrained model and 0.754 for my own model. The best model scored 0.661 on the public leaderboard, so validation overestimated test performance. I discuss possible reasons, mainly the test set being less similar to the training set and the tuned decision rule being recall-heavy.

## INTRODUCTION

Surface defect inspection is a common quality control task in manufacturing. Deciding whether an image contains a defect is not enough here. The model must also say which type it is and which pixels it covers, which makes this a multi-class semantic segmentation problem with strong class imbalance. Defects vary in size, shape, position, contrast and number of occurrences, and a single image can contain several defect types or several separate regions of the same type.

The metric shapes the whole approach. About 84% of image-class pairs contain no defect, so a model that predicts nothing already scores 0.30. Almost everything above that comes from segmenting real defects accurately. A missed defect costs about 19 times more than a false alarm on a clean pair, so the models should lean towards recall.

The goal of this project is to build three different models for this task and compare them fairly: a model built from scratch, a model using transfer learning from a pretrained network, and a model of my own design that tries to improve on the other two. All models share the same data pipeline, validation split, metric code, test-time augmentation and decision rule tuning, so the differences in score come from the models and not from the setup. All runs are tracked with Weights and Biases, and the final submission is generated from the model with the best validation score.

## EXPLORATORY DATA ANALYSIS

Dataset
- The training set has 11,393 images and 45,572 rows (one per image and class). About 84% of image-class pairs are empty.
- Images per class: defect\_c 4,100, defect\_d 1,707, defect\_a 1,081 and defect\_b 313 (2.75%).
- 1,198 images contain more than one class. After decoding the masks I found zero overlapping pixels, so the classes are spatially exclusive.
- I checked the RLE decoding: the longest run ends at pixel 102,395 (canvas size 102,400), and the decoded pixel total matches the RLE length total (10,072,778).
- Cohen's d between each defect and its local background is 0.32 (a), 0.53 (b), 0.37 (c) and -0.05 (d). defect\_d is almost the same brightness as its background, so intensity thresholding cannot find it and texture features are needed.

Class balance. In the validation split, 84% of image-class pairs have no defect. The classes also differ strongly in size. Their share of all training pixels is 0.066% for defect_a, 0.019% for defect_b, 1.953% for defect_c and 1.029% for defect_d. So defect_a and defect_b are both rare and very small, while defect_c and defect_d cover much more area. The four classes never overlap at the pixel level, so each pixel belongs to at most one defect type. defect_d has almost the same brightness as its background, which makes it hard to see even though it covers a large area.

Consequences for the loss. With so few foreground pixels, plain cross-entropy is dominated by background. I give each class a positive weight of sqrt((1 - f) / f), where f is its pixel share, clipped between 1 and 20. This gives weights of 20.0 for defect_a, 20.0 for defect_b, 7.1 for defect_c and 9.8 for defect_d. I also sample images that contain defect_a or defect_b three times as often during training.

Near-duplicate images. To check whether a random validation split would be fair, I compared how similar each training image is to its closest other training image with how similar each test image is to its closest training image. Similarity is the correlation between downsized, brightness-centred versions of the images. The median similarity is 0.896 within the training set but only 0.855 from test to train. About 4.2% of training images have a near-identical neighbour (similarity above 0.99), against only 0.2% of test images. A random split would therefore place near-copies of validation images in the training set and give optimistic scores.

Validation split. To avoid this, I link images whose similarity is above a threshold into groups and never split a group between training and validation. The threshold starts at 0.98 and is raised until no group holds more than 2% of the images. At 0.98 the largest group has 323 images, which is too large, and at 0.99 it has 86, which is accepted and gives 10,982 groups. A stratified group split keeps the mix of defect combinations balanced and gives 9,207 training images and 2,186 validation images. The median similarity from validation to training is 0.884, closer to the test value of 0.855 than a random split would give, but still slightly higher. This remaining difference is one possible reason why validation scores are higher than leaderboard scores.

---

## Dataset Description
The dataset comprises $11{,}393$ labeled training images ($45{,}572$ image-class rows in train.csv) and $3{,}000$ unlabeled test images ($12{,}000$ prediction rows in sample_submission.csv). Every image is a $128 \times 800$ grayscale strip ($102{,}400$ pixels). Annotations provide image_id, defect_type, and mask_rle, where blank or missing RLE entries indicate that the corresponding defect category is absent.


---

## DATASET AND DATA PREPROCESSING

Dataset. The data comes from an industrial surface inspection competition. The training set has 11,393 grayscale JPEG images of size 128 x 800 pixels. The annotations give, for each image and each of the four defect types (defect_a to defect_d), a segmentation mask stored as column-major run length encoding (RLE) with 1-based positions. If an image has no defect of a type, that image-class pair has no entry. The test set has 3,000 images without annotations. A submission needs one row for every image and defect type, which gives 12,000 rows. An empty prediction is written as a single space.

Mask preparation. I decode each RLE string into a binary 128 x 800 mask and stack the four classes into a 4-channel target, one channel per defect type. Because the classes never overlap at the pixel level, each pixel belongs to at most one class. The models predict four independent probability maps, one per class, and the predictions are converted back to RLE for submission. Masks are decoded on the fly inside the data loader instead of being cached, which keeps memory use low on the 30 GB CPU and 15 GB GPU limits.

Input preprocessing. Each image is read as one grayscale channel, scaled to the range 0 to 1 and then normalised with a mean of 0.45 and a standard deviation of 0.225. The network input is therefore a single channel of shape 1 x 128 x 800. For the pretrained encoders, the first convolution is converted to one channel by summing its RGB weights, which gives the same output as feeding the gray image three times while using three times less input memory. Images are not resized or cropped, so no defect is lost to resizing.

Augmentation. Training images are flipped horizontally with probability 0.5 and vertically with probability 0.5, and the mask is flipped in the same way. A small random brightness and contrast change is also applied: the image is multiplied by a factor between 0.8 and 1.2, shifted by a value between -0.08 and 0.08 and clipped back to the range 0 to 1. Validation and test images are not modified.

Handling class imbalance. Two measures are used. First, images containing defect_a or defect_b, the two rare and small classes, are sampled three times as often during training with a weighted random sampler. Second, the binary cross-entropy loss uses a positive weight for each class of sqrt((1 - f) / f), where f is the class share of all training pixels, clipped between 1 and 20. This gives weights of 20.0, 20.0, 7.1 and 9.8 for defect_a, defect_b, defect_c and defect_d. The pixel counts are taken directly from the RLE strings, because every second number in an RLE string is a run length, so no decoding is needed.

Training setup. All models use a batch size of 16 and mixed precision training on one T4 GPU.

## VALIDATION SPLIT

Motivation. The validation score is only useful if it resembles the test score. In this dataset many training images have a near-identical neighbour, so a random split would put near-copies of validation images into the training set and give optimistic results. Test images are less similar to the training set than training images are to each other, so the validation split should be built to remove this advantage.

Measuring similarity. Each image is shrunk to 32 x 200 pixels with area interpolation, its mean brightness is subtracted and the result is scaled to unit length. The dot product of two such vectors is then their correlation, where 1.0 means the same picture. For every training image I find its six most similar other training images on the GPU.

Grouping. Two images are linked if their similarity is above a threshold, and each connected set of linked images forms a group. A group is never split between training and validation. The threshold starts at 0.98 and is raised until no group holds more than 2% of the images, so that very smooth, generic images do not merge into one giant group. At 0.98 the largest group has 323 images, which is too large. At 0.99 it has 86 images, which is accepted, and this gives 10,982 groups.

Stratified split. I use a stratified group 5-fold split with shuffling and a fixed seed of 42, and take the first fold as validation, which is 20% of the images. Stratification is done on the defect combination of each image, such as clean, defect_c or defect_c with defect_d, and combinations with fewer than 5 images are merged into one rare category. This keeps the mix of defect types similar in both parts. The result is 9,207 training images and 2,186 validation images, which gives 8,744 validation image-class pairs, of which 84% are empty, the same as in the training data.

How close the split is to the test set. The median similarity from validation images to the training images is 0.884, compared with 0.855 from test images to the training images and 0.896 within the training set. The grouped split is therefore much closer to the test situation than a random split would be, but validation images are still slightly more similar to the training set than test images are.

Use of the validation set. The validation set is used to choose the best epoch of each model and to tune the decision rule of each class, which consists of a presence gate, a pixel threshold and a minimum mask size, chosen from 105 combinations. Because the decision rule is tuned on the same images it is scored on, the validation scores are slightly optimistic. This, together with the small remaining similarity gap, is a likely reason why the leaderboard score of 0.661 is lower than the validation score of 0.754 for the best model.


## Input Representation & Mask Encoding Strategy 

INPUT REPRESENTATION AND MASK ENCODING STRATEGY

Input representation. Each image is read as a single grayscale channel of size 128 x 800 and used at its original size, with no resizing or cropping, so thin and small defects are not lost. Pixel values are scaled to the range 0 to 1 and normalised with a mean of 0.45 and a standard deviation of 0.225. The network input is a tensor of shape 1 x 128 x 800 per image. Both sides are divisible by 16, so the four down-sampling steps of the U-Net (bottleneck of 8 x 50) need no padding. For the pretrained encoders, the first convolution is turned into a one-channel layer by summing its RGB weights, which gives the same output as feeding the gray image three times while using one third of the input memory.

Mask decoding. The annotations are run length encoded with 1-based positions and column-major ordering. Each mask is stored as pairs of numbers, a start position and a run length. To decode a mask I create a flat array of 128 x 800 zeros, fill each run with ones (after converting the start to 0-based) and reshape it to 128 x 800 in column-major (Fortran) order. A pair with no entry in the annotation file is treated as an empty mask. The four class masks of an image are stacked into a target of shape 4 x 128 x 800, where channel 0 to 3 correspond to defect_a to defect_d. Masks are decoded on the fly in the data loader instead of being stored, which keeps memory use low.

Target and output design. Each of the four channels is treated as a separate binary segmentation problem, so the models output four independent probability maps with a sigmoid activation instead of a softmax over classes. This fits the task for two reasons. The score is computed for every combination of image and defect type, and one image can contain several defect types, several separate regions of the same type, or no defect at all. A softmax would force every pixel into exactly one class and would need an extra background class, while independent maps let each class be predicted and thresholded on its own. For the models with a presence head, a second target is created for each image-class pair, equal to 1 if any pixel of that class is marked and 0 otherwise. The presence head learns this target with binary cross-entropy, and the scratch model uses its most confident pixel as the presence score.

From probabilities to masks. Each probability map is converted to a binary mask with a decision rule chosen separately for every class. A pair may contain a mask only if its presence probability reaches the presence gate. A pixel is foreground if its probability exceeds the pixel threshold. A mask with fewer pixels than the minimum area is cleared completely. For validation, each image-class pair is flattened into one row of 102,400 values, so the ground truth is a boolean matrix and the predictions are stored in float16, which reduces memory use. In this layout every metric, including the per-pair Dice, the false positive score and the empty prediction accuracy, can be computed with a few vectorised operations.

Mask encoding for submission. The final binary masks are converted back to the required RLE format. A mask is flattened in column-major order and a zero is added at both ends. The positions where the value changes mark the start and end of each run, the run lengths are obtained by subtracting each start from the following end, and the pairs are written as start and length separated by spaces. An empty mask is written as a single space, as in the sample submission. Row order and image identifiers are taken from the sample submission file, which gives 12,000 rows, one for each of the 3,000 test images and four defect types. I checked the encoder and decoder on the example from the competition description and on random masks, and decoding an encoded mask always returned the original mask.


---

## MODELS

All three models are U-Net style networks. They share the same data pipeline, loss weights, optimiser family (AdamW with a one-cycle learning rate), mixed precision training, flip test-time augmentation and per-class decision rule tuning. Each model is trained independently and logged as its own Weights and Biases run.

**Model 1**: U-Net from scratch. This is a small U-Net written by hand with random weights. The encoder has five levels with 32, 64, 128, 256 and 512 channels. Each level is two blocks of convolution, batch normalisation and ReLU, followed by max pooling. The decoder mirrors it with transposed convolutions, skip connections that are concatenated, and two convolution blocks per level. A 1 x 1 convolution produces the four mask maps. The model has 7.8 million parameters. It has no presence head, so the presence score of an image-class pair is its most confident pixel. The loss is class-weighted binary cross-entropy plus batch Dice. Because it learns from zero, it is trained for 30 epochs with a learning rate of 2e-3.

**Model 2**: pretrained EfficientNet-B3 U-Net with a presence head. The encoder is EfficientNet-B3 pretrained on ImageNet, with its first layer converted to one channel. The U-Net decoder is standard. An extra head pools the deepest features and predicts, for each class, whether that defect is present anywhere in the image. The loss is class-weighted binary cross-entropy plus batch Dice over the classes present in the batch, plus 0.5 times the presence cross-entropy. An exponential moving average (EMA) of the weights with decay 0.999 is the copy that is validated and saved. It has 13.2 million parameters and is trained for 20 epochs with a learning rate of 5e-4.

**Model 3**: my own design, ResNet-34 U-Net with scSE attention and a metric-matched loss. In the error analysis of Model 2, the weak spots were the small defects: defect_a and defect_b were missed about a quarter of the time and had the lowest Dice when found. I kept the U-Net idea and made three changes aimed at that. First, the encoder is a pretrained ResNet-34, a plain stack of residual blocks that is easy to explain and quick to train. Second, every decoder block uses scSE attention, which re-weights feature channels (what matters) and pixel positions (where it matters) and should help with small or low-contrast defects. Third, the loss computes Dice for each image-class pair and averages it over the positive pairs, which mirrors how the competition metric works. Every defect then counts equally however small it is, while a batch-level Dice is dominated by large defects. The presence head, EMA, learning rate and number of epochs are the same as in Model 2, so differences come from these three changes. It has 24.5 million parameters.

## PERFORMANCE

Scores are computed on the grouped validation split of 2,186 images, using flip test-time augmentation and the decision rule tuned per class. The table shows the final run.

| Model | Official | Pixel F1 | Pair F1 | Pair acc. | Best epoch | Params (M) | Minutes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Model 1 (scratch) | 0.6920 | 0.6683 | 0.7055 | 0.8831 | 30 | 7.8 | 96.3 |
| Model 2 (EfficientNet-B3) | 0.7383 | 0.7587 | 0.8397 | 0.9461 | 16 | 13.2 | 74.3 |
| Model 3 (ResNet-34, scSE) | 0.7542 | 0.7341 | 0.7280 | 0.8888 | 18 | 24.5 | 66.1 |

The scratch model is clearly the weakest. The two pretrained models are 0.05 to 0.06 higher, which shows the value of transfer learning even though the images are grayscale and not natural photographs. Model 1 reached its best epoch at the last epoch, so it was still improving when training stopped. Model 3 has the best official score, 0.0159 above Model 2 and 0.0622 above Model 1. The gain comes from foreground Dice, which carries 70% of the score.

The per-class foreground Dice from my first full run (official scores 0.682, 0.740 and 0.754) shows where the difference comes from.

| Class | Model 1 | Model 2 | Model 3 |
| :--- | :---: | :---: | :---: |
| defect_a | 0.400 | 0.461 | 0.474 |
| defect_b | 0.409 | 0.507 | 0.471 |
| defect_c | 0.572 | 0.636 | 0.693 |
| defect_d | 0.670 | 0.762 | 0.765 |

Model 3 is best on defect_a, defect_c and defect_d, with the largest gain on defect_c. Model 2 is better on defect_b. All models are weakest on the small, rare classes defect_a and defect_b, and best on defect_d.

Model 3 has a much lower pair F1 and pair accuracy than Model 2 (0.728 against 0.840, and 0.889 against 0.946). The tuned rule for Model 3 is recall-heavy, so it reports defects on many clean pairs, while Model 2 is more conservative. This costs little in the official score because a missed defect is penalised about 19 times more than a false alarm, which is why the validation tuning chose it.

In my earlier notebook run of the pretrained model, flip test-time augmentation raised the official score from 0.7275 to 0.7372, and per-class tuning of the decision rule raised it to 0.7402. Both steps are therefore worth using.

Leaderboard result. The submission from Model 3 scored 0.661 on the public leaderboard, which is about 0.09 below its validation score and below the 0.679 of my earlier pretrained model. The top leaderboard scores are above 0.75. Likely reasons are that test images are less similar to the training set than validation images are, that the decision rule is tuned on the same images it is scored on, and that the recall-heavy rule of Model 3 transfers less well to the test set. I have not yet submitted Models 1 and 2, so I cannot say for certain which of these explains the gap.

---

## CONCLUSION

I built and compared three segmentation models for pixel-level surface anomaly detection: a U-Net from scratch, a U-Net with a pretrained EfficientNet-B3 encoder and a presence head, and my own ResNet-34 U-Net with scSE attention and a per-pair Dice loss. With the same data pipeline, grouped validation split, test-time augmentation and decision rule tuning for all of them, the ranking on validation was Model 3 (0.754), Model 2 (0.738) and Model 1 (0.692). Pretrained encoders gave the largest improvement, and the attention decoder with the metric-matched loss gave a further gain, mainly on defect_c and defect_a. The submission was generated from the best model, Model 3.

The main limitation is the gap between validation and leaderboard scores. The grouped split removed most of the near-duplicate leakage, but validation images are still slightly more similar to the training set than test images are, and the tuned decision rule adds some optimism. The small classes defect_a and defect_b remain the weakest, with a Dice of about 0.5 and a large share of missed defects.

Future work, in order of expected value: train on five folds and tune the decision rule on all out-of-fold predictions, which makes the thresholds less noisy; average the predictions of several models or folds; use a more conservative decision rule; add a separate image-level classifier to decide which classes are present; and retrain the best setup on training plus validation data. Higher input resolution for the small defects and longer training for the scratch model, which was still improving at epoch 30, could also help.

---

## References

1. Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI 2015. arXiv:1505.04597.
2. Tan, M., & Le, Q. V. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML 2019. arXiv:1905.11946.
3. He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. CVPR 2016. arXiv:1512.03385.
4. Zhou, Z., Siddiquee, M. M. R., Tajbakhsh, N., & Liang, J. (2018). *UNet++: A Nested U-Net Architecture for Medical Image Segmentation*. DLMIA/MICCAI 2018. arXiv:1807.10165.
5. Xie, S., Girshick, R., Dollár, P., Tu, Z., & He, K. (2017). *Aggregated Residual Transformations for Deep Neural Networks (ResNeXt)*. CVPR 2017. arXiv:1611.05431.
6. Hu, J., Shen, L., & Sun, G. (2018). *Squeeze-and-Excitation Networks*. CVPR 2018. arXiv:1709.01507.
7. Roy, A. G., Navab, N., & Wachinger, C. (2018). *Concurrent Spatial and Channel Squeeze & Excitation in Fully Convolutional Networks*. MICCAI 2018. arXiv:1803.02579.
8. Abraham, N., & Khan, N. M. (2019). *A Novel Focal Tversky Loss Function With Improved Attention U-Net for Lesion Segmentation*. IEEE ISBI 2019. arXiv:1810.07842.
9. Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). *Focal Loss for Dense Object Detection*. ICCV 2017. arXiv:1708.02002.
10. Iakubovskii, P. (2019). *Segmentation Models PyTorch (SMP)*. https://github.com/qubvel-org/segmentation_models.pytorch
11. Paszke, A., et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep Learning Library*. NeurIPS 2019.
12. Biewald, L. (2020). *Experiment Tracking with Weights and Biases*. https://www.wandb.com/
13. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12, 2825–2830.
14. Bradski, G. (2000). *The OpenCV Library*. Dr. Dobb's Journal of Software Tools.
15. Kaggle Competition: *Industrial Surface Defect Detection*.
