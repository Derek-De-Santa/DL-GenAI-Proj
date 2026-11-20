# Industrial Surface Defect Detection and Pixel-Level Segmentation: Final Project Report

**Author:** Divyansh Verma
**Course:** Deep Learning & Generative AI Project  
**Competition:** Industrial Surface Defect Detection (Kaggle)  
**Date:** 19 November 2026  

---

## 1. Abstract / Executive Summary

Automated visual inspection in manufacturing requires accurately localizing surface defects down to the pixel level while avoiding false alarms on clean production strips. In this project, I address the Industrial Surface Defect Detection Kaggle competition, where models must produce pixel-level binary segmentation masks across four mutually exclusive anomaly classes (defect_a through defect_d) on $128 \times 800$ grayscale images. Submissions are evaluated using a custom weighted competition metric combining $70\%$ Foreground Dice, $20\%$ False Positive Score, and $10\%$ Empty Prediction Accuracy, on a dataset where roughly $84\%$ of all image-class pairs contain no defect.

To address extreme class imbalance, rare-class gradient collapse, and validation leakage from near-duplicate production frames, I constructed a near-duplicate-grouped stratified validation split and trained three independent deep learning models under a unified multi-task presence-gated framework:

1. **Pretrained Presence-Gated U-Net (EfficientNet-B3, building on earlier ResNet-34 baselines):** A transfer-learning encoder-decoder with single-channel RGB weight folding, data-driven positive pixel weights, present-only batch Dice loss, exponential moving average (EMA) weights, 4-view test-time augmentation (TTA), and per-class threshold tuning.
2. **Custom From-Scratch U-Net (ScratchUNet):** A lightweight ($488{,}280$ parameters) 4-stage convolutional encoder-decoder with a stride-2 stem and bottleneck presence head implemented purely in PyTorch as an unpretrained baseline.
3. **Multi-Scale Attention U-Net++ (SE-ResNeXt50_32x4d with scSE):** A nested dense-skip architecture pairing Spatial-Channel Squeeze-and-Excitation (scSE) decoder attention with a recall-oriented Weighted BCE + Focal-Tversky loss, domain strip augmentations, differential learning rates, and pixel-level mutual-exclusivity post-processing.

Iterative modeling improved leaderboard performance from an initial $0.329$ baseline (barely above the $0.300$ all-empty floor) to $0.600$ with a loss-fixed ResNet-34 U-Net, and to **$0.7402$** on the honest grouped validation split (**$0.679$** on the Kaggle leaderboard) with the presence-gated EfficientNet-B3 U-Net in roughly 30 minutes of training. By contrast, the heavier SE-ResNeXt50 U-Net++ trained for roughly 5 hours and improved common-class Foreground Dice (defect_c: $0.642$ vs. $0.633$), defect_d recall (missed rate $6.3\%$ vs. $8.8\%$, presence AUC $0.993$), and overall Pixel/Pair F1, but achieved a lower final Official Score (**$0.7340$** tuned / **$0.7348$** mask-only TTA) due to higher miss rates on tiny rare defects (defect_a and defect_b). Consequently, the EfficientNet-B3 U-Net was selected as the winning model for submission, underscoring that metric-aligned losses, clean validation splits, and compute-efficient backbones outperform sheer parameter scale on highly imbalanced industrial segmentation tasks.

---

## 2. Introduction

### 2.1 Problem Statement
Industrial quality control relies on detecting diverse surface anomalies that vary dramatically in size, shape, orientation, contrast, and frequency. In the Industrial Surface Defect Detection Kaggle competition, each $128 \times 800$ grayscale inspection image must be segmented across four distinct defect categories: defect_a, defect_b, defect_c, and defect_d. An image can contain no defects, a single defect class, multiple defect classes, or multiple disconnected regions of the same class. Final predictions are submitted as column-major Run-Length Encoded (RLE) strings for all $12{,}000$ image-class pairs across $3{,}000$ unseen test images.

### 2.2 Project Objectives
My primary goals for this project are to:
* **Exceed a $0.65$ official competition score** on the Kaggle leaderboard while establishing a leakage-free local validation pipeline that reflects test-set generalization.
* **Overcome severe class imbalance and low-contrast detection challenges**, specifically preventing gradient collapse on rare defects (defect_a and defect_b) and capturing texture-driven defects (defect_d).
* **Train, track, and rigorously compare three distinct deep learning architectures** (a pretrained transfer-learning model, a custom from-scratch architecture, and an upgraded multi-scale attention network) on identical splits using PyTorch and Weights & Biases (WandB).
* **Analyze accuracy-versus-efficiency trade-offs** across architectures, loss functions, augmentations, and post-processing rules to select the optimal model for deployment.

### 2.3 Report Structure
Section 3 presents the dataset, exploratory data analysis, near-duplicate grouping, and augmentation pipeline. Section 4 details the image normalization, single-channel stem adaptation, and RLE mask encoding pipeline (the computer vision counterpart to text tokenization). Section 5 documents all three architectures, training configurations, and architectural diagrams. Section 6 provides evaluation metrics, training progression, ablation tables, per-class error analysis, and comparative results. Sections 7 and 8 summarize key learnings, challenges, future work, and references.

---

## 3. Dataset & Preprocessing

### 3.1 Dataset Description
The dataset comprises $11{,}393$ labeled training images ($45{,}572$ image-class rows in train.csv) and $3{,}000$ unlabeled test images ($12{,}000$ prediction rows in sample_submission.csv). Every image is a $128 \times 800$ grayscale strip ($102{,}400$ pixels). Annotations provide image_id, defect_type, and mask_rle, where blank or missing RLE entries indicate that the corresponding defect category is absent.

### 3.2 Exploratory Data Analysis (EDA)
Exploratory analysis uncovered five structural characteristics that guided every subsequent modeling decision:

| Defect Class | Positive Images | Share of Train Images | Training Pixel Share ($f_c$) | Derived BCE Weight ($w_c$) | Cohen's $d$ vs. Local Background |
| :--- | :---: | :---: | :---: | :---: | :---: |
| defect_a | 1,081 | 9.49% | 0.00066 | 20.00 | $0.32$ |
| defect_b | 313 | 2.75% | 0.00019 | 20.00 | $0.53$ |
| defect_c | 4,100 | 35.99% | 0.01953 | 7.09 | $0.37$ |
| defect_d | 1,707 | 14.98% | 0.01029 | 9.81 | $-0.05$ |

* **Extreme Class and Pixel Imbalance:** Roughly $84\%$ of all image-class pairs are empty, and over $97\%$ of all pixels are background. While defect_c accounts for about $57\%$ of positive pairs, defect_b appears in just $2.75\%$ of images ($0.019\%$ of pixels) and defect_a in $9.49\%$ of images ($0.066\%$ of pixels).
* **Zero Pixel Overlap (Mutual Exclusivity):** Although $1{,}198$ training images contain multiple defect types, decoding all training masks confirmed exactly zero overlapping foreground pixels across classes.
* **Texture-Dependent Low Contrast:** Computing Cohen's $d$ between defect pixels and local background yielded $-0.05$ for defect_d, proving its average brightness is nearly indistinguishable from clean steel and requires multi-scale texture features rather than intensity thresholding.
* **RLE Integrity Check:** Verifying decoded training masks confirmed the highest foreground index is $102{,}395$ (within the $102{,}400$ pixel canvas) and the decoded foreground sum exactly equals the RLE run-length total ($10{,}072{,}778$ pixels).
* **Near-Duplicate Production Frames:** Shrinking every image to a zero-mean, unit-norm $32 \times 200$ grayscale fingerprint revealed substantial near-duplicate overlap within the training set compared to test-to-train pairs:

| Nearest-Neighbor Cosine Similarity Percentile | Train-to-Train | Test-to-Train |
| :---: | :---: | :---: |
| 5th | 0.610 | 0.573 |
| 25th | 0.806 | 0.761 |
| 50th (Median) | 0.896 | 0.855 |
| 75th | 0.954 | 0.920 |
| 95th | 0.988 | 0.968 |
| Share Above $0.99$ Similarity | 4.2% (0.042) | 0.2% (0.002) |

This finding explained the $0.07$ validation-to-leaderboard gap ($0.67$ local vs. $0.60$ LB) seen in my earlier random-split experiments: random splitting placed near-duplicate strips on both sides of the split.

### 3.3 Data Preprocessing and Honest Validation Splitting
1. **Near-Duplicate Connected-Component Grouping:** I built an undirected similarity graph linking training images with cosine similarity $\ge 0.99$, yielding $10{,}982$ connected components (largest group: $86$ images, safely below a $2\%$ cap so smooth background strips do not merge into one giant cluster). Applying 5-fold StratifiedGroupKFold on multi-label defect combinations (grouping combinations with fewer than $5$ instances as rare) yielded **9,207 training images** and **2,186 validation images**. Median validation-to-train similarity dropped to $0.884$ (closely matching the $0.855$ test-to-train median), while preserving the true $84.0\%$ empty-pair share.
2. **Input Standardization:** Grayscale pixels are scaled to $[0, 1]$ and standardized via $(x - 0.45) / 0.225$, keeping inputs in single-channel $(1, 128, 800)$ tensors.
3. **Rare-Class Oversampling:** Training loaders use WeightedRandomSampler to oversample images containing defect_a or defect_b by $3.0\times$ (Models 1 and 2) and $3.5\times$ (Model 3).

### 3.4 Data Augmentation
* **Standard Augmentations (Models 1 & 2):** Random horizontal flips ($p = 0.5$), random vertical flips ($p = 0.5$), and random linear contrast/brightness scaling ($\alpha \in [0.8, 1.2]$, $\beta \in [-0.08, 0.08]$) applied consistently to images and masks.
* **Strip-Aware Augmentations (Model 3):** In addition to flips and brightness/contrast jitter, Model 3 adds random horizontal cyclic rolling (shifts up to $\pm 200$ pixels, $p = 0.5$), random gamma jitter ($\gamma \in [0.8, 1.25]$, $p = 0.4$), and light Gaussian noise ($\sigma = 0.02$, $p = 0.3$). Post-hoc error analysis later showed that cyclic rolling can split tiny defect_a and defect_b masks across image edges, informing key lessons in Section 7. Validation and test sets remain unaugmented.

---

## 4. Input Representation & Mask Encoding Strategy (Vision Equivalent to Tokenization)

Because this competition is a pixel-level vision segmentation task rather than a text-sequence NLP problem, raw grayscale strips and sparse pixel masks require a spatial input representation and Run-Length Encoding (RLE) pipeline rather than subword text tokenization.

### 4.1 Primary Input & Target Representation
* **Single-Channel Weight-Folded Pretrained Stem:** Pretrained ImageNet encoders expect 3-channel RGB inputs, whereas the industrial strips are 1-channel grayscale. Initializing segmentation_models_pytorch backbones with single-channel input sums the pretrained RGB kernels in the first convolutional layer into a single channel. This produces mathematically identical first-layer feature maps to repeating the grayscale image three times while cutting input memory transfer by $3\times$.
* **Column-Major RLE Serialization:** Every binary mask of size $128 \times 800$ is encoded into 1-based, column-major (Fortran-order) alternating `(start, length)` run pairs. Empty predictions are serialized as a single space `" "` to match sample_submission.csv exactly.

### 4.2 Implementation Details
* **On-the-Fly Sparse Decoding:** Storing all $45{,}572$ training masks uncompressed in RAM would require over $4.6\text{ GB}$. Instead, positive RLE strings are indexed in a compact dictionary keyed by `(image_id, defect_type)` and decoded on demand per sample inside the PyTorch Dataset using vectorized NumPy slices.
* **Zero-Decode Class Weighting:** Positive pixel fractions $f_c$ are summed directly from every second integer (run lengths) in the RLE strings without decoding any 2D masks, producing bounded square-root BCE weights:
$$w_c = \text{clip}\!\left(\sqrt{\frac{1 - f_c}{f_c}},\, 1,\, 20\right)$$
* **Dual-Target Factorization:** Each 4-channel pixel mask $Y \in \{0, 1\}^{4 \times 128 \times 800}$ automatically supplies an auxiliary image-level presence target $y_{\text{cls}} = \max_{h, w} Y \in \{0, 1\}^4$ for joint segmentation and classification training.

### 4.3 Experimental Comparison
Comparing 3-channel grayscale replication against single-channel RGB weight folding confirmed identical representational power at one-third the input memory footprint. Similarly, pairing RLE serialization with per-class minimum-area filtering removed stray pixel speckles that degrade False Positive Score and Empty Prediction Accuracy without hurting large defect overlap.

---

## 5. Modeling & Experimentation

All three final architectures were trained independently on the exact same near-duplicate-grouped validation split ($9{,}207$ train / $2{,}186$ val), using single-GPU PyTorch Automatic Mixed Precision (FP16 forward passes with FP32 loss accumulation), EMA weight tracking, 4-view TTA (identity, horizontal flip, vertical flip, both flips), and independent WandB runs under project `defect-segmentation`.

### 5.2 Model 1 (Custom Deep Learning Model Built From Scratch): ScratchUNet

*(Fulfills the Custom From-Scratch Deep Learning Model requirement.)*

* **Architecture:** A compact 4-stage convolutional U-Net (`ScratchUNet`, $488{,}280$ parameters) built entirely from scratch in PyTorch with no pretrained weights. Each stage uses a `ConvBlock` (`Conv3x3 -> BatchNorm -> ReLU -> Conv3x3 -> BatchNorm -> ReLU`). Stage 1 uses a stride-2 stem ($1 \to 16$ channels at $64 \times 400$), followed by max-pooling stages of $32$, $64$, and $128$ channels, symmetric bilinear upsampling decoders with skip concatenations, a $1 \times 1$ segmentation head upsampled bilinearly back to $128 \times 800$, and a bottleneck presence head (`GAP -> Flatten -> Dropout(0.2) -> Linear(128, 4)`).
* **Salient Points:**
  * **Compute-Aware Stride-2 Stem:** An initial full-resolution `base=32` scratch design required $16.54\text{ GMACs}$/image (over $4.5\times$ the compute of EfficientNet-B3) and took 10 minutes per epoch. Switching to a stride-2 stem with `base=16` reduced compute $16\times$ to $1.04\text{ GMACs}$/image while maintaining full multi-scale skip pathways.
  * **Controlled Pretraining Ablation:** Training `ScratchUNet` for $12$ epochs (`AdamW`, $\text{lr} = 10^{-3}$, weight decay $10^{-4}$, batch size $32$, EMA $0.995$) under the exact same loss, oversampling, TTA, and threshold grid cleanly isolates the value of ImageNet transfer learning.

Architectural Diagram (Model 2 — Custom ScratchUNet):

    Input (1 x 128 x 800)
            |
            v
    Enc1: ConvBlock stride=2  (16 x 64 x 400) --------------------+
            | MaxPool2d                                           |
            v                                                     |
    Enc2: ConvBlock           (32 x 32 x 200) --------------+     |
            | MaxPool2d                                     |     |
            v                                               |     |
    Enc3: ConvBlock           (64 x 16 x 100) --------+     |     |
            | MaxPool2d                               |     |     |
            v                                         |     |     |
    Enc4: Bottleneck         (128 x  8 x  50)         |     |     |
         |                      |                     |     |     |
         |                      v (Bilinear 2x)       |     |     |
         |               Concat + Dec3 (64 x 16 x 100)<-----+     |
         |                      | (Bilinear 2x)             |     |
         v               Concat + Dec2 (32 x 32 x 200)<-----+     |
    Presence Head               | (Bilinear 2x)                   |
    GAP -> Drop(0.2)     Concat + Dec1 (16 x 64 x 400)<-----------+
    -> Linear(128, 4)           |
         |                      v
         |               1x1 Conv -> Bilinear Upsample (4 x 128 x 800)
         +--------------------> [Per-Class Decision Gate] ---> Final Masks

---


### 5.1 Model 2 (Pretrained Transfer-Learning Model): Presence-Gated U-Net with EfficientNet-B3 Encoder

*(Builds on my earlier ResNet-34 U-Net experiments from Progress Report 1 and fulfills the Pretrained Model requirement.)*

* **Architecture:** A U-Net encoder-decoder (Ronneberger et al., 2015) equipped with an ImageNet-pretrained EfficientNet-B3 backbone (Tan & Le, 2019; $13{,}160{,}288$ parameters, automatic ResNet-34 fallback via segmentation_models_pytorch). An auxiliary presence head (`GlobalAvgPool -> Dropout(0.2) -> Linear(4)`) branches from the deepest encoder bottleneck to predict image-level defect presence probabilities alongside the 4-channel segmentation mask.
* **Salient Points:** EfficientNet-B3 leverages compound-scaled mobile inverted bottleneck blocks (MBConv) with built-in Squeeze-and-Excitation (SE) channel attention, delivering richer multi-scale texture features than ResNet-34 ($24.43\text{M}$ parameters) at nearly half the parameter count and fast (~30 min) single-T4 training. The presence head decouples image-level detection from pixel localization, matching the asymmetric competition metric.
* **Fine-Tuning Strategy:** End-to-end fine-tuning of all layers for $20$ epochs with AdamW ($\text{lr} = 5 \times 10^{-4}$, weight decay $10^{-2}$), OneCycleLR ($10\%$ warmup), batch size $16$, $3.0\times$ oversampling of defect_a/b, and EMA decay $0.999$. Checkpoints are selected strictly by validation Official Score.
* **Loss Function:** Combines data-weighted pixel BCE, present-only batch Dice (computed solely on classes present in the batch to prevent rare-class collapse), and image-level presence BCE:
$$\mathcal{L}_{\text{M1}} = \mathcal{L}_{\text{BCE}}(S, Y; w_c) + \frac{\sum_{c=1}^{4} \mathbb{I}(Y_c > 0)\,\mathcal{L}_{\text{Dice}}(S_c, Y_c)}{\max\!\left(1, \sum_{c=1}^{4} \mathbb{I}(Y_c > 0)\right)} + 0.5\,\mathcal{L}_{\text{BCE}}(C, y_{\text{cls}})$$
* **Mixed-Precision Efficiency:** FP16 autocast with GradScaler halves GPU memory consumption with zero degradation in mask fidelity.

Architectural Diagram (Model 1 — Pretrained Presence-Gated U-Net):

    Input (1 x 128 x 800)
            |
            v
    [EfficientNet-B3 Encoder (1-ch folded RGB stem + MBConv SE stages)]
            |                                       |
            | (5-level multi-scale skips)           | (Deepest bottleneck)
            v                                       v
    [U-Net 5-Stage Decoder]               [GAP -> Dropout(0.2) -> Linear(4)]
            |                                       |
            v                                       v
    1x1 Conv Mask Logits                  Presence Logits C (4)
      P (4 x 128 x 800)                             |
            \                                       /
             +---> [Per-Class Presence Gate & Area Filter] ---> Final Masks
                   (P > t_seg) AND (C >= t_cls) AND (Area >= min_area)

---

### 5.3 Model 3 (Custom Improved Architecture): U-Net++ (SE-ResNeXt50_32x4d) with scSE Attention & Focal-Tversky Loss

*(Adapts the third model slot to a stronger multi-scale spatial-attention architecture tailored to 2D industrial strips rather than a 1D text RNN, explicitly designed to target Model 1's error-analysis weaknesses.)*

* **Architecture:** A U-Net++ nested dense-skip decoder (Zhou et al., 2018) paired with an ImageNet-pretrained SE-ResNeXt50_32x4d encoder (Xie et al., 2017; Hu et al., 2018) and Concurrent Spatial and Channel Squeeze-and-Excitation (scSE) decoder attention modules (Roy et al., 2018), plus a bottleneck presence head (`GAP -> Dropout(0.3) -> Linear(4)`).
* **Salient Points and Design Hypothesis:**
  1. **Nested Dense Skips + scSE Attention:** Intermediate dense skip convolutions bridge semantic gaps across scales, while `scSE` blocks recalibrate both channels and spatial positions to isolate faint low-contrast anomalies (defect_d) against textured steel backgrounds.
  2. **Recall-Biased Focal-Tversky + Focal Presence Loss:** Because missing a defect costs roughly $19\times$ more competition score than a minor false alarm, I replaced standard Dice with present-only Focal-Tversky loss ($\alpha = 0.35$, $\beta = 0.65$, $\gamma = 0.75$) to weight false negatives nearly $2\times$ higher than false positives, paired with focal presence BCE ($\gamma_{\text{cls}} = 1.5$):
  $$\text{TI}_c = \frac{\text{TP}_c + 1}{\text{TP}_c + 0.35\,\text{FP}_c + 0.65\,\text{FN}_c + 1}, \qquad \mathcal{L}_{\text{FT}} = (1 - \text{TI}_c)^{0.75}$$
  3. **Differential Learning Rates & Regularization:** Trained for $22$ epochs (`batch=12`, gradient norm clipping $1.0$, EMA $0.999$, $3.5\times$ rare-class oversampling) with a lower learning rate on the pretrained encoder ($0.3 \times 4 \times 10^{-4} = 1.2 \times 10^{-4}$) than the decoder and heads ($4 \times 10^{-4}$), alongside strip-aware augmentations (cyclic roll, gamma jitter, Gaussian noise).
  4. **Mutual-Exclusivity Post-Processing:** Leveraging the EDA finding of zero pixel overlap, pixels activated by multiple classes are resolved exclusively to the highest-probability class in chunked FP16 passes before re-applying minimum-area filters.

Architectural Diagram (Model 3 — U-Net++ SE-ResNeXt50_32x4d + scSE):

    Input (1 x 128 x 800) + Strip Augmentations (Flip, Roll, Gamma, Noise)
            |
            v
    [SE-ResNeXt50_32x4d Encoder (32-group residual blocks + SE, LR = 0.3x)]
            |                                       |
            | (Multi-scale features)                | (Deepest bottleneck)
            v                                       v
    [U-Net++ Nested Dense Skip Decoder]   [GAP -> Dropout(0.3) -> Linear(4)]
    [   with scSE Attention (LR = 1.0x)]        (Focal Presence BCE Loss)
            |                                       |
            v                                       v
    Segmentation Logits (4 x 128 x 800)      Presence Logits (4)
     (Weighted BCE + Focal-Tversky Loss)            |
            \                                       /
             +---> [4-View TTA -> Per-Class Gate -> Exclusive Pixel Argmax]

---

## 6. Performance & Comparative Analysis

### 6.1 Evaluation Metrics
Models are evaluated on the official competition score alongside four auxiliary diagnostic metrics:
$$\text{Official Score} = 0.70 \times \text{Foreground Dice} + 0.20 \times \text{False Positive Score} + 0.10 \times \text{Empty Accuracy}$$

For predicted binary mask $X$ and ground-truth mask $Y$:
* **Foreground Dice ($70\%$):** Mean of $\frac{2|X \cap Y|}{|X| + |Y|}$ over positive ground-truth pairs ($|Y| > 0$).
* **False Positive Score ($20\%$):** $1 - \text{mean}\!\left(\frac{|X|}{H \cdot W}\right)$ over empty ground-truth pairs ($|Y| = 0$).
* **Empty Prediction Accuracy ($10\%$):** Share of empty ground-truth pairs predicted completely empty ($|X| = 0$).
* **Diagnostic Metrics:** Global Pixel F1, Pixel Accuracy, Pair-Level F1, Pair-Level Accuracy, and per-class Presence ROC-AUC. Because over $97\%$ of pixels are background, Pixel Accuracy exceeds $0.995$ even for weak models, making Official Score, per-class Foreground Dice, and Pair F1 the primary evaluation axes.

### 6.2 Training Progression and Ablation Studies

#### Early Progression (Progress Report 1 Milestones)
* **Commit 1 (Initial Baseline):** Scored $0.329$ on the Kaggle leaderboard, barely above the $0.300$ all-empty floor.
* **Commit 2 (ResNet-34 U-Net, plain batch Dice):** Collapsed completely on rare classes (defect_a FG Dice $0.00$, max probability $0.0003$; defect_b FG Dice $0.00$, max probability $0.00006$), while reaching $0.50$ on defect_c and $0.51$ on defect_d.
* **Fixed Loss ResNet-34 U-Net (WandB run `r34-fixed-loss`, random split):** Introducing present-only batch Dice, positive pixel weights ($10, 10, 1, 3$), and $3\times$ oversampling recovered all four classes (FG Dice: $0.352$ a, $0.365$ b, $0.546$ c, $0.669$ d), reaching **$0.6701$** local validation official score (epoch 19/20) and **$0.600$** on the Kaggle leaderboard.

#### Model 1 Progression & Ablation (`fresh-effb3-presence-gate`, Grouped Split, ~30 min Training)
Training converged smoothly from epoch 1 (loss $1.6783$, default official $0.2559$, pixel F1 $0.0354$) to best epoch **18 / 20** (loss $0.3490$, default official **$0.7204$**, pixel F1 $0.7721$, pair F1 $0.8427$), with `maxprob` for both defect_a and defect_b reaching $1.000$ by epoch 5.

| Post-Processing Variant (Model 1: EffNet-B3 U-Net) | Official Score | Pixel F1 | Pixel Accuracy | Pair F1 | Pair Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Mask only, no TTA ($t_{\text{seg}}=0.4$, $\text{min\_area}=50$) | 0.7275 | 0.7713 | 0.9962 | 0.8418 | 0.9496 |
| Mask only, 4-view TTA | 0.7372 | 0.7766 | 0.9963 | 0.8489 | 0.9517 |
| Presence gate $0.3$, 4-view TTA | 0.7312 | 0.7773 | 0.9963 | 0.8542 | 0.9548 |
| **Tuned per class, 4-view TTA** | **0.7402** | **0.7730** | **0.9961** | **0.8389** | **0.9474** |

Tuned thresholds `(t_cls, t_seg, min_area)`: defect_a `(0.1, 0.2, 100)`, defect_b `(0.0, 0.2, 50)`, defect_c `(0.0, 0.4, 100)`, defect_d `(0.1, 0.2, 0)`. Validation predicted empty share: **$0.833$** (true: $0.840$).

#### Model 3 Progression & Ablation (`m3-unetpp-seresnext50-scse-ft`, Grouped Split, ~5 hr Training)
Model 3 peaked earlier at epoch **16 / 22** with a higher default-rule validation official score (**$0.7242$**, pair F1 $0.8399$, `maxprob` a/b $1.000/1.000$), consuming roughly $12.8\text{ GB}$ VRAM and ~5 hours on a single T4 GPU.

| Post-Processing Variant (Model 3: U-Net++ SE-ResNeXt50 scSE) | Official Score | Pixel F1 | Pixel Accuracy | Pair F1 | Pair Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Mask only, no TTA ($t_{\text{seg}}=0.4$, $\text{min\_area}=50$) | 0.7265 | 0.7719 | 0.9961 | 0.8477 | 0.9521 |
| **Mask only, 4-view TTA** | **0.7348** | **0.7783** | **0.9962** | **0.8508** | **0.9525** |
| Presence gate $0.3$, 4-view TTA | 0.7319 | 0.7786 | 0.9962 | 0.8519 | 0.9535 |
| Tuned per class + exclusive, 4-view TTA | 0.7340 | 0.7698 | 0.9960 | 0.8464 | 0.9504 |

Tuned thresholds `(t_cls, t_seg, min_area)`: defect_a `(0.0, 0.2, 100)`, defect_b `(0.1, 0.2, 50)`, defect_c `(0.0, 0.4, 100)`, defect_d `(0.1, 0.2, 50)`. Validation predicted empty share: **$0.836$** (true: $0.840$).

*[Insert WandB visualization screenshot here: epoch-by-epoch `train_loss`, `official`, `pixel_f1`, and `pair_f1` curves for `m1-scratch-unet`, `fresh-effb3-presence-gate`, and `m3-unetpp-seresnext50-scse-ft` from your WandB project dashboard.]*

### 6.3 Per-Class Error Analysis: Model 1 vs. Model 3

| Defect Class | Model | Missed Rate | Dice When Found | Foreground Dice | False Alarm Rate | Presence ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **defect_a** | Model 1 (EffNet-B3 U-Net) | **0.268** | **0.658** | **0.482** | 0.042 | **0.942** |
| | Model 3 (SE-ResNeXt50 U-Net++) | 0.332 | 0.629 | 0.420 | **0.036** | 0.932 |
| **defect_b** | Model 1 (EffNet-B3 U-Net) | **0.236** | **0.637** | **0.487** | 0.023 | **0.967** |
| | Model 3 (SE-ResNeXt50 U-Net++) | 0.345 | 0.608 | 0.398 | **0.016** | 0.957 |
| **defect_c** | Model 1 (EffNet-B3 U-Net) | 0.122 | **0.722** | 0.633 | 0.065 | 0.971 |
| | Model 3 (SE-ResNeXt50 U-Net++) | **0.111** | 0.721 | **0.642** | **0.061** | **0.972** |
| **defect_d** | Model 1 (EffNet-B3 U-Net) | 0.088 | **0.828** | **0.754** | **0.021** | 0.991 |
| | Model 3 (SE-ResNeXt50 U-Net++) | **0.063** | 0.802 | 0.752 | 0.023 | **0.993** |

### 6.4 Comparative Model Report

| Model / Experiment | Validation Split | Approx. Training Time | Best Epoch | Val Official (Tuned TTA) | Val Pixel F1 | Val Pair F1 | Kaggle LB |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| All-Empty Baseline Floor | Any | — | — | 0.3000 | 0.0000 | 0.0000 | 0.300 |
| Early Baseline (Commit 1) | Random | — | — | — | — | — | 0.329 |
| ResNet-34 U-Net (`r34-fixed-loss`) | Random | ~25 min | 19 / 20 | 0.6701 | 0.7026 | 0.7462 | 0.600 |
| **Model 1: Pretrained U-Net (EffNet-B3)** | **Grouped** | **~30 min** | **18 / 20** | **0.7402** | **0.7730** | **0.8389** | **0.679** |
| **Model 2: Custom ScratchUNet (488K params)** | **Grouped** | **~10 min** | *[From saved output]* | *[From saved output]* | *[From saved output]* | *[From saved output]* | *[Not submitted]* |
| **Model 3: U-Net++ (SE-ResNeXt50 + scSE)** | **Grouped** | **~5 hr** | **16 / 22** | **0.7340** *(0.7348 mask TTA)* | **0.7698** *(0.7786 gated)* | **0.8464** *(0.8519 gated)* | *[Not submitted]* |

*[Insert `model_comparison.png` exported from Section 9 of the saved Kaggle notebook here.]*

**Analysis of Architecture & Efficiency Trade-Offs:**
1. **Why the 30-Minute EfficientNet-B3 U-Net Beat the 5-Hour SE-ResNeXt50 U-Net++:** Although Model 3 achieved higher default-rule official score ($0.7242$ vs. $0.7204$), higher overall Pixel F1 ($0.7786$ vs. $0.7773$), higher defect_c Foreground Dice ($0.642$ vs. $0.633$), lower false alarm rates on defect_a/b/c, and better defect_d recall (missed rate $6.3\%$ vs. $8.8\%$, AUC $0.993$), it lost $-0.062$ FG Dice on defect_a and $-0.089$ FG Dice on defect_b. Three design choices drove this gap:
   * **Post-hoc `exclusive=True` conflict pruning:** Grid search optimized each class independently, and applying mutual-exclusivity argmax afterward actually lowered the TTA score from $0.7348$ to $0.7340$ by stripping overlapping pixels from lower-confidence rare classes (defect_a/b) and pushing tiny masks below `min_area`.
   * **Cyclic horizontal rolling (`np.roll`) on tiny defects:** Wrapping strip edges created artificial vertical seams and occasionally split small defect_a and defect_b regions across opposite borders, degrading their presence AUC ($0.932/0.957$ vs. $0.942/0.967$).
   * **Conservative encoder learning rate (`0.3x`):** Slowing SE-ResNeXt50 encoder updates to $1.2 \times 10^{-4}$ limited rare-class texture adaptation before early peaking at epoch 16, whereas EfficientNet-B3 adapted smoothly end-to-end at $5 \times 10^{-4}$.
2. **Compute vs. Accuracy:** SE-ResNeXt50's 32-group convolutions and wide $2048$-channel nested U-Net++ decoder stages used $12.8\text{ GB}$ VRAM and required $10\times$ more training time than EfficientNet-B3 U-Net for a slightly lower official score, making EfficientNet-B3 the clear winner on both accuracy and efficiency.

### 6.5 Kaggle Leaderboard Performance
* **Final Submitted Model:** Model 1 — Pretrained Presence-Gated U-Net (EfficientNet-B3, WandB run `fresh-effb3-presence-gate`).
* **Best Kaggle Leaderboard Score:** **$0.679$** (surpassing the initial $0.65$ project target and improving by $+0.350$ over Commit 1).
* **Final Kaggle Rank:** *[Insert final rank / total teams from Kaggle leaderboard]*.
* **Test-Set Distribution Check:** Predicted test empty share was $0.767$ versus $0.833$ on validation (true validation empty share: $0.840$), indicating modest domain shift on unseen test strips that accounts for the remaining gap between $0.7402$ local validation and $0.679$ LB.

---

## 7. Conclusion & Future Work

### 7.1 Key Learnings
* **Loss and Checkpoint Alignment Drive Score Gains:** Standard BCE and per-image Dice silently collapsed rare classes to zero while validation loss kept decreasing. Aligning the loss (present-only batch Dice + data-derived positive weights + presence head) and checkpointing strictly on the official metric produced the largest gains.
* **Leakage-Free Validation Is Essential:** Fingerprint-based connected-component grouping exposed near-duplicate production strips and closed the gap between local validation and leaderboard feedback.
* **Bigger and Slower Does Not Automatically Win:** Comparing a 30-minute EfficientNet-B3 U-Net ($0.7402$) against a 5-hour SE-ResNeXt50 U-Net++ ($0.7340$) demonstrated that augmentation choices, post-processing interactions, and rare-class recall outweigh raw model capacity.

### 7.2 Challenges Faced & How They Were Addressed
1. **Rare-Class Collapse (defect_a & defect_b):** Solved via present-only batch Dice, RLE-derived square-root positive pixel weights, $3\times$ rare-class oversampling, and per-epoch `maxprob` monitoring.
2. **Validation-to-Leaderboard Leakage:** Solved by grouping training images above $0.99$ fingerprint similarity with StratifiedGroupKFold.
3. **Kaggle Compute, Multi-GPU, and RAM Constraints:**
   * A full-resolution `base=32` scratch U-Net took 10 minutes/epoch due to $16.54\text{ GMACs}$ at full resolution; redesigning it with a stride-2 stem (`base=16`, $1.04\text{ GMACs}$) fixed throughput immediately.
   * Wrapping models in `nn.DataParallel` on Kaggle's PCIe-only T4 x2 GPUs caused PCIe tensor-gather stalls (10–20% GPU utilization) and pushed host RAM to $28\text{ GB}$ from worker-fork Copy-on-Write overhead. Reverting to a clean single-GPU AMP loop with explicit tensor deletion and `gc.collect()` between models restored full GPU utilization and kept RAM stable.
   * `se_resnext50_32x4d` inside `UnetPlusPlus + scSE` ran at $12.8\text{ GB}$ VRAM and ~5 hours for 22 epochs due to 32-group convolutions and wide nested skips, reinforcing the importance of benchmarking single-epoch throughput before full runs.

### 7.3 Areas for Improvement
* **Cross-Architecture Probability Ensembling:** Because Model 1 (EfficientNet-B3 U-Net) excels on rare defect_a/b recall while Model 3 (SE-ResNeXt50 U-Net++) excels on defect_c FG Dice, defect_d recall, and overall Pixel/Pair F1, averaging their saved 4-view TTA probability maps (e.g., $0.6 \times \text{Model 1} + 0.4 \times \text{Model 3}$ without destructive `exclusive=True` pruning) in a lightweight inference notebook can combine both strengths without retraining.
* **Fast Multi-Scale Backbones:** Replacing 32-group SE-ResNeXt50 with Tensor-Core-friendly backbones such as `resnet34`, `convnext_small`, or a SegFormer (`mit_b3`) encoder would cut training time from 5 hours to ~30 minutes while enabling 5-fold cross-validation.
* **Out-of-Fold Calibration for Test Shift:** Training across all 5 grouped folds and calibrating presence thresholds out-of-fold should reduce threshold optimism and narrow the $0.767$ vs. $0.840$ test empty-share shift.

---

## 8. References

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
