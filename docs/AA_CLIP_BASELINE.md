# AA-CLIP Baseline Model

## 1. Project Title

Enhanced AA-CLIP for Robust Zero-Shot Visual Anomaly Detection and Localization.

## 2. Base Research Paper

**Title:** AA-CLIP: Enhancing Zero-Shot Anomaly Detection via Anomaly-Aware CLIP.

**Publication:** CVPR 2025.

## 3. Purpose of the Baseline

The original AA-CLIP model is selected as the baseline for our major project.

Before developing our proposed enhancement, we need to understand and evaluate the original model.

The baseline will help us compare the performance of the original model with our future enhanced model.

## 4. Working Principle of AA-CLIP

AA-CLIP is based on CLIP (Contrastive Language-Image Pre-training).

It improves the ability of CLIP to distinguish normal and abnormal image regions.

The main working steps are:

1. Extract visual features from the input image using CLIP.
2. Create anomaly-aware text representations for normal and abnormal conditions.
3. Adapt visual and text features using residual adapters.
4. Align image patch features with normal and abnormal text representations.
5. Generate an anomaly map to identify abnormal regions.
6. Produce an image-level anomaly prediction.

## 5. Main Components

- CLIP visual encoder.
- Anomaly-aware text anchors.
- Residual adapters.
- Text feature adaptation.
- Image feature adaptation.
- Patch-level feature alignment.
- Anomaly localization.

## 6. Dataset Scope

Our project uses four datasets:

1. MVTec AD
2. VisA
3. MPDD
4. BTAD

## 7. Baseline Implementation Status

- Original AA-CLIP selected as baseline: Completed.
- Remote GPU environment configured: Completed.
- Source-code inspection: Pending.
- Pretrained checkpoint verification: Pending.
- Baseline inference: Pending.
- Baseline training and evaluation: Pending.
- Baseline metric collection: Pending.

## 8. Planned Baseline Evaluation

We plan to evaluate the original AA-CLIP model using:

- Image-level AUROC.
- Pixel-level AUROC.
- PRO/AUPRO.
- Accuracy.
- Precision.
- Recall.
- F1-score.

Actual values will be added after experiments are conducted.

## 9. Future Comparison

After establishing the original AA-CLIP baseline, we will investigate transformation-consistency regularization.

The original model's performance will be compared with the enhanced model using the same evaluation protocol.

**Note:** This document describes the selected baseline and planned evaluation. It does not claim that baseline training or evaluation has already been completed.