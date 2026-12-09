# Transformation-Consistency Enhancement

## 1. Introduction

Our project, Enhanced AA-CLIP for Robust Zero-Shot Visual Anomaly Detection and Localization, aims to improve the performance of the original AA-CLIP model.

## 2. Proposed Enhancement

We propose Transformation-Consistency Regularization to improve the stability and robustness of anomaly detection and localization.

## 3. Image Transformations

We plan to investigate four image transformations:

1. Brightness changes
2. Gaussian blur
3. Noise addition
4. Image rotation

## 4. Working Principle

The same input image is given to the model in its original and transformed forms.

The anomaly maps generated from both versions are compared. The model is encouraged to produce consistent anomaly localization results even when small changes are applied to the input image.

## 5. Objective

The main objective is to reduce variations in anomaly localization caused by minor image changes and improve the robustness of the model.

## 6. Current Status

- Proposed enhancement: Identified.
- Methodology documentation: Prepared.
- Code implementation: Pending.
- Experimental evaluation: Pending.