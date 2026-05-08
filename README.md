# AeroRescueAI RescueNet Segmentation Results

This repository contains the RescueNet semantic segmentation experiment deliverables for the AeroRescueAI project.

## Contents

- `AeroRescueAI_RescueNet_最终实验报告.docx`: final experiment report.
- `segmentation_model_full.pth`: PyTorch checkpoint trained on the full RescueNet segmentation split.
- `metrics_full_val.csv`: validation metrics.
- `metrics_full_test.csv`: test metrics.
- `predictions_full_val/`: five visual comparison images, each containing original image, ColorMask label, and model prediction.

## Dataset Split

- Train: 3595 images
- Val: 449 images
- Test: 450 images

## Main Results

- Val pixel accuracy: 0.5436
- Val mIoU: 0.1264
- Test pixel accuracy: 0.5304
- Test mIoU: 0.1266

## Notes

The checkpoint is a PyTorch `.pth` file. It is intended for loading through the project training/evaluation code, not for direct viewing.
