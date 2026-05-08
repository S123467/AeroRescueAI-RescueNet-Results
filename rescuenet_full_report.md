# AeroRescueAI RescueNet 全量语义分割训练结果

## 1. 实验目的

本次实验在 RescueNet 已下载数据上跑完整个语义分割训练闭环，包括：

1. 原始图像与 ColorMask 标注整理。
2. Lightweight U-Net 训练。
3. checkpoint 保存。
4. 验证集与测试集评估。
5. 预测可视化图导出。

本实验用于证明 AeroRescueAI 的 Auto Segmentation 模块已经能够基于 RescueNet 数据完成训练、推理与评估流程。

## 2. 数据集整理结果

数据来源：

```text
D:\AI测试图片
```

整理后的训练目录：

```text
D:\RescueNetMini\data\segmentation_full
```

数据量：

| 划分 | 原图数量 | ColorMask 数量 |
| --- | ---: | ---: |
| train | 3595 | 3595 |
| val | 449 | 449 |
| test | 450 | 450 |
| total | 4494 | 4494 |

目录结构：

```text
segmentation_full/
  train/
    images/
    color_masks/
  val/
    images/
    color_masks/
  test/
    images/
    color_masks/
```

## 3. 类别体系

本次实验使用 RescueNet 11 类语义分割类别：

| 编号 | 类别 |
| ---: | --- |
| 0 | background |
| 1 | water |
| 2 | building-no-damage |
| 3 | building-minor-damage |
| 4 | building-major-damage |
| 5 | building-total-destruction |
| 6 | vehicle |
| 7 | road-clear |
| 8 | road-blocked |
| 9 | tree |
| 10 | pool |

## 4. 模型与训练设置

模型：Lightweight U-Net  
框架：PyTorch  
训练设备：NVIDIA GeForce RTX 5060 Laptop GPU  
训练样本：3595 张  
验证样本：449 张  
输入尺寸：384 × 384  
batch size：1  
训练 epoch：5  
checkpoint 保存策略：保存验证 loss 最低的模型  

最终保存的最佳 checkpoint：

```text
checkpoints/segmentation_model_full.pth
```

说明：5 个 epoch 中，验证 loss 最低出现在 epoch 2，因此最终 checkpoint 对应 epoch 2 的最佳模型，而不是 epoch 5 的最后模型。

训练命令：

```bash
python training/train_segmentation.py \
  --data-root /mnt/d/RescueNetMini/data/segmentation_full \
  --epochs 5 \
  --batch-size 1 \
  --input-size 384 \
  --output checkpoints/segmentation_model_full.pth
```

## 5. 训练过程结果

| Epoch | Train Loss | Train Pixel Accuracy | Val Loss | Val Pixel Accuracy |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.4227 | 0.5189 | 1.3208 | 0.5194 |
| 2 | 1.1521 | 0.6629 | 1.2838 | 0.5436 |
| 3 | 1.0279 | 0.6997 | 1.3028 | 0.5624 |
| 4 | 0.9781 | 0.7132 | 1.2983 | 0.5320 |
| 5 | 0.9457 | 0.7215 | 1.4882 | 0.4718 |

训练现象说明：

1. Train loss 持续下降，说明模型在训练集上正常学习。
2. Val loss 在 epoch 2 达到最低，随后没有继续下降，说明后续可能开始出现过拟合或验证集波动。
3. 因此本次保存 epoch 2 的 checkpoint 作为当前最佳模型。

## 6. 验证集评估结果

验证集样本数：449

评估 checkpoint：

```text
checkpoints/segmentation_model_full.pth
```

| 指标 | 数值 |
| --- | ---: |
| Val Loss | 1.2838 |
| Pixel Accuracy | 0.5436 |
| mIoU | 0.1264 |

验证集 per-class IoU：

| 类别 | IoU |
| --- | ---: |
| background | 0.4890 |
| water | 0.1717 |
| building-no-damage | 0.2781 |
| building-minor-damage | 0.0109 |
| building-major-damage | 0.0000 |
| building-total-destruction | 0.0000 |
| vehicle | 0.0000 |
| road-clear | 0.0714 |
| road-blocked | 0.0000 |
| tree | 0.3693 |
| pool | 0.0000 |

详细 CSV：

```text
outputs/metrics_full_val.csv
```

## 7. 测试集评估结果

测试集样本数：450

| 指标 | 数值 |
| --- | ---: |
| Test Loss | 1.3245 |
| Pixel Accuracy | 0.5304 |
| mIoU | 0.1266 |

测试集 per-class IoU：

| 类别 | IoU |
| --- | ---: |
| background | 0.4670 |
| water | 0.1953 |
| building-no-damage | 0.2677 |
| building-minor-damage | 0.0126 |
| building-major-damage | 0.0000 |
| building-total-destruction | 0.0000 |
| vehicle | 0.0000 |
| road-clear | 0.0800 |
| road-blocked | 0.0000 |
| tree | 0.3699 |
| pool | 0.0000 |

详细 CSV：

```text
outputs/metrics_full_test.csv
```

## 8. 预测效果图

已导出 5 组验证集预测对比图，每张图包含：

```text
原图 | 人工标注 ColorMask | 模型预测图
```

输出目录：

```text
outputs/predictions_full_val
```

已生成文件：

```text
outputs/predictions_full_val/10781_comparison.png
outputs/predictions_full_val/10793_comparison.png
outputs/predictions_full_val/10803_comparison.png
outputs/predictions_full_val/10834_comparison.png
outputs/predictions_full_val/10842_comparison.png
```

## 9. 结果分析

本次全量 RescueNet 训练已经完成，训练、评估与预测可视化链路均已跑通。模型在 background、tree、building-no-damage、water 等类别上已经出现有效识别能力，但在 vehicle、road-blocked、pool、building-major-damage、building-total-destruction 等类别上 IoU 仍为 0 或接近 0。

主要原因可能包括：

1. Lightweight U-Net 模型容量有限。
2. batch size 为 1，训练稳定性有限。
3. 训练 epoch 仅 5 个，尚不足以充分学习少数类别。
4. RescueNet 类别分布不均衡，车辆、泳池、阻断道路等类别像素占比较低。
5. 输入尺寸 384 × 384 对小目标和细长道路区域有信息损失。

因此，该模型目前可作为 Auto Segmentation 工程闭环验证版本，但不应宣称已经达到高精度最终模型。

## 10. 后续建议

1. 继续使用当前 `segmentation_model_full.pth` 作为可运行 checkpoint，证明自动分割流程已接通。
2. 后续训练可提高到 10-30 epoch，并使用早停策略保存最佳验证集模型。
3. 尝试 Attention U-Net 作为增强模型，与 Lightweight U-Net 对比 mIoU、per-class IoU 和推理速度。
4. 引入类别权重或 Dice Loss / Focal Loss，改善少数类别识别。
5. 使用 512 × 512 或更大输入尺寸训练，提高道路、车辆和灾损建筑边界识别能力。

## 11. 可写入报告的表述

本项目基于 RescueNet 高分辨率灾后 UAV 语义分割数据集完成了自动语义分割模块训练闭环。本次实验共整理 RescueNet 图像 4494 张，其中训练集 3595 张、验证集 449 张、测试集 450 张，并采用 11 类像素级语义标签，包括水域、不同损毁等级建筑、车辆、可通行道路、阻断道路、树木和泳池等类别。

模型方面，本项目首先采用 Lightweight U-Net 作为基础模型，在 NVIDIA GeForce RTX 5060 Laptop GPU 上进行训练。训练输入尺寸为 384 × 384，batch size 为 1，共训练 5 个 epoch，并保存验证 loss 最低的 checkpoint。实验生成了 `segmentation_model_full.pth` 模型文件，并在验证集和测试集上完成评估。验证集 pixel accuracy 为 0.5436，mIoU 为 0.1264；测试集 pixel accuracy 为 0.5304，mIoU 为 0.1266。同时，系统导出了 5 组“原图、人工标注 ColorMask、模型预测图”的可视化结果，证明 Auto Segmentation 模块已经能够完成从数据读取、模型训练、checkpoint 保存、模型评估到预测可视化的完整流程。

由于当前模型为轻量级基础模型，且训练轮数较少，对于车辆、阻断道路、泳池和严重损毁建筑等少数类别识别效果仍有限。后续将进一步引入 Attention U-Net 结构，并结合类别权重、更多训练 epoch 和更高输入分辨率提升关键灾情类别的识别能力。
