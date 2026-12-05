---
name: ct-mri-spatial-navigator
description: CT 与 MRI 三维体数据空间导航技能，支持轴位/矢状位/冠状位切层、HU 窗宽窗位渲染（肺窗/纵隔窗/骨窗/脑窗）及靶向 ROI 高清放大。
---
# ct-mri-spatial-navigator

面向 `.dcm` / DICOM 序列文件夹 / `.nii.gz` / `.npz` 三维体数据，先输出 `4x4` 轴位概览拼图与 HU/高信号定量扫描结果，再调用 `navigate_3d_volume` 精查最大截面积层与局部 ROI 边界。
