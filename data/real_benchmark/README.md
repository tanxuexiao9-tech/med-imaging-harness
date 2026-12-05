# 真实去标识化医学影像评测数据集规范（P1-01）

本目录用于存放**脱敏/去标识化后的真实临床病例数据与专家标注清单**，与离线 `mock_demo` 和合成 `synthetic_demo` 严格隔离，严禁混算临床准确率。

## 1. 推荐目录结构

```text
data/real_benchmark/
├── README.md                  # 本说明文档
├── manifest.json              # 真实标注清单（参考 benchmarks/real_dataset_manifest.template.json）
├── ct/                        # 脱敏 CT NIfTI (.nii.gz) 或 DICOM 序列子目录
├── mri/                       # 脱敏 MRI 多序列目录 (T1 / T2 / FLAIR / DWI)
├── dynamic_video/             # 脱敏动态超声/造影视频 (.mp4)
└── wsi/                       # 脱敏全视野病理切片 (.svs / .tif)
```

## 2. 患者级划分与去标识化铁律

1. **去标识化**：入库前必须清除 DICOM 中的 `PatientName`、`PatientID`、`PatientBirthDate`、`InstitutionName` 等直接标识符，仅保留匿名 `patient_uid` 与 `study_uid`。
2. **患者级切分**：训练/验证/测试划分必须按 `patient_uid` 隔离，禁止同一患者的不同切片或序列同时出现在测试与参考集中。
3. **三类评测隔离**：
   - `evaluation_mode = mock`：仅用于离线演示与链路冒烟；
   - `evaluation_mode = real_model`：真实大模型推理链路测试；
   - `evaluation_mode = ground_truth`：面向本目录真实专家标注的独立量化评测（分类 Accuracy/F1、检测 IoU/Dice/中心距、证据核验率、P50/P95 延迟与真实 API Token）。
