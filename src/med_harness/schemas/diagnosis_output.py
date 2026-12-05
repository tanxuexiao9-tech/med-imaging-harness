from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class LesionClinicalProfile(BaseModel):
    """病灶五维临床核心特征评估结构。"""

    anatomical_location: str = Field(default="见定位框标注区", description="大致解剖定位")
    modality_anchor: str = Field(default="-", description="切片/帧/病理层级锚点")
    bbox_norm: Optional[List[int]] = Field(default=None, description="病灶大致位置框 [x1, y1, x2, y2] (0-1000)")
    lesion_nature: str = Field(..., description="病灶性质（如实性/磨玻璃/囊性/富血供/核异型等）")
    density_level: str = Field(..., description="密度高低及 HU/灰度/回声/信号特征")
    size_summary: str = Field(..., description="病灶大小（最大径、体积或大致视野占比）")
    margin_smoothness: str = Field(..., description="边缘是否光滑及形态规则度")
    biological_activity: str = Field(..., description="生物活动度倾向及进一步核验建议")


class EvidenceItem(BaseModel):
    """P0 任务 3 统一多模态证据协议（支持 CT/MRI/超声/动态影像/WSI 全链路溯源）。"""

    evidence_id: str = Field(..., description="工具返回的证据唯一编号，如 EV-01")
    case_id: str = Field(default="", description="所属病例 ID")
    modality: str = Field(default="", description="所属影像模态")

    source_file: str = Field(default="", description="原始影像文件路径")
    source_view_id: Optional[str] = Field(default=None, description="真实来源视图编号，如 VW-02")
    source_tool_call_id: str = Field(default="", description="来源工具调用 ID")

    finding: str = Field(..., description="该区域观察到的影像或病理征象")
    modality_anchor: str = Field(..., description="定位锚点，如 axial_slice_28 / frames_18_26 / wsi_level0")

    bbox_norm: Optional[List[int]] = Field(default=None, description="全图归一化坐标 [x1, y1, x2, y2]")
    orig_pixel_bbox: Optional[List[int]] = Field(default=None, description="映射回原图的二维像素坐标")
    voxel_coordinate: Optional[List[float]] = Field(default=None, description="三维体素坐标 [ix, iy, iz]")
    physical_coordinate_mm: Optional[List[float]] = Field(default=None, description="患者物理空间坐标 [px, py, pz] (mm)")

    coordinate_system: Optional[str] = Field(default=None, description="物理坐标系（LPS 或 RAS）")
    slice_index: Optional[int] = Field(default=None, description="3D 切片索引")
    frame_index: Optional[int] = Field(default=None, description="动态影像帧索引")

    mask_path: Optional[str] = Field(default=None, description="分割掩码路径（可选）")
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="单条证据置信度")

    evidence_source_type: str = Field(default="observed", description="observed | heuristic_candidate | model_prediction | human_verified")
    model_id: Optional[str] = Field(default=None, description="来源模型 ID（若有）")
    model_version: Optional[str] = Field(default=None, description="来源模型版本（若有）")
    created_at: Optional[float] = Field(default=None, description="证据创建时间戳")
    verification_status: str = Field(
        default="unverified",
        description="verified | unverified | invalid_reference | coordinate_mismatch | source_missing | insufficient_evidence",
    )
    verified: bool = Field(default=False, description="布尔快捷标识，仅当 verification_status=='verified' 时为 True")
    anatomical_location: Optional[str] = Field(default=None, description="人体解剖部位描述（如右肺下叶）")
    max_diameter_mm: Optional[float] = Field(default=None, description="病灶三维最大径 (mm)")
    volume_mm3: Optional[float] = Field(default=None, description="病灶三维真实体积 (mm^3)")
    volume_cm3: Optional[float] = Field(default=None, description="病灶三维真实体积 (cm^3)")
    density_uniformity: Optional[str] = Field(default=None, description="病灶内部密度均匀性及 HU/灰度统计")
    validation_reason: str = Field(default="", description="空间与来源校验说明")


class DiagnosisReport(BaseModel):
    case_id: str
    modality: Literal["ct_3d", "mri_3d", "ultrasound", "dynamic_video", "wsi_pathology"]
    primary_diagnosis: str = Field(..., description="主要诊断结论")
    differential_diagnoses: List[str] = Field(default_factory=list, description="鉴别诊断列表")
    confidence: float = Field(..., ge=0.0, le=1.0, description="诊断置信度 0-1")
    verification_status: str = Field(
        default="unverified",
        description="报告整体证据核验状态：verified / insufficient_evidence / invalid_reference / coordinate_mismatch / source_missing / unverified",
    )
    evidences: List[EvidenceItem] = Field(default_factory=list, description="支撑诊断的定位证据链")
    lesion_profile: Optional[LesionClinicalProfile] = Field(
        default=None,
        description="病灶五维临床特征（性质、密度高低、大小、边缘是否光滑、生物活动度）",
    )
    reasoning_summary: str = Field(..., description="结合多尺度/空间/时序证据的临床推理摘要")


def validate_report(data: Dict[str, Any]) -> DiagnosisReport:
    if hasattr(DiagnosisReport, "model_validate"):
        return DiagnosisReport.model_validate(data)  # type: ignore[attr-defined]
    return DiagnosisReport.parse_obj(data)


def dump_report(report: DiagnosisReport) -> Dict[str, Any]:
    if hasattr(report, "model_dump"):
        return report.model_dump()  # type: ignore[attr-defined]
    return report.dict()
