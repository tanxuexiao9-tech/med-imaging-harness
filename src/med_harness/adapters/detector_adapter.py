from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from med_harness.loaders.quant_extractor import extract_top_k_candidates
from .base import AdapterStatus, BaseModalityAdapter


@dataclass
class DetectionCandidate:
    candidate_id: str
    bbox_norm: List[int]
    slice_range: List[int]
    score: Optional[float]
    source: str  # "model_prediction" | "heuristic_candidate"
    is_ai_model: bool
    verified: bool = False
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "bbox_norm": self.bbox_norm,
            "slice_range": self.slice_range,
            "score": self.score,
            "source": self.source,
            "is_ai_model": self.is_ai_model,
            "verified": self.verified,
            "note": self.note,
        }


@dataclass
class DetectorResult:
    case_id: str
    mode: str  # "model_inference" | "heuristic_only"
    is_ai_model: bool
    model_id: str
    model_version: str
    weights_hash: Optional[str]
    inference_latency_ms: float
    candidates: List[DetectionCandidate] = field(default_factory=list)
    warning: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "case_id": self.case_id,
            "mode": self.mode,
            "is_ai_model": self.is_ai_model,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "weights_hash": self.weights_hash,
            "inference_latency_ms": self.inference_latency_ms,
            "candidates": [c.to_dict() for c in self.candidates],
            "warning": self.warning,
        }


class DetectorAdapter(BaseModalityAdapter):
    """
    P0-02 专用病灶检测模型 Adapter：
    - 严格分离“真实预训练检测模型”与“启发式初筛候选（heuristic_only）”。
    - 未加载真实权重时，显式返回 is_ai_model=False, mode='heuristic_only' 并给出告警，
      严禁伪装成 AI 已完成病灶检测或伪造模型置信度。
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self._config: Dict[str, Any] = dict(config or {})
        self._loaded: bool = False
        self._model_id: str = str(self._config.get("model_id", "unconfigured_detector"))
        self._version: str = str(self._config.get("version", "0.0.0"))
        self._weights_path: Optional[Path] = Path(self._config["weights_path"]) if self._config.get("weights_path") else None
        self._weights_hash: Optional[str] = None
        self._has_monai: bool = self._check_lib("monai")
        self._call_count: int = 0

    @staticmethod
    def _check_lib(name: str) -> bool:
        try:
            __import__(name)
            return True
        except Exception:
            return False

    def load_model(self, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if config:
            self._config.update(config)
            self._model_id = str(self._config.get("model_id", self._model_id))
            self._version = str(self._config.get("version", self._version))
            if self._config.get("weights_path"):
                self._weights_path = Path(self._config["weights_path"])

        if self._weights_path and self._weights_path.exists() and self._weights_path.is_file():
            h = hashlib.sha256()
            h.update(self._weights_path.read_bytes())
            self._weights_hash = h.hexdigest()[:16]
            self._loaded = self._has_monai
        else:
            self._weights_hash = None
            self._loaded = False

        return self.model_metadata()

    def load(self, path: Path) -> Dict[str, Any]:
        return self.load_model({"weights_path": str(path)})

    def unload(self) -> None:
        self._loaded = False

    def model_metadata(self) -> Dict[str, Any]:
        return {
            "model_id": self._model_id,
            "version": self._version,
            "weights_path": str(self._weights_path) if self._weights_path else None,
            "weights_hash": self._weights_hash,
            "monai_available": self._has_monai,
            "loaded": self._loaded,
            "license": self._config.get("license", "unspecified"),
            "preprocess": self._config.get("preprocess", {"resample_mm": [1.0, 1.0, 1.0], "hu_clip": [-1000, 400]}),
        }

    def status(self) -> AdapterStatus:
        backend = f"MONAI-Detector({self._model_id})" if self._loaded else "Heuristic-Only (未加载检测权重)"
        return AdapterStatus(
            name="DetectorAdapter",
            backend=backend,
            available_libs={"monai": self._has_monai, "weights_ready": self._weights_hash is not None},
            notes="P0-02 专用病灶检测适配层；无真实检测权重时严格标记 heuristic_only，不冒充 AI 确诊。",
        )

    def health_check(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "ai_model_ready": self._loaded,
            "mode": "model_inference" if self._loaded else "heuristic_only",
            "metadata": self.model_metadata(),
        }

    def get_metrics(self) -> Dict[str, Any]:
        return {
            "name": "DetectorAdapter",
            "calls": self._call_count,
            "ai_model_ready": self._loaded,
        }

    def predict(self, request: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self._call_count += 1
        case_id = str(request.get("case_id", "UNKNOWN"))
        volume = request.get("volume")
        top_k = int(request.get("top_k", 3))

        candidates: List[DetectionCandidate] = []
        if isinstance(volume, np.ndarray) and volume.ndim == 3:
            mid_z = volume.shape[0] // 2
            raw_cands = extract_top_k_candidates(volume[mid_z], top_k=top_k)
            for idx, c in enumerate(raw_cands, start=1):
                candidates.append(
                    DetectionCandidate(
                        candidate_id=f"CAND-{idx:02d}",
                        bbox_norm=c["bbox_norm"],
                        slice_range=[max(0, mid_z - 2), min(volume.shape[0] - 1, mid_z + 2)],
                        score=None,  # 启发式初筛严禁伪造模型概率置信度
                        source="heuristic_candidate",
                        is_ai_model=False,
                        verified=False,
                        note="非模型确诊候选（HU/对比度初筛提示，须经局部复核或专用检测模型确认）",
                    )
                )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        res = DetectorResult(
            case_id=case_id,
            mode="heuristic_only",
            is_ai_model=False,
            model_id="heuristic_screening" if not self._loaded else self._model_id,
            model_version="1.0-heuristic" if not self._loaded else self._version,
            weights_hash=self._weights_hash,
            inference_latency_ms=latency_ms,
            candidates=candidates,
            warning="当前未加载真实预训练病灶检测模型权重，已显式降级为 heuristic_only 候选提示（非 AI 确诊）。",
        )
        return res.to_dict()
