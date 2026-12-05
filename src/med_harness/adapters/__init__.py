from .base import AdapterStatus, BaseModalityAdapter, RUNTIME_MODES
from .ct_mri_adapter import CTMRIAdapter
from .detector_adapter import DetectionCandidate, DetectorAdapter, DetectorResult
from .dynamic_adapter import DynamicImagingAdapter
from .medsam2_adapter import MedSAM2Adapter, find_medsam2_checkpoint, render_mask_overlay_b64
from .segmentation_adapter import SegmentationAdapter, SegmentationResult
from .vlm_adapter import VLMAdapter
from .wsi_adapter import WSIAdapter


def get_all_adapter_statuses() -> list[dict]:
    adapters = [
        VLMAdapter(),
        CTMRIAdapter(),
        DetectorAdapter(),
        SegmentationAdapter(),
        DynamicImagingAdapter(),
        WSIAdapter(),
    ]
    return [
        {
            "name": a.status().name,
            "backend": a.status().backend,
            "available_libs": a.status().available_libs,
            "notes": a.status().notes,
        }
        for a in adapters
    ]


__all__ = [
    "AdapterStatus",
    "BaseModalityAdapter",
    "RUNTIME_MODES",
    "VLMAdapter",
    "CTMRIAdapter",
    "DetectorAdapter",
    "DetectionCandidate",
    "DetectorResult",
    "MedSAM2Adapter",
    "find_medsam2_checkpoint",
    "render_mask_overlay_b64",
    "SegmentationAdapter",
    "SegmentationResult",
    "DynamicImagingAdapter",
    "WSIAdapter",
    "get_all_adapter_statuses",
]
