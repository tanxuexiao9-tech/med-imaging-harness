from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Dict

from med_harness.adapters.base import AdapterStatus, BaseModalityAdapter
from med_harness.loaders.wsi_loader import WSICase


def _has(pkg: str) -> bool:
    try:
        importlib.import_module(pkg)
        return True
    except Exception:
        return False


class WSIAdapter(BaseModalityAdapter):
    """
    全视野病理切片（WSI）底层独立适配器：
    - 优先接入 OpenSlide 与 TIAToolbox（支持组织掩码与多尺度瓦片提取）；
    - 未安装时平滑降级至 Pillow 多尺度内存金字塔（WSICase）。
    """

    def __init__(self) -> None:
        self.has_openslide = _has("openslide")
        self.has_tiatoolbox = _has("tiatoolbox")

    def status(self) -> AdapterStatus:
        backend = "TIAToolbox+OpenSlide" if (self.has_tiatoolbox and self.has_openslide) else (
            "OpenSlide" if self.has_openslide else "Pillow-Pyramid-Fallback"
        )
        return AdapterStatus(
            name="WSIAdapter",
            backend=backend,
            available_libs={"OpenSlide": self.has_openslide, "TIAToolbox": self.has_tiatoolbox},
            notes="支持 OpenSlide 原生金字塔与 TIAToolbox 组织掩码分析",
        )

    def load(self, path: Path) -> Dict[str, Any]:
        if self.has_tiatoolbox:
            try:
                from tiatoolbox.wsicore.wsireader import WSIReader  # type: ignore

                reader = WSIReader.open(str(path))
                info = reader.info.as_dict()
                return {"backend": "TIAToolbox", "info": info, "wsi_case": WSICase(path)}
            except Exception:
                pass
        wsi = WSICase(path)
        return {
            "backend": "OpenSlide" if wsi._osr is not None else "Pillow-Pyramid-Fallback",
            "level_dimensions": wsi.level_dimensions,
            "level_downsamples": wsi.level_downsamples,
            "wsi_case": wsi,
        }
