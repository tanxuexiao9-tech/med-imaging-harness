from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


class WSICase:
    """支持 OpenSlide 原生金字塔；未装 openslide 时自动回退为多尺度内存金字塔。"""

    def __init__(self, path: Path):
        self.path = path
        self._osr = None
        self._base_img: Optional[Image.Image] = None

        try:
            import openslide  # type: ignore

            self._osr = openslide.OpenSlide(str(path))
            self.level_dimensions = list(self._osr.level_dimensions)
            self.level_downsamples = [float(d) for d in self._osr.level_downsamples]
        except Exception:
            img = Image.open(path).convert("RGB")
            self._base_img = img
            w0, h0 = img.size
            self.level_dimensions = []
            self.level_downsamples = []
            for lvl in range(4):
                scale = 2**lvl
                if w0 // scale < 224 or h0 // scale < 224:
                    break
                self.level_dimensions.append((w0 // scale, h0 // scale))
                self.level_downsamples.append(float(scale))
            if not self.level_dimensions:
                self.level_dimensions = [(w0, h0)]
                self.level_downsamples = [1.0]

    @property
    def max_level(self) -> int:
        return len(self.level_dimensions) - 1

    def render_overview(self, out_size: int = 896) -> Image.Image:
        top_lvl = self.max_level
        w, h = self.level_dimensions[top_lvl]
        if self._osr is not None:
            region = self._osr.read_region((0, 0), top_lvl, (w, h)).convert("RGB")
        else:
            assert self._base_img is not None
            region = self._base_img.resize((w, h), Image.Resampling.BILINEAR)
        return region.resize((out_size, out_size), Image.Resampling.BILINEAR)

    def read_tile(
        self,
        level: int,
        center_x_norm: int,
        center_y_norm: int,
        tile_size: int = 448,
    ) -> Tuple[Image.Image, Dict[str, object]]:
        level = max(0, min(level, self.max_level))
        w0, h0 = self.level_dimensions[0]
        downsample = self.level_downsamples[level]

        cx0 = int(center_x_norm / 1000.0 * w0)
        cy0 = int(center_y_norm / 1000.0 * h0)
        span0 = int(tile_size * downsample)

        x0 = max(0, min(w0 - span0, cx0 - span0 // 2))
        y0 = max(0, min(h0 - span0, cy0 - span0 // 2))

        if self._osr is not None:
            tile = self._osr.read_region((x0, y0), level, (tile_size, tile_size)).convert("RGB")
        else:
            assert self._base_img is not None
            crop = self._base_img.crop((x0, y0, min(w0, x0 + span0), min(h0, y0 + span0)))
            tile = crop.resize((tile_size, tile_size), Image.Resampling.BICUBIC)

        arr = np.asarray(tile)
        blank_ratio = float(np.mean(np.all(arr > 235, axis=-1)))
        meta: Dict[str, object] = {
            "level": level,
            "downsample": downsample,
            "level0_bbox": [x0, y0, min(w0, x0 + span0), min(h0, y0 + span0)],
            "tissue_ratio": round(1.0 - blank_ratio, 3),
            "is_mostly_blank": blank_ratio > 0.85,
        }
        return tile, meta
