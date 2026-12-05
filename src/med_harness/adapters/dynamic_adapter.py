from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from med_harness.adapters.base import AdapterStatus, BaseModalityAdapter


class DynamicImagingAdapter(BaseModalityAdapter):
    """
    动态影像/超声底层独立适配器：
    - 分段按需读取（segment-based reading），避免长视频整段载入导致 OOM；
    - 相位相关运动校正（cv2.phaseCorrelate）补偿呼吸/探头抖动漂移；
    - 时相分析（Baseline / Wash-in / Peak / Wash-out 强化曲线）。
    """

    def status(self) -> AdapterStatus:
        return AdapterStatus(
            name="DynamicImagingAdapter",
            backend="OpenCV-Segmented+PhaseCorrelate",
            available_libs={"opencv-python": True, "numpy": True},
            notes="支持分段读取、相位相关运动校正与动态时相曲线分析",
        )

    def load(self, path: Path) -> Dict[str, Any]:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open dynamic video: {path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        cap.release()
        return {"backend": "OpenCV-Segmented", "total_frames": total, "fps": fps, "frame_size": (w, h)}

    def read_segment(
        self,
        path: Path,
        frame_start: int = 0,
        frame_end: int = 30,
        motion_correct: bool = True,
    ) -> Tuple[List[np.ndarray], Dict[str, Any]]:
        """分段读取 [frame_start, frame_end] 帧，并可选执行相位相关运动校正与时相分析。"""
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_start))

        raw_frames: List[np.ndarray] = []
        idx = max(0, frame_start)
        while idx <= frame_end:
            ok, bgr = cap.read()
            if not ok:
                break
            raw_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            idx += 1
        cap.release()

        if not raw_frames:
            return [], {"error": "Empty segment"}

        corrected: List[np.ndarray] = [raw_frames[0]]
        shifts: List[Tuple[float, float]] = [(0.0, 0.0)]
        ref_gray = cv2.cvtColor(raw_frames[0], cv2.COLOR_RGB2GRAY).astype(np.float32)

        for fr in raw_frames[1:]:
            if motion_correct:
                cur_gray = cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY).astype(np.float32)
                (dx, dy), _ = cv2.phaseCorrelate(ref_gray, cur_gray)
                # 限幅避免伪影过校正
                dx = float(np.clip(dx, -20.0, 20.0))
                dy = float(np.clip(dy, -20.0, 20.0))
                M = np.float32([[1, 0, -dx], [0, 1, -dy]])
                aligned = cv2.warpAffine(fr, M, (fr.shape[1], fr.shape[0]), borderMode=cv2.BORDER_REPLICATE)
                corrected.append(aligned)
                shifts.append((round(dx, 2), round(dy, 2)))
            else:
                corrected.append(fr)
                shifts.append((0.0, 0.0))

        luma = [round(float(f.mean()), 2) for f in corrected]
        peak_offset = int(np.argmax(luma))
        peak_frame = frame_start + peak_offset
        baseline = luma[0]
        peak_val = luma[peak_offset]
        end_val = luma[-1]

        phases = {
            "baseline_luma": baseline,
            "peak_frame": peak_frame,
            "peak_luma": peak_val,
            "wash_in_delta": round(peak_val - baseline, 2),
            "wash_out_delta": round(peak_val - end_val, 2),
            "motion_corrected": motion_correct,
            "max_shift_px": round(max((abs(x) + abs(y)) for x, y in shifts), 2),
        }
        return corrected, phases
