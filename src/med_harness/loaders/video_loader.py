from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw


class VideoCase:
    def __init__(self, path: Path):
        self.path = path
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {path}")
        self.fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
        frames: List[np.ndarray] = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
        if not frames:
            raise ValueError(f"Empty video: {path}")
        self.frames = np.stack(frames, axis=0)  # (T, H, W, 3)

    @property
    def num_frames(self) -> int:
        return int(self.frames.shape[0])

    @property
    def frame_size(self) -> Tuple[int, int]:
        return int(self.frames.shape[2]), int(self.frames.shape[1])

    def select_frames(self, frame_start: int, frame_end: int, sample_mode: str, max_frames: int) -> List[int]:
        frame_start = max(0, min(frame_start, self.num_frames - 1))
        frame_end = max(frame_start, min(frame_end, self.num_frames - 1))
        if sample_mode == "uniform" or frame_end - frame_start + 1 <= max_frames:
            return np.linspace(frame_start, frame_end, num=min(max_frames, frame_end - frame_start + 1), dtype=int).tolist()

        sub = self.frames[frame_start : frame_end + 1].astype(np.float32)
        diffs = np.zeros(len(sub), dtype=np.float32)
        if len(sub) > 1:
            diffs[1:] = np.mean(np.abs(sub[1:] - sub[:-1]), axis=(1, 2, 3))
        top_local = np.argsort(diffs)[-max_frames:]
        return sorted((frame_start + int(i)) for i in top_local)

    def render_frame_grid(
        self,
        frame_start: int = 0,
        frame_end: Optional[int] = None,
        sample_mode: str = "uniform",
        max_frames: int = 9,
        track_box: Optional[List[int]] = None,
        out_size: int = 896,
    ) -> Tuple[Image.Image, List[int], Dict[str, object]]:
        if frame_end is None:
            frame_end = self.num_frames - 1
        indices = self.select_frames(frame_start, frame_end, sample_mode, max_frames)
        grid_n = 3 if len(indices) <= 9 else 4
        cell = out_size // grid_n
        canvas = Image.new("RGB", (out_size, out_size), (12, 14, 18))
        draw = ImageDraw.Draw(canvas)

        w, h = self.frame_size
        intensities: List[float] = []
        for slot, fidx in enumerate(indices[: grid_n * grid_n]):
            r, c = divmod(slot, grid_n)
            img = self.frames[fidx]
            if track_box is not None:
                x1 = max(0, min(w - 1, int(track_box[0] / 1000.0 * w)))
                y1 = max(0, min(h - 1, int(track_box[1] / 1000.0 * h)))
                x2 = max(x1 + 1, min(w, int(track_box[2] / 1000.0 * w)))
                y2 = max(y1 + 1, min(h, int(track_box[3] / 1000.0 * h)))
                img = img[y1:y2, x1:x2]
            intensities.append(float(img.mean()))
            pil_fr = Image.fromarray(img).resize((cell, cell), Image.Resampling.BILINEAR)
            x0, y0 = c * cell, r * cell
            canvas.paste(pil_fr, (x0, y0))
            draw.rectangle([x0 + 4, y0 + 4, x0 + 68, y0 + 24], fill=(0, 0, 0))
            draw.text((x0 + 8, y0 + 7), f"F{fidx}", fill=(96, 165, 250))

        summary: Dict[str, object] = {
            "sampled_count": len(indices),
            "peak_frame": int(indices[int(np.argmax(intensities))]) if intensities else 0,
            "mean_luma": round(float(np.mean(intensities)) if intensities else 0.0, 2),
        }
        return canvas, indices, summary

    def track_roi_over_time(
        self,
        init_bbox_norm: List[int],
        ref_frame: int = 0,
    ) -> Dict[str, object]:
        """
        基于 OpenCV 模板匹配对病灶 ROI 执行逐帧时序追踪，并输出位移轨迹与造影时间-强度曲线（TIC）。
        """
        w, h = self.frame_size
        ref_idx = max(0, min(self.num_frames - 1, int(ref_frame)))
        x1 = max(0, min(w - 2, int(init_bbox_norm[0] / 1000.0 * w)))
        y1 = max(0, min(h - 2, int(init_bbox_norm[1] / 1000.0 * h)))
        x2 = max(x1 + 2, min(w, int(init_bbox_norm[2] / 1000.0 * w)))
        y2 = max(y1 + 2, min(h, int(init_bbox_norm[3] / 1000.0 * h)))

        ref_gray = cv2.cvtColor(self.frames[ref_idx], cv2.COLOR_RGB2GRAY)
        tmpl = ref_gray[y1:y2, x1:x2]
        tw, th = x2 - x1, y2 - y1

        trajectory: List[Dict[str, object]] = []
        tic: List[float] = []
        max_disp = 0.0
        for fi in range(self.num_frames):
            g = cv2.cvtColor(self.frames[fi], cv2.COLOR_RGB2GRAY)
            if tmpl.shape[0] < g.shape[0] and tmpl.shape[1] < g.shape[1]:
                res = cv2.matchTemplate(g, tmpl, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                tx, ty = int(max_loc[0]), int(max_loc[1])
            else:
                tx, ty, max_val = x1, y1, 1.0
            patch = g[ty : ty + th, tx : tx + tw]
            mean_int = round(float(patch.mean()) if patch.size else 0.0, 2)
            disp = float(np.hypot(tx - x1, ty - y1))
            max_disp = max(max_disp, disp)
            tic.append(mean_int)
            trajectory.append({
                "frame_index": fi,
                "timestamp_sec": round(fi / max(self.fps, 1e-3), 3),
                "bbox_px": [tx, ty, tx + tw, ty + th],
                "displacement_px": round(disp, 2),
                "match_score": round(float(max_val), 3),
                "mean_intensity": mean_int,
            })

        peak_frame = int(np.argmax(tic)) if tic else 0
        return {
            "num_frames": self.num_frames,
            "fps": round(self.fps, 2),
            "peak_frame": peak_frame,
            "peak_intensity": tic[peak_frame] if tic else 0.0,
            "baseline_intensity": tic[0] if tic else 0.0,
            "max_displacement_px": round(max_disp, 2),
            "time_intensity_curve": tic,
            "trajectory": trajectory,
        }
