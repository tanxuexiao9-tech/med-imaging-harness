from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from med_harness.evidence import EvidenceManager, ViewRegistry
from med_harness.loaders import VideoCase, VolumeCase, WSICase, encode_pil_base64
from med_harness.loaders.quant_extractor import extract_quantitative_summary
from med_harness.spatial import ROITransform, VolumeGeometry, map_coordinate_to_anatomy, measure_lesion_3d


@dataclass
class ToolCallResult:
    text_payload: Dict[str, Any]
    image: Optional[Image.Image] = None
    image_b64: Optional[str] = None
    image_tag: str = ""
    view_id: Optional[str] = None
    is_overview: bool = False


@dataclass
class CaseSandbox:
    case_id: str
    modality: str
    file_path: Path
    overview_size: int = 896
    roi_size: int = 448
    _case_obj: Any = field(init=False, default=None)
    _call_cache: Dict[str, ToolCallResult] = field(default_factory=dict)
    view_registry: ViewRegistry = field(default_factory=ViewRegistry)
    evidence_manager: EvidenceManager = field(init=False)

    def __post_init__(self) -> None:
        self.evidence_manager = EvidenceManager(view_registry=self.view_registry)
        if self.modality in ("ct_3d", "mri_3d"):
            self._case_obj = VolumeCase(self.file_path)
        elif self.modality in ("dynamic_video", "ultrasound"):
            self._case_obj = VideoCase(self.file_path)
        elif self.modality == "wsi_pathology":
            self._case_obj = WSICase(self.file_path)
        else:
            raise ValueError(f"Unsupported modality: {self.modality}")

    @property
    def evidences(self) -> List[Dict[str, Any]]:
        return self.evidence_manager.all_records()

    def _volume_geometry(self) -> Optional[VolumeGeometry]:
        if isinstance(self._case_obj, VolumeCase):
            return VolumeGeometry(
                shape=self._case_obj.shape,
                spacing=self._case_obj.spacing,
                origin=self._case_obj.origin,
                direction=self._case_obj.direction,
                coordinate_system=self._case_obj.coordinate_system,
            )
        return None

    def _orig_frame_size(self) -> tuple[int, int]:
        if isinstance(self._case_obj, VolumeCase):
            _, h, w = self._case_obj.shape
            return (w, h)
        if isinstance(self._case_obj, VideoCase):
            return self._case_obj.frame_size
        assert isinstance(self._case_obj, WSICase)
        return self._case_obj.level_dimensions[0]

    def build_initial_overview(self) -> ToolCallResult:
        orig_sz = self._orig_frame_size()
        geom = self._volume_geometry()
        if isinstance(self._case_obj, VolumeCase):
            img, indices = self._case_obj.render_contact_sheet(
                axis="axial", window_preset="lung" if self.modality == "ct_3d" else "default", out_size=self.overview_size
            )
            anchor = f"axial_overview_{indices[0]}_{indices[-1]}"
            meta: Dict[str, Any] = {
                "case_id": self.case_id,
                "modality": self.modality,
                "volume_shape_zyx": list(self._case_obj.shape),
                "spacing_mm": list(self._case_obj.spacing),
                "overview_slices": indices,
            }
            sl_idx = indices[len(indices) // 2] if indices else 0
            fr_idx = None
            wsi_lvl = None
        elif isinstance(self._case_obj, VideoCase):
            img, indices, summary = self._case_obj.render_frame_grid(
                sample_mode="uniform", max_frames=9, out_size=self.overview_size
            )
            anchor = f"frames_overview_{indices[0]}_{indices[-1]}"
            meta = {
                "case_id": self.case_id,
                "modality": self.modality,
                "total_frames": self._case_obj.num_frames,
                "fps": self._case_obj.fps,
                "overview_frames": indices,
                **summary,
            }
            sl_idx = None
            fr_idx = int(summary.get("peak_frame", 0))
            wsi_lvl = None
        else:
            assert isinstance(self._case_obj, WSICase)
            img = self._case_obj.render_overview(out_size=self.overview_size)
            anchor = f"wsi_overview_L{self._case_obj.max_level}"
            meta = {
                "case_id": self.case_id,
                "modality": self.modality,
                "max_level": self._case_obj.max_level,
                "level_dimensions": self._case_obj.level_dimensions,
            }
            sl_idx = None
            fr_idx = None
            wsi_lvl = self._case_obj.max_level

        vrec = self.view_registry.register(
            case_id=self.case_id,
            modality=self.modality,
            source_file=str(self.file_path),
            source_tool="build_initial_overview",
            source_tool_call_id="init_overview",
            anchor=anchor,
            image_size=img.size,
            orig_frame_size=orig_sz,
            slice_index=sl_idx,
            frame_index=fr_idx,
            wsi_level=wsi_lvl,
            geometry=geom,
            is_overview=True,
            meta=meta,
        )
        meta["view_id"] = vrec.view_id
        meta["quantitative_findings"] = extract_quantitative_summary(self._case_obj, self.modality)
        return ToolCallResult(
            text_payload=meta,
            image=img,
            image_b64=encode_pil_base64(img),
            image_tag=f"{vrec.view_id}_{self.case_id}_overview",
            view_id=vrec.view_id,
            is_overview=True,
        )

    def execute(self, tool_name: str, args: Dict[str, Any], tool_call_id: str = "tool_call") -> ToolCallResult:
        cache_key = f"{tool_name}:{json.dumps(args, sort_keys=True)}"
        if cache_key in self._call_cache and tool_name != "commit_evidence_and_measure":
            cached = self._call_cache[cache_key]
            return ToolCallResult(
                text_payload={
                    "cache_hit": True,
                    "view_id": cached.view_id,
                    "notice": f"该区域与参数已查看（对应视图 {cached.view_id}），请勿重复调用；请切换视角或使用该 view_id 提交证据。",
                },
                view_id=cached.view_id,
            )

        if tool_name == "navigate_3d_volume":
            res = self._run_navigate_3d(args, tool_call_id)
        elif tool_name == "analyze_temporal_frames":
            res = self._run_temporal(args, tool_call_id)
        elif tool_name == "browse_wsi_pyramid":
            res = self._run_wsi(args, tool_call_id)
        elif tool_name == "commit_evidence_and_measure":
            res = self._run_commit_evidence(args, tool_call_id)
        else:
            res = ToolCallResult(text_payload={"error": f"Unknown tool: {tool_name}"})

        if tool_name != "commit_evidence_and_measure":
            self._call_cache[cache_key] = res
        return res

    def _run_navigate_3d(self, args: Dict[str, Any], tool_call_id: str) -> ToolCallResult:
        assert isinstance(self._case_obj, VolumeCase)
        orig_sz = self._orig_frame_size()
        geom = self._volume_geometry()
        axis = args.get("axis", "axial")
        s_start = int(args.get("slice_start", 0))
        s_end = int(args.get("slice_end", s_start))
        preset = args.get("window_preset", "default")
        roi_box = args.get("roi_box")

        if roi_box is not None:
            mid_slice = (s_start + s_end) // 2
            img, stats = self._case_obj.render_roi_crop(
                axis=axis, slice_idx=mid_slice, roi_box=roi_box, window_preset=preset, out_size=self.roi_size
            )
            px = stats["pixel_bbox"]
            roi_tf = ROITransform(
                orig_width=orig_sz[0],
                orig_height=orig_sz[1],
                crop_x1=int(px[0]),
                crop_y1=int(px[1]),
                crop_x2=int(px[2]),
                crop_y2=int(px[3]),
                roi_width=img.size[0],
                roi_height=img.size[1],
            )
            vrec = self.view_registry.register(
                case_id=self.case_id,
                modality=self.modality,
                source_file=str(self.file_path),
                source_tool="navigate_3d_volume",
                source_tool_call_id=tool_call_id,
                anchor=f"{axis}_slice_{mid_slice}",
                image_size=img.size,
                orig_frame_size=orig_sz,
                axis=axis,
                slice_index=mid_slice,
                roi_transform=roi_tf,
                geometry=geom,
                is_overview=False,
                meta=stats,
            )
            return ToolCallResult(
                text_payload={"view_id": vrec.view_id, "axis": axis, "window": preset, **stats},
                image=img,
                image_b64=encode_pil_base64(img),
                image_tag=f"{vrec.view_id}_roi_{axis}_{mid_slice}",
                view_id=vrec.view_id,
            )

        img, indices = self._case_obj.render_contact_sheet(
            axis=axis, slice_start=s_start, slice_end=s_end, window_preset=preset, out_size=self.overview_size
        )
        vrec = self.view_registry.register(
            case_id=self.case_id,
            modality=self.modality,
            source_file=str(self.file_path),
            source_tool="navigate_3d_volume",
            source_tool_call_id=tool_call_id,
            anchor=f"{axis}_slices_{s_start}_{s_end}",
            image_size=img.size,
            orig_frame_size=orig_sz,
            axis=axis,
            slice_index=(s_start + s_end) // 2,
            geometry=geom,
            is_overview=True,
        )
        return ToolCallResult(
            text_payload={"view_id": vrec.view_id, "axis": axis, "window": preset, "slices_shown": indices},
            image=img,
            image_b64=encode_pil_base64(img),
            image_tag=f"{vrec.view_id}_grid_{axis}_{s_start}_{s_end}",
            view_id=vrec.view_id,
            is_overview=True,
        )

    def _run_temporal(self, args: Dict[str, Any], tool_call_id: str) -> ToolCallResult:
        assert isinstance(self._case_obj, VideoCase)
        orig_sz = self._orig_frame_size()
        f_start = int(args.get("frame_start", 0))
        f_end = int(args.get("frame_end", self._case_obj.num_frames - 1))
        mode = args.get("sample_mode", "motion_peak")
        max_f = int(args.get("max_frames", 9))
        track_box = args.get("track_box")
        out_sz = self.roi_size if track_box is not None else self.overview_size

        img, indices, summary = self._case_obj.render_frame_grid(
            frame_start=f_start,
            frame_end=f_end,
            sample_mode=mode,
            max_frames=max_f,
            track_box=track_box,
            out_size=out_sz,
        )
        vrec = self.view_registry.register(
            case_id=self.case_id,
            modality=self.modality,
            source_file=str(self.file_path),
            source_tool="analyze_temporal_frames",
            source_tool_call_id=tool_call_id,
            anchor=f"frames_{f_start}_{f_end}",
            image_size=img.size,
            orig_frame_size=orig_sz,
            frame_index=int(summary.get("peak_frame", f_start)),
            is_overview=(track_box is None),
            meta=summary,
        )
        return ToolCallResult(
            text_payload={"view_id": vrec.view_id, "frames_shown": indices, "track_box": track_box, **summary},
            image=img,
            image_b64=encode_pil_base64(img),
            image_tag=f"{vrec.view_id}_frames_{f_start}_{f_end}",
            view_id=vrec.view_id,
            is_overview=(track_box is None),
        )

    def _run_wsi(self, args: Dict[str, Any], tool_call_id: str) -> ToolCallResult:
        assert isinstance(self._case_obj, WSICase)
        orig_sz = self._orig_frame_size()
        level = int(args.get("level", 0))
        cx = int(args.get("center_x_norm", 500))
        cy = int(args.get("center_y_norm", 500))
        tile_sz = int(args.get("tile_size", self.roi_size))

        img, meta = self._case_obj.read_tile(level=level, center_x_norm=cx, center_y_norm=cy, tile_size=tile_sz)
        if meta.get("is_mostly_blank"):
            return ToolCallResult(
                text_payload={
                    **meta,
                    "notice": "该视野超过 85% 为空白玻片背景，未传输图像以节省 Token，请重新选择组织区坐标。",
                }
            )
        l0 = meta["level0_bbox"]
        roi_tf = ROITransform(
            orig_width=orig_sz[0],
            orig_height=orig_sz[1],
            crop_x1=int(l0[0]),
            crop_y1=int(l0[1]),
            crop_x2=int(l0[2]),
            crop_y2=int(l0[3]),
            roi_width=img.size[0],
            roi_height=img.size[1],
        )
        vrec = self.view_registry.register(
            case_id=self.case_id,
            modality=self.modality,
            source_file=str(self.file_path),
            source_tool="browse_wsi_pyramid",
            source_tool_call_id=tool_call_id,
            anchor=f"wsi_level{level}_cx{cx}_cy{cy}",
            image_size=img.size,
            orig_frame_size=orig_sz,
            wsi_level=level,
            roi_transform=roi_tf,
            is_overview=(level >= 2),
            meta=meta,
        )
        return ToolCallResult(
            text_payload={"view_id": vrec.view_id, **meta},
            image=img,
            image_b64=encode_pil_base64(img),
            image_tag=f"{vrec.view_id}_wsi_L{level}_{cx}_{cy}",
            view_id=vrec.view_id,
            is_overview=(level >= 2),
        )

    def _run_commit_evidence(self, args: Dict[str, Any], tool_call_id: str) -> ToolCallResult:
        explicit_vid = args.get("source_view_id")
        if explicit_vid is None:
            latest = self.view_registry.latest_detailed_view()
            source_vid = latest.view_id if latest else None
        else:
            source_vid = str(explicit_vid)

        record = self.evidence_manager.commit(
            case_id=self.case_id,
            modality=self.modality,
            modality_anchor=str(args.get("modality_anchor", "unknown")),
            bbox_norm=args.get("bbox_norm"),
            finding=str(args.get("finding", "")),
            source_view_id=source_vid,
            source_tool_call_id=tool_call_id,
            coord_space=str(args.get("coord_space", "global")),
            confidence=args.get("confidence"),
            mask_path=args.get("mask_path"),
        )
        if record.get("verified") and isinstance(self._case_obj, VolumeCase) and record.get("orig_pixel_bbox") and record.get("slice_index") is not None:
            anat = map_coordinate_to_anatomy(
                modality=self.modality,
                bbox_norm=record.get("bbox_norm"),
                slice_index=record.get("slice_index"),
                volume_shape_zyx=self._case_obj.shape,
                physical_coordinate_mm=record.get("physical_coordinate_mm"),
                coordinate_system=record.get("coordinate_system"),
                case_hint=f"{self.case_id} {self.file_path.name}",
                volume_zyx=self._case_obj.volume,
            )
            meas = measure_lesion_3d(
                volume=self._case_obj.volume,
                spacing_zyx_mm=self._case_obj.spacing,
                orig_pixel_bbox=record["orig_pixel_bbox"],
                slice_index=int(record["slice_index"]),
                is_hu=(self.modality == "ct_3d"),
            )
            try:
                from med_harness.adapters.medsam2_adapter import MedSAM2Adapter

                msam = MedSAM2Adapter()
                if msam.is_available:
                    _, seg_res, msam_extra = msam.segment_3d_volume_with_box(
                        volume_zyx=self._case_obj.volume,
                        spacing_zyx_mm=self._case_obj.spacing,
                        bbox_px=record["orig_pixel_bbox"],
                        anchor_slice_z=int(record["slice_index"]),
                        window_preset="lung" if self.modality == "ct_3d" else "default",
                        origin_xyz=self._case_obj.origin,
                        direction=self._case_obj.direction,
                        coordinate_system=self._case_obj.coordinate_system,
                        source_volume_id=self.case_id,
                        is_hu=(self.modality == "ct_3d"),
                    )
                    if seg_res.voxel_count > 0:
                        meas["max_diameter_mm"] = msam_extra["max_diameter_mm"]
                        meas["volume_mm3"] = msam_extra["volume_mm3"]
                        meas["volume_cm3"] = msam_extra["volume_cm3"]
                        meas["circularity_2d"] = msam_extra["circularity_2d"]
                        meas["density_stats"] = msam_extra["density_stats"]
                        meas["segmentation_backend"] = seg_res.backend
                        meas["is_ai_model"] = True
            except Exception:
                pass
            record["anatomical_location"] = anat.get("anatomical_location")
            record["anatomy_source"] = anat.get("anatomy_source")
            if meas:
                record["max_diameter_mm"] = meas.get("max_diameter_mm")
                record["volume_mm3"] = meas.get("volume_mm3")
                record["volume_cm3"] = meas.get("volume_cm3")
                record["density_uniformity"] = meas.get("density_uniformity")
                record["density_stats"] = meas.get("density_stats")

        return ToolCallResult(
            text_payload={
                "status": "verified" if record["verified"] else "unverified_rejected",
                **record,
                "instruction": (
                    "证据已通过真实视图来源与空间坐标校验。"
                    if record["verified"]
                    else f"拒绝标记为已验证（{record['verification_status']}）：请先调用影像浏览工具获取真实 view_id 后重新提交。"
                ),
            }
        )
