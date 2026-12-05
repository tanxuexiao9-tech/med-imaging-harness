import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from med_harness.adapters import SegmentationAdapter, VLMAdapter, get_all_adapter_statuses
from med_harness.eval.generate_synthetic import generate_all_cases
from med_harness.loaders.quant_extractor import extract_top_k_candidates
from med_harness.loaders.video_loader import VideoCase
from med_harness.tools.unified_sandbox import UnifiedMultiModalSandbox


class TestAdaptersQuantAndRouting(unittest.TestCase):
    def test_all_five_independent_adapters_registered(self) -> None:
        statuses = get_all_adapter_statuses()
        names = {s["name"] for s in statuses}
        self.assertEqual(len(statuses), 6)
        self.assertIn("VLMAdapter", names)
        self.assertIn("CTMRIAdapter", names)
        self.assertIn("SegmentationAdapter", names)
        self.assertIn("DynamicImagingAdapter", names)
        self.assertIn("WSIAdapter", names)

    def test_vlm_adapter_auto_text_only_routing(self) -> None:
        ds = VLMAdapter(base_url="https://api.deepseek.com/v1", model_name="deepseek-v4-pro")
        self.assertTrue(ds.requires_text_only_quant())
        self.assertEqual(ds.capabilities()["recommended_mode"], "text_only_quant")

        qwen = VLMAdapter(base_url="https://dashscope.aliyuncs.com/compatible-mode/v1", model_name="qwen-vl-max")
        self.assertFalse(qwen.requires_text_only_quant())
        self.assertEqual(qwen.capabilities()["recommended_mode"], "multimodal_vision")

    def test_segmentation_adapter_physical_measurement(self) -> None:
        sl = np.zeros((128, 128), dtype=np.float32)
        yy, xx = np.ogrid[:128, :128]
        sl[(xx - 64) ** 2 + (yy - 64) ** 2 <= 10 ** 2] = 200.0

        seg = SegmentationAdapter().segment_roi_slice(sl, bbox_px=[40, 40, 90, 90], spacing_yx_mm=(0.5, 0.5), slice_thickness_mm=1.5)
        self.assertGreater(seg["mask_pixels"], 250)
        self.assertGreater(seg["area_mm2"], 50.0)
        self.assertGreater(seg["estimated_volume_mm3"], 75.0)
        self.assertGreater(seg["equivalent_diameter_mm"], 8.0)

    def test_top_k_candidates_are_unverified_hints(self) -> None:
        img = np.zeros((128, 128), dtype=np.float32)
        img[20:35, 20:35] = 220.0
        img[80:100, 80:100] = 250.0
        cands = extract_top_k_candidates(img, top_k=2)
        self.assertEqual(len(cands), 2)
        self.assertTrue(all(not c["verified"] for c in cands))

    def test_video_roi_temporal_tracking_and_unified_routing_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "samples"
            generate_all_cases(d)
            manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
            vid_item = next(s for s in manifest if s["modality"] == "dynamic_video")
            ct_item = next(s for s in manifest if s["modality"] == "ct_3d")

            vc = VideoCase(d / vid_item["file_path"])
            track = vc.track_roi_over_time(vid_item["gt_bbox_norm"])
            self.assertEqual(track["num_frames"], vc.num_frames)
            self.assertEqual(len(track["time_intensity_curve"]), vc.num_frames)

            # 在只载入 CT 的统一沙盒中调用 WSI 工具 -> 必须被路由边界拦截并提示可用模态
            usb = UnifiedMultiModalSandbox(case_id="BOUNDARY_CT", items=[("ct_3d", d / ct_item["file_path"])])
            res = usb.execute("browse_wsi_pyramid", {"level": 0, "center_x_norm": 500, "center_y_norm": 500})
            self.assertIn("error", res.text_payload)
            self.assertIn("active_modalities", res.text_payload)


    def test_vertex_express_aq_key_protocol(self) -> None:
        import os
        from med_harness.agent.llm_client import OpenAICompatibleVLMClient
        os.environ["TEST_AQ_KEY"] = "AQ.Ab8RN6TestPlaceholderKey"
        cli = OpenAICompatibleVLMClient(
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            model_name="gemini-2.5-flash",
            api_key_env="TEST_AQ_KEY",
        )
        self.assertTrue(cli._is_vertex_express())
        url, headers, body = cli._build_vertex_express_request(
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": [{"type": "text", "text": "hello"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]},
            ],
            tools=[{"type": "function", "function": {"name": "navigate_3d_volume", "description": "nav", "parameters": {"type": "object", "properties": {}}}}],
        )
        self.assertEqual(url, "https://aiplatform.googleapis.com/v1/publishers/google/models/gemini-2.5-flash:generateContent")
        self.assertEqual(headers.get("x-goog-api-key"), "AQ.Ab8RN6TestPlaceholderKey")
        self.assertNotIn("Authorization", headers)
        self.assertEqual(body["contents"][0]["parts"][1]["inlineData"]["mimeType"], "image/png")
        self.assertEqual(body["tools"][0]["functionDeclarations"][0]["name"], "navigate_3d_volume")

if __name__ == "__main__":
    unittest.main()
