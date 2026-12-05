import gzip
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from med_harness.spatial import map_coordinate_to_anatomy, measure_lesion_3d
from med_harness.tools.sandbox import CaseSandbox


def _write_synthetic_nifti_gz(path: Path, vol_zyx: np.ndarray, origin_xyz: tuple[float, float, float], spacing_zyx: tuple[float, float, float]) -> None:
    """生成带真实非零原点 srow_x/y/z affine 的标准 NIfTI-1 (.nii.gz) 测试文件。"""
    nz, ny, nx = vol_zyx.shape
    sz, sy, sx = spacing_zyx
    ox, oy, oz = origin_xyz

    hdr = bytearray(348)
    struct.pack_into("<i", hdr, 0, 348)
    struct.pack_into("<8h", hdr, 40, 3, nx, ny, nz, 1, 0, 0, 0)
    struct.pack_into("<h", hdr, 70, 16)  # float32
    struct.pack_into("<h", hdr, 72, 32)
    struct.pack_into("<8f", hdr, 76, 0.0, sx, sy, sz, 0.0, 0.0, 0.0, 0.0)
    struct.pack_into("<f", hdr, 108, 352.0)
    struct.pack_into("<h", hdr, 254, 1)  # sform_code = 1
    struct.pack_into("<4f", hdr, 280, sx, 0.0, 0.0, ox)
    struct.pack_into("<4f", hdr, 296, 0.0, sy, 0.0, oy)
    struct.pack_into("<4f", hdr, 312, 0.0, 0.0, sz, oz)

    arr_f = np.transpose(vol_zyx.astype(np.float32), (2, 1, 0)).tobytes(order="F")
    with gzip.open(path, "wb") as f:
        f.write(bytes(hdr) + b"\x00" * 4 + arr_f)


class TestAnatomyAnd3DMeasurement(unittest.TestCase):
    def test_anatomy_mapping_right_lower_lobe_and_left_upper_lobe(self) -> None:
        r_low = map_coordinate_to_anatomy(
            modality="ct_3d",
            bbox_norm=[240, 560, 340, 680],  # 图像左侧 -> 患者右侧; 后部
            slice_index=10,
            volume_shape_zyx=(64, 256, 256),
            physical_coordinate_mm=[55.0, -40.0, 120.0],
            coordinate_system="RAS",
        )
        self.assertIn("右肺下叶", r_low["anatomical_location"])
        self.assertEqual(r_low["anatomy_source"], "geometric_atlas_estimate")

        l_up = map_coordinate_to_anatomy(
            modality="ct_3d",
            bbox_norm=[660, 260, 780, 380],  # 图像右侧 -> 患者左侧
            slice_index=52,
            volume_shape_zyx=(64, 256, 256),
            physical_coordinate_mm=[-62.0, 30.0, 280.0],
            coordinate_system="RAS",
        )
        self.assertIn("左肺上叶", l_up["anatomical_location"])

    def test_3d_lesion_volume_diameter_and_density_uniformity(self) -> None:
        # 1. 密度均匀实性球体（半径 6px，体素 1x1x1 mm -> 理论体积 ~ 4/3 * pi * 6^3 = 904.8 mm^3，直径 12 mm）
        vol_u = np.full((32, 64, 64), -800.0, dtype=np.float32)
        zz, yy, xx = np.ogrid[:32, :64, :64]
        sphere = (zz - 16) ** 2 + (yy - 32) ** 2 + (xx - 32) ** 2 <= 6 ** 2
        vol_u[sphere] = 40.0
        m_u = measure_lesion_3d(vol_u, (1.0, 1.0, 1.0), [22, 22, 42, 42], slice_index=16, is_hu=True)
        self.assertGreater(m_u["volume_mm3"], 650.0)
        self.assertLess(m_u["volume_mm3"], 1150.0)
        self.assertGreaterEqual(m_u["max_diameter_mm"], 11.0)
        self.assertEqual(m_u["density_uniformity_level"], "均匀")

        # 2. 明显不均匀混杂密度病灶（实性 + 坏死低密度 + 钙化高密度）
        vol_h = vol_u.copy()
        vol_h[sphere] = 35.0
        vol_h[14:19, 30:35, 30:35] = -120.0
        vol_h[15:18, 33:36, 33:36] = 280.0
        m_h = measure_lesion_3d(vol_h, (1.0, 1.0, 1.0), [22, 22, 42, 42], slice_index=16, is_hu=True)
        self.assertIn("不均匀", m_h["density_uniformity_level"])

    def test_p01_nifti_nonzero_origin_and_sandbox_commit_enrichment(self) -> None:
        vol = np.full((32, 128, 128), -750.0, dtype=np.float32)
        zz, yy, xx = np.ogrid[:32, :128, :128]
        lesion = (zz - 8) ** 2 + (yy - 70) ** 2 + (xx - 36) ** 2 <= 8 ** 2
        vol[lesion] = 30.0

        with tempfile.TemporaryDirectory() as td:
            nii_path = Path(td) / "chest_ct.nii.gz"
            _write_synthetic_nifti_gz(nii_path, vol, origin_xyz=(15.0, -120.0, 45.0), spacing_zyx=(2.0, 1.0, 1.0))

            sb = CaseSandbox(case_id="P01_CT", modality="ct_3d", file_path=nii_path)
            geom = sb._volume_geometry()
            assert geom is not None
            # P0-01 验收：禁止硬编码为 (0, 0, 0)，必须继承真实 NIfTI affine 原点与 RAS 坐标系
            self.assertEqual(geom.origin, (15.0, -120.0, 45.0))
            self.assertEqual(geom.coordinate_system, "RAS")

            nav = sb.execute("navigate_3d_volume", {"axis": "axial", "slice_index": 8, "window_preset": "lung"}, tool_call_id="tc_nav")
            commit = sb.execute(
                "commit_evidence_and_measure",
                {
                    "source_view_id": nav.view_id,
                    "modality_anchor": "axial_slice_8",
                    "bbox_norm": [200, 450, 380, 650],
                    "finding": "右肺下叶实性占位",
                },
                tool_call_id="tc_com",
            )
            payload = commit.text_payload
            self.assertTrue(payload["verified"])
            self.assertIn("右肺下叶", payload["anatomical_location"])
            self.assertGreater(payload["volume_mm3"], 0.0)
            self.assertGreater(payload["max_diameter_mm"], 0.0)
            self.assertIn("HU", payload["density_uniformity"])


if __name__ == "__main__":
    unittest.main()
