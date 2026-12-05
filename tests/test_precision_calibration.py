import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from med_harness.loaders.quant_extractor import extract_top_k_candidates
from med_harness.spatial.anatomy_locator import (
    compute_lung_z_bounds,
    extract_lung_parenchyma_mask_2d,
    map_coordinate_to_anatomy,
    measure_lesion_3d,
)


class TestPrecisionCalibration(unittest.TestCase):
    def test_3d_connected_component_filters_adjacent_vessel_and_chest_wall(self) -> None:
        # 中心是一个半径 5px 的实性结节，ROI 角落里人为放一块高密度胸壁/血管（不与结节相连）
        vol = np.full((32, 64, 64), -820.0, dtype=np.float32)
        zz, yy, xx = np.ogrid[:32, :64, :64]
        nodule = (zz - 16) ** 2 + (yy - 32) ** 2 + (xx - 32) ** 2 <= 5 ** 2
        vol[nodule] = 35.0
        # 角落里的无关胸壁/血管块（在同一个 ROI [18, 18, 46, 46] 内）
        vol[10:22, 18:24, 18:24] = 120.0

        m = measure_lesion_3d(vol, (1.0, 1.0, 1.0), [18, 18, 46, 46], slice_index=16, is_hu=True)
        # 理论球体体积 4/3*pi*5^3 ≈ 523.6 mm^3，如果没剔除角落胸壁，体积会超过 950 mm^3
        self.assertTrue(m["vessel_interference_filtered"])
        self.assertGreater(m["volume_mm3"], 420.0)
        self.assertLess(m["volume_mm3"], 680.0)
        self.assertEqual(m["lesion_density_type"], "实性结节 (Solid)")

    def test_pure_ggo_nodule_detection_and_typing(self) -> None:
        # 构造纯磨玻璃结节（Pure GGO，-500 HU，周围肺实质 -850 HU）
        vol = np.full((24, 64, 64), -850.0, dtype=np.float32)
        zz, yy, xx = np.ogrid[:24, :64, :64]
        ggo = (zz - 12) ** 2 + (yy - 32) ** 2 + (xx - 32) ** 2 <= 5 ** 2
        vol[ggo] = -500.0

        m = measure_lesion_3d(vol, (1.0, 1.0, 1.0), [22, 22, 42, 42], slice_index=12, is_hu=True)
        self.assertEqual(m["lesion_density_type"], "纯磨玻璃结节 (Pure GGO)")
        self.assertEqual(m["density_uniformity_level"], "均匀")
        self.assertGreater(m["volume_mm3"], 400.0)

    def test_oblique_lesion_3d_feret_max_diameter(self) -> None:
        # 构造沿 45° 斜向延伸的病灶（长度约 sqrt(10^2 + 10^2) ≈ 14.1 mm，轴对齐 bbox 仅 10 mm）
        vol = np.full((20, 64, 64), -800.0, dtype=np.float32)
        for k in range(11):
            vol[9:12, 24 + k : 27 + k, 24 + k : 27 + k] = 40.0
        m = measure_lesion_3d(vol, (1.0, 1.0, 1.0), [20, 20, 44, 44], slice_index=10, is_hu=True)
        # Feret 最大径应显著大于 12 mm（准确反映斜向长度）
        self.assertGreater(m["max_diameter_mm"], 13.5)

    def test_lung_parenchyma_calibration_with_extra_abdomen_slices(self) -> None:
        # 60 层 CT：0~24 为腹部软组织 (+40 HU)，25~55 为真实双肺 (-820 HU)，56~59 为颈部 (+30 HU)
        # 体外空气为 -1000 HU；病灶位于第 30 层（属于肺底部/右肺下叶，但若按全图 30/60=0.50 会误判成中叶！）
        vol = np.full((60, 128, 128), -1000.0, dtype=np.float32)
        yy, xx = np.ogrid[:128, :128]
        body = ((xx - 64) ** 2) / (46 ** 2) + ((yy - 64) ** 2) / (36 ** 2) <= 1.0
        vol[:, body] = 40.0  # 胸腹软组织

        r_lung = ((xx - 44) ** 2) / (16 ** 2) + ((yy - 64) ** 2) / (22 ** 2) <= 1.0
        l_lung = ((xx - 84) ** 2) / (16 ** 2) + ((yy - 64) ** 2) / (22 ** 2) <= 1.0
        for zi in range(25, 56):
            vol[zi, r_lung] = -820.0
            vol[zi, l_lung] = -820.0

        z_min, z_max, _ = compute_lung_z_bounds(vol)
        self.assertGreaterEqual(z_min, 20)
        self.assertLessEqual(z_max, 58)

        anat = map_coordinate_to_anatomy(
            modality="ct_3d",
            bbox_norm=[280, 450, 380, 550],
            slice_index=30,
            volume_shape_zyx=vol.shape,
            volume_zyx=vol,
        )
        self.assertEqual(anat["anatomy_source"], "lung_parenchyma_calibrated")
        self.assertIn("右肺下叶", anat["anatomical_location"])

        # 同时验证肺实质掩码排除胸壁骨骼 (+500 HU) 并过滤细长血管，只留肺内圆形结节
        sl = vol[35].copy()
        sl[18:24, 60:68] = 500.0  # 胸壁外骨性高密度（应被肺实质掩码屏蔽）
        sl[58:61, 74:94] = 20.0   # 左肺内细长血管（长宽比 20/3=6.7，应被过滤）
        sl[60:69, 40:49] = 30.0   # 右肺内圆形实性结节（应被排第 1）

        lm = extract_lung_parenchyma_mask_2d(sl)
        self.assertFalse(bool(lm[20, 64]))  # 胸壁骨骼在肺掩码外
        cands = extract_top_k_candidates(sl, top_k=2)
        self.assertGreaterEqual(len(cands), 1)
        # 排名第 1 的候选必须精准落在右肺结节附近 (x ~ 40..49 -> norm ~ 312..382)
        top_box = cands[0]["bbox_norm"]
        self.assertLess(top_box[0], 400)
        self.assertGreater(top_box[2], 300)


if __name__ == "__main__":
    unittest.main()
