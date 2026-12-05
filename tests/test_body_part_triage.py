import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from med_harness.loaders.auto_triage import auto_triage_file


class TestBodyPartAndFiveModalityAutoTriage(unittest.TestCase):
    def test_blind_filename_auto_identifies_chest_brain_abdomen_ct_mri_and_wsi(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            yy, xx = np.ogrid[:128, :128]
            body = ((xx - 64) ** 2) / (46 ** 2) + ((yy - 64) ** 2) / (36 ** 2) <= 1.0

            # 1. 匿名胸部 CT（双肺含气 -820 HU）
            chest = np.full((16, 128, 128), -1000.0, dtype=np.float32)
            chest[:, body] = 40.0
            r_lung = ((xx - 44) ** 2) / (16 ** 2) + ((yy - 64) ** 2) / (22 ** 2) <= 1.0
            l_lung = ((xx - 84) ** 2) / (16 ** 2) + ((yy - 64) ** 2) / (22 ** 2) <= 1.0
            chest[:, r_lung] = -820.0
            chest[:, l_lung] = -820.0
            p_chest = root / "anon_001.npz"
            np.savez_compressed(p_chest, volume=chest)

            # 2. 匿名颅脑 CT（厚颅骨环 +700 HU 包裹均匀脑实质 +38 HU）
            brain = np.full((16, 128, 128), -1000.0, dtype=np.float32)
            skull_outer = ((xx - 64) ** 2) / (40 ** 2) + ((yy - 64) ** 2) / (44 ** 2) <= 1.0
            skull_inner = ((xx - 64) ** 2) / (33 ** 2) + ((yy - 64) ** 2) / (37 ** 2) <= 1.0
            brain[:, skull_outer] = 700.0
            brain[:, skull_inner] = 38.0
            p_brain = root / "anon_002.npz"
            np.savez_compressed(p_brain, volume=brain)

            # 3. 匿名腹部 CT（大面积肝脾软组织 +55 HU 与腹腔脂肪 -90 HU，无肺气无厚颅骨环）
            abd = np.full((16, 128, 128), -1000.0, dtype=np.float32)
            abd[:, body] = -90.0
            liver = ((xx - 52) ** 2) / (28 ** 2) + ((yy - 60) ** 2) / (22 ** 2) <= 1.0
            abd[:, liver] = 55.0
            p_abd = root / "anon_003.npz"
            np.savez_compressed(p_abd, volume=abd)

            # 4. 匿名 MRI（非负信号强度）
            mri = np.full((16, 128, 128), 0.0, dtype=np.float32)
            mri[:, skull_inner] = 420.0
            p_mri = root / "anon_004.npz"
            np.savez_compressed(p_mri, volume=mri)

            # 5. 匿名 H&E 病理染色图（粉紫通道差显著）
            he = np.zeros((128, 128, 3), dtype=np.uint8)
            he[:, :, 0] = 195
            he[:, :, 1] = 120
            he[:, :, 2] = 185
            p_wsi = root / "anon_005.png"
            Image.fromarray(he).save(p_wsi)

            m1, _, ev1 = auto_triage_file(p_chest)
            self.assertEqual(m1, "ct_3d")
            self.assertEqual(ev1["body_part"], "ct_chest")
            self.assertEqual(ev1["suggested_profile"], "ct_lung_nodule")

            m2, _, ev2 = auto_triage_file(p_brain)
            self.assertEqual(m2, "ct_3d")
            self.assertEqual(ev2["body_part"], "ct_brain")
            self.assertEqual(ev2["suggested_profile"], "ct_brain_hemorrhage")

            m3, _, ev3 = auto_triage_file(p_abd)
            self.assertEqual(m3, "ct_3d")
            self.assertEqual(ev3["body_part"], "ct_abdomen")
            self.assertEqual(ev3["suggested_profile"], "ct_abdomen_lesion")

            m4, _, ev4 = auto_triage_file(p_mri)
            self.assertEqual(m4, "mri_3d")
            self.assertEqual(ev4["suggested_profile"], "mri_brain_lesion")

            m5, _, ev5 = auto_triage_file(p_wsi)
            self.assertEqual(m5, "wsi_pathology")
            self.assertEqual(ev5["suggested_profile"], "wsi_nuclear_atypia")


if __name__ == "__main__":
    unittest.main()
