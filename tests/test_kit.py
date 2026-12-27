import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from faceswap_kit.hardware import build_commands, recommend_profile
from faceswap_kit.quality import audit_directory, compute_dhash, hamming_distance
from faceswap_kit.report import write_reports


class FaceSwapKitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _make_img(self, name, arr):
        p = self.root / name
        cv2.imwrite(str(p), arr)
        return p

    def test_audit_scores_sharp_blurry_dark_and_duplicates(self):
        # Asymmetric sharp image (gradient + crisp geometric shapes)
        yy, xx = np.mgrid[0:512, 0:512]
        sharp = np.zeros((512, 512, 3), dtype=np.uint8)
        sharp[:, :, 0] = (xx * 255 // 511).astype(np.uint8)
        sharp[:, :, 1] = (yy * 255 // 511).astype(np.uint8)
        sharp[:, :, 2] = 120
        sharp[::16, :, 2] = 240
        sharp[:, ::16, 2] = 20
        self._make_img("sharp.png", sharp)
        self._make_img("sharp_dup.png", sharp.copy())

        # Distinct blurry image (rotated 90 deg + heavily blurred)
        blurry = cv2.GaussianBlur(cv2.rotate(sharp, cv2.ROTATE_90_CLOCKWISE), (41, 41), 15)
        self._make_img("blurry.png", blurry)

        # Too dark image (subtle ramp so hash is distinct from blurry/sharp)
        dark = np.full((512, 512, 3), 10, dtype=np.uint8)
        cv2.circle(dark, (120, 400), 60, (25, 25, 25), -1)
        self._make_img("dark.png", dark)

        report = audit_directory(self.root, min_dim=256, min_blur=60.0, max_hamming=4)
        self.assertEqual(report["total_images"], 4)
        self.assertEqual(report["duplicate_count"], 1)
        self.assertGreaterEqual(report["flagged_count"], 2)

        jp, hp = write_reports(report, self.root / "out")
        self.assertTrue(jp.is_file() and hp.is_file())

    def test_dhash_distance(self):
        a = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))
        h1 = compute_dhash(a)
        h2 = compute_dhash(np.clip(a.astype(np.int16) + 2, 0, 255).astype(np.uint8))
        self.assertLessEqual(hamming_distance(h1, h2), 2)

    def test_hardware_profile_and_commands(self):
        prof = recommend_profile({"gpu_vendor": "nvidia", "vram_gb": 12.0})
        self.assertEqual(prof["model"], "phaze-a")
        cmds = build_commands("a.mp4", "b.mp4", "models/m1", "work", prof)
        self.assertIn("faceswap.py train", cmds["train"])
        self.assertIn("phaze-a", cmds["train"])


if __name__ == "__main__":
    unittest.main()
