"""检查张力条边缘识别在不同渔场背景下的稳定性。"""

from pathlib import Path
from unittest import TestCase, skipUnless

import cv2
import numpy as np

from vision import ASSETS, Vision


_FIXTURES = Path(__file__).resolve().parents[1] / "test_temp"
_JIUYOU_REEL = _FIXTURES / "jiuyou_fight_02.png"
_JIUYOU_RESULT = _FIXTURES / "jiuyou_live_diagnostic_0.png"
_OPPO_RECORDING = _FIXTURES / "v3_cast_diagnosis.mp4"


class TensionVisionTest(TestCase):
    def setUp(self):
        self.vision = Vision()

    def test_edge_is_detected_against_dark_and_bright_backdrops(self):
        texture = cv2.imdecode(np.frombuffer((ASSETS / "tension_edge.png").read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
        self.assertEqual(texture.shape[2], 4)
        visible = texture[:, :, 3] == 255
        for sky in ((42, 32, 22), (148, 205, 244)):
            with self.subTest(sky=sky):
                frame = np.full((540, 960, 3), sky, dtype=np.uint8)
                frame[31:71, 274:294][visible] = texture[:, :, :3][visible]
                frame[45:57, 296:668] = (46, 53, 69)
                frame[45:57, 296:482] = (94, 188, 66)
                frame[79:85, 279:681] = (46, 53, 69)
                frame[79:85, 279:359] = (46, 151, 215)
                self.vision.inspect(frame)
                tension, energy = self.vision.bars()
                self.assertAlmostEqual(tension, .5)
                self.assertAlmostEqual(energy, 80 / 402)

    def test_colored_pixels_without_the_edge_are_not_read_as_tension(self):
        frame = np.full((540, 960, 3), (44, 32, 24), dtype=np.uint8)
        frame[45:57, 296:668] = (94, 188, 66)
        frame[79:85, 279:681] = (46, 151, 215)
        self.vision.inspect(frame)
        self.assertEqual(self.vision.bars(), (None, None))

    @skipUnless(_JIUYOU_REEL.is_file() and _JIUYOU_RESULT.is_file(), "当前机器没有九游的实测画面")
    def test_real_jiuyou_night_reel_and_result(self):
        self.vision.inspect(self.read_fixture(_JIUYOU_REEL))
        self.assertEqual(self.vision.main_button(("reel",)), "reel")
        tension, energy = self.vision.bars()
        self.assertAlmostEqual(tension, .11, delta=.02)
        self.assertEqual(energy, 0.)
        self.vision.inspect(self.read_fixture(_JIUYOU_RESULT))
        self.assertIsNone(self.vision.main_button(("reel",)))
        self.assertEqual(self.vision.bars(), (None, None))

    @skipUnless(_OPPO_RECORDING.is_file(), "当前机器没有OPPO的实测录像")
    def test_real_oppo_sunset_reel(self):
        video = cv2.VideoCapture(str(_OPPO_RECORDING))
        try:
            video.set(cv2.CAP_PROP_POS_FRAMES, 450)
            ok, frame = video.read()
            self.assertTrue(ok)
        finally:
            video.release()
        self.vision.inspect(frame)
        self.assertEqual(self.vision.main_button(("reel",)), "reel")
        tension, energy = self.vision.bars()
        self.assertAlmostEqual(tension, .925, delta=.02)
        self.assertAlmostEqual(energy, .33, delta=.02)

    @staticmethod
    def read_fixture(path):
        frame = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        return cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
