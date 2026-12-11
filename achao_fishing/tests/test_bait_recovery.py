"""回放已打开鱼饵菜单时恢复使用中的鱼饵，并继续抛竿。"""

from pathlib import Path
from threading import Event
from unittest import TestCase, mock, skipUnless

import cv2
import numpy as np

from fishing import Session
from vision import Vision


FIXTURES = Path(__file__).resolve().parents[1] / "test_temp"
SELECTED = FIXTURES / "bait_selected_only_android_20261129.png"
READY = FIXTURES / "cast_stock_current_wgc.png"
EMPTY = FIXTURES / "cast_empty.png"


def replay_frame(path):
    pixels = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    screenshot = cv2.imdecode(pixels, cv2.IMREAD_COLOR)
    return cv2.resize(screenshot, (960, 540), interpolation=cv2.INTER_AREA)


class BaitRecoveryTest(TestCase):
    @skipUnless(READY.is_file() and EMPTY.is_file(), "需要本机库存和空饵截图")
    def test_orange_worm_is_stocked_and_gray_worm_is_empty(self):
        vision = Vision()
        vision.inspect(replay_frame(READY))
        self.assertFalse(vision.empty_bait())
        vision.inspect(replay_frame(EMPTY))
        self.assertTrue(vision.empty_bait())

    @skipUnless(SELECTED.is_file() and READY.is_file(), "需要本机两张钓鱼回放截图")
    def test_open_menu_with_only_selected_stocked_bait_resumes_cast(self):
        emulator = mock.Mock(fast_touch=True)
        emit = mock.Mock()
        menu = replay_frame(SELECTED)
        ready = replay_frame(READY)

        with mock.patch("fishing.monotonic", return_value=10.0) as clock:
            session = Session(emulator, Event(), emit, 1, False, 0)
            session.vision.inspect(menu)
            self.assertTrue(session.vision.bait_menu())
            self.assertEqual(session.vision.stocked_baits(), [])
            self.assertFalse(session.vision.no_bait_choices())
            self.assertIsNotNone(session.vision.selected_bait())

            for instant in (10.0, 10.25, 10.50):
                clock.return_value = instant
                self.assertIsNone(session.step(instant, menu))
            self.assertIn("关闭", session.action)
            self.assertEqual(session.stats["attempts"], 0)

            for instant in (11.0, 11.4):
                clock.return_value = instant
                self.assertIsNone(session.step(instant, ready))
            self.assertEqual(session.action, "抛竿")
            self.assertEqual(session.stats["attempts"], 1)
            self.assertEqual(session.stats["failed"], 0)
            emit.assert_any_call("stats", session.snapshot(11.4))
