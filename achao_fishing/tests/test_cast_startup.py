"""覆盖首次抛竿转场误读和未确认手势的重试。"""

from threading import Event
from unittest import TestCase, mock

from fishing import CAST_RETRY_DELAY, Session
from vision import REEL


class CastStartupTest(TestCase):
    def setUp(self):
        self.session = Session(mock.Mock(), Event(), mock.Mock(), 2, False, 0, started=8.)
        self.session.enter("cast", 9.)
        self.session.start_round(10.)
        self.session.action = "抛竿"
        self.session.action_time = 10.15
        self.session.scene_actions = 1

        self.vision = self.session.vision = mock.Mock()
        self.vision.inspect.side_effect = self.inspect
        self.vision.bars.return_value = (None, None)
        self.vision.retry.return_value = None
        self.vision.bait_menu.return_value = False
        self.vision.activity.return_value = True
        self.vision.tier.return_value = None
        self.vision.find.return_value = mock.Mock(score=.95)
        self.vision.empty_bait.return_value = False
        self.strike = mock.patch("fishing.observe_strike", return_value=mock.Mock(present=False))
        self.strike.start()
        self.addCleanup(self.strike.stop)

    def inspect(self, frame):
        self.vision.frame = frame

    def test_first_cast_ignores_single_home_frame(self):
        self.vision.main_button.return_value = "start"
        self.session.step(11.34, object())
        self.session.step(11.74, object())
        self.vision.main_button.return_value = None
        self.session.step(11.81, object())
        self.assertTrue(self.session.in_round)
        self.assertEqual(self.session.stats["failed"], 0)
        self.session.emulator.swipe.assert_not_called()

    def test_unchanged_cached_home_frame_cannot_confirm_exit(self):
        self.vision.main_button.return_value = "start"
        cached = object()
        self.session.step(11.90, cached)
        self.session.step(12.20, cached)
        self.assertTrue(self.session.in_round)
        self.session.step(12.21, object())
        self.assertFalse(self.session.in_round)
        self.assertEqual(self.session.stats["failed"], 0)
        self.session.emulator.swipe.assert_called_once_with(*REEL, *REEL, 55)

    def test_first_cast_retries_once_only_when_still_ready(self):
        self.vision.main_button.return_value = "cast"
        self.session.step(11.30, object())
        self.session.step(11.55, object())
        self.session.emulator.native_swipe.assert_not_called()
        retry_time = 10.15 + CAST_RETRY_DELAY + .01
        self.session.step(retry_time, object())
        self.session.emulator.native_swipe.assert_called_once_with(*REEL, REEL[0], 295, 155)
        self.assertEqual(self.session.stats["attempts"], 1)

    def test_mumu_first_cast_uses_system_swipe_without_changing_reel_controls(self):
        emulator = mock.Mock(fast_touch=True, prefer_native_cast=True)
        session = Session(emulator, Event(), mock.Mock(), 1, False, 0, started=8.)
        session.vision = self.vision
        session.enter("cast", 9.)
        session.cast(10.)
        emulator.native_swipe.assert_called_once_with(*REEL, REEL[0], 295, 155)
        emulator.swipe.assert_not_called()
        self.assertEqual(session.stats["attempts"], 1)

