"""回放进化前摇、输出窗口和普通收线的爆发决策。"""

from threading import Event
from types import SimpleNamespace
from unittest import TestCase, mock

from fishing import Session


class EvolutionControlTest(TestCase):
    def setUp(self):
        self.emulator = mock.Mock(fast_touch=True)
        self.emit = mock.Mock()
        self.session = Session(self.emulator, Event(), self.emit, 0, False, 0)
        self.session.in_round = True
        self.session.vision = mock.Mock()
        self.session.vision.burst.return_value = True
        self.session.vision.direction.return_value = 0
        self.session.gesture = mock.Mock(return_value=True)
        detector = mock.patch("fishing.observe_evolution")
        self.detect = detector.start()
        self.addCleanup(detector.stop)

    def show(self, time, stage, label="", tension=.78, energy=1.):
        self.detect.return_value = SimpleNamespace(stage=stage, label=label)
        self.session.fight(time, tension, energy)

    def test_saves_ready_burst_until_active_stage_is_confirmed(self):
        self.show(10.8, "active", "全力输出")
        self.show(10.87, "active", "全力输出")
        self.session.gesture.assert_not_called()

        self.show(10.94, "active", "全力输出")
        self.session.gesture.assert_called_once()
        self.assertEqual(self.session.gesture.call_args.args[0], "爆发")
        self.emit.assert_any_call("log", "进入进化输出窗口 · 全力输出")

    def test_active_without_energy_keeps_reeling(self):
        self.show(10., "active", "全力输出", tension=.48, energy=.40)
        self.show(10.07, "active", "全力输出", tension=.55, energy=.43)
        self.show(10.14, "active", "全力输出", tension=.55, energy=.43)
        self.emulator.touch_down.assert_called_once()
        self.session.gesture.assert_not_called()
        self.assertEqual(self.session.status, "进化进行中 · 收线输出")

    def test_new_evolution_window_can_follow_a_success(self):
        self.show(10., "success", "超进化", energy=.68)
        self.show(10.07, "success", "超进化", energy=.68)
        self.emit.assert_any_call("log", "进化成功 · 超进化")
        self.show(10.14, "active", "全力输出")
        self.show(10.21, "active", "全力输出")
        self.session.gesture.assert_not_called()
        self.show(10.28, "active", "全力输出")
        self.session.gesture.assert_called_once()

    def test_unconfirmed_active_window_does_not_block_ordinary_burst_indefinitely(self):
        self.show(10., "active", "全力输出")
        self.session.gesture.assert_not_called()
        self.show(10.07, None)
        self.session.gesture.assert_called_once()
        self.assertEqual(self.session.gesture.call_args.args[0], "爆发")
