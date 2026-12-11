"""验证运行中的张力、爆发能量门槛和降张力保护。"""

from threading import Event
from types import SimpleNamespace
from unittest import TestCase, mock

from fishing import ControlSettings, REEL_BUILD_HOLD, REEL_PULSE_MAX, Session, run


class LiveControlTest(TestCase):
    def make_session(self, controls=None, *, fast_touch=True):
        emulator = mock.Mock(fast_touch=fast_touch)
        emit = mock.Mock()
        session = Session(emulator, Event(), emit, 0, False, 0, controls=controls)
        session.vision = mock.Mock()
        session.vision.burst.return_value = True
        session.vision.direction.return_value = 0
        return session, emulator, emit

    def test_safety_reduction_respects_settings_identity(self):
        initial = ControlSettings(.92, .40)
        session, _, emit = self.make_session(initial)
        emit.assert_called_once_with("controls", {"tension_target": .92, "burst_energy_min": .40})

        session.lower_tension("断线保护")
        session.apply_controls(initial)
        session.start_round(10.)
        self.assertEqual(session.reel.target, .85)
        emit.assert_any_call("controls", {"tension_target": .85, "burst_energy_min": .40})

        session.apply_controls(ControlSettings(.92, .40))
        self.assertEqual(session.reel.target, .92)
        session.apply_controls(ControlSettings(.73, .40))
        session.lower_tension("断线保护")
        self.assertEqual(session.reel.target, .73)

    def test_lowering_target_releases_the_current_touch(self):
        session, emulator, _ = self.make_session()
        session.reel.held_since = 10.
        session.apply_controls(ControlSettings(.70, 1.))
        emulator.touch_up.assert_called_once()
        self.assertIsNone(session.reel.held_since)

    def test_compatible_reeling_uses_the_lower_target_and_existing_cap(self):
        session, _, _ = self.make_session(ControlSettings(.60, .78), fast_touch=False)
        session.in_round = True
        session.gesture = mock.Mock(return_value=True)
        with mock.patch("fishing.observe_evolution", return_value=SimpleNamespace(stage=None)):
            session.fight(10., .62, .20)
            session.gesture.assert_not_called()
            session.fight(10.2, .50, .20)
            session.gesture.assert_called_once_with("收线", (810, 425), hold=211)
            session.apply_controls(ControlSettings(.95, .78))
            session.fight(10.4, .85, .20)
            self.assertEqual(session.gesture.call_count, 1)

    def test_burst_fires_on_rising_energy_without_waiting_for_prompt_or_tension_to_drop(self):
        session, _, _ = self.make_session(ControlSettings(.90, .95))
        session.gesture = mock.Mock(return_value=True)
        self.assertFalse(session.handle_burst(10., .78, .94))
        session.vision.burst.assert_not_called()

        session.vision.burst.return_value = False
        session.handle_burst(10.1, .89, .97)
        session.gesture.assert_called_once_with("爆发", (810, 425), (810, 282), 205, native=False)
        session.handle_burst(10.2, .84, .96)
        self.assertEqual(session.gesture.call_count, 1)

    def test_minimum_tension_target_can_start_reeling_from_zero(self):
        session, emulator, _ = self.make_session(ControlSettings(.01, 0.))
        session.fast_reel(10., 0.)
        emulator.touch_down.assert_called_once_with(810, 425)
        session.gesture = mock.Mock(return_value=True)
        session.handle_burst(11., .96, 1.)
        session.gesture.assert_not_called()

    def test_fast_reeling_builds_then_switches_to_timed_pulses(self):
        session, emulator, _ = self.make_session()

        def sample(at, value):
            with mock.patch("fishing.monotonic", return_value=at):
                session.fast_reel(at, value)

        sample(10., .2)
        sample(10.2, .31)
        self.assertEqual(session.reel.pressed_for, REEL_BUILD_HOLD)
        emulator.touch_up.assert_not_called()
        sample(10.9, .82)
        emulator.touch_up.assert_called_once()
        sample(10.96, .83)
        self.assertEqual(emulator.touch_down.call_count, 2)
        self.assertLessEqual(session.reel.pressed_for, REEL_PULSE_MAX)
        pulse_end = 10.96 + session.reel.pressed_for + .001
        sample(pulse_end, .845)
        self.assertEqual(emulator.touch_up.call_count, 2)
        sample(pulse_end + .010, .84)
        self.assertEqual(emulator.touch_down.call_count, 2)
        sample(pulse_end + session.reel.rest_for + .001, .84)
        self.assertEqual(emulator.touch_down.call_count, 3)
        sample(pulse_end + session.reel.rest_for + .02, .90)
        self.assertEqual(emulator.touch_up.call_count, 3)

    def test_high_tension_flicker_cannot_trigger_a_long_hold(self):
        session, emulator, _ = self.make_session()
        session.fast_reel(10., .90)
        session.fast_reel(10.01, .20)
        session.fast_reel(10.07, .20)
        emulator.touch_down.assert_not_called()
        session.fast_reel(10.11, .20)
        emulator.touch_down.assert_called_once()

    def test_worker_polls_new_settings_without_repeating_status(self):
        settings = ControlSettings()
        changed = ControlSettings(.60, .95)
        provider = mock.Mock(side_effect=(settings, settings, changed, changed))
        emulator = mock.Mock(fast_touch=True)
        stop, emit = Event(), mock.Mock()
        with mock.patch("fishing.Emulator", return_value=emulator), mock.patch.object(
            Session, "step", side_effect=(None, None, "完成")
        ):
            run(stop, emit, limit=0, observe=True, lift_delay=0, adb_path=None, control_provider=provider)
        controls = [call.args[1] for call in emit.call_args_list if call.args[0] == "controls"]
        self.assertEqual(controls, [
            {"tension_target": .90, "burst_energy_min": .78},
            {"tension_target": .60, "burst_energy_min": .95},
        ])

    def test_controls_validate_ranges(self):
        for tension, floor in ((0., .50), (.96, .50), (.90, -.01), (.90, 1.01)):
            with self.subTest(tension=tension, floor=floor), self.assertRaises(ValueError):
                ControlSettings(tension, floor)
