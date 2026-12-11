"""检查提竿红区读数、首程目标与手动延迟。"""

from threading import Event
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np

from fishing import Session
from vision import Match, REEL, Vision


class LiftTimingTest(TestCase):
    def make_session(self, delay=0):
        session = Session(SimpleNamespace(fast_touch=True), Event(), mock.Mock(), 0, False, delay)
        session.start_round(10.)
        session.lift_start = 10.
        return session

    def test_cursor_does_not_shift_red_center(self):
        vision = Vision()
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        frame[258:286, 309:318] = (68, 104, 227)
        frame[267:275, 309:318] = (105, 202, 235)
        vision.inspect(frame)
        with mock.patch.object(vision, "find", return_value=Match(.90, (305, 271))):
            self.assertEqual(vision.lift_timing(), (271, 271.5, 14.))

    def test_repeated_frame_keeps_velocity_and_aims_above_center(self):
        session = self.make_session()
        timings = [(234, 270.5, 14.), (240, 270.5, 14.), (240, 270.5, 14.)]
        with mock.patch.object(session.vision, "lift_timing", side_effect=timings):
            self.assertIsNone(session.lift_position(10.400))
            self.assertIsNone(session.lift_position(10.420))
            predicted = session.lift_position(10.430)
        self.assertGreaterEqual(predicted, .20)
        self.assertLess(predicted, .50)
        self.assertEqual(len(session.needle), 2)

    def test_occluded_edge_uses_last_complete_band(self):
        session = self.make_session()
        timings = [(240, 270.5, 14.), (263, 277., 12.)]
        with mock.patch.object(session.vision, "lift_timing", side_effect=timings):
            session.lift_position(10.400)
            session.lift_position(10.470)
        self.assertEqual(session.lift_band, (270.5, 14.))

    def test_uneven_capture_intervals_do_not_trigger_before_red_band(self):
        session = self.make_session()
        # 实测第二竿的八个有效坐标，最后四帧会把速度估成约380像素/秒。
        trace = ((.752, 205), (.775, 210), (.787, 216), (.808, 220),
                 (.818, 225), (.839, 230), (.850, 236), (.866, 240), (.883, 245))
        with mock.patch.object(session.vision, "lift_timing", side_effect=[(y, 271., 14.5) for _, y in trace]):
            for stamp, _ in trace[:-1]:
                self.assertIsNone(session.lift_position(10 + stamp))
            self.assertTrue(.20 <= session.lift_position(10 + trace[-1][0]) < .50)

    def test_frozen_or_reversed_cursor_cannot_trigger(self):
        session = self.make_session()
        timings = [(234, 270.5, 14.), (240, 270.5, 14.), (240, 270.5, 14.), (236, 270.5, 14.)]
        with mock.patch.object(session.vision, "lift_timing", side_effect=timings):
            for now in (10.400, 10.420, 10.466, 10.484):
                self.assertIsNone(session.lift_position(now))

    def test_manual_delay_controls_lift_without_cursor(self):
        session = self.make_session(delay=350)
        with mock.patch.object(session, "gesture", return_value=True) as gesture:
            with mock.patch.object(session.vision, "lift_timing") as timing:
                session.lift(10.349)
                gesture.assert_not_called()
                session.lift(10.351)
                gesture.assert_called_once_with("提竿", REEL, hold=42)
                timing.assert_not_called()
