"""验证单竿统计、实拍空饵提示，以及历史写入与结束汇总。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase, mock, skipUnless

import cv2
import numpy as np

from catches import CatchIdentity
from fishing import BAIT_EXHAUSTED, Session, run
from history import History


EMPTY_BAIT_FRAME = Path(__file__).resolve().parents[1] / "test_temp" / "bait_empty_notice_20261129.png"


class RunStatisticsTest(TestCase):
    def test_stop_finishes_identity_without_casting_again(self):
        with TemporaryDirectory() as directory:
            history = History(Path(directory) / "history.sqlite3")
            job = history.begin_run()
            stop = Event()
            session = Session(mock.Mock(), stop, mock.Mock(), 0, False, 0, history=history, run_id=job)
            session.start_round(12.)
            stop.set()
            self.assertFalse(session.ready_to_stop())
            self.assertTrue(session.can_input())
            session.enter("result", 37.)
            with mock.patch("fishing.identify_catch", side_effect=(
                CatchIdentity(quality="普通"), CatchIdentity("鲈鱼", "普通"),
            )), mock.patch.object(session, "gesture") as gesture:
                session.result(37., ((700, 450), True))
                self.assertFalse(session.ready_to_stop())
                session.result(37.35, ((700, 450), True))
                self.assertTrue(session.ready_to_stop())
                gesture.assert_not_called()
            self.assertEqual(history.summary(job)["species"], {"鲈鱼": 1})

    def test_force_close_does_not_count_pending_rod(self):
        stop = Event()
        session = Session(mock.Mock(), stop, mock.Mock(), 0, False, 0)
        session.start_round(15.)
        stop.abort_now = True
        stop.set()
        self.assertTrue(session.ready_to_stop())
        self.assertFalse(session.can_input())
        self.assertEqual(session.snapshot(16.)["attempts"], 0)

    def test_partial_identity_is_completed_without_recounting_a_rod(self):
        with TemporaryDirectory() as directory:
            history = History(Path(directory) / "history.sqlite3")
            run_id = history.begin_run(ground="雷夏泽")
            session = Session(mock.Mock(), Event(), mock.Mock(), 1, False, 0,
                              started=10., history=history, run_id=run_id)
            session.start_round(12.)
            session.enter("result", 37.)
            reads = [SimpleNamespace(name=None, quality="稀有"), SimpleNamespace(name="胭脂鱼", quality=None)]
            with mock.patch("fishing.identify_catch", side_effect=reads) as identify:
                self.assertIsNone(session.result(37., ((700, 450), True)))
                self.assertEqual(session.result(37.15, ((700, 450), True)), "已完成设定竿数")
                self.assertEqual(session.result(37.4, ((700, 450), True)), "已完成设定竿数")
                self.assertEqual(identify.call_count, 2)
            self.assertEqual(session.snapshot(40.)["elapsed_seconds"], 30.)
            self.assertEqual(session.snapshot(40.)["average_seconds"], 25.)
            self.assertEqual(session.snapshot(40.)["qualities"], {"稀有": 1})
            self.assertEqual(session.snapshot(40.)["species"], {"胭脂鱼": 1})
            stored = history.summary(run_id)
            self.assertEqual((stored["casts"], stored["caught"], stored["success_rate"]), (1, 1, 1.))
            self.assertEqual(stored["species"], {"胭脂鱼": 1})

    def test_unknown_fish_does_not_delay_next_cast(self):
        session = Session(mock.Mock(), Event(), mock.Mock(), 0, False, 0, started=10.)
        session.start_round(12.)
        session.enter("result", 37.)
        retry = ((700, 450), True)
        with mock.patch("fishing.identify_catch", return_value=CatchIdentity(quality="普通")) as identify:
            with mock.patch.object(session, "gesture") as gesture:
                session.result(37., retry)
                session.result(37.14, retry)
                session.result(37.24, retry)
                gesture.assert_not_called()
                session.result(37.25, retry)
                gesture.assert_called_once_with("再钓一次", retry[0])
                self.assertEqual(identify.call_count, 2)
        self.assertEqual(session.stats["caught"], 1)
        self.assertEqual(session.last_catch, {"name": None, "quality": "普通"})

    @skipUnless(EMPTY_BAIT_FRAME.is_file(), "需要本机的实际空饵画面")
    def test_empty_bait_shows_summary_once_after_shutdown(self):
        frame = cv2.imdecode(np.frombuffer(EMPTY_BAIT_FRAME.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        emulator = mock.Mock(description="回放画面", fast_touch=True, _package="com.sgshd")
        emulator.frame.return_value = frame
        events = []

        def emit(kind, value):
            if kind == "summary":
                emulator.close.assert_called_once()
            events.append((kind, value))

        with TemporaryDirectory() as directory:
            history = History(Path(directory) / "history.sqlite3")
            with mock.patch("fishing.Emulator", return_value=emulator), mock.patch("fishing.History", return_value=history):
                run(Event(), emit, limit=0, observe=False, lift_delay=0, adb_path=None)
            self.assertEqual(history.summary()["casts"], 0)
            self.assertEqual(history.summary()["runs"], 1)
        summary = [value for kind, value in events if kind == "summary"]
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary[0]["reason"], "bait_empty")
        self.assertEqual(summary[0]["detail"], BAIT_EXHAUSTED)
        self.assertEqual((summary[0]["attempts"], summary[0]["caught"]), (0, 0))
        emulator.swipe.assert_not_called()
