"""验证赛后展示尚未响应首击时，助手会等待并再次关闭。"""

from threading import Event
from time import perf_counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from qibusha.catalog import Recipe
from qibusha.game import Card, Game
from qibusha.replay import Replay, ReplayError, RetryStage
from qibusha.vision import Frame


class ResultReplay(Replay):
    def __init__(self, states):
        super().__init__(None, None, Event(), interval=0)
        self.states = iter(states)
        self.taps = []

    def screen(self):
        return next(self.states)

    def delay(self, seconds):
        pass

    def tap(self, point):
        self.taps.append(point)


class ResultGame(Game):
    def hit(self, screen, name):
        return (1, 1) if name in screen else None

    def point(self, screen, x, y):
        return (x, y)


class ResultTests(unittest.TestCase):
    def test_intro_number_can_fall_back_to_the_narrow_digit_area(self):
        game = ResultGame(ResultReplay([]), {})
        frame = SimpleNamespace(frame=Frame(Image.new("RGB", (1920, 1080))))
        with patch.object(game, "_number", side_effect=[None, 107]) as read:
            self.assertEqual(game._intro_stage(frame), 107)
        self.assertEqual(read.call_args.args[0].frame.size, (130, 46))
        self.assertEqual(read.call_args.kwargs["scale"], 2.1)

    def test_mvp_number_prioritizes_contrast_before_reading_dimmed_pixels(self):
        game = ResultGame(ResultReplay([]), {})
        frame = SimpleNamespace(frame=Frame(Image.new("RGB", (1920, 1080))))
        with patch.object(game, "_number", side_effect=[362, 302]) as read:
            self.assertEqual(game._intro_stage(frame, mvp=True), 362)
        read.assert_called_once()
        self.assertEqual(read.call_args.kwargs["scale"], 1.5)

    def test_victory_exit_uses_the_detected_frame_and_the_available_button(self):
        class VictoryFrame(set):
            captured_at = perf_counter()

        replay = ResultReplay([])
        game = ResultGame(replay, {})
        replay.last_screen = VictoryFrame(("victory", "result_back", "result_next_unfinished"))
        self.assertEqual(game.leave_victory(direct=True)["control"], "result_next_unfinished")
        self.assertEqual(game.leave_victory(direct=False)["control"], "result_back")
        replay.last_screen.remove("result_next_unfinished")
        self.assertEqual(game.leave_victory(direct=True)["control"], "result_back")
        self.assertEqual(len(replay.taps), 3)

    def test_battle_number_requires_repetition_before_stopping_on_an_ocr_mismatch(self):
        battle = {"battle_plus"}
        game = ResultGame(ResultReplay([battle, battle]), {})
        with patch.object(game, "_number", side_effect=[45, 88]):
            game.await_battle(88)
        self.assertEqual(game.replay.taps, [])

        game = ResultGame(ResultReplay([battle, battle]), {})
        with patch.object(game, "_number", side_effect=[45, 45]):
            with self.assertRaisesRegex(ReplayError, "第 45 关"):
                game.await_battle(88)
        self.assertEqual(game.replay.taps, [])

    def test_next_falls_back_as_soon_as_the_unfinished_list_appears(self):
        replay = ResultReplay([{"list_search", "list_all_tab"}])
        game = ResultGame(replay, {})
        self.assertIsNone(game.await_next_uncleared(55))
        self.assertEqual(replay.taps, [])

    def test_next_does_not_treat_the_start_page_as_the_list(self):
        replay = ResultReplay([{"list_search"}, {"start", "list_search"}, {"battle_plus"}])
        game = ResultGame(replay, {})
        game._number = lambda screen, roi: 70
        self.assertEqual(game.await_next_uncleared(69), 70)
        self.assertEqual(replay.taps, [(1, 1)])

    def test_next_button_that_does_not_leave_the_result_falls_back_to_back(self):
        victory = {"victory", "result_back", "result_next_unfinished"}
        replay = ResultReplay([victory] * 9 + [{"list_search", "list_filter_text"}])
        game = ResultGame(replay, {})
        self.assertIsNone(game.await_next_uncleared(55))
        self.assertEqual(len(replay.taps), 3)

    def test_next_retries_start_before_accepting_the_actual_battle_number(self):
        start = {"start"}
        replay = ResultReplay([start, start, start, start, {"intro"}, {"battle_plus"}])
        game = ResultGame(replay, {})
        game._number = lambda screen, roi: 58
        self.assertEqual(game.await_next_uncleared(55), 58)
        self.assertEqual(len(replay.taps), 3)

    def test_back_waits_for_the_list_without_waiting_a_fixed_interval(self):
        replay = ResultReplay([{"list_search", "list_all_tab"}])
        game = ResultGame(replay, {})
        with patch.object(game, "_ensure_filtered") as filtered, patch.object(replay, "delay") as delay:
            game.return_to_list(after_result_back=True)
        filtered.assert_called_once_with({"list_search", "list_all_tab"})
        delay.assert_not_called()
        self.assertEqual(replay.taps, [])

    def test_back_recognizes_today_recommendations_before_filtering(self):
        recommended = {"list_search", "list_today_tab"}
        replay = ResultReplay([recommended])
        game = ResultGame(replay, {})
        with patch.object(game, "_ensure_filtered") as filtered, patch.object(game, "_scroll_to_top") as rewind:
            game.return_to_list(after_result_back=True)
        filtered.assert_called_once_with(recommended)
        rewind.assert_called_once_with()
        self.assertEqual(replay.taps, [])

    def test_back_rewinds_a_viewport_beyond_the_next_unchecked_stage(self):
        all_list = {"list_search", "list_all_tab"}
        replay = ResultReplay([all_list])
        game = ResultGame(replay, {})
        with (
            patch.object(game, "_ensure_filtered"),
            patch.object(game, "page", return_value=(Card(537, "测试关", (1, 1)),)),
            patch.object(game, "_scroll_to_top", return_value=False) as rewind,
        ):
            with self.assertRaisesRegex(ReplayError, "第86关起的顺序"):
                game.return_to_list(after_result_back=True, resume_after=85)
        rewind.assert_called_once_with()
        self.assertEqual(replay.taps, [])

    def test_rewind_rechecks_after_one_unresponsive_swipe(self):
        replay = ResultReplay([set()] * 3)
        game = ResultGame(replay, {})
        late = (Card(341, "较后关卡", (631, 350)),)
        top = (Card(1, "首关", (631, 350)),)
        with patch.object(game, "_cards", side_effect=(late, late, top)), patch.object(game, "_swipe") as swipe:
            self.assertTrue(game._scroll_to_top())
        self.assertEqual(swipe.call_count, 2)

    def test_retry_reenters_same_stage_and_keeps_both_attempts(self):
        replay = ResultReplay([])
        replay.notify = lambda message: None
        game = ResultGame(replay, {})
        card = Card(28, "测试", (0, 0))
        recipe = Recipe(28, "测试", "source", {}, [], max_attempts=2)
        attempts = 0

        def play(actions, locators):
            nonlocal attempts
            attempts += 1
            replay.action_timings = [{"label": "步骤"}]
            if attempts == 1:
                raise RetryStage("录像中已知的分支失败")

        with (
            patch.object(game, "enter_battle") as enter,
            patch.object(game, "recover") as recover,
            patch.object(game, "_finish_battle") as finish,
            patch.object(replay, "perform", side_effect=play),
        ):
            game.play(card, recipe)
        self.assertEqual([call.args for call in enter.call_args_list], [(28,), (28,)])
        recover.assert_called_once_with()
        finish.assert_called_once_with()
        self.assertEqual([entry["attempt"] for entry in replay.action_timings], [1, 2])

    def test_mvp_retries_until_the_victory_panel_is_visible(self):
        mvp = {"mvp"}
        victory = {"victory", "result_back"}
        replay = ResultReplay([mvp, mvp, mvp, mvp, victory])
        ResultGame(replay, {})._finish_battle()
        self.assertEqual(replay.taps, [(957, 890), (957, 890)])

    def test_victory_without_the_mvp_needs_no_extra_click(self):
        replay = ResultReplay([{"victory", "result_back"}])
        ResultGame(replay, {})._finish_battle()
        self.assertEqual(replay.taps, [])

    def test_defeat_is_reported_when_result_returns(self):
        replay = ResultReplay([{"defeat", "result_back"}])
        with self.assertRaisesRegex(ReplayError, "客户端结算显示失败"):
            ResultGame(replay, {})._finish_battle()
        self.assertEqual(replay.taps, [])
