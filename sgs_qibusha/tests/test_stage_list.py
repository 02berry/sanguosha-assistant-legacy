"""回归关卡列表中三位数被 OCR 截成一位数的情形。"""

from threading import Event
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from qibusha.catalog import Recipe
from qibusha.game import Card, Game
from qibusha.replay import BattleDefeat, Replay, ReplayError, RetryStage, Screen
from qibusha.settings import apply_profile
from qibusha.vision import Frame, TextMatch


def label(number, x, y):
    return TextMatch(f"关 卡 ： {number}", (x - 56, y - 14, x + 56, y + 14))


class ListOcr:
    def read(self, frame, region, *, scale):
        if region[2] - region[0] > 0.5:
            return (
                label(162, 631, 348), label(163, 1121, 348), label(1, 1611, 348),
                label(165, 631, 651), label(166, 1121, 651), label(167, 1611, 651),
            )
        if region[0] > 0.77 and region[1] < 0.50:
            return (label(164, 1611, 348),)
        return ()


class RewardOrderOcr(ListOcr):
    def read(self, frame, region, *, scale):
        if region[2] - region[0] < 0.5:
            return ()
        return (
            label(6, 631, 348), label(1, 1121, 348), label(2, 1611, 348),
            label(3, 631, 651), label(4, 1121, 651), label(5, 1611, 651),
        )


class ListGame(Game):
    def hit(self, screen, name):
        return (1, 1)

    def _filter(self, screen):
        return True


class StageListTests(unittest.TestCase):
    def test_prepared_recovery_retries_after_settlement_without_exiting_the_battle(self):
        replay = Mock()
        game = Game(replay, {}, allow_battle_exit=False)
        played = [{"label": "预置出牌"}]
        settlement = ({"label": "按预置弃牌结算"},)
        recipe = Recipe(28, "总角之好", "来源", {}, played, max_attempts=2, retry_actions=settlement)

        def perform(actions, _, *, battle_only=False):
            replay.action_timings = [{"label": actions[0]["label"]}]
            if replay.perform.call_count == 1:
                raise RetryStage("反间未造成伤害")

        replay.perform.side_effect = perform
        with (
            patch.object(game, "enter_battle") as enter,
            patch.object(game, "recover") as exit_battle,
            patch.object(game, "_finish_battle", side_effect=(BattleDefeat("客户端结算显示失败"), None)),
            patch.object(game, "_start_settled_retry") as retry,
        ):
            game.play(Card(28, "总角之好", (0, 0)), recipe)

        enter.assert_called_once_with(28)
        exit_battle.assert_not_called()
        retry.assert_called_once_with(28)
        self.assertEqual([item.args[0] for item in replay.perform.call_args_list], [played, settlement, played])
        self.assertEqual([timing["attempt"] for timing in replay.action_timings], [1, 1, 2])

    def test_single_stage_keeps_the_verified_search_card_without_resetting_the_filter(self):
        replay = Mock()
        result = {"list_search": (1679, 155), "list_search_clear": (1539, 154)}
        card = Card(388, "", (631, 355))
        replay.wait.side_effect = lambda check, **_: check(result)
        game = Game(replay, {})
        progress = {"cleared": 95, "total": 545}
        with (
            patch.object(game, "_enter_list", return_value=result),
            patch.object(game, "_ensure_filtered") as ensure_filtered,
            patch.object(game, "_filter", return_value=False),
            patch.object(game, "_green", return_value=False) as badge,
            patch.object(game, "hit", side_effect=lambda screen, anchor: screen.get(anchor)),
            patch.object(game, "progress", return_value=progress),
            patch.object(game, "_cards", return_value=(card,)),
            patch.object(game, "_reopen_mode") as reopen,
        ):
            self.assertEqual(game.prepare(first_requested=388, single=True), progress)
            self.assertEqual(game.page(), (card,))
            badge.return_value = True
            self.assertIsNone(game._searched_card(result, 388))
        replay.tap.assert_not_called()
        ensure_filtered.assert_not_called()
        reopen.assert_not_called()

    def test_out_of_order_short_read_is_corrected_in_the_local_card_crop(self):
        ocr = ListOcr()
        game = ListGame(Replay(None, ocr, Event()), {})
        game.total = 545
        game._scan_floor = 156
        screen = Screen(Frame(Image.new("RGB", (1920, 1080))), ocr)
        self.assertEqual([card.stage for card in game._cards(screen)], list(range(162, 168)))

    def test_completed_tab_puts_a_reward_ahead_of_lower_stage_numbers(self):
        ocr = RewardOrderOcr()
        game = ListGame(Replay(None, ocr, Event()), {})
        screen = Screen(Frame(Image.new("RGB", (1920, 1080))), ocr)
        self.assertEqual([card.stage for card in game._cards(screen, completed=True)], [6, 1, 2, 3, 4, 5])

    def test_detail_rechecks_number_at_native_scale_before_starting(self):
        frame = Frame(Image.new("RGB", (1920, 1080)))
        replay = Mock()
        replay.ocr.available.return_value = True
        replay.ocr.read.side_effect = lambda image, roi, scale: (
            [TextMatch("410", (748, 248, 798, 269))] if scale == 1.0 else []
        )
        screen = Screen(frame, replay.ocr)
        replay.wait.side_effect = lambda read, **_: read(screen)
        game = Game(replay, {})
        game.en = Mock()
        game.en.available.return_value = False
        with (
            patch.object(game, "page", return_value=[Card(410, "两虎相斗", (631, 355))]),
            patch.object(game, "hit", return_value=(957, 874)),
            patch.object(game, "await_battle") as verify,
        ):
            game.enter_battle(410)
        self.assertEqual([call.args[0] for call in replay.tap.call_args_list], [(631, 355), (957, 874)])
        verify.assert_called_once_with(410, accept_intro=True)
        replay.tap.reset_mock()
        with (
            patch.object(game, "page", return_value=[Card(411, "下一关", (631, 355))]),
            patch.object(game, "hit", return_value=(957, 874)),
            self.assertRaisesRegex(ReplayError, "410"),
        ):
            game.enter_battle(411)
        replay.tap.assert_called_once_with((631, 355))

    def test_completed_replay_rechecks_the_completed_card_and_detail(self):
        replay = Mock()
        game = Game(replay, {})
        replay.wait.side_effect = lambda read, **_: read(replay.last_screen)
        cards = [Card(6, "先领奖", (100, 200)), Card(4, "指定复测", (500, 400))]
        with (
            patch.object(game, "_cards", return_value=cards) as visible,
            patch.object(game, "_detail_number", return_value=4),
            patch.object(game, "hit", side_effect=lambda _, name: (900, 800) if name == "start" else None),
            patch.object(game, "await_battle") as verify,
        ):
            game.enter_battle(4, completed=True)
        visible.assert_called_once_with(replay.screen.return_value, completed=True)
        self.assertEqual([call.args[0] for call in replay.tap.call_args_list], [(500, 400), (900, 800)])
        verify.assert_called_once_with(4, accept_intro=True)

    def test_completed_search_reads_card_number_when_wide_list_ocr_misses_it(self):
        replay = Mock()
        replay.ocr.available.return_value = True
        replay.ocr.read.side_effect = lambda _, roi, **__: (
            [TextMatch("532", (657, 334, 712, 359))] if roi[2] - roi[0] < 0.05 else []
        )
        image = Image.new("RGB", (1920, 1080))
        image.paste((30, 130, 42), (785, 243, 836, 286))
        screen = Screen(Frame(image), replay.ocr)
        replay.screen.return_value = screen
        replay.wait.side_effect = lambda read, **_: read(screen)
        game = Game(replay, {})
        visible = {"list_search", "list_cleared_tab", "list_search_clear", "start"}
        with (
            patch.object(game, "hit", side_effect=lambda _, name: (900, 800) if name in visible else None),
            patch.object(game, "_detail_number", return_value=532),
            patch.object(game, "_cards", return_value=()) as wide_ocr,
            patch.object(game, "await_battle") as verify,
        ):
            self.assertIsNone(game.completed_search_card(screen, 533))
            game.enter_battle(532, completed=True)
        wide_ocr.assert_not_called()
        self.assertEqual([call.args[0] for call in replay.tap.call_args_list], [(631, 377), (900, 800)])
        verify.assert_called_once_with(532, accept_intro=True)

    def test_single_digit_completed_result_can_use_the_full_card_label(self):
        screen = Screen(Frame(Image.new("RGB", (1920, 1080))), ListOcr())
        game = ListGame(Replay(None, ListOcr(), Event()), {})
        card = Card(2, "三英战吕布", (631, 377))
        with (
            patch.object(game, "_number", return_value=None),
            patch.object(game, "_green", return_value=True),
            patch.object(game, "_cards", return_value=(card,)) as cards,
        ):
            self.assertEqual(game.completed_search_card(screen, 2), card)
            cards.return_value = (Card(2, "三英战吕布", (1121, 377)),)
            self.assertIsNone(game.completed_search_card(screen, 2))

    def test_entry_dismisses_known_panels_in_order(self):
        back = (1857, 76)
        later = (864, 836)
        views = iter([
            {"first_match_offer": (1025, 236), "first_match_later": later},
            {"event_signin_offer": (1119, 219), "daily_signin_back": back},
            {"caozhi_promotion": (940, 177), "daily_signin_back": back},
            {"return_campaign": (352, 308), "daily_signin_back": back},
            {"year_end_benefit_offer": (850, 190), "daily_signin_back": back},
            {"list_search": (1679, 155)},
        ])
        replay = Mock()
        replay.screen.return_value = {"daily_signin": (736, 80), "daily_signin_back": back}
        replay.wait.side_effect = lambda read, **_: read(next(views))
        game = Game(replay, {})
        with patch.object(game, "hit", side_effect=lambda view, name: view.get(name)):
            self.assertEqual(game._enter_list(), {"list_search": (1679, 155)})
        self.assertEqual([call.args[0] for call in replay.tap.call_args_list], [back, later, back, back, back, back])

    def test_entry_recovers_when_signin_appears_after_tapping_activity(self):
        lobby = {"lobby_activity": (1570, 804)}
        activity = {"activity_qibusha": (982, 327)}
        stage_list = {"list_search": (1679, 155)}
        back = (1857, 76)
        views = iter([{"daily_signin": (736, 80), "daily_signin_back": back},
                      lobby, activity, stage_list])
        replay = Mock()
        replay.screen.return_value = lobby
        replay.wait.side_effect = lambda read, **_: read(next(views))
        game = Game(replay, {})
        with patch.object(game, "hit", side_effect=lambda view, name: view.get(name)):
            self.assertEqual(game._enter_list(), stage_list)
        self.assertEqual([call.args[0] for call in replay.tap.call_args_list],
                         [lobby["lobby_activity"], back, lobby["lobby_activity"], activity["activity_qibusha"]])

    def test_entry_uses_lobby_shortcut_to_open_stage_list(self):
        shortcut = (1628, 688)
        lobby = {"lobby_qibusha_shortcut": shortcut, "lobby_activity": (1550, 805)}
        stage_list = {"list_search": (1679, 155)}
        replay = Mock()
        replay.screen.return_value = lobby
        replay.wait.side_effect = lambda read, **_: read(stage_list)
        game = Game(replay, {})

        with patch.object(game, "hit", side_effect=lambda view, name: view.get(name)):
            self.assertEqual(game._enter_list(), stage_list)
        replay.tap.assert_called_once_with(shortcut)

    def test_list_entry_waits_through_a_loading_frame_after_restart(self):
        back = (1857, 76)
        stage_list = {"list_search": (1679, 155)}
        views = iter([{"daily_signin": (736, 80), "daily_signin_back": back}, stage_list])
        replay = Mock()
        replay.screen.return_value = {}
        replay.wait.side_effect = lambda read, **_: read(next(views))
        game = Game(replay, {})

        with patch.object(game, "hit", side_effect=lambda view, name: view.get(name)):
            self.assertEqual(game._enter_list(), stage_list)
        replay.tap.assert_called_once_with(back)

    def test_closing_game_settings_dismisses_return_campaign(self):
        close, back = (1606, 174), (1857, 76)
        views = iter([
            {"return_campaign": (352, 308), "daily_signin_back": back},
            {"lobby_activity": (1400, 385)},
        ])
        replay = Mock()
        replay.screen.return_value = dict.fromkeys(
            ("game_title", "auto_select_on", "skip_unplayable_off", "auto_skill_off"), (850, 610)
        )
        replay.wait.side_effect = lambda read, **_: read(next(views))
        game = Game(replay, {})
        with (
            patch("qibusha.settings._controls", return_value={}),
            patch.object(game, "hit", side_effect=lambda view, name: view.get(name)),
            patch.object(game, "point", return_value=close),
        ):
            apply_profile(game)
        self.assertEqual([call.args[0] for call in replay.tap.call_args_list], [close, back])

    def test_signin_during_settings_entry_retries_from_verified_lobby(self):
        plus, menu, close, back = (1853, 1003), (1263, 810), (1606, 174), (1857, 76)
        lobby = {"lobby_activity": (1400, 385), "lobby_plus": plus}
        options = dict.fromkeys(
            ("game_title", "auto_select_on", "skip_unplayable_off", "auto_skill_off"), (850, 610)
        )
        views = iter([
            {"daily_signin": (736, 80), "daily_signin_back": back},
            lobby,
            {"lobby_settings": menu},
            options,
            lobby,
        ])
        replay = Mock()
        replay.screen.return_value = lobby
        replay.wait.side_effect = lambda read, **_: read(next(views))
        game = Game(replay, {})
        with (
            patch("qibusha.settings._controls", return_value={}),
            patch.object(game, "hit", side_effect=lambda view, name: view.get(name)),
            patch.object(game, "point", return_value=close),
        ):
            apply_profile(game)
        self.assertEqual([call.args[0] for call in replay.tap.call_args_list], [plus, back, plus, menu, close])

    def test_unified_settings_enable_auto_select_and_disable_both_other_options(self):
        title, select, skip, skill, close = (580, 509), (842, 596), (846, 691), (1332, 691), (1606, 174)
        views = iter([
            {"game_title": title, "auto_select_on": select, "skip_unplayable_on": skip, "auto_skill_on": skill},
            {"game_title": title, "auto_select_on": select, "skip_unplayable_off": skip, "auto_skill_on": skill},
            {"game_title": title, "auto_select_on": select, "skip_unplayable_off": skip, "auto_skill_off": skill},
            {"lobby_activity": (1400, 385)},
        ])
        replay = Mock()
        replay.screen.return_value = {
            "game_title": title, "auto_select_off": select, "skip_unplayable_on": skip, "auto_skill_on": skill,
        }
        replay.wait.side_effect = lambda read, **_: read(next(views))
        game = Game(replay, {})
        with (
            patch("qibusha.settings._controls", return_value={}),
            patch.object(game, "hit", side_effect=lambda view, name: view.get(name)),
            patch.object(game, "point", return_value=close),
        ):
            apply_profile(game)
        self.assertEqual([call.args[0] for call in replay.tap.call_args_list], [select, skip, skill, close])

    def test_progress_verifies_total_against_the_start_of_the_run(self):
        ocr = Mock()
        ocr.available.return_value = True
        ocr.read.return_value = [TextMatch("22 / 545", (682, 124, 786, 153))]
        game = ListGame(Replay(None, ocr, Event()), {})
        game.total = 545
        game.en = Mock()
        game.en.available.return_value = True
        game.en.read.return_value = [TextMatch("22/5451", (682, 124, 792, 162))]
        screen = Screen(Frame(Image.new("RGB", (1920, 1080))), ocr)
        self.assertEqual(game._progress(screen), {"cleared": 22, "total": 545})
