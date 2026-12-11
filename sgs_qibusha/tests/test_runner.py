"""离线检查关卡跳过、失败恢复与逐关及全程用时报告。"""

import csv
from datetime import datetime
import json
from time import sleep
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from qibusha.adb import Device, GIB, HostMemoryPressure
from qibusha.catalog import load_recipes
from qibusha.game import Card
from qibusha.replay import BattleDefeat, ReplayError, ScreenTimeout, Stopped
from qibusha.runner import Report, run


TEST_TEMP = Path(__file__).resolve().parent.parent / "test_temp"


class Clock:
    seconds = 0.0
    # 文件被短暂占用时给 Windows 留出真实的释放时间。
    sleep = staticmethod(sleep)

    def monotonic(self):
        return self.seconds


class GameStub:
    def __init__(self, clock, pages, *, failing=None):
        self.clock = clock
        self.pages = pages
        self.failing = failing
        self.replay = SimpleNamespace(last_screen=None)
        self.played = []
        self.recovered = 0
        self.cleared = set()
        self.current_page = 0
        self.individual = None

    def prepare(self, *, first_requested=None, single=False):
        self.first_requested = first_requested
        self.single = single
        return self.progress()

    def page(self):
        return tuple(Card(stage, f"关卡{stage}", (0, 0))
                     for stage in self.pages[self.current_page] if stage not in self.cleared)

    def advance(self, *, toward=None):
        self.toward = toward
        if self.current_page + 1 == len(self.pages):
            return False
        self.current_page += 1
        self.clock.seconds += 0.75
        return True

    def play(self, card, recipe):
        self.played.append(card.stage)
        self.clock.seconds += 4.125
        if card.stage == self.failing:
            raise ReplayError("画面不符")
        self.cleared.add(card.stage)

    def finish_if_result_visible(self, stage):
        return False

    def recover(self):
        self.recovered += 1
        self.clock.seconds += 0.25

    def leave_victory(self, *, direct):
        return {"control": "result_back", "frame_to_tap_ms": 0.0}

    def return_to_list(self, *, after_result_back=False, resume_after=None):
        self.clock.seconds += 0.25

    def progress(self):
        return {"cleared": 2 + len(self.cleared), "total": 2 + sum(map(len, self.pages))}

    def claim_individual(self, stages, *, pending_only=False):
        self.individual = list(stages)
        self.clock.seconds += 0.375
        return len(stages)

    def claim(self):
        self.clock.seconds += 0.5
        return {"milestones_claimed": 1}


def write_recipe(directory, stage, status, *, requires_manual=False):
    recipe = {
        "stage": stage,
        "status": status,
        "title": f"关卡{stage}",
        "source": "测试数据",
        "actions": [{"label": "确认", "expect": ["ok"], "tap": "ok"}],
        "requires_manual": requires_manual,
    }
    (directory / f"{stage:03d}.json").write_text(json.dumps(recipe, ensure_ascii=False), encoding="utf-8")


class RunnerTests(unittest.TestCase):
    def setUp(self):
        TEST_TEMP.mkdir(exist_ok=True)
        folder = TemporaryDirectory(dir=TEST_TEMP)
        self.addCleanup(folder.cleanup)
        self.directory = Path(folder.name)
        self.recipes = self.directory / "recipes"
        self.recipes.mkdir()
        self.clock = Clock()
        runner_clock = patch("qibusha.runner.time", self.clock)
        runner_clock.start()
        self.addCleanup(runner_clock.stop)
        commit = patch("qibusha.runner.available_commit_bytes", return_value=6 * GIB)
        commit.start()
        self.addCleanup(commit.stop)

    def run_with(self, game, *, notify=lambda message: None, **options):
        locators = {"ok": {"text": ["确定"]}}
        recipes = load_recipes(self.directory, locators)
        report = Report(self.directory)
        run(game, recipes, report, notify=notify, **options)
        contents = json.loads((report.directory / "report.json").read_text(encoding="utf-8"))
        with (report.directory / "stages.csv").open(encoding="utf-8-sig", newline="") as file:
            csv_rows = list(csv.DictReader(file))
        return contents, csv_rows

    def test_directed_batch_takes_early_visible_stage_then_seeks_the_next(self):
        for n in (4, 11):
            write_recipe(self.recipes, n, "replay_ready")
        game = GameStub(self.clock, ((3, 4, 5), (10, 11, 12)))
        self.run_with(game, selected={4, 11}, limit=2, claim=False)
        self.assertEqual(game.first_requested, 4)
        self.assertEqual(game.played, [4, 11])
        self.assertEqual(game.toward, 11)

    def test_ordered_batch_uses_next_and_replays_the_entered_stage(self):
        for number in (3, 4):
            write_recipe(self.recipes, number, "replay_ready")

        class ChainedGame(GameStub):
            entered = []

            def leave_victory(self, *, direct):
                return {"control": "result_next_unfinished" if direct else "result_back", "frame_to_tap_ms": 0.0}

            def await_next_uncleared(self, stage):
                return 4 if stage == 3 else None

            def play(self, card, recipe, *, already_entered=False):
                self.entered.append(already_entered)
                super().play(card, recipe)

        game = ChainedGame(self.clock, ((3, 4),))
        report, _ = self.run_with(game, selected={3, 4}, limit=2, claim=False)
        self.assertEqual(game.played, [3, 4])
        self.assertEqual(game.entered, [False, True])
        self.assertEqual(report["direct_next"], [{"from": 3, "to": 4, "seconds": 0.0}])

    def test_single_stage_passes_target_to_list_preparation(self):
        write_recipe(self.recipes, 4, "replay_ready")
        game = GameStub(self.clock, ((1, 2), (3, 4)))
        self.run_with(game, stage=4, limit=1, claim=False)
        self.assertEqual(game.first_requested, 4)
        self.assertEqual(game.toward, 4)
        self.assertTrue(game.single)
        self.assertEqual(game.played, [4])

    def test_stage_finish_hook_sees_saved_result_after_recovery_or_return(self):
        for n in (1, 2):
            write_recipe(self.recipes, n, "replay_ready")
        game = GameStub(self.clock, ((1, 2),), failing=1)
        events = []

        def hook(report, stage):
            saved = json.loads((report.directory / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["phase"], "running")
            events.append((stage, saved["stages"][-1]["status"], game.recovered))

        self.run_with(game, claim=False, on_stage_finished=hook)
        self.assertEqual(events, [(1, "failed", 1), (2, "cleared", 1)])

    def test_fresh_result_after_step_timeout_counts_as_clear(self):
        write_recipe(self.recipes, 1, "replay_ready")
        game = GameStub(self.clock, ((1,),))
        game.play = self.timeout_in_battle(game)

        def confirmed(stage):
            game.cleared.add(stage)
            return True

        game.finish_if_result_visible = confirmed
        report, _ = self.run_with(game, claim=False)
        self.assertEqual(report["counts"]["cleared"], 1)
        self.assertIn("胜利", report["stages"][0]["detail"])
        self.assertEqual(game.recovered, 0)

    def test_hold_after_timeout_leaves_battle_and_does_not_start_next_stage(self):
        for stage in (1, 2):
            write_recipe(self.recipes, stage, "replay_ready")
        game = GameStub(self.clock, ((1, 2),))
        entered = []

        def timeout(card, recipe):
            entered.append(card.stage)
            game.replay.action_timings = []
            raise ScreenTimeout("等待超时（测试步骤）")

        game.play = timeout
        with patch.object(game, "return_to_list") as leave:
            report, _ = self.run_with(game, claim=False, hold_on_failure=True)
        self.assertEqual(entered, [1])
        self.assertEqual(game.recovered, 0)
        leave.assert_not_called()
        self.assertEqual(report["phase"], "held_at_stage")
        self.assertEqual(report["held_stage"], 1)
        self.assertIsNone(report["ending_progress"])

    def test_distinguishes_timeout_from_client_defeat(self):
        write_recipe(self.recipes, 1, "replay_ready")
        for kind in ("battle_step_timeout", "game_defeat"):
            with self.subTest(kind=kind):
                game = GameStub(self.clock, ((1,),))
                game.play = self.timeout_in_battle(game)

                if kind == "game_defeat":
                    def confirmed(stage):
                        raise BattleDefeat("客户端结算显示失败")
                    game.finish_if_result_visible = confirmed

                report, _ = self.run_with(game, claim=False)
                self.assertEqual(report["counts"]["failed"], 1)
                self.assertEqual(report["stages"][0]["failure_kind"], kind)
                self.assertEqual(game.recovered, 1)

    @staticmethod
    def timeout_in_battle(game):
        def play(card, recipe):
            game.replay.action_timings = []
            raise ScreenTimeout("等待超时（测试步骤）")

        return play

    def test_selected_batch_resumes_at_first_remaining_stage(self):
        for n in (4, 11):
            write_recipe(self.recipes, n, "replay_ready")
        pages = ((4, 5), (10, 11, 12))
        before = GameStub(self.clock, pages)
        after = GameStub(self.clock, pages)
        after.current_page = 1
        after.cleared.add(4)

        def restart(pressure, report, make_game, notify):
            self.assertEqual(report.rows[4]["status"], "cleared")
            return after

        recovery = SimpleNamespace(restart=restart)
        with patch("qibusha.runner.available_commit_bytes", side_effect=[6 * GIB, 2 * GIB, 6 * GIB]):
            report, _ = self.run_with(before, selected={4, 11}, claim=False, recovery=recovery)
        self.assertEqual(before.first_requested, 4)
        self.assertEqual(after.first_requested, 11)
        self.assertEqual(after.played, [11])
        self.assertEqual(report["counts"]["cleared"], 2)

    def test_pre_battle_memory_recovery_keeps_next_battle_unstarted(self):
        write_recipe(self.recipes, 1, "replay_ready")
        before = GameStub(self.clock, ((1,),))
        after = GameStub(self.clock, ((1,),))

        def restart(pressure, report, make_game, notify):
            self.assertEqual(pressure.threshold, 3 * GIB)
            self.assertEqual(report.rows, {})
            return after

        recovery = SimpleNamespace(restart=restart)
        with patch("qibusha.runner.available_commit_bytes", side_effect=[5 * GIB // 2, 6 * GIB]):
            result, _ = self.run_with(before, claim=False, recovery=recovery)
        self.assertEqual(before.played, [])
        self.assertEqual(after.played, [1])
        self.assertEqual(result["stage_attempts"], 1)

    def test_low_memory_in_directly_entered_battle_restarts_only_after_saved_victory(self):
        for number in (3, 4):
            write_recipe(self.recipes, number, "replay_ready")
        before = GameStub(self.clock, ((3, 4),))
        before.captured_departures = []
        before.leave_victory = lambda *, direct: (before.captured_departures.append(direct)
                                                  or {"control": "result_next_unfinished"})
        before.await_next_uncleared = lambda stage: 4
        after = GameStub(self.clock, ((3, 4),))
        after.cleared.update((3, 4))
        device = Device.__new__(Device)
        device.read_only = False
        device._battle_memory_notify = None
        device.pending_memory_pressure = None
        device._stream_cleanup = None
        before.replay.device = device
        play = before.play

        def play_with_pressure(card, recipe, *, already_entered=False):
            if card.stage == 4:
                self.assertTrue(already_entered)
                device._check_commit_headroom()
                self.assertIsNotNone(device.pending_memory_pressure)
            play(card, recipe)

        before.play = play_with_pressure

        def restart(pressure, report, make_game, notify):
            self.assertEqual(pressure.settled_stage, 4)
            self.assertEqual(report.rows[4]["status"], "cleared")
            self.assertFalse(report.rows[4].get("retry_after_recovery"))
            return after

        recover = Mock(side_effect=restart)
        with patch("qibusha.adb.available_commit_bytes", return_value=GIB):
            result, _ = self.run_with(before, selected={3, 4}, claim=False, recovery=SimpleNamespace(restart=recover))
        recover.assert_called_once()
        self.assertEqual(before.played, [3, 4])
        self.assertEqual(before.captured_departures, [True])
        self.assertEqual(after.played, [])
        self.assertEqual(result["counts"]["cleared"], 2)

    def test_low_memory_without_a_settlement_preserves_the_battle(self):
        write_recipe(self.recipes, 1, "replay_ready")
        game = GameStub(self.clock, ((1,),))
        device = Device.__new__(Device)
        device.read_only = False
        device._battle_memory_notify = None
        device.pending_memory_pressure = None
        game.replay.device = device

        def stop_on_unmatched_screen(card, recipe):
            device._check_commit_headroom()
            raise ScreenTimeout("下一步画面未出现")

        game.play = stop_on_unmatched_screen
        recover = Mock()
        with patch("qibusha.adb.available_commit_bytes", return_value=GIB):
            result, _ = self.run_with(game, claim=False, recovery=SimpleNamespace(restart=recover))
        recover.assert_not_called()
        self.assertEqual(game.recovered, 0)
        self.assertEqual(result["phase"], "held_at_stage")

    def test_low_memory_after_defeat_records_the_result_before_restart(self):
        write_recipe(self.recipes, 1, "replay_ready")
        before = GameStub(self.clock, ((1,),))
        after = GameStub(self.clock, ((1,),))
        device = Device.__new__(Device)
        device.read_only = False
        device._battle_memory_notify = None
        device.pending_memory_pressure = None
        device._stream_cleanup = None
        before.replay.device = device

        def play_to_defeat(card, recipe):
            device._check_commit_headroom()
            raise BattleDefeat("客户端结算显示失败")

        def restart(pressure, report, make_game, notify):
            self.assertEqual(pressure.settled_stage, 1)
            self.assertEqual(report.rows[1]["failure_kind"], "game_defeat")
            return after

        before.play = play_to_defeat
        recover = Mock(side_effect=restart)
        with patch("qibusha.adb.available_commit_bytes", return_value=GIB):
            self.run_with(before, claim=False, recovery=SimpleNamespace(restart=recover))
        recover.assert_called_once()
        self.assertEqual(before.recovered, 0)
        self.assertEqual(after.played, [])

    def test_missing_draft_disabled_skipped_and_next_playable_is_timed(self):
        write_recipe(self.recipes, 2, "draft")
        write_recipe(self.recipes, 3, "disabled")
        write_recipe(self.recipes, 4, "replay_ready")
        game = GameStub(self.clock, ((1, 2), (3, 4)))

        result, csv_rows = self.run_with(game)

        self.assertEqual(game.played, [4])
        self.assertIsNone(game.individual)
        self.assertEqual(result["phase"], "finished")
        self.assertEqual(result["rewards"], {})
        self.assertEqual(result["unaccounted_stages"], 0)
        self.assertEqual(result["starting_progress"], {"cleared": 2, "total": 6})
        self.assertEqual(result["ending_progress"], {"cleared": 3, "total": 6})
        self.assertIsNotNone(datetime.fromisoformat(result["started_at"]).utcoffset())
        self.assertEqual(result["elapsed_seconds"], 5.125)
        self.assertEqual(result["recorded_stage_seconds"], 4.125)
        self.assertEqual(result["counts"]["no_recipe"], 3)
        self.assertEqual(result["counts"]["cleared"], 1)
        self.assertEqual(
            [(row["stage"], row["status"], row["seconds"]) for row in result["stages"]],
            [(1, "no_recipe", None), (2, "no_recipe", None), (3, "no_recipe", None), (4, "cleared", 4.125)],
        )
        self.assertEqual(
            [(row["stage"], row["status"], row["seconds"]) for row in csv_rows],
            [("1", "no_recipe", ""), ("2", "no_recipe", ""), ("3", "no_recipe", ""), ("4", "cleared", "4.125")],
        )

    def test_recoverable_replay_error_continues_and_records_elapsed_time(self):
        write_recipe(self.recipes, 1, "replay_ready")
        write_recipe(self.recipes, 2, "replay_ready")
        game = GameStub(self.clock, ((1, 2),), failing=1)

        result, _ = self.run_with(game)

        self.assertEqual(game.played, [1, 2])
        self.assertEqual(game.recovered, 1)
        self.assertIsNone(game.individual)
        self.assertEqual(
            [(row["status"], row["seconds"], row["detail"]) for row in result["stages"]],
            [("failed", 4.125, "画面不符"), ("cleared", 4.125, "")],
        )

    def test_battle_timings_preserve_partial_inputs_without_carrying_to_next_stage(self):
        for stage in (1, 2, 3):
            write_recipe(self.recipes, stage, "replay_ready")
        game = GameStub(self.clock, ((1, 2, 3),), failing=1)
        first = dict(label="出牌", validation_wait_ms=70, input="tap", input_interval_ms=None, within_target=None)
        second = dict(label="选人", validation_wait_ms=110, input="tap", input_interval_ms=1005, within_target=False)
        stopped = dict(label="确认", validation_wait_ms=80, input=None, input_interval_ms=None, within_target=None)
        play = game.play

        def play_timed(card, recipe):
            if card.stage == 1:
                game.replay.action_timings = [first, second]
            if card.stage == 3:
                game.replay.action_timings = [first, stopped]
                raise Stopped("已停止")
            play(card, recipe)

        game.play = play_timed
        result, csv_rows = self.run_with(game)

        self.assertEqual(result["phase"], "stopped")
        failed, cleared, interrupted = result["stages"]
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["battle_timing"]["actions"], [first, second])
        self.assertEqual(failed["battle_timing"]["max_input_interval_ms"], 1005)
        self.assertNotIn("battle_timing", cleared)
        self.assertEqual(interrupted["status"], "interrupted")
        self.assertEqual(interrupted["battle_timing"]["actions"], [first, stopped])
        self.assertIsNone(interrupted["battle_timing"]["all_intervals_within_target"])
        self.assertEqual(result["battle_timing"], {
            "target_interval_ms": 1000,
            "input_count": 3,
            "interval_count": 1,
            "over_target_count": 1,
            "max_input_interval_ms": 1005,
            "all_intervals_within_target": False,
            "validation_wait_ms": 330,
            "assistant_timing": {
                "target_interval_ms": 1000,
                "interval_count": 0,
                "over_target_count": 0,
                "max_assistant_interval_ms": None,
                "all_intervals_within_target": None,
                "client_wait_ms": None,
            },
        })
        self.assertEqual(list(csv_rows[0]), ["stage", "title", "status", "seconds", "detail"])

    def test_assistant_timing_reports_only_attributed_intervals(self):
        write_recipe(self.recipes, 1, "replay_ready")
        game = GameStub(self.clock, ((1,),))
        play = game.play
        messages = []

        def play_timed(card, recipe):
            game.replay.action_timings = [
                dict(input="tap", input_interval_ms=None, within_target=None, validation_wait_ms=10,
                     assistant_interval_ms=None, client_wait_ms=None),
                dict(input="tap", input_interval_ms=8200, within_target=False, validation_wait_ms=8050,
                     assistant_interval_ms=200, client_wait_ms=8000),
                dict(input="tap", input_interval_ms=1000, within_target=True, validation_wait_ms=25,
                     assistant_interval_ms=1000, client_wait_ms=0),
                dict(input="tap", input_interval_ms=15000, within_target=False, validation_wait_ms=12000,
                     assistant_interval_ms=None, client_wait_ms=None),
            ]
            play(card, recipe)

        game.play = play_timed
        result, _ = self.run_with(game, notify=messages.append)
        timing = result["battle_timing"]
        self.assertEqual(timing["max_input_interval_ms"], 15000)
        self.assertEqual(timing["assistant_timing"], {
            "target_interval_ms": 1000,
            "interval_count": 2,
            "over_target_count": 0,
            "max_assistant_interval_ms": 1000,
            "all_intervals_within_target": True,
            "client_wait_ms": 8000,
        })
        self.assertEqual(result["stages"][0]["battle_timing"]["assistant_timing"], timing["assistant_timing"])
        self.assertEqual(messages[-1], "助手可控输入最大间隔 1000.000 毫秒，超过 1000 毫秒 0/2 次")

    def test_memory_restart_keeps_cleared_and_retries_interrupted_unfinished_stage(self):
        for stage in (1, 2):
            write_recipe(self.recipes, stage, "replay_ready")
        before = GameStub(self.clock, ((1, 2),))
        after = GameStub(self.clock, ((1, 2),))
        after.cleared.add(1)
        play = before.play

        def interrupted(card, recipe):
            if card.stage == 2:
                self.clock.seconds += 1.5
                raise HostMemoryPressure(GIB)
            play(card, recipe)

        def restart(error, report, make_game, notify):
            self.assertEqual(error.interrupted_stage, 2)
            self.assertEqual(report.rows[1]["status"], "cleared")
            self.assertTrue(report.rows[2]["retry_after_recovery"])
            return after

        before.play = interrupted
        result, _ = self.run_with(before, recovery=SimpleNamespace(restart=restart), limit=2)

        self.assertEqual(before.played, [1])
        self.assertEqual(after.played, [2])
        self.assertEqual(after.individual, [1, 2, 3, 4])
        self.assertEqual(result["starting_progress"]["cleared"], 2)
        self.assertEqual(result["ending_progress"]["cleared"], 4)
        self.assertEqual(result["phase"], "finished")
        self.assertEqual(result["stages"][1]["seconds"], 5.625)
        self.assertEqual(result["stages"][1]["previous_attempts"][0]["seconds"], 1.5)

    def test_jiuyou_relogin_rechecks_unfinished_stage_with_same_limit(self):
        for stage in (1, 2):
            write_recipe(self.recipes, stage, "replay_ready")
        game = GameStub(self.clock, ((1, 2),), failing=2)
        def restore(active, report, stage, notify):
            self.assertIs(active, game)
            self.assertEqual(stage, 2)
            self.assertTrue(report.rows[2]["retry_after_recovery"])
            game.failing = None

        session = SimpleNamespace(interrupted=lambda game: True, restore=restore)
        result, _ = self.run_with(game, session=session, limit=2, claim=False)
        self.assertEqual(game.played, [1, 2, 2])
        self.assertEqual(result["counts"]["cleared"], 2)
        self.assertEqual(result["stage_attempts"], 2)
        self.assertEqual(result["stages"][1]["previous_attempts"][0]["detail"],
                         "九游登录中断，等待恢复后核对关卡")
        self.assertEqual(result["rewards"], {})

    def test_memory_restart_preserves_already_reported_individual_rewards(self):
        write_recipe(self.recipes, 1, "replay_ready")
        before = GameStub(self.clock, ((1,),))
        after = GameStub(self.clock, ((1,),))
        after.cleared.add(1)

        def claim():
            raise HostMemoryPressure(GIB)

        before.claim = claim
        recovery = SimpleNamespace(restart=lambda error, report, make_game, notify: after)
        result, _ = self.run_with(before, recovery=recovery)

        self.assertEqual(before.individual, [1, 2, 3])
        self.assertIsNone(after.individual)
        self.assertEqual(result["rewards"], {"individual": 3, "milestones_claimed": 1})

    def test_all_cleared_claims_all_account_stages_including_previous_runs(self):
        write_recipe(self.recipes, 1, "replay_ready")
        game = GameStub(self.clock, ((1,),))

        result, _ = self.run_with(game, stage=1)

        self.assertEqual(game.individual, [1, 2, 3])
        self.assertEqual(result["rewards"], {"individual": 3, "milestones_claimed": 1})

    def test_no_claim_is_respected_after_all_stages_clear(self):
        write_recipe(self.recipes, 1, "replay_ready")
        game = GameStub(self.clock, ((1,),))

        result, _ = self.run_with(game, claim=False)

        self.assertEqual(result["ending_progress"], {"cleared": 3, "total": 3})
        self.assertIsNone(game.individual)
        self.assertEqual(result["rewards"], {})

    def test_manual_recipe_runs_in_order_with_unified_settings(self):
        for stage in range(1, 5):
            write_recipe(self.recipes, stage, "replay_ready", requires_manual=stage == 2)
        game = GameStub(self.clock, ((1, 2, 3, 4, 5),))
        calls = []
        play = game.play

        def apply_profile(current):
            self.assertIs(current, game)
            calls.append(("settings",))

        def play_with_profile(card, recipe):
            calls.append(("play", card.stage))
            if card.stage == 4:
                self.clock.seconds += 1.5
                game.replay.action_timings = []
                raise ScreenTimeout("已进对局后等不到预写步骤")
            return play(card, recipe)

        game.play = play_with_profile
        result, _ = self.run_with(game, apply_profile=apply_profile)

        self.assertEqual(calls, [("settings",), ("play", 1), ("play", 2), ("play", 3), ("play", 4)])
        self.assertEqual([row["status"] for row in result["stages"]],
                         ["cleared", "cleared", "cleared", "failed", "no_recipe"])
        self.assertEqual(result["stage_attempts"], 4)
        self.assertEqual(result["settings_profile"], "video")
        self.assertEqual(result["settings_checks"], 1)
        self.assertEqual(result["settings_check_reasons"], ["start"])
        self.assertNotIn("deferred_stages", result)
        self.assertEqual(result["rewards"], {})
        self.assertEqual(game.recovered, 1)

    def test_limit_does_not_retry_a_failed_stage_with_different_settings(self):
        write_recipe(self.recipes, 1, "replay_ready")
        game = GameStub(self.clock, ((1,),))
        apply_profile = Mock()

        def fail(card, recipe):
            game.replay.action_timings = []
            raise ReplayError("已进对局后画面不符")

        game.play = fail
        result, _ = self.run_with(
            game, limit=1, apply_profile=apply_profile,
        )

        apply_profile.assert_called_once_with(game)
        self.assertEqual(result["stage_attempts"], 1)
        self.assertEqual(result["stages"][0]["status"], "failed")
        self.assertEqual(result["rewards"], {})

    def test_resume_in_same_window_reuses_settings_and_continues_at_recorded_step(self):
        write_recipe(self.recipes, 1, "replay_ready")
        game = GameStub(self.clock, ((1,),))
        game.replay.screen = Mock(return_value=True)
        game.hit = lambda screen, name: name == "battle_plus"
        game.await_battle = Mock()
        game.prepare = Mock(side_effect=AssertionError("应直接在当前牌局续跑"))
        played = game.play
        game.play = Mock(side_effect=lambda card, recipe, **_: played(card, recipe))
        apply_profile = Mock()
        actions = load_recipes(self.directory, {"ok": {"text": ["确定"]}})[1].actions

        result, _ = self.run_with(
            game, stage=1, limit=1, claim=False, apply_profile=apply_profile,
            settings_valid=lambda _: True,
            paused_battle=lambda _: {
                "stage": 1, "resume_at": 1, "progress": {"cleared": 0, "total": 3}, "actions": actions,
            },
        )

        apply_profile.assert_not_called()
        game.await_battle.assert_called_once_with(1)
        self.assertEqual(game.play.call_args.kwargs, {"already_entered": True, "resume_at": 1})
        self.assertEqual(result["settings_checks"], 0)
        self.assertEqual(result["resumed_battle"], {"stage": 1, "next_step": 2})

    def test_single_manual_stage_reapplies_only_current_settings_after_memory_restart(self):
        write_recipe(self.recipes, 1, "replay_ready", requires_manual=True)
        write_recipe(self.recipes, 2, "replay_ready")
        before = GameStub(self.clock, ((1, 2),))
        after = GameStub(self.clock, ((1, 2),))
        calls = []

        def interrupt(card, recipe):
            calls.append(("interrupted", card.stage))
            raise HostMemoryPressure(GIB)

        def apply_profile(current):
            calls.append(("settings", "before" if current is before else "after"))

        before.play = interrupt
        recovery = SimpleNamespace(restart=lambda error, report, make_game, notify: after)
        result, _ = self.run_with(before, stage=1, recovery=recovery, apply_profile=apply_profile)

        self.assertEqual(calls, [("settings", "before"), ("interrupted", 1), ("settings", "after")])
        self.assertEqual(after.played, [1])
        self.assertEqual(result["stage_attempts"], 1)
        self.assertEqual(result["stages"][0]["status"], "cleared")
        self.assertEqual(result["rewards"], {})

    def test_default_replay_checks_video_settings_at_start_and_after_recovery(self):
        write_recipe(self.recipes, 1, "replay_ready", requires_manual=True)
        before = GameStub(self.clock, ((1,),))
        after = GameStub(self.clock, ((1,),))
        before.play = Mock(side_effect=HostMemoryPressure(GIB))
        apply_profile = Mock()
        recovery = SimpleNamespace(restart=Mock(return_value=after))

        result, _ = self.run_with(before, stage=1, recovery=recovery, apply_profile=apply_profile)

        self.assertEqual([entry.args for entry in apply_profile.call_args_list], [(before,), (after,)])
        self.assertEqual(after.played, [1])
        self.assertEqual(result["settings_profile"], "video")
        self.assertEqual(result["settings_checks"], 2)
        self.assertEqual(result["settings_check_reasons"], ["start", "emulator_recovery"])
