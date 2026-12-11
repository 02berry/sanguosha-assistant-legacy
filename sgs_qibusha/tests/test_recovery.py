"""离线检查雷电自动恢复的实例绑定、重启顺序与登录校验。"""

from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from qibusha.adb import GIB, DeviceError, DeviceTransportError, HostMemoryPressure
from qibusha.recovery import LocalLDPlayer, MAX_RESTARTS
from qibusha.replay import ReplayError, ScreenTimeout


TEST_TEMP = Path(__file__).resolve().parent.parent / "test_temp"


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        TEST_TEMP.mkdir(exist_ok=True)
        temporary = TemporaryDirectory(dir=TEST_TEMP)
        self.addCleanup(temporary.cleanup)
        self.adb = Path(temporary.name) / "adb.exe"
        self.adb.touch()
        self.adb.with_name("ldconsole.exe").touch()
        self.stopped = Event()
        self.ld = LocalLDPlayer(self.stopped, adb=self.adb, serial="emulator-5554")
        self.report = SimpleNamespace(info={"phase": "running"}, save=Mock())
        self.pressure = HostMemoryPressure(GIB)

    def test_launch_uses_resolved_component_on_verified_transport(self):
        component = f"{self.ld.package}/pub.db.policylib.LaunchActivity"
        with (
            patch("qibusha.recovery.connect_local_ldplayer", return_value="61"),
            patch("qibusha.recovery._run_adb", side_effect=[f"priority=0\r\n{component}\r\n".encode(),
                                                            b"Status: ok\r\n"]) as adb,
        ):
            self.ld._launch_game()
        self.assertEqual(adb.call_args_list[0].args[1][:6], ("-t", "61", "shell", "cmd", "package", "resolve-activity"))
        self.assertEqual(adb.call_args_list[1].args[1], ("-t", "61", "shell", "am", "start", "-W", "-n", component))

    def test_launch_rejects_components_from_another_package(self):
        with (
            patch("qibusha.recovery.connect_local_ldplayer", return_value="61"),
            patch("qibusha.recovery._run_adb", return_value=b"com.android.launcher3/.Launcher\r\n") as adb,
            self.assertRaisesRegex(DeviceError, "启动组件"),
        ):
            self.ld._launch_game()
        adb.assert_called_once()

    def test_restart_targets_only_instance_zero_after_process_exit_and_memory_recovery(self):
        results = ("0,雷电,1,2,1,11,12", "", "", "0,雷电,1,2", "0,雷电,1,2,1,21,22")
        command = Mock(side_effect=results)
        game = object()
        with (
            patch.object(self.ld, "_command", command),
            patch.object(self.ld, "_android_booted", return_value=True) as boot,
            patch.object(self.ld, "_launch_game") as launch,
            patch.object(self.ld, "_wait_game_entry") as entry,
            patch("qibusha.recovery.watch_process_exit", return_value=nullcontext(lambda: True)) as watch,
            patch("qibusha.recovery.available_commit_bytes", return_value=5 * GIB),
        ):
            reopened = self.ld.restart(self.pressure, self.report, lambda: game, lambda message: None)

        self.assertIs(reopened, game)
        watch.assert_called_once_with({11, 12})
        entry.assert_called_once_with(game, None, preserve_battle=False)
        boot.assert_called_once_with()
        launch.assert_called_once_with()
        self.assertEqual(command.call_args_list, [
            call("list2"),
            call("quit", "--index", "0"),
            call("launch", "--index", "0"),
            call("list2"),
            call("list2"),
        ])
        event = self.report.info["memory_restarts"][0]
        self.assertEqual(event["status"], "resumed")
        self.assertEqual(event["new_pids"], [21, 22])
        self.assertEqual(event["recovered_commit_available_bytes"], 5 * GIB)

    def test_reopens_connection_after_startup_screenshot_transport_loss(self):
        first, second = Mock(), Mock()
        make_game = Mock(side_effect=[first, second])
        with (
            patch.object(self.ld, "_command", side_effect=("", "")),
            patch.object(self.ld, "_android_booted", return_value=True),
            patch.object(self.ld, "_launch_game"),
            patch.object(self.ld, "_bound_instance", side_effect=[(1, {11, 12}), (1, {21, 22})]),
            patch.object(self.ld, "_wait_game_entry",
                         side_effect=[DeviceTransportError("ADB emulator not found"), None]) as entry,
            patch.object(self.stopped, "wait", return_value=False),
            patch("qibusha.recovery.watch_process_exit", return_value=nullcontext(lambda: True)),
            patch("qibusha.recovery.available_commit_bytes", return_value=5 * GIB),
        ):
            recovered = self.ld.restart(self.pressure, self.report, make_game, Mock(), preserve_battle=True)

        self.assertIs(recovered, second)
        first.replay.device.close.assert_called_once_with()
        self.assertEqual(entry.call_args_list, [call(first, None, preserve_battle=True),
                                               call(second, None, preserve_battle=True)])

    def test_tries_the_bound_frontend_once_when_console_launch_creates_no_process(self):
        def poll(read, timeout, description):
            for _ in range(3):
                if result := read():
                    return result
            self.fail(description)

        game = object()
        with (
            patch.object(self.ld, "_command", side_effect=("", "")),
            patch.object(self.ld, "_android_booted", return_value=True),
            patch.object(self.ld, "_launch_game"),
            patch.object(self.ld, "_bound_instance",
                         side_effect=[(1, {11, 12}), (0, set()), (0, set()), (1, {21, 22})]),
            patch.object(self.ld, "_launch_frontend") as frontend,
            patch.object(self.ld, "_wait", side_effect=poll),
            patch.object(self.ld, "_wait_game_entry"),
            patch("qibusha.recovery.watch_process_exit", return_value=nullcontext(lambda: True)),
            patch("qibusha.recovery.available_commit_bytes", return_value=5 * GIB),
            patch("qibusha.recovery.time.monotonic", side_effect=(0, 1, 10, 12, 15)),
        ):
            self.assertIs(self.ld.restart(self.pressure, self.report, lambda: game, Mock()), game)

        frontend.assert_called_once_with()
        event = self.report.info["memory_restarts"][0]
        self.assertEqual(event["launch_method"], "frontend_retry")
        self.assertEqual(event["new_pids"], [21, 22])

    def test_rejects_mismatched_device_and_additional_running_instance(self):
        with self.assertRaises(DeviceError):
            LocalLDPlayer(self.stopped, adb=self.adb, serial="127.0.0.1:5557")
        multiple = "0,雷电,1,2,1,11,12\n1,雷电分身,3,4,1,13,14"
        with patch.object(self.ld, "_command", return_value=multiple) as command:
            with self.assertRaisesRegex(DeviceError, "唯一运行"):
                self.ld.restart(self.pressure, self.report, Mock(), Mock())
        command.assert_called_once_with("list2")

    def test_transport_recovery_reports_the_correct_reason_and_stage(self):
        error = DeviceTransportError("ADB 只读查询超时")
        error.interrupted_stage = 255
        with patch.object(self.ld, "_bound_instance", return_value=(1, set())), self.assertRaises(DeviceError):
            self.ld.restart(error, self.report, Mock(), Mock(), preserve_battle=True)

        event = self.report.info["transport_restarts"][0]
        self.assertEqual(event["transport_error"], str(error))
        self.assertEqual(event["interrupted_stage"], 255)
        self.assertEqual(event["status"], "failed")
        self.assertNotIn("memory_restarts", self.report.info)

    def test_no_launch_before_enough_commit_memory_is_available(self):
        def one_poll(read, timeout, description):
            result = read()
            if not result:
                raise DeviceError(description)
            return result

        with (
            patch.object(self.ld, "_command", side_effect=("0,雷电,1,2,1,11,12", "")) as command,
            patch.object(self.ld, "_wait", side_effect=one_poll),
            patch("qibusha.recovery.watch_process_exit", return_value=nullcontext(lambda: True)),
            patch("qibusha.recovery.available_commit_bytes", return_value=3 * GIB),
            self.assertRaisesRegex(DeviceError, "4 GiB"),
        ):
            self.ld.restart(self.pressure, self.report, Mock(), Mock())

        self.assertEqual(command.call_args_list, [call("list2"), call("quit", "--index", "0")])
        self.assertEqual(self.report.info["memory_restarts"][0]["status"], "failed")

    def test_restart_limit_does_not_touch_the_emulator(self):
        self.report.info["memory_restarts"] = [{} for _ in range(MAX_RESTARTS)]
        with patch.object(self.ld, "_command") as command, self.assertRaisesRegex(DeviceError, "上限"):
            self.ld.restart(self.pressure, self.report, Mock(), Mock())
        command.assert_not_called()

    def test_restart_limit_allows_a_long_batch_after_stage_progress(self):
        self.report.info.update(
            stage_attempts=93,
            memory_restarts=[{"attempts_before_recovery": 12}, {"attempts_before_recovery": 51}],
        )
        with patch.object(self.ld, "_bound_instance", return_value=(1, set())) as identify:
            with self.assertRaisesRegex(DeviceError, "缺少明确"):
                self.ld.restart(self.pressure, self.report, Mock(), Mock())
        identify.assert_called_once()
        self.assertEqual(self.report.info["memory_restarts"][-1]["attempts_before_recovery"], 93)

    def test_saved_login_waits_for_identified_interrupted_battle_before_leaving(self):
        game = Mock()
        frames = iter((
            {"official_announcement": (960, 220)},
            {"official_start_game": (1580, 650), "official_saved_account": (780, 52)},
            {"battle_plus": (90, 65)},
        ))
        game.hit.side_effect = lambda screen, anchor: screen.get(anchor)
        game.point.return_value = (170, 500)
        game.replay.wait.side_effect = lambda read, **options: read(next(frames))

        self.ld._wait_game_entry(game, 26)

        self.assertEqual(game.replay.tap.call_args_list, [call((170, 500)), call((1580, 650))])
        self.assertEqual(game.method_calls[-2:], [call.await_battle(26), call.recover()])

    def test_restart_can_preserve_a_verified_active_battle(self):
        game = Mock()
        game.hit.side_effect = lambda screen, anchor: screen.get(anchor)
        game.replay.wait.side_effect = lambda read, **options: read({"battle_plus": (90, 65)})

        self.ld._wait_game_entry(game, 84, preserve_battle=True)

        game.await_battle.assert_called_once_with(84)
        game.recover.assert_not_called()
        game.replay.tap.assert_not_called()

    def test_restart_can_return_from_a_recorded_defeat_after_checking_the_stage(self):
        game = Mock()
        frame = {"result_back": (772, 803), "defeat": (960, 370)}
        game.hit.side_effect = lambda screen, anchor: screen.get(anchor)
        game.replay.wait.side_effect = lambda read, **options: read(frame)
        game._intro_stage.return_value = 493
        self.ld._wait_game_entry(game, None, settled_stage=493)
        game.return_to_list.assert_called_once_with()
        game.recover.assert_not_called()

        game.reset_mock()
        game._intro_stage.return_value = 492
        with self.assertRaisesRegex(ReplayError, "核对本局结算关号"):
            self.ld._wait_game_entry(game, None, settled_stage=493)
        game.return_to_list.assert_not_called()

    def test_start_button_waits_for_saved_account_to_load(self):
        game = Mock()
        game.hit.side_effect = lambda screen, anchor: screen.get(anchor)
        button = {"official_start_game": (1580, 650)}
        saved = {**button, "official_saved_account": (780, 52)}
        frames = iter((button, saved, {"battle_plus": (90, 65)}))
        polls = []

        def wait(read, **kw):
            for frame in frames:
                polls.append(frame)
                if result := read(frame):
                    return result
            raise ScreenTimeout(kw["description"])

        game.replay.wait.side_effect = wait
        self.ld._wait_game_entry(game, 311)
        self.assertEqual(polls[:2], [button, saved])
        game.replay.tap.assert_called_once_with((1580, 650))
        game.await_battle.assert_called_once_with(311)

    def test_official_relogin_uses_the_confirmed_dialog_button_once(self):
        game = Mock()
        frames = iter((
            {"official_relogin_prompt": (960, 480), "official_relogin_button": (1160, 630),
             "official_start_game": (1580, 650)},
            {"official_start_game": (1580, 650), "official_saved_account": (780, 52)},
            {"lobby_activity": (1550, 800)},
        ))
        game.hit.side_effect = lambda screen, anchor: screen.get(anchor)
        game.replay.wait.side_effect = lambda read, **options: read(next(frames))

        self.ld._wait_game_entry(game, None, settled_stage=519)

        self.assertEqual(game.replay.tap.call_args_list, [call((1160, 630)), call((1580, 650))])

    def test_official_login_form_prompts_for_manual_sign_in(self):
        game = Mock()
        frame = {"official_login_fields": (580, 300), "official_login_submit": (960, 550),
                 "official_start_game": (1580, 650)}
        game.hit.side_effect = lambda screen, anchor: screen.get(anchor)
        game.replay.wait.side_effect = lambda read, **options: read(frame)

        with self.assertRaisesRegex(ReplayError, "官服已进入账号登录窗口"):
            self.ld._wait_game_entry(game, None, settled_stage=519)

        game.replay.tap.assert_not_called()

    def test_unknown_battle_and_missing_saved_account_do_not_send_inputs(self):
        for frame in ({"battle_plus": (90, 65)}, {"official_start_game": (1580, 650)}):
            game = Mock()
            game.hit.side_effect = lambda screen, anchor: screen.get(anchor)
            def wait(read, **options):
                if actual := read(frame):
                    return actual
                raise ScreenTimeout(options["description"])

            game.replay.wait.side_effect = wait
            with self.assertRaises(ReplayError):
                self.ld._wait_game_entry(game, None)
            game.replay.tap.assert_not_called()
            game.recover.assert_not_called()
