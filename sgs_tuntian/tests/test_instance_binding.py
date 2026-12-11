"""离线验证多开选择、客户端切换、故障恢复和紧停快捷键的隔离。"""

import os
import time
import unittest
from contextlib import nullcontext
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

from capture import (CaptureError, Emulator, FarmTarget, OPPO_PACKAGE, TargetMismatch,
                     _Instance, _active_instance, foreground_package, verify_local_device_binding)
from farm_app import make_target, run_job
from farm_watchdog import RecoveryWatchdog, _BootTarget
from shortcuts import DesktopShortcuts, VK_F8, VK_F9


OFFICIAL = "com.bf.sgs.hdexp"
ROWS = "0,官方,1,2,1,31,32\n1,屯田,3,4,1,41,42"
INDEX_ONE = _Instance(1, 3, 4, 41, 42)


def resumed(package):
    return f"mResumedActivity: ActivityRecord{{99 u0 {package}/.MainActivity t21}}"


class InstanceBindingTests(unittest.TestCase):
    def test_default_refuses_multiple_running_devices(self):
        with patch("capture._run", return_value=ROWS):
            with self.assertRaises(CaptureError):
                _active_instance(Path("ldconsole"))
            self.assertEqual(_active_instance(Path("ldconsole"), 1), INDEX_ONE)
            with self.assertRaises(CaptureError):
                _active_instance(Path("ldconsole"), 2)

    def test_validated_targets_and_first_binding(self):
        self.assertIsNone(make_target("", "当前客户端"))
        self.assertEqual(make_target("1", "OPPO"), FarmTarget(1, OPPO_PACKAGE))
        for index, package in (("-1", ""), (0, "com.android.settings")):
            with self.assertRaises(ValueError):
                make_target(index, package)
        target = make_target("", OPPO_PACKAGE)
        target.bind(1, OPPO_PACKAGE)
        for index, package in ((0, OPPO_PACKAGE), (1, OFFICIAL)):
            with self.assertRaises(TargetMismatch):
                target.bind(index, package)

    def test_direct_adb_matches_indexed_console(self):
        token = "01234567-89ab-cdef-0123-456789abcdef"
        with patch.dict(os.environ, {}, clear=True), patch("capture._run", return_value=token) as run:
            verify_local_device_binding("console", "adb", INDEX_ONE)
            self.assertEqual(run.call_args_list[0].args[1:4], ("adb", "--index", "1"))
            self.assertEqual(run.call_args_list[1].args[1:3], ("-s", "emulator-5556"))
        other = "44444444-aaaa-bbbb-cccc-0123456789ab"
        with patch.dict(os.environ, {}, clear=True), patch("capture._run", side_effect=(token, other)):
            with self.assertRaises(TargetMismatch):
                verify_local_device_binding("console", "adb", INDEX_ONE)
        with patch.dict(os.environ, {"ADB_SERVER_SOCKET":"tcp:other:5037"}), patch("capture._run") as run:
            with self.assertRaises(TargetMismatch):
                verify_local_device_binding("console", "adb", INDEX_ONE)
            run.assert_not_called()

    def test_android_restricting_boot_id_uses_and_cleans_index_scoped_marker(self):
        def route(exe, *args):
            cmd = args[-1]
            if "boot_id" in cmd:
                raise CaptureError("Permission denied")
            if cmd.startswith("ls "):
                self.assertEqual(args[:3], ("-s", "emulator-5556", "shell"))
                return cmd.removeprefix("ls ")
            self.assertEqual(args[:3], ("adb", "--index", "1"))
            return ""
        with patch.dict(os.environ, {}, clear=True), patch("capture._run", side_effect=route) as run:
            verify_local_device_binding("console", "adb", INDEX_ONE)
            self.assertIn("rm -f /data/local/tmp/tuntian-", run.call_args.args[-1])

    def test_explicit_mode_remains_background_and_refuses_wrong_app_before_touch(self):
        win = Mock()
        win.process_path.return_value = Path("dnplayer.exe")
        win.window_pid.side_effect = (41, 42)
        win.get_ancestor.return_value = 3
        with (patch("capture._Win32", return_value=win), patch("capture._executables", return_value=("console","adb")),
              patch("capture._active_instance", return_value=INDEX_ONE), patch("capture.verify_local_device_binding"),
              patch("capture._run", return_value="emulator-5556 device"), patch.object(Emulator, "_android",
              side_effect=("Physical size: 1920x1080", resumed(OFFICIAL))), patch("capture.ScrcpyTouch") as touch):
            with self.assertRaises(TargetMismatch):
                Emulator(target=FarmTarget(1, OPPO_PACKAGE))
            touch.assert_not_called()
            win.show_window_async.assert_not_called()

    def test_channel_switch_before_new_gesture_prevents_input(self):
        device = Emulator.__new__(Emulator)
        device._instance = INDEX_ONE
        device._target = FarmTarget(1, OPPO_PACKAGE, True)
        device._package = OPPO_PACKAGE
        device._android = Mock(return_value=resumed(OFFICIAL))
        device._focus_state = time.monotonic(), ""
        device._closed = device._read_only = False
        device._target_error = None
        device._background_run = True
        device._android_size = (960,540)
        device._check_window_handles = Mock()
        device._touch = Mock()
        with self.assertRaises(TargetMismatch):
            device.tap(62, 302)
        device._touch.down.assert_not_called()
        with self.assertRaises(TargetMismatch):
            foreground_package(resumed(OPPO_PACKAGE) + "\n" + resumed(OFFICIAL))

    def test_watchdog_only_relaunches_on_bound_launcher(self):
        watchdog = RecoveryWatchdog(binding=FarmTarget(1, OPPO_PACKAGE))
        watchdog.console, watchdog.adb = "console", "adb"
        rows = {0: (True,31,32), 1: (True,41,42)}
        with patch.object(watchdog, "_rows", return_value=rows):
            with self.assertRaises(CaptureError):
                watchdog._find_target()
            emulator = Mock(_console="console", _adb="adb", _instance=INDEX_ONE, _package=OPPO_PACKAGE)
            watchdog.bind(emulator)
            self.assertEqual(watchdog._find_target(), rows[1])
        stop = Mock()
        stop.is_set.return_value = stop.wait.return_value = False
        with (patch.object(watchdog, "_shell", return_value=resumed(OFFICIAL)) as shell,
              patch("farm_watchdog.verify_local_device_binding"), self.assertRaises(TargetMismatch)):
            watchdog._relay_game(stop, Mock())
        self.assertEqual(shell.call_count, 1)
        with (patch.object(watchdog, "_shell", side_effect=(resumed("com.android.launcher3"), "")) as shell,
              patch("farm_watchdog.verify_local_device_binding")):
            self.assertTrue(watchdog._relay_game(stop, Mock()))
            self.assertEqual(shell.call_args.args[:3], ("monkey", "-p", OPPO_PACKAGE))
            self.assertEqual(watchdog.target, _BootTarget(1, OPPO_PACKAGE))

    def test_continuous_job_stops_without_retry_on_mismatch(self):
        with (patch("farm_app.active_game_control", return_value=nullcontext()),
              patch("farm_app._run_connected", side_effect=TargetMismatch("客户端已切换")) as connect):
            with self.assertRaises(TargetMismatch):
                run_job(Event(), Mock(), cycles=None, observe_only=False, task="farm_all",
                        auto_entry=True, target=FarmTarget(1, OPPO_PACKAGE))
        connect.assert_called_once()

    def test_reconnect_preserves_original_target_without_watchdog(self):
        stop = Mock()
        stop.is_set.return_value = stop.wait.return_value = False
        target = FarmTarget(1)

        def connect(stop, log, **options):
            binding = options["target"]
            if not binding.bound:
                binding.bind(1, OPPO_PACKAGE)
                raise CaptureError("短暂断线")
            binding.bind(1, OFFICIAL)

        with (patch("farm_app.active_game_control", return_value=nullcontext()),
              patch("farm_app._run_connected", side_effect=connect) as session):
            with self.assertRaises(TargetMismatch):
                run_job(stop, Mock(), cycles=None, observe_only=False, task="farm_all", target=target)
        self.assertEqual(session.call_count, 2)
        self.assertEqual(target.package, OPPO_PACKAGE)

    def test_gui_target_settings_and_local_start_without_global_hooks(self):
        import tkinter as tk
        from farm_app import FarmApp

        root = tk.Tk()
        root.withdraw()
        try:
            with patch.object(DesktopShortcuts, "install", return_value=True):
                app = FarmApp(root, Mock(), None, ld_index=1, game_package=OPPO_PACKAGE)
            self.assertIn("索引 1", app.target_label.get())
            self.assertIn("OPPO", app.target_label.get())
            self.assertTrue(app.background_run.get())
            self.assertEqual(str(app.background_control["state"]), "disabled")
            self.assertFalse(app.allow_hotkey(VK_F8))
            with patch.object(app, "start_job") as start:
                app.start_button.invoke()
            start.assert_called_once()
        finally:
            root.destroy()

    def test_shortcuts_leave_other_apps_f8_and_f9_available(self):
        emit = Mock()
        keys = DesktopShortcuts(emit, allowed=lambda key: key == VK_F9, consume=lambda _: False)
        self.assertFalse(keys.edge(VK_F8, True))
        self.assertFalse(keys.edge(VK_F8, False))
        self.assertFalse(keys.edge(VK_F9, True))
        self.assertFalse(keys.edge(VK_F9, True))
        self.assertFalse(keys.edge(VK_F9, False))
        emit.assert_called_once_with("hotkey", VK_F9)


if __name__ == "__main__":
    unittest.main()
