"""验证按前台选择三国杀客户端，以及按画面接入新渠道。"""

from unittest import TestCase, mock
from pathlib import Path

from capture import CaptureError, Emulator, _active_mumu_instances, _channel_description, _Instance


OPPO = "com.sgshd.nearme.gamecenter"
JIUYOU = "com.bf.sgs.hdexp.uc"
XIAOMI = "com.bf.sgs.mi"
NEW_CHANNEL = "com.example.mobilefish.distributor"


class ChannelDetectionTest(TestCase):
    def setUp(self):
        self.emulator = Emulator.__new__(Emulator)
        self.emulator._package = None
        self.emulator._android = mock.Mock()

    def show(self, package):
        self.emulator._android.return_value = (
            f"mResumedActivity: ActivityRecord{{abc u0 {package}/org.cocos2dx.lua.AppActivity t88}}"
        )

    def test_known_channels_can_resume_without_a_starting_scene(self):
        for package in (OPPO, JIUYOU, XIAOMI, "com.sgshd", "com.bf.sgs.hdexp"):
            with self.subTest(package=package):
                self.show(package)
                with mock.patch.object(self.emulator, "_confirm_fishing_scene") as confirm:
                    self.emulator._attach_foreground()
                confirm.assert_not_called()
                self.assertEqual(self.emulator._package, package)

    def test_new_channel_requires_two_distinct_matching_frames(self):
        self.show(NEW_CHANNEL)
        first, second = object(), object()
        self.emulator._capture_frame = mock.Mock(side_effect=(first, first, second))
        self.emulator._fishing_scene = mock.Mock(return_value="cast")
        with mock.patch("capture.time.sleep"):
            self.emulator._attach_foreground()
        self.assertEqual(self.emulator._package, NEW_CHANNEL)
        self.assertEqual(self.emulator._capture_frame.call_count, 3)
        self.assertEqual(self.emulator._fishing_scene.call_count, 2)

    def test_unrecognized_foreground_does_not_bind(self):
        self.show("com.android.launcher3")
        self.emulator._capture_frame = mock.Mock(side_effect=(object(), object()))
        self.emulator._fishing_scene = mock.Mock(return_value=None)
        with mock.patch("capture.time.sleep"), mock.patch("capture.time.monotonic", side_effect=(0, .2, .5, 2.)):
            with self.assertRaisesRegex(CaptureError, r"com\.android\.launcher3"):
                self.emulator._attach_foreground()
        self.assertIsNone(self.emulator._package)

    def test_other_channel_markers_never_bypass_scene_verification(self):
        for suffix in ("vivo", "yyb", "tencent", "new"):
            package = f"com.bf.sgs.hdexp.{suffix}"
            with self.subTest(package=package), mock.patch.object(self.emulator, "_confirm_fishing_scene") as confirm:
                self.show(package)
                self.emulator._attach_foreground()
                confirm.assert_called_once_with(package)
                self.assertEqual(self.emulator._package, package)
                self.assertIn(package, _channel_description(package))
        self.assertIn("小米渠道", _channel_description(XIAOMI))

    def test_switch_requires_restart_or_return_to_original_client(self):
        self.show(OPPO)
        self.emulator._attach_foreground()
        for switched_to in (JIUYOU, NEW_CHANNEL, "com.android.launcher3"):
            with self.subTest(switched_to=switched_to):
                self.show(switched_to)
                with self.assertRaisesRegex(CaptureError, "前台已切换"):
                    self.emulator._read_foreground()
                self.assertEqual(self.emulator._package, OPPO)
        self.show(OPPO)
        self.emulator._read_foreground()

    def test_mumu_launcher_has_specific_error_and_settings_path(self):
        self.emulator._package = OPPO
        self.emulator._instance = _Instance(1, 21, 22, 23, 23, "127.0.0.1:16416")
        self.show("app.lawnchair")
        with self.assertRaisesRegex(CaptureError, r"\[SGS-202\]"):
            self.emulator._read_foreground()
        self.assertEqual(self.emulator._package, OPPO)


class EmulatorSelectionTest(TestCase):
    def test_embedded_ldplayer_uses_parent_address_for_capture_and_touch(self):
        adb = Path("ld/adb.exe")
        window = _Instance(0, 11, 12, 13, 14)
        binding = {"index": 0, "serial": "127.0.0.2:5555", "package": OPPO}
        devices = "127.0.0.2:5555\tdevice\nemulator-5554\tdevice\n"
        foreground = f"mResumedActivity: ActivityRecord{{abc u0 {OPPO}/.AppActivity t88}}"
        with (mock.patch("capture._Win32"), mock.patch("capture._Surface"),
              mock.patch("capture._connections", return_value=[(window, adb)]) as connections,
              mock.patch("capture._WindowGraphicsCapture"),
              mock.patch("capture._run", side_effect=(devices, "Physical size: 1920x1080", foreground, foreground)) as run,
              mock.patch.object(Emulator, "_check_window"),
              mock.patch.object(Emulator, "_confirm_fishing_scene") as confirm,
              mock.patch("capture.ScrcpyTouch") as touch, mock.patch("capture.Thread")):
            emulator = Emulator(adb, backend="ldplayer", binding=binding)
        connections.assert_called_once_with(emulator._win, adb, "ldplayer", index=0)
        confirm.assert_called_once_with(OPPO)
        touch.assert_called_once_with(adb, binding["serial"], (1920, 1080), run)
        self.assertEqual(emulator._instance.root, window.root)
        self.assertFalse(emulator.prefer_native_cast)
        shell_calls = [args.args for args in run.call_args_list if args.args[1] == "-s"]
        self.assertEqual(len(shell_calls), 3)
        self.assertTrue(all(args[2] == binding["serial"] for args in shell_calls))

    def test_mumu_reads_running_window_and_instance_port(self):
        manager = Path("MuMuManager.exe")
        with mock.patch("capture._run", return_value='''{
            "0": {"index":"0", "is_android_started":false},
            "2": {"index":"2", "is_android_started":true, "pid":101,
                "main_wnd":"00051234", "render_wnd":"00055678", "adb_port":16416}
        }''') as run:
            instance, = _active_mumu_instances(manager)
        run.assert_called_once_with(manager, "info", "-v", "all")
        self.assertEqual((instance.root, instance.render, instance.serial), (0x51234, 0x55678, "127.0.0.1:16416"))

    def test_auto_selects_the_only_fishing_instance_and_closes_probes(self):
        emulator = Emulator.__new__(Emulator)
        emulator._open_capture = mock.Mock()
        emulator._close_capture = mock.Mock()
        emulator._foreground_package = mock.Mock(side_effect=("com.android.launcher3", OPPO))
        emulator._confirm_fishing_scene = mock.Mock(side_effect=(CaptureError("not fishing"), None))
        connections = [(_Instance(0, 11, 12, 13, 14), Path("ld/adb.exe")),
                       (_Instance(0, 21, 22, 23, 23, "127.0.0.1:16384"), Path("mumu/adb.exe"))]
        self.assertEqual(emulator._pick_fishing_instance(connections), connections[1])
        self.assertEqual(emulator._open_capture.call_args_list, [mock.call(*value) for value in connections])
        self.assertEqual(emulator._close_capture.call_count, 2)
        emulator._foreground_package.side_effect = (OPPO, OPPO)
        emulator._confirm_fishing_scene.side_effect = None
        with self.assertRaisesRegex(CaptureError, "多个模拟器实例"):
            emulator._pick_fishing_instance(connections)
