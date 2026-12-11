"""核对 ADB 断线恢复、输入边界及宿主内存保护。"""

import ctypes
import struct
import subprocess
import unittest
from io import BytesIO
from unittest.mock import patch

from PIL import Image

from qibusha.adb import (
    MIN_COMMIT_HEADROOM,
    Device,
    DeviceError,
    DeviceTransportError,
    HostMemoryPressure,
    RawScreenStreamError,
    _PerformanceInformation,
    available_commit_bytes,
    connect_local_ldplayer,
)


RESET = subprocess.CompletedProcess([], 1, b"", b"adb: protocol fault: connection reset")


class DeviceTransportTests(unittest.TestCase):
    def setUp(self):
        self.available_commit = self.enterContext(
            patch("qibusha.adb.available_commit_bytes", return_value=MIN_COMMIT_HEADROOM)
        )
        self.device = Device.__new__(Device)
        self.device.adb = "adb.exe"
        self.device.serial = "emulator-5554"
        self.device.read_only = False
        self.device._size = None
        self.device._raw_capture = False
        self.device._stream_enabled = False
        self.device._screen_stream = None
        self.device._stream_cleanup = None
        self.device._focus_dump_section = "windows"
        self.device._transport_id = None
        self.device._boot_id = None
        self.device._battle_memory_notify = None
        self.device.pending_memory_pressure = None

    def test_capture_recovers_on_same_device_after_reset(self):
        data = BytesIO()
        Image.new("RGB", (960, 540)).save(data, format="PNG")
        recovered = subprocess.CompletedProcess([], 0, data.getvalue(), b"")
        with patch("qibusha.adb.subprocess.run", side_effect=[RESET, recovered]) as command, \
                patch("qibusha.adb.time.sleep"):
            self.assertEqual(self.device.capture().size, (960, 540))
        for call in command.call_args_list:
            self.assertEqual(call.args[0], ["adb.exe", "-s", "emulator-5554", "exec-out", "screencap", "-p"])

    def test_ldplayer_raw_rgba_frame_keeps_rgb_channels(self):
        self.device._raw_capture = True
        pixel = b"\x12\x34\x56\xff"
        raw = struct.pack("<IIII", 960, 540, 1, 0) + pixel * (960 * 540)
        with patch.object(self.device, "_read", return_value=raw) as read:
            frame = self.device.capture()
        self.assertEqual(frame.image.getpixel((0, 0)), (18, 52, 86))
        read.assert_called_once_with("-s", "emulator-5554", "exec-out", "screencap")

    def test_unknown_raw_frame_switches_to_png(self):
        self.device._raw_capture = True
        png = BytesIO()
        Image.new("RGB", (960, 540)).save(png, format="PNG")
        with patch.object(self.device, "_read", side_effect=[b"unrecognized", png.getvalue()]) as read:
            self.assertEqual(self.device.capture().size, (960, 540))
        self.assertFalse(self.device._raw_capture)
        self.assertEqual(read.call_args.args[-1], "-p")

    def test_persistent_capture_reads_one_frame_at_a_time_and_releases_the_process(self):
        self.device._stream_enabled = True
        pixel = b"\x64\x22\x18\xff"
        raw = struct.pack("<IIII", 960, 540, 1, 0) + pixel * (960 * 540)
        with patch("qibusha.adb.RawScreenStream") as stream, patch.object(self.device, "_read") as read:
            stream.return_value.capture.return_value = raw
            for _ in range(2):
                self.assertEqual(self.device.capture().image.getpixel((0, 0)), (100, 34, 24))
            self.device.close()
            self.device.close()
        stream.assert_called_once_with("adb.exe", "emulator-5554", transport_id=None)
        self.assertEqual(stream.return_value.capture.call_count, 2)
        stream.return_value.close.assert_called_once()
        read.assert_not_called()

    def test_persistent_capture_failure_switches_to_independent_raw_requests(self):
        self.device._stream_enabled = self.device._raw_capture = True
        pixel = b"\x12\x34\x56\xff"
        raw = struct.pack("<III", 960, 540, 1) + pixel * (960 * 540)
        with patch("qibusha.adb.RawScreenStream") as stream, patch.object(self.device, "_read", return_value=raw) as read:
            stream.return_value.capture.side_effect = RawScreenStreamError("帧损坏")
            for _ in range(2):
                self.assertEqual(self.device.capture().image.getpixel((0, 0)), (18, 52, 86))
        self.assertFalse(self.device._stream_enabled)
        stream.assert_called_once()
        stream.return_value.close.assert_called_once()
        self.assertEqual(read.call_count, 2)

    def test_low_commit_closes_active_stream_before_requesting_another_frame(self):
        self.device._stream_enabled = True
        pixel = b"\x00\x00\x00\xff"
        raw = struct.pack("<III", 960, 540, 1) + pixel * (960 * 540)
        with patch("qibusha.adb.RawScreenStream") as stream, patch.object(self.device, "_read") as read:
            stream.return_value.capture.return_value = raw
            self.device.capture()
            self.available_commit.return_value = MIN_COMMIT_HEADROOM - 1
            with self.assertRaises(HostMemoryPressure):
                self.device.capture()
        stream.return_value.capture.assert_called_once()
        stream.return_value.close.assert_called_once()
        read.assert_not_called()

    def test_input_with_unconfirmed_delivery_is_not_resent(self):
        with patch.object(self.device, "check_foreground"), \
                patch("qibusha.adb.subprocess.run", return_value=RESET) as command:
            with self.assertRaises(DeviceTransportError):
                self.device.tap((332, 388))
        self.assertEqual(command.call_count, 1)

    def test_multiple_devices_require_a_choice_and_offline_choice_does_not_fall_back(self):
        devices = b"List of devices attached\nemulator-5554\tdevice\nemulator-5556\tdevice\nemulator-5558\toffline\n"
        with patch.object(self.device, "_read", return_value=devices):
            self.assertEqual(self.device._select("emulator-5556"), "emulator-5556")
            with self.assertRaises(DeviceError):
                self.device._select(None)
            with self.assertRaisesRegex(DeviceError, "emulator-5558"):
                self.device._select("emulator-5558")

    def test_other_android_app_blocks_input_on_the_selected_device(self):
        self.device.serial = "emulator-5556"
        self.device.package = "com.bf.sgs.hdexp"
        focus = b"mCurrentFocus=Window{12 u0 com.bf.sgs.hdexp.uc/MainActivity}"
        with patch.object(self.device, "_read", return_value=focus) as read, \
                patch.object(self.device, "_device_command") as send:
            with self.assertRaisesRegex(DeviceError, "com.bf.sgs.hdexp.uc.+emulator-5556"):
                self.device.tap((500, 500))
        read.assert_called_once_with("-s", "emulator-5556", "shell", "dumpsys", "window", "windows")
        send.assert_not_called()

    def test_new_android_uses_display_focus_and_rechecks_before_each_input(self):
        self.device.package = "com.bf.sgs.hdexp"
        focus = b"\n  mCurrentFocus=Window{12 u0 com.bf.sgs.hdexp/MainActivity}\n"
        another_focus = b"\n  mCurrentFocus=Window{13 u0 com.sgshd.nearme.gamecenter/MainActivity}\n"
        with patch.object(self.device, "_read", side_effect=[b"WINDOW MANAGER WINDOWS", focus, another_focus]) as read, \
                patch.object(self.device, "_device_command") as send:
            self.device.tap((500, 500))
            with self.assertRaisesRegex(DeviceError, "com.sgshd.nearme.gamecenter"):
                self.device.tap((500, 500))
        self.assertEqual([call.args[-1] for call in read.call_args_list], ["windows", "displays", "displays"])
        send.assert_called_once_with("shell", "input", "tap", "500", "500")

    def test_local_endpoint_requires_ldplayer_process_and_returns_its_transport(self):
        listing = b"emulator-5554 device transport_id:60\n127.0.0.2:5555 device transport_id:61\n"
        verified = subprocess.CompletedProcess([], 0, rb"C:\Program Files\ldplayer9box\VBoxNetNAT.exe", b"")
        wrong = subprocess.CompletedProcess([], 0, rb"D:\MuMu\MuMuNxDevice.exe", b"")
        with patch("qibusha.adb._run_adb", side_effect=[b"", listing, b"", listing]), \
                patch("qibusha.adb.subprocess.run", side_effect=[verified, wrong]):
            self.assertEqual(connect_local_ldplayer("adb.exe"), "61")
            with self.assertRaisesRegex(DeviceError, "端口归属"):
                connect_local_ldplayer("adb.exe")

    def test_tap_to_a_stale_transport_does_not_fall_back_to_serial(self):
        self.device._transport_id = "61"
        missing = subprocess.CompletedProcess([], 1, b"", b"adb: no device with transport id '61'")
        with patch("qibusha.adb.subprocess.run", return_value=missing) as command, patch("qibusha.adb.time.sleep"):
            with self.assertRaises(DeviceTransportError):
                self.device.tap((500, 500))
        self.assertEqual(len(command.call_args_list), 3)
        for attempt in command.call_args_list:
            self.assertEqual(attempt.args[0], ["adb.exe", "-t", "61", "shell", "dumpsys", "window", "windows"])

    def test_bound_tap_verifies_android_boot_id_in_the_same_command(self):
        self.device._transport_id = "61"
        self.device._boot_id = "aabbccdd-0000-0000-0000-1234567890ab"
        changed = subprocess.CompletedProcess([], 1, b"", b"device boot id changed")
        with patch.object(self.device, "check_foreground"), patch("qibusha.adb.subprocess.run", return_value=changed) as command:
            with self.assertRaises(DeviceTransportError):
                self.device.tap((500, 500))
        args = command.call_args.args[0]
        self.assertEqual(args[:4], ["adb.exe", "-t", "61", "shell"])
        self.assertIn(f'"$(cat /proc/sys/kernel/random/boot_id)" = {self.device._boot_id}', args[4])
        self.assertIn("then input tap 500 500; else", args[4])

    def test_low_commit_blocks_connection_before_adb_starts(self):
        self.available_commit.return_value = MIN_COMMIT_HEADROOM - 1
        with patch("qibusha.adb.Path.is_file", return_value=True), \
                patch("qibusha.adb.subprocess.run") as command:
            with self.assertRaises(HostMemoryPressure) as pressure:
                Device(adb="adb.exe", serial="emulator-5554")
        self.assertEqual(pressure.exception.commit_available, MIN_COMMIT_HEADROOM - 1)
        command.assert_not_called()

    def test_commit_drop_stops_adb_read_retry(self):
        self.available_commit.side_effect = [MIN_COMMIT_HEADROOM, MIN_COMMIT_HEADROOM - 1]
        with patch("qibusha.adb.subprocess.run", return_value=RESET) as command, \
                patch("qibusha.adb.time.sleep"):
            with self.assertRaises(HostMemoryPressure):
                self.device.capture()
        self.assertEqual(command.call_count, 1)

    def test_low_memory_allows_current_battle_io_and_returns_one_restart_request(self):
        self.available_commit.return_value = MIN_COMMIT_HEADROOM - 1
        alerts = []
        self.device.watch_battle_memory(alerts.append)
        result = subprocess.CompletedProcess([], 0, b"ok", b"")
        with patch("qibusha.adb.subprocess.run", return_value=result) as command:
            self.assertEqual(self.device._command("capture"), b"ok")
            self.assertEqual(self.device._command("input"), b"ok")
            self.assertEqual(command.call_count, 2)
            pending = self.device.finish_battle_memory_watch()
            self.assertEqual(pending.commit_available, MIN_COMMIT_HEADROOM - 1)
            with self.assertRaises(HostMemoryPressure):
                self.device._command("next")
            self.assertEqual(command.call_count, 2)
        self.assertEqual(len(alerts), 1)
        self.assertIsNone(self.device.finish_battle_memory_watch())

    def test_missing_commit_sample_allows_adb(self):
        self.available_commit.return_value = None
        result = subprocess.CompletedProcess([], 0, b"ok", b"")
        with patch("qibusha.adb.subprocess.run", return_value=result) as command:
            self.assertEqual(self.device._read("devices"), b"ok")
        command.assert_called_once()

    def test_read_only_device_does_not_check_commit(self):
        self.device.read_only = True
        result = subprocess.CompletedProcess([], 0, b"ok", b"")
        with patch("qibusha.adb.subprocess.run", return_value=result) as command:
            self.assertEqual(self.device._read("devices"), b"ok")
        command.assert_called_once()
        self.available_commit.assert_not_called()


class HostMemoryQueryTests(unittest.TestCase):
    def test_commit_headroom_uses_page_size_and_system_commit(self):
        def query(pointer, size):
            self.assertEqual(size, ctypes.sizeof(_PerformanceInformation))
            info = ctypes.cast(pointer, ctypes.POINTER(_PerformanceInformation)).contents
            info.commit_limit = 800_000
            info.commit_total = 300_000
            info.page_size = 4096
            info.physical_available = 100_000
            return True

        with patch("qibusha.adb.ctypes.windll.psapi.GetPerformanceInfo", side_effect=query):
            self.assertEqual(available_commit_bytes(), 500_000 * 4096)

    def test_failed_windows_query_is_unknown(self):
        with patch("qibusha.adb.ctypes.windll.psapi.GetPerformanceInfo", return_value=False):
            self.assertIsNone(available_commit_bytes())


if __name__ == "__main__":
    unittest.main()
