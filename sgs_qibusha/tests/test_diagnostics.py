from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from qibusha.diagnostics import diagnose, format_diagnostic, record_diagnostic
from qibusha.emulators import Emulator


class DiagnosticTest(unittest.TestCase):
    def test_mumu_launcher_output_has_its_own_code_and_settings_path(self):
        item = diagnose("模拟器前台已切换为 app.lawnchair", mode="钓鱼", emulator="MuMu")
        self.assertEqual(item["code"], "SGS-202")
        self.assertIn("设备设置 → 其他 → 应用保活 → 关", format_diagnostic(item))
        self.assertEqual(diagnose("模拟器前台已切换为 app.lawnchair", mode="钓鱼", emulator="雷电")["code"],
                         "SGS-102")

    def test_preformatted_incident_keeps_one_code_and_detail(self):
        initial = diagnose("设备管理器不支持读取", mode="钓鱼", code="SGS-201")
        item = diagnose(format_diagnostic(initial), mode="钓鱼")
        self.assertEqual(item["code"], "SGS-201")
        self.assertEqual(item["detail"], "设备管理器不支持读取")

    def test_diagnostic_storage_redacts_account_data(self):
        item = diagnose("玩家 ID: 12345678，未匹配", mode="日常")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "diagnostics.jsonl"
            with patch("qibusha.diagnostics.diagnostic_log", return_value=path):
                self.assertTrue(record_diagnostic(item))
            output = path.read_text(encoding="utf-8")
        self.assertIn("SGS-108", output)
        self.assertNotIn("12345678", output)


class MuMuKeepaliveTest(unittest.TestCase):
    def test_modify_only_selected_instance_and_confirm(self):
        emulator = Emulator("MuMu", Path("MuMuManager.exe"), Path("adb.exe"), index=7)
        with patch("qibusha.emulators._manager", side_effect=[
            '{"app_keptlive":"true"}', "{}", '{"app_keptlive":"false"}'
        ]) as manager:
            self.assertTrue(emulator.ensure_fishing_keepalive_off())
        key = ("setting", "--vmindex", "7", "--key", "app_keptlive")
        self.assertEqual([call.args[1:] for call in manager.call_args_list], [key, (*key, "--value", "false"), key])

    def test_skip_write_when_already_off(self):
        emulator = Emulator("MuMu", Path("MuMuManager.exe"), Path("adb.exe"))
        with patch("qibusha.emulators._manager", return_value='{"app_keptlive":false}') as manager:
            self.assertFalse(emulator.ensure_fishing_keepalive_off())
        manager.assert_called_once()
