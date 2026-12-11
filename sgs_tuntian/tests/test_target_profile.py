"""以已有成熟号实拍核对四田、果园、不同人物资料及分实例账本。"""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from threading import Event
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from capture import OPPO_PACKAGE, FarmTarget, TargetMismatch
from farm_field_layout import FieldAtlas, four_field_regions
from farm_orchard_grid import FIELD_WORLD_CENTER
from farm_target_profile import FarmAccountProfile, use_profile, verify_mature_map, verify_orchard


ROOT = Path(__file__).resolve().parents[1]
FRAMES = ROOT / "assets" / "field_layout"


def frame(name):
    return cv2.imdecode(np.fromfile(FRAMES / name, np.uint8), cv2.IMREAD_COLOR)


class TargetProfileTests(unittest.TestCase):
    def test_registered_geometry_accepts_another_portrait_and_appearance_changes(self):
        samples = dict(zip((region.world for region in four_field_regions()), (
            "four_west_north_clear.png", "four_east_north_rice.png",
            "four_west_south_clear.png", "four_gold_ripe_center.png",
        )))
        samples[FIELD_WORLD_CENTER] = "four_orchard_whole.png"
        target = FarmTarget(1, OPPO_PACKAGE)
        device = SimpleNamespace(_target=target, scene="four_west_north_clear.png")
        other_account = False

        def shot():
            current = frame(device.scene)
            if not other_account:
                # 地景使用实拍，仅替换头像模拟同布局的另一玩家。
                current[24:73, 29:79] = 255 - current[24:73, 29:79]
            return current

        def goto(atlas, point, view, **kwargs):
            device.scene = samples[tuple(point)]
            return atlas.session.inspect()

        device.frame = shot
        previous = cv2.getNumThreads()
        cv2.setNumThreads(1)
        try:
            with patch.object(FieldAtlas, "goto", goto):
                profile = verify_mature_map(device, Event(), Mock(), target)
                self.assertTrue(profile.registered)
                self.assertEqual(profile.fields, {region.key for region in four_field_regions()})
                folder = profile.folder
                other_account = True
                self.assertIs(verify_mature_map(device, Event(), Mock(), target), profile)
                self.assertEqual(profile.folder, folder)
        finally:
            cv2.setNumThreads(previous)

    def test_projected_positions_alone_do_not_verify_orchard(self):
        atlas = Mock()
        atlas.goto.return_value = SimpleNamespace(screen="map")
        with patch("farm_orchard_grid.pose", return_value=None), self.assertRaises(TargetMismatch):
            verify_orchard(SimpleNamespace(last_frame=None), atlas, atlas.goto.return_value)

    def test_storage_scope_preserves_single_instance_and_separates_runs(self):
        from farm_beginner_progress import default_database as progress
        from farm_capacity import default_database as capacity
        from farm_crop_rotation import _ledger_path
        from farm_daily_chests import _database as chests
        from farm_telemetry import default_database as economy

        paths = []
        with patch.dict(os.environ, {"LOCALAPPDATA": str(ROOT / "test_temp")}, clear=True):
            default = economy()
            for index in (1, 2, 1, 1):
                profile = FarmAccountProfile()
                profile.bind_run(FarmTarget(index, OPPO_PACKAGE))
                with use_profile(profile):
                    scoped = (chests(), capacity(), progress(), economy(), _ledger_path())
                self.assertEqual({p.parent for p in scoped}, {profile.folder})
                paths.append(profile.folder)
            self.assertEqual(default, economy())
        self.assertEqual(len(set(paths)), 4)

    def test_real_waterfront_and_missing_or_changed_nickname_reuse_only_this_run(self):
        path = ROOT / "test_temp" / "oppo0_live_v241_20261201_215203" / "entry_map.png"
        if not path.is_file():
            self.skipTest("缺少本机 OPPO 河岸入口历史截图")
        water = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        profile = FarmAccountProfile()
        target = FarmTarget(0, OPPO_PACKAGE)
        from farm_vision import FarmVision
        self.assertEqual(FarmVision().inspect(water).screen, "map")
        profile.bind_run(target)
        original = profile.folder
        self.assertIn("runs", original.parts)
        self.assertNotIn("profiles", original.parts)
        profile.bind_run(target)
        self.assertEqual(original, profile.folder)
        on_relaunch = FarmAccountProfile()
        on_relaunch.bind_run(target)
        self.assertNotEqual(original, on_relaunch.folder)

    def test_registered_station_and_chests_use_run_when_no_portrait_is_visible(self):
        from farm_daily_chests import bind_chests
        from farm_station import station_account

        scratch = ROOT / "test_temp"
        scratch.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=scratch) as temporary, patch.dict(
            os.environ, {"LOCALAPPDATA": temporary}, clear=True
        ), patch("farm_daily_chests.map_account", side_effect=AssertionError("不应读取外观")):
            profile = FarmAccountProfile()
            profile.bind_run(FarmTarget(0, OPPO_PACKAGE))
            profile.registered = True
            device = SimpleNamespace(account_profile=profile)
            session = SimpleNamespace(emulator=device, last_frame=None, log=Mock())
            with use_profile(profile):
                self.assertEqual(station_account(session), profile.account)
                opened = bind_chests(session, "station", map_visible=True)
                self.assertEqual(opened.account, profile.account)
                self.assertEqual(opened.path.parent, profile.folder)
                opened.confirm_row(0)
                reconnect = SimpleNamespace(emulator=device, last_frame=None, log=Mock())
                restored = bind_chests(reconnect, "station", map_visible=True)
                self.assertTrue(restored.claimed_row(0))


if __name__ == "__main__":
    unittest.main()
