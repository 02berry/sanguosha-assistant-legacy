"""回放钓场菜单、主页和鱼饵对话框，验证选场导航。"""

from pathlib import Path
from unittest import TestCase, mock, skipUnless

import cv2

from grounds import GroundCard, GroundNavigator, GroundObservation, GroundVision


FIXTURES = Path(__file__).resolve().parents[1] / "test_temp"
LIVE_HOMES = {
    "shanjian": "山间小湖", "fuchun": "富春江畔", "yunmeng": "云梦泽", "juye": "巨野泽",
    "dalu": "大陆泽", "leixia": "雷夏泽", "tuntian": "屯田钓台",
}


def scene(name):
    frame = cv2.imread(str(FIXTURES / name))
    return cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)


class GroundNavigationReplayTest(TestCase):
    @skipUnless(all((FIXTURES / f"ground_v6_verified_{name}.png").is_file() for name in LIVE_HOMES),
                "本机已解锁钓场主页回放")
    def test_verified_ground_home_labels(self):
        vision = GroundVision()
        for name, title in LIVE_HOMES.items():
            with self.subTest(ground=title):
                actual = vision.observe(scene(f"ground_v6_verified_{name}.png"))
                self.assertEqual((actual.kind, actual.current), ("home", title))

    @skipUnless((FIXTURES / "v2_live" / "000.703.jpg").is_file(), "本机OPPO孟渚泽主页回放")
    def test_mengzhu_label_on_oppo_home(self):
        frame = scene("v2_live/000.703.jpg")
        self.assertEqual(GroundVision().observe(frame).current, "孟渚泽")
        self.assertEqual(GroundNavigator("孟渚泽").step(frame, 100.).kind, "done")

    @skipUnless((FIXTURES / "ground_list_leixia_first.png").is_file(), "本机钓场回放")
    def test_locked_ground_yields_no_touch(self):
        frame = scene("ground_list_leixia_first.png")
        info = GroundVision().observe(frame)
        self.assertEqual(info.current, "雷夏泽")
        self.assertEqual([(card.name, card.state) for card in info.cards], [
            ("大陆泽", "available"), ("雷夏泽", "current"), ("孟渚泽", "locked"),
        ])
        action = GroundNavigator("孟渚泽").step(frame, 100.)
        self.assertEqual(action.kind, "error")
        self.assertIsNone(action.point)
        self.assertIn("尚未解锁", action.message)

    @skipUnless(all((FIXTURES / name).is_file() for name in (
        "ground_home_dalu.png", "ground_list_dalu_first.png",
        "ground_list_tuntian.png", "ground_home_tuntian.png",
    )), "本机钓场回放")
    def test_switch_categories_then_verify_actual_target(self):
        navigator = GroundNavigator("屯田钓台")
        steps = [("ground_home_dalu.png", (889, 306)),
                 ("ground_list_dalu_first.png", (371, 68)),
                 ("ground_list_tuntian.png", (223, 263))]
        for i, (filename, point) in enumerate(steps):
            action = navigator.step(scene(filename), 100. + 2 * i)
            self.assertEqual((action.kind, action.point), ("tap", point))
        action = navigator.step(scene("ground_home_tuntian.png"), 106.)
        self.assertEqual(action.kind, "done")

    @skipUnless((FIXTURES / "ground_list_after_live_error.png").is_file(), "本机钓场回放")
    def test_first_page_names_and_unverified_target_require_navigation(self):
        frame = scene("ground_list_after_live_error.png")
        info = GroundVision().observe(frame)
        self.assertEqual([card.name for card in info.cards], ["山间小湖", "富春江畔", "云梦泽"])
        action = GroundNavigator("雷夏泽").step(frame, 100.)
        self.assertEqual((action.kind, action.point, action.end), ("swipe", (750, 270), (215, 270)))

    @skipUnless(all((FIXTURES / name).is_file() for name in (
        "bait_selected_only_android_20261129.png", "ground_cast_tuntian.png",
    )), "本机鱼饵和抛竿回放")
    def test_close_bait_menu_then_return_from_cast(self):
        navigator = GroundNavigator("大陆泽")
        action = navigator.step(scene("bait_selected_only_android_20261129.png"), 100.)
        self.assertEqual((action.kind, action.point), ("tap", (697, 270)))
        action = navigator.step(scene("ground_cast_tuntian.png"), 102.)
        self.assertEqual((action.kind, action.point), ("tap", (873, 52)))

    @skipUnless(all((FIXTURES / name).is_file() for name in (
        "ground_list_after_live_error.png", "ground_list_after_native_swipe.png",
        "ground_list_leixia_first.png",
    )), "本机两次翻页回放")
    def test_swipe_two_pages_then_stop_at_locked_ground(self):
        navigator = GroundNavigator("孟渚泽")
        for i, filename in enumerate(("ground_list_after_live_error.png", "ground_list_after_native_swipe.png")):
            action = navigator.step(scene(filename), 100. + 2 * i)
            self.assertEqual((action.kind, action.point, action.end), ("swipe", (750, 270), (215, 270)))
        action = navigator.step(scene("ground_list_leixia_first.png"), 104.)
        self.assertEqual(action.kind, "error")
        self.assertIsNone(action.point)

    @skipUnless((FIXTURES / "ground_list_mid_motion.png").is_file(), "本机滚动中间位置回放")
    def test_select_card_at_nonstandard_scroll_offset(self):
        frame = scene("ground_list_mid_motion.png")
        action = GroundNavigator("大陆泽").step(frame, 100.)
        self.assertEqual((action.kind, action.point), ("tap", (566, 263)))
        clipped = GroundNavigator("雷夏泽").step(frame, 100.)
        self.assertEqual((clipped.kind, clipped.point, clipped.end), ("swipe", (750, 270), (215, 270)))

    def test_home_without_label_requires_current_card_verification(self):
        navigator = GroundNavigator("巨野泽")
        unknown_home = GroundObservation("home")
        available = GroundCard("巨野泽", "available", (225, 263))
        current = GroundCard("巨野泽", "current", (225, 263))
        navigator.vision.observe = mock.Mock(side_effect=(
            unknown_home, GroundObservation("map", "sihai", cards=(available,)),
            unknown_home, GroundObservation("map", "sihai", "巨野泽", (current,)), unknown_home,
        ))
        actions = [navigator.step(None, 100. + 2 * i) for i in range(5)]
        self.assertEqual([(action.kind, action.point) for action in actions], [
            ("tap", (889, 306)), ("tap", (225, 263)), ("tap", (889, 306)),
            ("tap", (873, 52)), ("done", None),
        ])
