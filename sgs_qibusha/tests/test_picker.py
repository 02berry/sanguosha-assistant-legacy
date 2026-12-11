"""核对唯一手牌面板的正反例和旧牌面后备。"""

from pathlib import Path
import unittest

from PIL import Image, ImageDraw

from qibusha.picker import upgrade_unique_hand_pickers
from qibusha.replay import Screen, validate_actions
from qibusha.seats import resolve_seat_actions
from qibusha.vision import Frame


def region(left, top, right, bottom):
    return [left / 1920, top / 1080, right / 1920, bottom / 1080]


class UniqueHandPickerTests(unittest.TestCase):
    def setUp(self):
        self.locators = {
            "guide_snatch_title": {"region": region(812, 172, 1107, 220),
                                   "template": Image.new("RGB", (295, 48), (205, 128, 35)),
                                   "max_distance": .01},
            "g9_snatch_title": {"region": region(812, 172, 1107, 220), "text": ["旧标题"]},
            "g9_dismantle_panel": {"region": region(812, 172, 1107, 220), "text": ["旧过拆标题"]},
            "g9_card": {"region": region(255, 278, 375, 335),
                        "template": Image.new("RGB", (120, 57), (105, 96, 65)),
                        "max_distance": .01},
            "g9_finished": {"region": region(1200, 680, 1400, 744), "text": ["结束出牌"]},
        }
        self.source = {"label": "取赵云上排唯一张手牌", "tap": "g9_card",
                       "expect": ["g9_snatch_title", "g9_card"], "skip_if": ["g9_finished"],
                       "prefer_skip": True}

    def frame(self, *, title=True, countdown=True, first=True, second=False, old_card=False):
        image = Image.new("RGB", (1920, 1080), (57, 52, 48))
        draw = ImageDraw.Draw(image)
        if title:
            draw.rectangle((812, 172, 1106, 219), fill=(205, 128, 35))
        if countdown:
            draw.rectangle((514, 836, 1405, 850), fill=(229, 54, 29))
        if first:
            draw.rectangle((242, 268, 429, 520), fill=(225, 216, 195))
        if second:
            draw.rectangle((440, 268, 625, 520), fill=(225, 216, 195))
        if old_card:
            draw.rectangle((255, 278, 374, 334), fill=(105, 96, 65))
        return Screen(Frame(image), None)

    def upgraded(self, input_row=None):
        raw = input_row or self.source
        return upgrade_unique_hand_pickers([raw], [raw], self.locators)[0]

    def branch(self, screen, row):
        return next((i for i, group in enumerate([row["expect"], *row["expect_any"]])
                     if all(screen.match(self.locators[name]) for name in group)), None)

    def test_single_hand_with_matching_title_and_countdown_uses_fixed_point(self):
        row = self.upgraded()
        self.assertEqual(row["tap"], [335 / 1920, 363 / 1080])
        self.assertEqual(row["fixed_picker_slot"], {"area": "hand", "slot": 1, "count": 1})
        self.assertEqual(row["skip_if"], self.source["skip_if"])
        self.assertEqual(self.branch(self.frame(), row), 0)

    def test_picker_slot_must_resolve_to_an_input(self):
        slot = {"area": "hand", "slot": 1, "count": 1}
        wait = {"label": "取第一张手牌", "expect": ["g9_card"]}
        with self.assertRaisesRegex(ValueError, "固定选牌槽缺少点击坐标"):
            validate_actions([{**wait, "fixed_picker_slot": slot}], self.locators)
        actions = resolve_seat_actions([{**wait, "picker_slot": slot}], None)
        validate_actions(actions, self.locators)
        self.assertEqual(actions[0]["tap"], [335 / 1920, 363 / 1080])

    def test_wrong_title_missing_countdown_multiple_or_empty_slots_are_rejected(self):
        row = self.upgraded()
        for overrides in ({"title": False}, {"countdown": False}, {"second": True}, {"first": False}):
            with self.subTest(overrides=overrides):
                self.assertIsNone(self.branch(self.frame(**overrides), row))

    def test_fallback_requires_original_local_card_and_still_rejects_other_panels(self):
        row = self.upgraded()
        self.assertEqual(self.branch(self.frame(first=False, old_card=True), row), 1)
        for overrides in ({"title": False}, {"countdown": False}, {"second": True}):
            with self.subTest(overrides=overrides):
                self.assertIsNone(self.branch(self.frame(first=False, old_card=True, **overrides), row))

    def test_ambiguous_titles_and_non_unique_or_non_first_slot_are_preserved(self):
        for row in ({**self.source, "label": "点赵云上排第二张手牌"},
                    {**self.source, "tap": [535 / 1920, 363 / 1080]},
                    {**self.source, "expect_any": [["g9_dismantle_panel", "g9_card"]]},
                    {**self.source, "tap": [335 / 1920, 363 / 1080], "expect": ["g9_snatch_title"]}):
            with self.subTest(row=row):
                self.assertIs(self.upgraded(row), row)

    def test_already_mixed_layout_keeps_existing_coordinates_and_branches(self):
        self.locators["g9_single_row"] = {"countdown_layout": "single_row_picker"}
        action = self.source | {"expect_any": [["g9_snatch_title", "g9_card", "g9_single_row"]]}
        self.assertIs(self.upgraded(action), action)

    def test_dismantle_title_is_decoded_only_for_eager_recipes(self):
        action = self.source | {"expect": ["g9_dismantle_panel", "g9_card"]}
        lazy = self.locators.copy()
        row = upgrade_unique_hand_pickers([action], [action], lazy)[0]
        title = row["expect"][0]
        self.assertIsInstance(lazy[title]["template"], str)

        data = Path(__file__).resolve().parents[1] / "data"
        row = upgrade_unique_hand_pickers([action], [action], self.locators, directory=data)[0]
        decoded = self.locators[row["expect"][0]]["template"]
        self.assertIsInstance(decoded, Image.Image)
