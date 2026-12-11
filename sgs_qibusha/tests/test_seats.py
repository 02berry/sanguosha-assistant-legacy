"""核对固定座位、手牌和选牌面板的操作点。"""

import unittest

from qibusha.seats import fixed_picker_point, resolve_seat_actions
from qibusha.hand import HAND_SPANS, MAX_HAND_CARDS, hand_slot_point, hand_slot_points


def tap_pixels(table_size, seat, variant=None):
    action = {"label": "选人", "seat": seat, "expect": ["guard"], "settle": 0}
    resolved, = resolve_seat_actions([action], table_size, variant)
    if "seat" in resolved or resolved["expect"] != ["guard"] or resolved["settle"] != 0:
        raise AssertionError(resolved)
    x, y = resolved["tap"]
    return round(x * 1920), round(y * 1080)


class SeatActionsTests(unittest.TestCase):
    def test_fixed_seat(self):
        self.assertEqual(tap_pixels(2, "north"), (960, 170))
        self.assertEqual(tap_pixels(6, "self"), (1786, 882))
        self.assertEqual(tap_pixels(8, "north_right", "fan"), (1230, 205))

    def test_four_player_layouts_differ(self):
        self.assertEqual(tap_pixels(4, "north"), (960, 170))
        self.assertEqual(tap_pixels(4, "north", "left_and_upper_pair"), (915, 173))
        with self.assertRaisesRegex(ValueError, "没有座位"):
            tap_pixels(4, "right", "left_and_upper_pair")

    def test_unverified_layout_does_not_pick_a_target(self):
        with self.assertRaises(ValueError):
            tap_pixels(8, "north")
        with self.assertRaises(ValueError):
            tap_pixels(None, "self")
        with self.assertRaises(ValueError):
            resolve_seat_actions([{"seat": "north", "tap": [0.5, 0.2]}], 2)

    def test_legacy_recipe_is_preserved(self):
        actions = [{"tap": "confirm", "expect": ["confirm"]}]
        self.assertEqual(resolve_seat_actions(actions, None), actions)

    def test_fixed_confirm_and_overlapping_hand_slots(self):
        actions = [
            {"control": "battle_active_confirm"},
            {"hand_slot": {"count": 1, "slot": 1}},
            {"hand_slot": {"count": 2, "slot": 2}},
            {"hand_slot": {"count": 10, "slot": 10}},
            {"hand_slot": {"count": 9, "slot": 7, "layout": "compact"}},
        ]
        resolved = resolve_seat_actions(actions, None)
        points = [(round(a["tap"][0] * 1920), round(a["tap"][1] * 1080)) for a in resolved]
        self.assertEqual(points, [(904, 712), (209, 945), (398, 945), (1226, 945), (919, 945)])

    def test_each_current_hand_size_uses_its_own_exposed_slot(self):
        for layout, width in HAND_SPANS.items():
            for count in range(1, MAX_HAND_CARDS + 1):
                self.assertEqual(len(hand_slot_points(count, layout)), count)
                self.assertEqual(len(set(hand_slot_points(count, layout))), count)
                if count == 1:
                    self.assertEqual(hand_slot_point(1, 1, layout), (209, 945))
                    continue
                stride = min(188.7, width / (count - 1))
                for slot in range(1, count + 1):
                    x, y = hand_slot_point(count, slot, layout)
                    origin = 139 + (slot - 1) * stride
                    self.assertTrue(origin < x < origin + stride, (layout, count, slot, x))
                    self.assertEqual(y, 945)
        self.assertEqual([hand_slot_point(n, 4)[0] for n in (9, 8, 7, 6)], [590, 650, 724, 775])
        self.assertEqual(hand_slot_point(7, 4, "compact"), (689, 945))
        self.assertNotEqual(hand_slot_point(10, 8, "standard"), hand_slot_point(10, 8, "compact"))
        self.assertEqual(hand_slot_point(20, 20, "compact"), (1124, 945))
        with self.assertRaises(ValueError):
            hand_slot_point(21, 1)

    def test_drag_starts_at_fixed_hand_slot(self):
        position = {"count": 10, "slot": 8, "layout": "compact"}
        action = {"swipe": {"hand_slot": position, "end": [0.3, 0.2], "milliseconds": 275}}
        resolved, = resolve_seat_actions([action], None)
        start = resolved["swipe"]["start"]
        self.assertEqual((round(start[0] * 1920), round(start[1] * 1080)), hand_slot_point(10, 8, "compact"))
        self.assertEqual(resolved["swipe"]["end"], [0.3, 0.2])
        self.assertEqual(resolved["fixed_hand_slot"], position)
        action["swipe"]["start"] = [0.4, 0.2]
        with self.assertRaises(ValueError):
            resolve_seat_actions([action], None)

    def test_ice_sword_picker_points_match_native_regions(self):
        self.assertEqual(fixed_picker_point({"area": "hand", "slot": 1, "count": 1}), (335, 363))
        self.assertEqual(
            fixed_picker_point({"area": "hand", "slot": 1, "count": 1, "layout": "single_row"}), (335, 525),
        )
        self.assertEqual(fixed_picker_point({"area": "hand", "slot": 1, "count": 2}), (335, 363))
        self.assertEqual(fixed_picker_point({"area": "hand", "slot": 2, "count": 2}), (530, 363))
        equipment = ["weapon", "armor", "plus_one", "minus_one"]
        self.assertEqual(
            [fixed_picker_point({"area": "equipment", "slot": slot}) for slot in equipment],
            [(335, 640), (530, 640), (728, 640), (924, 640)],
        )

    def test_ice_sword_picker_taps_exposed_part_of_overlapping_cards(self):
        stride = 1304 / (MAX_HAND_CARDS - 1)
        points = [
            fixed_picker_point({"area": "hand", "slot": slot, "count": MAX_HAND_CARDS})
            for slot in range(1, MAX_HAND_CARDS + 1)
        ]
        for index, (x, y) in enumerate(points):
            origin = 242 + index * stride
            self.assertLess(origin, x)
            self.assertLess(x, origin + stride)
            self.assertEqual(y, 363)

    def test_kirin_bow_mount_panels_keep_both_fixed_positions(self):
        for slot, x in (("plus_one", 903), ("minus_one", 1098)):
            picker = {"area": "kirin_mount", "slot": slot}
            self.assertEqual(fixed_picker_point(picker), (x, 492))
            [action] = resolve_seat_actions([{"picker_slot": picker}], None)
            self.assertEqual(action["fixed_picker_slot"], picker)
            self.assertEqual(action["tap"], [x / 1920, 492 / 1080])

    def test_ice_sword_picker_resolution_preserves_metadata_and_guards(self):
        slot = {"area": "hand", "slot": 2, "count": 2}
        action = {"label": "弃右侧手牌", "picker_slot": slot, "expect": ["panel"], "settle": 0.12}
        resolved, = resolve_seat_actions([action], None)
        self.assertEqual(resolved, {
            "label": "弃右侧手牌",
            "tap": [530 / 1920, 363 / 1080],
            "fixed_picker_slot": slot,
            "expect": ["panel"],
            "settle": 0.12,
        })
        self.assertIsNot(resolved["fixed_picker_slot"], slot)

    def test_ice_sword_picker_rejects_invalid_slots_and_conflicting_input(self):
        for slot in (
            None,
            {"area": "hand", "slot": 1},
            {"area": "hand", "slot": 3, "count": 2},
            {"area": "hand", "slot": True, "count": 2},
            {"area": "hand", "slot": 1, "count": MAX_HAND_CARDS + 1},
            {"area": "equipment", "slot": "treasure"},
            {"area": "equipment", "slot": "armor", "count": 1},
        ):
            with self.subTest(slot=slot), self.assertRaisesRegex(ValueError, "选牌面板|寒冰剑"):
                fixed_picker_point(slot)
        slot = {"area": "equipment", "slot": "armor"}
        for other in ({"seat": "north"}, {"tap": [0.5, 0.2]}, {"swipe": {"end": [0.5, 0.2]}}):
            with self.subTest(other=other), self.assertRaisesRegex(ValueError, "单独指定"):
                resolve_seat_actions([{"picker_slot": slot, **other}], 2)
