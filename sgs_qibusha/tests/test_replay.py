"""离线检查回放指令只在画面锚点匹配时发送输入。"""

import base64
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

from PIL import Image, ImageDraw

from qibusha.catalog import RehearsedRecipe
from qibusha.replay import (
    Hit, InputTiming, Replay, ReplayError, RetryStage, Screen, battle_settle_delay, load_locators,
    judgment_trigger, relax_picture_guards, rescue_trigger, retire_legacy_picture_guards, validate_actions,
)
from qibusha.skills import expand_skill_actions
from qibusha.vision import CountdownRefresh, Frame, TextMatch, response_countdown
from tools.compile_trace import compile_trace


class DeviceStub:
    def __init__(self, frame):
        self.frame = frame
        self.taps = []
        self.swipes = []

    def capture(self):
        return self.frame

    def tap(self, point):
        self.taps.append(point)

    def swipe(self, start, end, milliseconds):
        self.swipes.append((start, end, milliseconds))


class OcrStub:
    def __init__(self, words):
        self.words = words

    def find(self, frame, labels, region, *, scale, exact):
        return tuple(word for word in self.words if word.text in labels)


class TemplateDiagnosticsTests(unittest.TestCase):
    def test_failed_template_preserves_exact_regions_for_comparison(self):
        shot = Image.new("RGB", (100, 80), "white")
        box = (10, 20, 30, 40)
        shot.paste("red", box)
        missed = {"region": (.1, .25, .3, .5), "template": Image.new("RGB", (10, 10), "blue")}
        matched = {**missed, "template": Image.new("RGB", (10, 10), "red")}
        screen = Screen(Frame(shot), None)
        self.assertFalse(screen.match(missed))
        self.assertTrue(screen.match(matched))

        details = screen.failed_template_details({"missed": missed, "matched": matched}, ("missed", "matched"))
        self.assertEqual(list(details), ["missed"])
        comparison = details["missed"]["comparison"]
        self.assertEqual(comparison["box"], box)
        for key, color in (("reference", (0, 0, 255)), ("observed", (255, 0, 0))):
            with Image.open(BytesIO(base64.b64decode(comparison[key]))) as image:
                self.assertEqual(image.size, (10, 10))
                self.assertEqual(image.getpixel((5, 5)), color)

    def test_retired_picture_cannot_block_or_skip_a_ready_action(self):
        old = {"region": (.4, .65, .54, .68), "template": Image.new("RGB", (14, 3), "white")}
        native = {"text": ["确定"]}
        locators = {"old_confirm": old, "old_prompt": old, "battle_active_confirm": native}
        [action] = retire_legacy_picture_guards([{
            "label": "确认", "tap": "old_confirm", "expect": ["old_confirm"],
            "unless": ["old_prompt"], "skip_if": ["old_prompt"], "prefer_skip": True,
        }], locators)
        self.assertEqual(action["expect"], ["battle_active_confirm"])
        self.assertEqual(action["auxiliary"], ["old_confirm", "old_prompt"])
        self.assertNotIn("unless", action)
        self.assertNotIn("skip_if", action)
        self.assertNotIn("prefer_skip", action)
        validate_actions([action], locators)

    def test_retired_hand_picture_keeps_the_explicit_slot_point_and_readiness(self):
        old = {"region": (.33, .76, .42, .83), "template": Image.new("RGB", (14, 3))}
        locators = {"old_card": old, "battle_idle": {"text": ["结束出牌"]}}
        slot = {"slot": 4, "count": 7}
        for input_field in ("tap", "swipe"):
            with self.subTest(input_field=input_field):
                action_input = "old_card" if input_field == "tap" else {
                    "start": "old_card", "end": [.5, .2], "milliseconds": 300,
                }
                [action] = retire_legacy_picture_guards([{
                    "label": "使用固定槽位", input_field: action_input, "fixed_hand_slot": slot,
                    "expect": ["battle_idle", "old_card"],
                }], locators)
                actual_point = action["tap"] if input_field == "tap" else action["swipe"]["start"]
                self.assertEqual(actual_point, [724 / 1920, 945 / 1080])
                self.assertEqual(locators[action["expect"][1]], {"hand_slot_ready": slot})
                self.assertEqual(action["auxiliary"], ["old_card"])

    def test_multi_target_confirmation_keeps_both_orange_borders(self):
        locators = {"old_prompt": {"region": (.4, .71, .54, .74), "template": Image.new("RGB", (14, 3))},
                    "battle_active_confirm": {"text": ["确定"]},
                    "chosen_zhou": {"region": (.4, .1, .42, .24), "selected_glow": .04},
                    "chosen_cao": {"region": (.87, .7, .89, .95), "selected_glow": .04}}
        [action] = retire_legacy_picture_guards([{
            "label": "确认两目标", "tap": "battle_active_confirm",
            "expect": ["old_prompt", "chosen_zhou", "chosen_cao", "battle_active_confirm"],
        }], locators)
        self.assertEqual(action["expect"], ["chosen_zhou", "chosen_cao", "battle_active_confirm"])
        self.assertEqual(action["auxiliary"], ["old_prompt"])

    def test_legacy_card_picker_names_use_the_panel_countdown(self):
        picture = {"region": (.13, .29, .21, .4), "template": Image.new("RGB", (14, 14))}
        for name in ("snatch_panel", "right_snatch_equipment_panel", "dismantle_title", "dismantle_first_panel", "ice_sword_panel"):
            with self.subTest(panel=name):
                locators = {name: picture, "old_card": picture}
                [action] = retire_legacy_picture_guards([{
                    "label": "选择牌槽", "tap": "old_card", "expect": [name, "old_card"],
                }], locators)
                key = action["expect"][0]
                self.assertEqual(locators[key], {"countdown_layout": "card_picker"})
                self.assertIn(name, action["auxiliary"])

    def test_legacy_movement_panel_uses_its_own_countdown(self):
        panel = {"region": (.15, .25, .25, .4), "template": Image.new("RGB", (10, 10))}
        locators = {"jiewei_movement_panel": panel, "armor_picture": panel}
        [action] = retire_legacy_picture_guards([{
            "label": "点上排装备", "tap": "armor_picture",
            "expect": ["jiewei_movement_panel", "armor_picture"],
        }], locators)
        self.assertEqual([locators[name] for name in action["expect"]],
                         [{"countdown_layout": "field_card_picker"}])

    def test_legacy_card_picker_label_uses_panel_countdown_with_generic_locator_names(self):
        picture = {"region": (.12, .53, .21, .67), "template": Image.new("RGB", (10, 10))}
        locators = {"weapon_picture": picture}
        [action] = retire_legacy_picture_guards([{
            "label": "点选牌窗装备区左一黑桃A古锭刀", "tap": "weapon_picture", "expect": ["weapon_picture"],
        }], locators)
        self.assertEqual(locators[action["expect"][0]], {"countdown_layout": "card_picker"})

    def test_first_turn_end_uses_the_end_play_button(self):
        locators = {"recorded_button": {"region": (.63, .63, .72, .68),
                                        "template": Image.new("RGB", (18, 6))}}
        [action] = retire_legacy_picture_guards([{
            "label": "结束第一次出牌", "tap": "recorded_button", "expect": ["recorded_button"],
        }], locators)
        self.assertEqual(action["expect"], ["battle_idle"])

    def test_rescue_cancel_is_not_mapped_to_end_play_from_a_skip_condition(self):
        picture = {"region": (.63, .63, .72, .68), "template": Image.new("RGB", (18, 6))}
        locators = {"old_rescue": picture, "battle_idle": {"text": ["结束出牌"]},
                    "battle_cancel_button": {"text": ["取消"]},
                    "battle_countdown": {"countdown_layout": "battle"}}
        [action] = retire_legacy_picture_guards([{
            "label": "大乔需要一个桃时取消救援", "tap": "old_rescue", "expect": ["old_rescue"],
            "skip_if": [["battle_idle"]],
        }], locators)
        self.assertEqual(action["expect"], ["battle_countdown", "battle_cancel_button"])
        self.assertEqual(action["skip_if"], [["battle_idle"]])


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.device = DeviceStub(Frame(Image.new("RGB", (100, 80), (25, 30, 35))))
        self.button = TextMatch("确定", (32, 42, 52, 50))
        self.locators = {
            "button": {"text": ["确定"]},
            "guard": {
                "region": (0, 0, 0.5, 0.5),
                "template": Image.new("RGB", (20, 20), (25, 30, 35)),
                "max_distance": 0.001,
            },
        }
        self.action = {
            "label": "确认出牌",
            "tap": "button",
            "expect": ["guard", "button"],
            "timeout": 0.1,
            "settle": 0,
        }

    def make_replay(self, words):
        return Replay(self.device, OcrStub(words), Event(), notify=lambda message: None)

    def test_rehearsed_battle_exits_at_result_before_input(self):
        locators = self.locators | {name: {"text": [name]} for name in ("battle_plus", "mvp", "result_back")}
        outcome = TextMatch("result_back", (10, 10, 20, 20))
        replay = self.make_replay([self.button, outcome])
        replay.perform([self.action, self.action], locators, battle_only=True)
        self.assertEqual(self.device.taps, [])
        self.assertEqual(len(replay.action_timings), 1)
        self.assertTrue(replay.action_timings[0]["ended_before_input"])

    def test_excluded_idle_screen_blocks_rescue_input(self):
        self.locators["idle"] = {"text": ["结束"]}
        self.action["unless"] = ["idle"]
        validate_actions([self.action], self.locators)
        self.assert_rejected(self.make_replay([self.button, TextMatch("结束", (12, 20, 30, 40))]))

    def test_auxiliary_picture_mismatch_does_not_block_a_ready_button(self):
        self.locators["guard"]["template"] = Image.new("RGB", (20, 20), "white")
        actions = relax_picture_guards([self.action], self.locators)
        validate_actions(actions, self.locators)
        self.assertEqual(actions[0]["expect"], ["button"])
        self.assertEqual(actions[0]["auxiliary"], ["guard"])
        replay = self.make_replay([self.button])
        replay.perform(actions, self.locators)
        self.assertEqual(self.device.taps, [(42, 46)])
        self.assertEqual(replay.action_timings[0]["auxiliary_missing"], ["guard"])

    def test_qinzheng_branches_dispatch_only_the_prescribed_inputs(self):
        idle, active, recast = "battle_idle", "battle_active_confirm", "battle_recast"
        locators = {name: {"test_button": name} for name in (idle, active, recast)}
        call = {"skill": "勤政续牌", "peach": "peach.png", "chain": "chain.png", "wine": "wine.png"}
        actions = expand_skill_actions([call], 507, locators)
        peach, chain, wine = (actions[index]["tap"] for index in (0, 2, 4))
        third = "qinzheng_third_slot_raised"
        first = "qinzheng_chain_slot_raised"
        points = {name: (index, 10) for index, name in enumerate(locators)}
        lookup = {id(locator): name for name, locator in locators.items()}
        for states, expected in (
            ([(idle, wine), (active, third, wine)], [wine, active]),
            ([(idle, peach), (active, third, peach), (idle, chain), (recast, first, chain),
              (idle, wine), (active, third, wine)], [peach, active, chain, recast, wine, active]),
        ):
            with self.subTest(first_hand=states[0]):
                self.device.taps.clear()
                replay = self.make_replay([])

                def wait(read, **_kwargs):
                    visible = states[len(self.device.taps)]
                    screen = Screen(self.device.frame, replay.ocr)
                    replay.last_screen = screen
                    with patch.object(screen, "match", side_effect=lambda locator: (
                        (Hit(points[name]),) if (name := lookup[id(locator)]) in visible else ()
                    )):
                        result = read(screen)
                    self.assertIsNotNone(result)
                    return result

                with patch.object(replay, "wait", side_effect=wait):
                    replay.perform(actions, locators)
                self.assertEqual(self.device.taps, [points[name] for name in expected])

    def test_recorded_hand_slot_uses_geometry_without_matching_the_card_face(self):
        card = {"hand_template": Image.new("RGB", (151, 82)), "hand_state": "ready"}
        action = {"label": "选2/4", "expect": ["hand"], "tap": "hand", "settle": 0,
                  "recorded_hand_slot": {"slot": 2, "count": 4}, "auxiliary": ["guard"]}
        image = Image.new("RGB", (1920, 1080), (60, 46, 35))
        draw = ImageDraw.Draw(image)
        draw.rectangle((328, 820, 500, 1063), fill=(230, 215, 198))
        draw.rectangle((334, 827, 337, 873), fill=(189, 24, 24))  # 红色点数覆盖槽边。
        self.device.frame = Frame(image)
        replay = self.make_replay([])
        with patch("qibusha.replay.locate_hand_card") as locate:
            replay.perform([action], {"hand": card, "guard": self.locators["guard"]})
        self.assertEqual(self.device.taps, [(398, 945)])
        self.assertEqual(replay.action_timings[0]["execution_source"], "slot_geometry")
        self.assertNotIn("auxiliary_missing", replay.action_timings[0])
        locate.assert_not_called()

    def test_unreadable_slot_uses_same_slot_card_identity_on_the_next_step(self):
        face = Image.new("RGB", (151, 82))
        card = {"hand_template": face, "hand_state": "ready"}
        raised = {"hand_template": face, "hand_state": "raised", "slot_hint": 328}
        slot = {"slot": 2, "count": 4}
        action = {"label": "选2/4", "expect": ["hand"], "tap": "hand", "settle": 0,
                  "recorded_hand_slot": slot}
        confirm = {"label": "确定", "expect": ["battle_active_confirm", "raised_slot", "card_raised"],
                   "tap": "battle_active_confirm", "settle": 0}
        locators = {"hand": card, "card_raised": raised, "raised_slot": {"hand_slot_selected": slot},
                    "battle_active_confirm": self.locators["button"]}
        actions = relax_picture_guards([action, confirm], locators)
        self.assertEqual(actions[1]["expect"], ["battle_active_confirm", "card_raised__raised_slot_standard_2_4"])
        self.device.frame = Frame(Image.new("RGB", (1920, 1080)))
        replay = self.make_replay([self.button])
        with patch("qibusha.replay.locate_hand_card", return_value=((398, 945),)) as locate:
            replay.perform(actions, locators)
        self.assertEqual(locate.call_count, 2)
        for call in locate.call_args_list:
            self.assertTrue(call.kwargs["only_hint"])
            self.assertEqual(call.kwargs["slot_hint"], 328)
        self.assertEqual(replay.action_timings[1]["execution_source"], "local_card")

    def test_ready_slot_next_to_an_already_selected_gold_border(self):
        image = Image.new("RGB", (1920, 1080), (70, 50, 40))
        draw = ImageDraw.Draw(image)
        draw.rectangle((513, 797, 515, 1065), fill=(222, 170, 16))
        locator = {"hand_slot_ready": {"slot": 3, "count": 4}}
        self.assertFalse(Screen(Frame(image.copy()), None).match(locator))
        draw.rectangle((516, 819, 702, 1063), fill=(198, 174, 151))
        self.assertTrue(Screen(Frame(image), None).match(locator))

    def test_recorded_hand_slot_falls_back_to_the_card_face_when_geometry_is_missing(self):
        card = {"hand_template": Image.new("RGB", (151, 82)), "hand_state": "ready"}
        action = {"label": "选牌", "expect": ["hand"], "tap": "hand", "settle": 0,
                  "recorded_hand_slot": {"slot": 2, "count": 4}}
        self.device.frame = Frame(Image.new("RGB", (1920, 1080)))
        replay = self.make_replay([])
        with patch("qibusha.replay.locate_hand_card", return_value=((398, 945),)) as locate:
            replay.perform([action], {"hand": card})
        self.assertEqual(locate.call_args.kwargs["slot_hint"], 328)
        self.assertTrue(locate.call_args.kwargs["only_hint"])
        self.assertEqual(self.device.taps, [(398, 945)])
        self.assertNotIn("slot_hint", card)

    def test_known_slot_pose_rejects_old_face_when_it_disagrees(self):
        slot = {"count": 4, "slot": 2}
        image = Image.new("RGB", (1920, 1080), (50, 38, 27))
        ImageDraw.Draw(image).rectangle((328, 820, 500, 1063), fill=(230, 215, 198))
        locator = {"hand_template": Image.new("RGB", (151, 82)), "hand_state": "raised", "slot_hint": 328,
                   "recorded_slot_selected": True, "recorded_slot_geometry": slot}
        with patch("qibusha.replay.locate_hand_card", return_value=((398, 945),)) as locate:
            self.assertFalse(Screen(Frame(image), None).match(locator))
            locate.assert_not_called()
        ImageDraw.Draw(image).rectangle((328, 820, 500, 1063), fill=(104, 92, 81))
        available = {**locator, "hand_state": "ready", "recorded_slot_selected": False}
        with patch("qibusha.replay.locate_hand_card", return_value=((398, 945),)) as locate:
            self.assertFalse(Screen(Frame(image), None).match(available))
            locate.assert_not_called()

    def test_numeric_slot_uses_pose_before_legacy_card_region(self):
        slot = {"slot": 2, "count": 4}
        card = {"region": (330 / 1920, 823 / 1080, 460 / 1920, 892 / 1080),
                "template": Image.new("RGB", (20, 20), (25, 30, 35)), "max_distance": .01}
        locators = {"legacy_card": card, "battle_idle": self.locators["button"], "skill_phase": {"text": ["技能"]}}
        action = {"label": "选择2/4", "tap": [398 / 1920, 945 / 1080], "fixed_hand_slot": slot,
                  "expect": ["battle_idle", "skill_phase", "legacy_card"], "settle": 0}
        actions = relax_picture_guards([action], locators)
        validate_actions(actions, locators)
        self.assertEqual(actions[0]["tap"], "legacy_card")
        for geometry, expected in ((True, "slot_geometry"), (False, "local_card")):
            with self.subTest(geometry=geometry), patch("qibusha.replay.ready_hand_slot", return_value=geometry):
                replay = self.make_replay([self.button, TextMatch("技能", (30, 40, 60, 70))])
                replay.perform(actions, locators)
                self.assertEqual(self.device.taps[-1], self.device.frame.point(tuple(action["tap"])))
                self.assertEqual(replay.action_timings[0]["execution_source"], expected)
        with_basic_control = {**action, "expect": ["battle_idle", "legacy_card"]}
        self.assertEqual(relax_picture_guards([with_basic_control], locators)[0]["tap"], "legacy_card")
        supplemental_slot = {key: value for key, value in with_basic_control.items() if key != "fixed_hand_slot"}
        supplemental_slot["recorded_hand_slot"] = slot
        self.assertEqual(relax_picture_guards([supplemental_slot], locators)[0]["tap"], action["tap"])

    def test_fixed_input_requires_the_slot_even_without_an_old_photo(self):
        slot = {"slot": 2, "count": 5}
        locators = {"battle_idle": self.locators["button"], "other_phase": self.locators["button"]}
        pick = {"label": "选2/5", "tap": [398 / 1920, .875], "settle": 0, "fixed_hand_slot": slot,
                "expect": ["battle_idle"], "expect_any": [["other_phase"]]}
        [compiled] = relax_picture_guards([pick], locators)
        ready = "fixed_hand_ready_standard_2_5"
        self.assertEqual(compiled["expect"], ["battle_idle", ready])
        self.assertEqual(compiled["expect_any"], [["other_phase", ready]])
        self.assertEqual(locators[ready], {"hand_slot_ready": slot})
        validate_actions([compiled], locators)
        explicit = {**pick, "fixed_hand_slot": {**slot, "layout": "standard"},
                    "expect": ["battle_idle", "already_ready"]}
        locators["already_ready"] = {"hand_slot_ready": slot}
        [compiled] = relax_picture_guards([explicit], locators)
        self.assertEqual(compiled["expect"], explicit["expect"])

    def test_fixed_input_keeps_a_local_fallback_for_each_phase(self):
        slot = {"slot": 2, "count": 4}
        card = {"hand_template": Image.new("RGB", (151, 82)), "hand_state": "ready"}
        locators = {
            "battle_idle": self.locators["button"],
            "battle_disabled_confirm": {"text": ["灰键"]},
            "first_card": card,
            "second_card": dict(card),
            "slot_ready": {"hand_slot_ready": slot},
        }
        pick = {"label": "选2/4", "tap": [398 / 1920, .875], "settle": 0, "fixed_hand_slot": slot,
                "expect": ["battle_idle", "first_card", "slot_ready"],
                "expect_any": [["battle_disabled_confirm", "second_card", "slot_ready"]]}
        [compiled] = relax_picture_guards([pick], locators)
        validate_actions([compiled], locators)
        self.assertEqual(compiled["expect"], ["battle_idle", "first_card__ready_slot_standard_2_4"])
        self.assertEqual(compiled["expect_any"], [["battle_disabled_confirm", "second_card__ready_slot_standard_2_4"]])
        self.device.frame = Frame(Image.new("RGB", (1920, 1080), (70, 50, 40)))
        replay = self.make_replay([TextMatch("灰键", (32, 42, 52, 50))])
        with patch("qibusha.replay.locate_hand_card", return_value=((398, 945),)) as locate:
            replay.perform([compiled], locators)
            locate.assert_called_once()
            self.assertTrue(locate.call_args.kwargs["only_hint"])
            self.assertEqual(locate.call_args.kwargs["slot_hint"], 328)
        self.assertEqual(self.device.taps, [(398, 945)])
        self.assertEqual(replay.action_timings[0]["execution_source"], "local_card")

        ImageDraw.Draw(self.device.frame.image).rectangle((328, 820, 500, 1063), fill=(230, 215, 198))
        with patch("qibusha.replay.locate_hand_card") as locate:
            replay.perform([compiled], locators)
            locate.assert_not_called()
        self.assertEqual(replay.action_timings[0]["execution_source"], "slot_geometry")

    def test_one_slot_cannot_be_both_ready_and_raised_in_the_same_frame(self):
        slot = {"slot": 2, "count": 4}
        screen = Screen(self.device.frame, None)
        with patch("qibusha.replay.raised_hand_slot", return_value=True) as raised:
            self.assertFalse(screen.match({"hand_slot_ready": slot}))
            self.assertTrue(screen.match({"hand_slot_selected": slot}))
            raised.assert_called_once()

    def test_lazy_recipe_preserves_the_ready_slot_fallback_pose(self):
        slot = {"slot": 2, "count": 4}
        definitions = {"card": {"hand_template": "card.png", "hand_state": "ready"},
                       "bound_card": {"recorded_slot_source": "card", "recorded_slot_geometry": slot,
                                      "slot_hint": 328}}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("RGB", (151, 82)).save(root / "card.png")
            recipe = RehearsedRecipe(1, "关卡", "录像", definitions, [], directory=root)
            locators = recipe.battle_locators({})
        self.assertNotIn("recorded_slot_selected", locators["bound_card"])
        self.assertEqual(locators["bound_card"]["recorded_slot_geometry"], slot)
        self.assertEqual(locators["bound_card"]["slot_hint"], 328)

    def test_selected_hand_guard_keeps_the_exact_judgment_button(self):
        slot = {"count": 3, "slot": 1}
        locators = {"judgment_countdown": {"countdown_layout": "judgment"},
                    "shortage_original": self.locators["guard"],
                    "shortage_confirm_active": self.locators["guard"],
                    "raised_slot": {"hand_slot_selected": slot}}
        confirm = {"label": "确认改判", "tap": [959 / 1920, 522 / 1080], "expect": list(locators)}
        [compiled] = relax_picture_guards([confirm], locators)
        self.assertEqual(compiled["expect"], confirm["expect"])

    def test_target_artwork_resolves_to_a_fixed_point_and_is_not_compared(self):
        artwork = {"template": Image.new("RGB", (125, 160), "red"),
                   "region": [.4, .1, .6, .3], "tap_point": [.45, .2]}
        locators = {**self.locators, "g115_self_avatar": artwork}
        action = {**self.action, "tap": "g115_self_avatar",
                  "expect": ["button", "g115_self_avatar"],
                  "skip_if": ["g115_self_avatar"], "auxiliary": ["g115_self_avatar"]}
        [resolved] = relax_picture_guards([action], locators)
        self.assertEqual(resolved["tap"], [.45, .2])
        self.assertEqual(resolved["expect"], ["button"])
        self.assertNotIn("skip_if", resolved)
        self.assertNotIn("auxiliary", resolved)
        replay = self.make_replay([self.button])
        replay.perform([resolved], locators)
        self.assertEqual(self.device.taps, [replay.last_screen.frame.point((.45, .2))])

    def test_correct_automatic_target_skips_the_grey_button_step(self):
        locators = {
            "battle_disabled_confirm": {"text": ["灰键"]},
            "battle_active_confirm": self.locators["button"],
            "target_unselected": {"region": [.1, .1, .2, .2], "unselected_glow": .15},
            "target_selected": {"region": [.1, .1, .2, .2], "selected_glow": .15},
            "card_raised": {"hand_template": Image.new("RGB", (151, 82)), "hand_state": "raised"},
        }
        ImageDraw.Draw(self.device.frame.image).rectangle((10, 8, 20, 16), fill=(255, 150, 30))
        actions = relax_picture_guards([
            {"label": "点目标", "tap": [.15, .15], "settle": 0,
             "expect": ["battle_disabled_confirm", "target_unselected", "card_raised"]},
            {"label": "提交", "tap": "battle_active_confirm", "settle": 0,
             "expect": ["battle_active_confirm", "target_selected", "card_raised"]},
        ], locators)
        self.assertEqual(actions[0]["skip_if"], [["battle_active_confirm", "target_selected", "card_raised"]])
        replay = self.make_replay([self.button])
        with patch("qibusha.replay.locate_hand_card", return_value=((20, 70),)):
            replay.perform(actions, locators)
        self.assertEqual(self.device.taps, [(42, 46)])
        self.assertTrue(replay.action_timings[0]["skipped"])

    def test_green_button_with_only_the_first_target_does_not_skip(self):
        first = [.1, .1, .2, .2]
        second = [.6, .1, .7, .2]
        locators = {
            "battle_disabled_confirm": {"text": ["灰键"]},
            "battle_active_confirm": self.locators["button"],
            "first_selected": {"region": first, "selected_glow": .15},
            "second_selected": {"region": second, "selected_glow": .15},
            "second_unselected": {"region": second, "unselected_glow": .15},
            "card_raised": {"hand_template": Image.new("RGB", (151, 82)), "hand_state": "raised"},
        }
        ImageDraw.Draw(self.device.frame.image).rectangle((10, 8, 20, 16), fill=(255, 150, 30))
        actions = relax_picture_guards([
            {"label": "点第二个目标", "tap": [.65, .15],
             "expect": ["battle_disabled_confirm", "first_selected", "second_unselected", "card_raised"]},
            {"label": "提交", "tap": "battle_active_confirm",
             "expect": ["battle_active_confirm", "first_selected", "second_selected", "card_raised"]},
        ], locators)
        screen = Screen(self.device.frame, OcrStub([self.button]))
        with patch("qibusha.replay.locate_hand_card", return_value=((20, 70),)):
            self.assertFalse(any(all(screen.match(locators[name]) for name in group)
                                 for group in actions[0]["skip_if"]))

    def test_repeated_bright_key_keeps_one_new_stage_signal(self):
        snapshot = self.locators["guard"]
        locators = {"battle_active_confirm": self.locators["button"], "old": snapshot,
                    "new": snapshot, "extra": snapshot}
        first = {**self.action, "tap": [.5, .5], "expect": ["battle_active_confirm", "old"]}
        second = {**first, "expect": ["battle_active_confirm", "new", "extra"]}
        actions = relax_picture_guards([first, second], locators)
        validate_actions(actions, locators)
        self.assertEqual(actions[0]["expect"], ["battle_active_confirm"])
        self.assertEqual(actions[1]["expect"], ["battle_active_confirm", "new"])
        self.assertEqual(actions[1]["auxiliary"], ["extra"])

    def test_picker_countdown_is_a_ready_signal_for_fixed_panel_input(self):
        locators = load_locators({"pick_progress": {"countdown_layout": "card_picker"}}, Path("."))
        screen = Screen(self.device.frame, None)
        with patch("qibusha.replay.response_countdown", return_value={"layout": "card_picker_confirm"}) as detect:
            self.assertTrue(screen.match(locators["pick_progress"]))
            self.assertFalse(screen.match({"countdown_layout": "battle"}))
        detect.assert_called_once_with(self.device.frame)

    def test_orange_confirmation_does_not_match_green_or_disabled_controls(self):
        locators = load_locators({"limited_confirm": {
            "region": [.4, .62, .54, .71], "orange_button": .35,
        }}, Path("."))
        for color, expected in (((191, 111, 69), True), ((91, 131, 72), False), ((139, 137, 133), False)):
            with self.subTest(color=color):
                frame = Frame(Image.new("RGB", (192, 108), color))
                self.assertEqual(bool(Screen(frame, None).match(locators["limited_confirm"])), expected)

    def test_hand_slot_presence_includes_dimmed_cards_during_skill_choices(self):
        slot = {"slot": 3, "count": 3}
        locators = load_locators({"present": {"hand_slot_present": slot}, "ready": {"hand_slot_ready": slot}}, Path("."))
        frame = Frame(Image.new("RGB", (1920, 1080), (65, 50, 42)))
        self.assertFalse(Screen(frame, None).match(locators["present"]))
        ImageDraw.Draw(frame.image).rectangle((516, 820, 688, 1060), fill=(109, 97, 80))
        screen = Screen(frame, None)
        self.assertTrue(screen.match(locators["present"]))
        self.assertFalse(screen.match(locators["ready"]))
        locators["judge"] = {"countdown_layout": "judgment"}
        [action] = relax_picture_guards([{
            "label": "判定窗口点第三槽", "tap": [586 / 1920, 945 / 1080],
            "fixed_hand_slot": slot, "expect": ["judge", "present"],
        }], locators)
        self.assertEqual(action["expect"], ["judge", "present"])

    def test_brightness_guard_accepts_values_inside_a_valid_range(self):
        definition = {"region": [.2, .3, .4, .5], "min_brightness": .3, "max_brightness": .6}
        locators = load_locators({"card_corner": definition}, Path("."))
        for level, expected in ((45, False), (120, True), (190, False)):
            frame = Frame(Image.new("RGB", (192, 108), (level, level, level)))
            self.assertEqual(bool(Screen(frame, None).match(locators["card_corner"])), expected)
        with self.assertRaisesRegex(ValueError, "亮度定位"):
            load_locators({"card_corner": {**definition, "max_brightness": .2}}, Path("."))

    def test_raised_slot_needs_both_edges_in_the_same_slot(self):
        frame = Image.new("RGB", (1920, 1080), (51, 43, 34))
        draw = ImageDraw.Draw(frame)
        gold = (247, 211, 80)
        # 提示区的黄线不能代替另一槽自己的黄左沿。
        draw.rectangle((147, 799, 185, 802), fill=gold)
        draw.rectangle((325, 830, 331, 937), fill=gold)
        draw.rectangle((336, 1050, 374, 1053), fill=gold)
        screen = Screen(Frame(frame), None)
        slot_one = {"hand_slot_selected": {"count": 5, "slot": 1}}
        slot_two = {"hand_slot_selected": {"count": 5, "slot": 2}}
        self.assertFalse(screen.match(slot_one))
        self.assertEqual(screen.match(slot_two)[0].center, (398, 945))

    def test_overlapping_hand_still_recognizes_its_last_raised_slot(self):
        frame = Image.new("RGB", (1920, 1080), (51, 43, 34))
        draw = ImageDraw.Draw(frame)
        gold = (247, 211, 80)
        draw.rectangle((1163, 830, 1168, 937), fill=gold)
        draw.rectangle((1178, 1057, 1212, 1061), fill=gold)
        screen = Screen(Frame(frame), None)
        self.assertTrue(screen.match({"hand_slot_selected": {"count": 11, "slot": 11}}))
        self.assertFalse(screen.match({"hand_slot_selected": {"count": 11, "slot": 10}}))

    def test_raised_overlapping_card_cannot_supply_neighbor_selection(self):
        frame = Image.new("RGB", (1920, 1080), (51, 43, 34))
        draw = ImageDraw.Draw(frame)
        gold = (247, 211, 80)
        draw.rectangle((650, 810, 657, 1058), fill=gold)
        draw.rectangle((650, 805, 837, 811), fill=gold)
        draw.rectangle((650, 1064, 837, 1069), fill=gold)
        screen = Screen(Frame(frame), None)
        self.assertTrue(screen.match({"hand_slot_selected": {"count": 9, "slot": 5}}))
        self.assertFalse(screen.match({"hand_slot_selected": {"count": 9, "slot": 6}}))

    def test_contiguous_raised_group_pushes_each_neighbor_only_once(self):
        frame = Image.new("RGB", (1920, 1080), (51, 43, 34))
        draw = ImageDraw.Draw(frame)
        for origin in (728, 917, 1064):
            draw.rectangle((origin - 3, 830, origin + 3, 937), fill=(247, 211, 80))
            draw.rectangle((origin + 9, 1050, origin + 44, 1054), fill=(247, 211, 80))
        screen = Screen(Frame(frame), None)
        for slot in (5, 6, 7):
            self.assertTrue(screen.match({"hand_slot_selected": {
                "count": 7, "slot": slot, "layout": "narrow", "group_start": 5,
            }}))
        self.assertFalse(screen.match({"hand_slot_selected": {"count": 7, "slot": 7, "layout": "narrow"}}))

    def test_raised_card_uses_its_own_bottom_edge_when_only_side_edges_are_bright(self):
        frame = Image.new("RGB", (1920, 1080), (51, 43, 34))
        draw = ImageDraw.Draw(frame)
        gold = (247, 211, 80)
        draw.rectangle((702, 829, 708, 937), fill=gold)
        draw.rectangle((890, 829, 897, 937), fill=gold)
        draw.rectangle((714, 1051, 748, 1054), fill=gold)
        screen = Screen(Frame(frame), None)
        self.assertTrue(screen.match({"hand_slot_selected": {"count": 6, "slot": 4}}))
        self.assertFalse(screen.match({"hand_slot_selected": {"count": 6, "slot": 5}}))

    def test_fixed_slot_is_tried_before_the_old_card_face(self):
        locators = {
            "battle_active_confirm": self.locators["button"], "battle_idle": self.locators["guard"],
            "card_selected": {"hand_state": "raised", "slot_hint": 328},
        }
        slot = {"count": 5, "slot": 2}
        actions = [
            {"label": "选2/5", "tap": [398 / 1920, .875], "fixed_hand_slot": slot, "expect": ["battle_idle"]},
            {"label": "确认", "tap": [904 / 1920, 712 / 1080], "expect": ["battle_active_confirm", "card_selected"]},
        ]
        prepared = relax_picture_guards(actions, locators)
        anchor = "card_selected__raised_slot_standard_2_5"
        self.assertEqual(locators[anchor]["recorded_slot_geometry"], slot)
        self.assertTrue(locators[anchor]["recorded_slot_selected"])
        self.assertEqual(prepared[1]["expect"], ["battle_active_confirm", anchor])
        self.assertNotIn("expect_any", prepared[1])

    def test_old_slot_fallback_is_bound_in_skip_retry_and_exec(self):
        slot = {"count": 4, "slot": 2}
        locators = {"battle_active_confirm": self.locators["button"], "battle_idle": self.locators["guard"],
                    "raised": {"hand_state": "raised", "slot_hint": 328}}
        actions = [
            {"label": "选2/4", "tap": [398 / 1920, .875], "fixed_hand_slot": slot, "expect": ["battle_idle"],
             "skip_if": ["battle_active_confirm", "raised"], "prefer_skip": True},
            {"label": "确认", "tap": "battle_active_confirm", "expect": ["battle_active_confirm", "raised"],
             "retry_if": ["battle_idle", "raised"], "unless": ["raised"]},
        ]
        pick, confirm = relax_picture_guards(actions, locators)
        guard = "raised__raised_slot_standard_2_4"
        self.assertEqual(pick["skip_if"], [["battle_active_confirm", guard]])
        self.assertEqual(confirm["expect"], ["battle_active_confirm", guard])
        self.assertEqual(confirm["retry_if"], [["battle_idle", guard]])
        self.assertEqual(confirm["unless"], [guard])

    def test_explicit_red_slot_gate_keeps_the_phase_guard(self):
        locators = {
            "battle_countdown": {"countdown_layout": "battle"},
            "battle_active_confirm": self.locators["button"],
            "raised_slot": {"hand_slot_selected": {"count": 4, "slot": 2}},
            "show_prompt": {"text": ["展示"]},
            "discard_prompt": {"text": ["弃置"]},
        }
        actions = [
            {"label": label, "tap": "battle_active_confirm", "expect": [
                "battle_countdown", "battle_active_confirm", "raised_slot", prompt,
            ]}
            for label, prompt in (("展示手牌", "show_prompt"), ("弃置手牌", "discard_prompt"))
        ]
        resolved = relax_picture_guards(actions, locators)
        self.assertEqual(resolved, actions)

    def test_card_panel_countdowns_distinguish_their_control_rows(self):
        for expected, y in (("shared_pick", 515), ("shared_pick_response", 607),
                            ("option_dialog", 651),
                            ("single_row_picker", 702), ("single_row_picker_confirm", 721),
                            ("yingshi_reward", 749),
                            ("skill_choice", 765),
                            ("skill_modifier", 798),
                            ("field_card_picker", 884)):
            image = Image.new("RGB", (1920, 1080), (42, 33, 20))
            ImageDraw.Draw(image).rectangle((514, y, 1403, y + 12), fill=(214, 16, 33))
            frame = Frame(image)
            locators = load_locators({"panel": {"countdown_layout": expected}}, Path("."))
            self.assertEqual(response_countdown(frame)["layout"], expected)
            self.assertTrue(Screen(frame, None).match(locators["panel"]))

    def test_card_declaration_has_the_same_red_bar_as_a_single_row_picker(self):
        image = Image.new("RGB", (1920, 1080), (39, 32, 24))
        draw = ImageDraw.Draw(image)
        draw.rectangle((514, 721, 1403, 733), fill=(214, 16, 33))
        self.assertEqual(response_countdown(Frame(image))["layout"], "single_row_picker_confirm")
        for top in (338, 456, 574):
            for left in (222, 467, 764, 1009, 1254, 1499):
                draw.rectangle((left, top, left + 194, top + 81), fill=(158, 155, 147))
        frame = Frame(image)
        declaration = load_locators({"panel": {"countdown_layout": "card_declaration"}}, Path("."))["panel"]
        self.assertTrue(Screen(frame, None).match(declaration))

    def test_judgment_refresh_still_requires_the_upper_button(self):
        image = Image.new("RGB", (1920, 1080), (40, 35, 25))
        draw = ImageDraw.Draw(image)
        draw.rectangle((514, 672, 1403, 681), fill=(214, 16, 33))
        screen = SimpleNamespace(frame=Frame(image), match=lambda _: [True])
        reading, allowed = judgment_trigger(screen, CountdownRefresh(), "first", {})
        self.assertEqual(reading["control_row"], "lower")
        self.assertFalse(allowed)
        self.assertTrue(judgment_trigger(screen, CountdownRefresh(), "first", {}, row="lower")[1])
        draw.rectangle((514, 587, 1403, 596), fill=(214, 16, 33))
        self.assertFalse(judgment_trigger(screen, CountdownRefresh(), "first", {}, row="lower")[1])
        screen.match = lambda _: []
        timer = CountdownRefresh(lowest_fill=80)
        self.assertFalse(judgment_trigger(screen, timer, "next", {})[1])

    def test_lower_judgment_red_bar_is_distinct_from_upper_and_battle(self):
        locator = load_locators({
            "lower": {"countdown_layout": "judgment", "countdown_control_row": "lower"},
        }, Path("."))["lower"]
        for y, matches in ((672, True), (587, False), (789, False)):
            with self.subTest(y=y):
                image = Image.new("RGB", (1920, 1080), (40, 35, 25))
                ImageDraw.Draw(image).rectangle((514, y, 1403, y + 9), fill=(214, 16, 33))
                self.assertEqual(bool(Screen(Frame(image), None).match(locator)), matches)

    def test_kirin_picker_requires_the_panel_and_the_requested_mount(self):
        locators = {
            "kirin_mount_panel": self.locators["guard"],
            "kirin_plus_one_present": {"region": [.4, .3, .5, .4], "min_brightness": .5},
        }
        [action] = relax_picture_guards([{
            "label": "弃置+1马", "tap": [.47, .46],
            "expect": ["kirin_mount_panel", "kirin_plus_one_present"],
        }], locators)
        self.assertEqual(action["expect"], ["kirin_mount_panel", "kirin_plus_one_present"])

    def test_trustee_overlay_is_clicked_once_until_it_disappears(self):
        overlay = TextMatch("托管中", (50, 42, 72, 48))
        battle = TextMatch("局内", (89, 4, 94, 11))
        locators = {"battle_plus": {"text": ["局内"]}, "battle_trustee": {"text": ["托管中"]}}
        replay = self.make_replay([])
        visible = Screen(self.device.frame, OcrStub([overlay, battle]))
        self.assertTrue(replay.dismiss_trustee(visible, locators))
        self.assertTrue(replay.dismiss_trustee(visible, locators))
        self.assertEqual(self.device.taps, [overlay.center])
        self.assertFalse(replay.dismiss_trustee(Screen(self.device.frame, OcrStub([battle])), locators))
        self.assertTrue(replay.dismiss_trustee(visible, locators))
        self.assertEqual(self.device.taps, [overlay.center, overlay.center])

    def test_reconnect_overlay_blocks_replay_and_taps_only_the_confirmed_button_once(self):
        request = TextMatch("再试一次", (35, 12, 65, 20))
        retry = TextMatch("重连按钮", (60, 42, 85, 50))
        pending = TextMatch("正在重连", (31, 12, 70, 20))
        locators = {
            "battle_network_request": {"text": [request.text]},
            "battle_network_retry": {"text": [retry.text]},
            "battle_network_wait": {"text": [pending.text]},
        }
        replay = self.make_replay([])
        screen = lambda *words: Screen(self.device.frame, OcrStub(words))
        self.assertFalse(replay.handle_battle_reconnect(screen(retry), locators))
        self.assertTrue(replay.handle_battle_reconnect(screen(request), locators))
        for _ in range(2):
            self.assertTrue(replay.handle_battle_reconnect(screen(request, retry), locators))
        self.assertEqual(self.device.taps, [retry.center])
        self.assertTrue(replay.handle_battle_reconnect(screen(pending), locators))
        self.assertFalse(replay.handle_battle_reconnect(screen(), locators))

    def test_cyan_prompt_ignores_countdown_and_distinguishes_next_text(self):
        def prompt(background, box=None):
            image = Image.new("RGB", (40, 16), background)
            if box:
                ImageDraw.Draw(image).rectangle(box, fill=(85, 170, 164))
            return image

        first = (4, 3, 11, 12)
        second = (22, 3, 29, 12)
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            prompt((187, 16, 10), first).save(directory / "text.png")
            glyphs = {"region": [0, 0, 1, 1], "template": "text.png", "cyan_text": True, "max_distance": .31}
            presence = {"region": [0, 0, 1, 1], "cyan_text": .08}
            locators = load_locators({"name": glyphs, "presence": presence}, directory)
            changed_bar = Screen(Frame(prompt((30, 23, 17), first)), None)
            next_prompt = Screen(Frame(prompt((187, 16, 10), second)), None)
            idle = Screen(Frame(prompt((187, 16, 10))), None)
            self.assertTrue(changed_bar.match(locators["name"]))
            self.assertTrue(next_prompt.match(locators["presence"]))
            self.assertFalse(next_prompt.match(locators["name"]))
            self.assertFalse(idle.match(locators["presence"]))

    def test_automatic_judgment_can_skip_a_wait_only_step(self):
        self.locators["later"] = {"text": ["闪电"]}
        action = {"label": "兵粮寸断判定", "expect": ["button"], "skip_if": ["later"], "prefer_skip": True}
        validate_actions([action], self.locators)
        replay = self.make_replay([TextMatch("闪电", (10, 10, 20, 20))])
        replay.perform([action], self.locators)
        self.assertTrue(replay.action_timings[0]["skipped"])
        self.assertEqual(self.device.taps, [])

    def assert_rejected(self, replay):
        clock = SimpleNamespace(monotonic=iter((0.0, 0.0, 1.0, 1.0)).__next__)
        with patch("qibusha.replay.time", clock), self.assertRaisesRegex(ReplayError, "确认出牌"):
            replay.perform([self.action], self.locators)
        self.assertEqual(self.device.taps, [])
        self.assertEqual(replay.action_timings[0]["validation_wait_ms"], 1000)
        self.assertIsNone(replay.action_timings[0]["input"])

    def test_mismatched_picture_guard_does_not_click_matching_text(self):
        self.locators["guard"]["template"] = Image.new("RGB", (20, 20), "red")
        self.assert_rejected(self.make_replay([self.button]))

    def test_observer_reports_missing_guard_then_timeout_without_input(self):
        events = []
        replay = self.make_replay([])
        replay.observe = events.append
        with self.assertRaises(ReplayError):
            replay.perform([self.action | {"timeout": .52}], self.locators)
        self.assertEqual([events[0]["state"], events[-1]["state"]], ["waiting", "timeout"])
        self.assertEqual(events[-1]["missing"], ("button",))
        self.assertIs(events[-1]["frame"], self.device.frame.image)
        self.assertEqual(self.device.taps, [])

    def test_observer_reports_the_dispatched_point(self):
        events = []
        replay = self.make_replay([self.button])
        replay.observe = events.append
        replay.perform([self.action], self.locators)
        self.assertEqual([event["state"] for event in events], ["waiting", "sent"])
        self.assertEqual(events[-1]["points"], (self.button.center,))
        self.assertEqual(replay.action_timings[0]["input_points"], (self.button.center,))

    def test_multiple_matching_buttons_do_not_click(self):
        second_button = TextMatch("确定", (68, 30, 88, 38))
        self.assert_rejected(self.make_replay([self.button, second_button]))

    def test_missing_template_skips_hand_and_ocr(self):
        self.locators["hand"] = {"hand_template": None}
        self.action["expect"] = ["button", "hand", "guard"]
        with patch("qibusha.replay.Screen.match", return_value=()) as match:
            self.assert_rejected(self.make_replay([self.button]))
        self.assertEqual(match.call_args_list, [call(self.locators["guard"])])

    def test_matching_guard_and_unique_button_send_one_click(self):
        replay = self.make_replay([self.button])
        replay.perform([self.action], self.locators)
        self.assertEqual(self.device.taps, [(42, 46)])
        self.assertEqual(replay.action_timings[0]["input"], "tap")
        self.assertIsNone(replay.action_timings[0]["input_interval_ms"])
        self.assertIsNone(replay.action_timings[0]["within_target"])

    def make_swipe(self):
        return {
            "label": "观星移牌",
            "expect": ["guard"],
            "swipe": {"start": [0.75, 0.5], "end": [0.25, 0.8], "milliseconds": 520},
            "timeout": 0.1,
            "settle": 0,
        }

    def test_swipe_scales_points_and_passes_duration(self):
        action = self.make_swipe()
        validate_actions([action], self.locators)
        self.make_replay([]).perform([action], self.locators)
        self.assertEqual(self.device.swipes, [((75, 40), (25, 64), 520)])
        self.assertEqual(self.device.taps, [])

    def test_swipe_requires_current_guard(self):
        self.locators["guard"]["template"] = Image.new("RGB", (20, 20), "red")
        clock = SimpleNamespace(monotonic=iter((0.0, 0.0, 1.0, 1.0)).__next__)
        with patch("qibusha.replay.time", clock), self.assertRaises(ReplayError):
            self.make_replay([]).perform([self.make_swipe()], self.locators)
        self.assertEqual(self.device.swipes, [])

    def test_only_required_button_phase_changes_shorten_settle(self):
        current = {"expect": ["battle_disabled_confirm", "target"]}
        following = {"expect": ["battle_active_confirm", "target"]}
        self.assertEqual(battle_settle_delay(current, following, 0.45), 0)
        self.assertEqual(battle_settle_delay(following, current, 0.45), 0)
        following["skip_if"] = ["skill_already_processed"]
        self.assertEqual(battle_settle_delay(current, following, 0.45), 0.45)
        del following["skip_if"]
        following["expect_any"] = [["battle_disabled_confirm", "another_target"]]
        self.assertEqual(battle_settle_delay(current, following, 0.45), 0.45)

    def test_swipe_can_start_from_a_unique_current_anchor(self):
        action = self.make_swipe()
        action["swipe"]["start"] = "button"
        with self.assertRaises(ValueError):
            validate_actions([action], self.locators)
        action["expect"].append("button")
        validate_actions([action], self.locators)
        replay = self.make_replay([self.button])
        replay.perform([action], self.locators)
        self.assertEqual(self.device.swipes, [((42, 46), (25, 64), 520)])
        replay.ocr.words.append(TextMatch("确定", (12, 22, 32, 30)))
        with self.assertRaises(ReplayError):
            replay.perform([action], self.locators)
        self.assertEqual(len(self.device.swipes), 1)

    def test_success_records_failed_frames_and_first_button_hit_without_extra_matches(self):
        button = "battle_active_confirm"
        locators = self.locators | {button: self.locators["button"]}
        action = self.action | {"tap": button, "expect": [button, "guard"]}
        replay = self.make_replay([self.button])
        frames = [self.device.frame] * 3

        def wait(read, **_kwargs):
            for index, frame in enumerate(frames):
                screen = Screen(frame, replay.ocr)
                replay.last_screen = screen
                expected = screen.match(locators[button])
                hits = {id(locators[button]): expected if index else (),
                        id(locators["guard"]): expected if index == 2 else ()}
                with patch.object(screen, "match", side_effect=lambda locator: hits[id(locator)]) as match:
                    point = read(screen)
                    self.assertEqual(match.call_count, 1 if index == 0 else 2)
                if point is not None:
                    return point
            self.fail("回放未到成功帧")

        # Screen 构造也从同一个时钟取时间。这里用其值模拟三帧的读取时刻。
        clock = iter((0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5))
        with patch.object(replay, "wait", side_effect=wait), patch("qibusha.replay.perf_counter", clock.__next__):
            replay.perform([action], locators)

        history = replay.action_timings[0]["guard_wait"]
        self.assertEqual(history["last_missing"], ["guard"])
        self.assertEqual(history["first_failed_ms"], 150)
        self.assertEqual(history["last_failed_ms"], 250)
        self.assertEqual(history["first_hits_ms"], {button: 250})
        self.assertEqual(self.device.taps, [self.button.center])

    def test_input_intervals_measure_dispatch_to_dispatch(self):
        replay = self.make_replay([self.button])
        clock = SimpleNamespace(now=0.0)
        clock.monotonic = lambda: clock.now
        dispatched = []

        def capture():
            clock.now += 0.0625
            return self.device.frame

        def tap(point):
            dispatched.append(clock.now)
            clock.now += 0.125

        def swipe(start, end, milliseconds):
            dispatched.append(clock.now)
            clock.now += 0.3125

        def delay(seconds):
            clock.now += seconds

        actions = [
            self.action | {"settle": 0.8125},
            self.make_swipe() | {"settle": 0.75},
            self.action,
        ]
        with (
            patch("qibusha.replay.time", clock),
            patch.object(self.device, "capture", capture),
            patch.object(self.device, "tap", tap),
            patch.object(self.device, "swipe", swipe),
            patch.object(replay, "delay", delay),
        ):
            replay.perform(actions, self.locators)

        self.assertEqual(dispatched, [0.0625, 1.0625, 2.1875])
        self.assertEqual([item["validation_wait_ms"] for item in replay.action_timings], [62.5] * 3)
        self.assertEqual([item["input"] for item in replay.action_timings], ["tap", "swipe", "tap"])
        self.assertEqual([item["input_duration_ms"] for item in replay.action_timings], [125, 312.5, 125])
        self.assertEqual([item["input_interval_ms"] for item in replay.action_timings], [None, 1000, 1125])
        self.assertEqual([item["within_target"] for item in replay.action_timings], [None, True, False])
        self.assertEqual([item["assistant_interval_ms"] for item in replay.action_timings], [None, 1000, 1125])
        self.assertEqual([item.get("previous_input_duration_ms") for item in replay.action_timings], [None, 125, 312.5])
        self.assertEqual([item.get("assistant_after_input_ms") for item in replay.action_timings], [None, 875, 812.5])

    def test_client_wait_excludes_only_consecutive_unavailable_frames(self):
        timing = InputTiming()
        first = {}
        timing.dispatch(first, 0.0)
        self.assertEqual(first, {})
        locators = {"battle_plus": "battle", "battle_active_confirm": "confirm"}
        screen = SimpleNamespace(frame=self.device.frame, match=lambda key: key == "battle")
        with patch("qibusha.replay.response_countdown", side_effect=(None, None, None, {"layout": "battle"}, None, None)):
            for sampled_at in (.125, .625, 1.5, 2.0, 2.125, 2.375):
                timing.observe(screen, sampled_at, locators, actionable=False)
        timing.observe(screen, 2.5, locators, actionable=True)
        result = {}
        timing.dispatch(result, 2.75)
        self.assertEqual(result["input_interval_ms"], 2750)
        self.assertEqual(result["client_wait_ms"], 750)
        self.assertEqual(result["assistant_interval_ms"], 2000)

        next_result = {}
        timing.dispatch(next_result, 3.125)
        self.assertEqual(next_result["client_wait_ms"], 0)
        self.assertEqual(next_result["assistant_interval_ms"], 375)

    def test_wait_for_nullification_with_red_bar_is_client_time_until_a_button_is_available(self):
        timing = InputTiming()
        timing.dispatch({}, 0.0)
        locators = {"battle_plus": "battle", "battle_active_confirm": "confirm",
                    "battle_wait_nullification": "please_wait"}
        waiting = SimpleNamespace(frame=self.device.frame, match=lambda key: key in {"battle", "please_wait"})
        ready = SimpleNamespace(frame=self.device.frame, match=lambda key: key in {"battle", "please_wait", "confirm"})
        red_only = SimpleNamespace(frame=self.device.frame, match=lambda key: key == "battle")
        with patch("qibusha.replay.response_countdown", return_value={"layout": "battle"}):
            timing.observe(waiting, .25, locators, actionable=False)
            timing.observe(waiting, .75, locators, actionable=False)
            timing.observe(ready, .875, locators, actionable=False)
            timing.observe(waiting, 1.0, locators, actionable=False)
            timing.observe(red_only, 1.25, locators, actionable=False)
            timing.observe(waiting, 1.5, locators, actionable=False)
            timing.observe(waiting, 1.75, locators, actionable=True)
        result = {}
        timing.dispatch(result, 1.875)
        self.assertEqual(result["client_wait_ms"], 500)
        self.assertEqual(result["assistant_interval_ms"], 1375)

    def test_readonly_reveal_wait_ends_when_a_control_appears(self):
        for layout, control in (("single_row_picker", "battle_active_confirm"),
                                ("battle", "battle_cancel_button")):
            with self.subTest(layout=layout, control=control):
                timing = InputTiming()
                timing.dispatch({}, 0)
                locators = {"battle_plus": "battle", control: "control", "battle_readonly_reveal": "reveal"}
                visible = {"battle", "reveal"}
                screen = SimpleNamespace(frame=self.device.frame, match=lambda key: key in visible)
                with patch("qibusha.replay.response_countdown", return_value={"layout": layout}):
                    timing.observe(screen, .125, locators, actionable=False)
                    timing.observe(screen, .625, locators, actionable=False)
                    visible.add("control")
                    timing.observe(screen, .75, locators, actionable=False)
                result = {}
                timing.dispatch(result, 1)
                self.assertEqual(result["client_wait_ms"], 500)
                self.assertEqual(result["assistant_interval_ms"], 500)

    def test_shared_picker_wait_excludes_only_frames_with_opponent_prompt(self):
        timing = InputTiming()
        timing.dispatch({}, 0)
        locators = {"battle_plus": "battle", "battle_shared_pick_opponent_wait": "opponent"}
        active = SimpleNamespace(frame=self.device.frame, match=lambda name: name == "battle")
        passive = SimpleNamespace(frame=self.device.frame, match=lambda name: name in {"battle", "opponent"})
        with patch("qibusha.replay.response_countdown", return_value={"layout": "shared_pick"}):
            timing.observe(active, .125, locators, actionable=False)
            timing.observe(passive, .25, locators, actionable=False)
            timing.observe(passive, .75, locators, actionable=False)
            timing.observe(active, .875, locators, actionable=False)
            timing.observe(active, 1.125, locators, actionable=False)
        result = {}
        timing.dispatch(result, 1.25)
        self.assertEqual(result["client_wait_ms"], 500)
        self.assertEqual(result["assistant_interval_ms"], 750)

    def test_rescue_cancel_waits_for_a_new_bar_and_available_cancel(self):
        tracker = CountdownRefresh(layout="battle")
        locators = {"guide_cancel": "cancel", "battle_active_confirm": "confirm",
                    "battle_wait_nullification": "opponent_wait"}
        visible = {"cancel"}
        screen = SimpleNamespace(frame=self.device.frame, match=lambda key: (key,) if key in visible else ())
        reading = {"layout": "battle", "fill_percent": 100}
        with patch("qibusha.replay.response_countdown", side_effect=lambda frame: reading):
            def trigger(mode="next"):
                return rescue_trigger(screen, tracker, mode, locators)[1]

            visible.add("confirm")
            self.assertIsNone(trigger("first"))
            visible.remove("confirm")
            visible.add("opponent_wait")
            self.assertIsNone(trigger("first"))
            visible.remove("opponent_wait")
            self.assertIsNotNone(trigger("first"))
            tracker.submitted(reading)
            self.assertIsNone(trigger())
            self.assertIsNone(trigger())
            reading = {"layout": "battle", "fill_percent": 92}
            self.assertIsNone(trigger())
            reading = {"layout": "battle", "fill_percent": 98}
            self.assertIsNotNone(trigger())
            tracker.submitted(reading)
            visible.clear()
            self.assertIsNone(trigger())
            self.assertIsNone(trigger())
            visible.add("cancel")
            reading = {"layout": "battle", "fill_percent": 87}
            self.assertIsNotNone(trigger())

    def test_rescue_countdown_validation_requires_first_and_fixed_cancel(self):
        locators = {"guide_cancel", "battle_active_confirm", "old_card_patch"}
        first = {"label": "第一次取消", "tap": "guide_cancel", "expect": ["guide_cancel"],
                 "rescue_countdown": "first"}
        following = {**first, "label": "第二次取消", "rescue_countdown": "next"}
        validate_actions([first, following], locators)
        with self.assertRaises(ValueError):
            validate_actions([following], locators)
        with self.assertRaises(ValueError):
            validate_actions([{**first, "expect": ["guide_cancel", "old_card_patch"]}], locators)

    def test_response_card_uses_the_fixed_slot_only_after_a_new_bar(self):
        slot = {"slot": 4, "count": 6}
        locators = {"guide_cancel": "cancel", "battle_active_confirm": "confirm"}
        visible = {"cancel"}
        screen = SimpleNamespace(
            frame=self.device.frame,
            match=lambda key: (key,) if key == {"hand_slot_ready": slot} and "card" in visible
            or isinstance(key, str) and key in visible else (),
        )
        old_bar = {"layout": "battle", "fill_percent": 92}
        refreshed_bar = {"layout": "battle", "fill_percent": 100}
        tracker = CountdownRefresh(layout="battle")
        tracker.submitted(old_bar)
        with patch("qibusha.replay.response_countdown", side_effect=[old_bar, refreshed_bar, refreshed_bar]):
            visible.add("card")
            self.assertIsNone(rescue_trigger(screen, tracker, "next", locators, hand_slot=slot)[1])
            visible.remove("card")
            self.assertIsNone(rescue_trigger(screen, tracker, "next", locators, hand_slot=slot)[1])
            visible.add("card")
            point = rescue_trigger(screen, tracker, "next", locators, hand_slot=slot)[1]
            self.assertEqual(point, self.device.frame.point((775 / 1920, 945 / 1080)))

    def test_fixed_wait_is_removed_only_if_every_branch_needs_a_new_panel(self):
        screen = SimpleNamespace(match=lambda locator: locator == "current")
        locators = {"battle_idle": "current", "judgment_upper_confirm": "upper", "guide_snatch_title": "picker"}
        current = {"expect": ["portrait"]}
        following = {"expect": ["judgment_upper_confirm"], "expect_any": [["guide_snatch_title", "target"]]}
        timing = {"before_input": screen, "locators": locators}
        self.assertEqual(battle_settle_delay(current, following, .8, **timing), 0)
        following["expect_any"].append(["battle_idle", "target"])
        self.assertEqual(battle_settle_delay(current, following, .8, **timing), .8)

    def test_settle_is_shortened_only_when_all_automatic_branches_require_a_new_frame(self):
        button = {"text": ["确定"]}
        hand = {"hand_slot_selected": {"count": 3, "slot": 2}}
        locators = {"battle_active_confirm": button, "battle_idle": {"text": ["出牌"]}, "new_slot": hand}
        screen = Screen(self.device.frame, OcrStub([self.button]))
        current = {"expect": ["battle_active_confirm"]}
        following = {"expect": ["battle_idle"], "skip_if": [["battle_active_confirm", "new_slot"]]}
        timing = {"before_input": screen, "locators": locators}
        self.assertEqual(battle_settle_delay(current, following, .30, **timing), 0)
        following["skip_if"] = [["battle_active_confirm"]]
        self.assertEqual(battle_settle_delay(current, following, .30, **timing), .30)

    def test_native_green_button_can_end_a_fixed_settle(self):
        green = {"region": (.2, .2, .8, .8), "green_button": .25}
        current = {"expect": ["picker"]}
        following = {"expect": ["picker", "confirm"]}
        locators = {"picker": {"text": ["选牌"]}, "confirm": green}
        for color, expected in (((112, 112, 112), 0), ((72, 110, 62), .30)):
            screen = Screen(Frame(Image.new("RGB", (100, 100), color)), None)
            self.assertEqual(battle_settle_delay(current, following, .30, before_input=screen,
                                                  locators=locators), expected)

    def test_existing_trailing_slot_makes_the_next_drag_wait_for_a_new_frame(self):
        idle = self.locators["button"]
        old_tail = {"hand_slot_ready": {"slot": 4, "count": 4}}
        locators = {"battle_idle": idle, "old_tail": old_tail}
        current = {"expect": ["battle_idle"]}
        following = {"expect": ["battle_idle"], "unless": ["old_tail"]}
        screen = Screen(self.device.frame, OcrStub([self.button]))
        with patch("qibusha.replay.ready_hand_slot", return_value=True):
            self.assertEqual(battle_settle_delay(current, following, .27, before_input=screen, locators=locators), 0)

    def test_short_hand_fallback_can_also_require_a_new_frame(self):
        locators = {"battle_idle": self.locators["button"], "new_card_ready": {
            "region": (.05, .76, .13, .85), "template": Image.new("RGB", (16, 16), "red"),
        }}
        current = {"expect": ["battle_idle"]}
        following = {"expect": ["battle_idle", "new_slot"], "expect_any": [["battle_idle", "new_card_ready"]]}
        locators["new_slot"] = {"hand_slot_ready": {"slot": 6, "count": 6}}
        screen = Screen(self.device.frame, OcrStub([self.button]))
        self.assertEqual(battle_settle_delay(current, following, .27, before_input=screen, locators=locators), 0)

    def test_missing_local_settlement_allows_earlier_rescue_polling(self):
        button = {"text": ["确定"]}
        result = {"region": (.1, .1, .3, .3), "template": Image.new("RGB", (20, 20), "red")}
        locators = {"battle_active_confirm": button, "guide_cancel": button, "g93_victory_mvp": result}
        screen = Screen(self.device.frame, OcrStub([self.button]))
        current = {"expect": ["battle_active_confirm"]}
        following = {"expect": ["guide_cancel"], "rescue_countdown": "first", "skip_if": ["g93_victory_mvp"]}
        self.assertEqual(battle_settle_delay(current, following, .54, before_input=screen, locators=locators), 0)

    def test_local_death_removes_settle_only_when_all_old_frame_branches_miss(self):
        button = {"text": ["确定"]}
        dead = "g95_dongzhuo_dead_state_prompt"
        old_pixel = (25, 30, 35)
        local_patch = {"region": (.1, .1, .3, .3), "template": Image.new("RGB", (20, 20), "red")}
        locators = {"battle_active_confirm": button, "battle_disabled_confirm": {"text": ["灰确定"]},
                    dead: local_patch}
        current = {"expect": ["battle_active_confirm"]}
        following = {"expect": ["battle_disabled_confirm"], "skip_if": [dead]}
        screen = Screen(self.device.frame, OcrStub([self.button]))
        timing = {"before_input": screen, "locators": locators}
        self.assertEqual(battle_settle_delay(current, following, .54, **timing), 0)
        following["skip_if"] = [[dead], ["battle_active_confirm"]]
        self.assertEqual(battle_settle_delay(current, following, .54, **timing), .54)
        following["skip_if"] = [dead]
        locators[dead] = {**local_patch, "template": Image.new("RGB", (20, 20), old_pixel)}
        self.assertEqual(battle_settle_delay(current, following, .54, **timing), .54)

    def test_missing_whole_screen_template_does_not_shorten_settle(self):
        button = {"text": ["确定"]}
        locators = {"battle_active_confirm": button, "battle_disabled_confirm": {"text": ["灰确定"]},
                    "mvp": {"region": (0, 0, 1, 1), "template": Image.new("RGB", (20, 20), "red")}}
        screen = Screen(self.device.frame, OcrStub([self.button]))
        current = {"expect": ["battle_active_confirm"]}
        following = {"expect": ["battle_disabled_confirm"], "skip_if": ["mvp"]}
        self.assertEqual(battle_settle_delay(current, following, .54, before_input=screen, locators=locators), .54)

    def test_optional_input_skips_only_on_distinct_completed_screen(self):
        self.locators["next"] = self.locators["guard"].copy()
        self.locators["guard"]["template"] = Image.new("RGB", (20, 20), "red")
        action = self.action | {"skip_if": ["next"]}
        validate_actions([action], self.locators)
        replay = self.make_replay([])
        replay.perform([action], self.locators)
        self.assertTrue(replay.action_timings[0]["skipped"])
        self.assertIsNone(replay.action_timings[0]["input"])
        self.assertEqual(self.device.taps, [])
        with self.assertRaises(ValueError):
            validate_actions([self.action | {"skip_if": ["guard"]}], self.locators)

    def test_auto_skip_reuses_frame_and_input_requires_fresh_capture(self):
        self.locators["automatic"] = {"text": ["已自动处理"]}
        automatic = TextMatch("已自动处理", (5, 5, 10, 10))
        action = self.action | {"skip_if": ["automatic"], "prefer_skip": True}
        replay = self.make_replay([self.button, automatic])
        with patch.object(self.device, "capture", wraps=self.device.capture) as capture:
            replay.perform([action, self.action, self.action], self.locators)
        self.assertEqual(capture.call_count, 2)
        self.assertTrue(replay.action_timings[0]["skipped"])
        self.assertEqual(self.device.taps, [self.button.center, self.button.center])

    def test_stale_or_unmatched_reused_frame_requests_a_fresh_capture(self):
        replay = self.make_replay([])
        initial = replay.screen()
        for stale in (False, True):
            with self.subTest(stale=stale):
                initial.captured_at = 9.0 if stale else 9.95
                observations = []

                def read(screen):
                    observations.append(screen)
                    return None if screen is initial else "fresh"

                with (
                    patch("qibusha.replay.perf_counter", return_value=10.0),
                    patch.object(self.device, "capture", wraps=self.device.capture) as capture,
                ):
                    self.assertEqual(replay.wait(read, initial=initial), "fresh")
                self.assertEqual(capture.call_count, 1)
                self.assertEqual(observations, [replay.last_screen] if stale else [initial, replay.last_screen])

    def test_battle_polling_counts_screenshot_time_in_the_interval(self):
        for capture_seconds in (0.02, 0.13):
            with self.subTest(capture_seconds=capture_seconds):
                elapsed = 0.0
                captures = []

                def screen():
                    nonlocal elapsed
                    captures.append(elapsed)
                    elapsed += capture_seconds
                    return len(captures)

                def delay(seconds):
                    nonlocal elapsed
                    elapsed += seconds

                def now():
                    return elapsed

                replay = self.make_replay([])
                with (
                    patch.object(replay, "screen", side_effect=screen),
                    patch.object(replay, "delay", side_effect=delay),
                    patch("qibusha.replay.perf_counter", side_effect=now),
                    patch("qibusha.replay.time.monotonic", side_effect=now),
                ):
                    self.assertEqual(replay.wait(lambda image: image if image > 1 else None,
                                                 interval=0.06, paced=True), 2)
                self.assertEqual(captures, [0.0, max(0.06, capture_seconds)])

    def test_wait_records_capture_and_guard_time_separately(self):
        clock = SimpleNamespace(now=0.0, frame=0)

        def capture():
            clock.now += .15
            clock.frame += 1
            return clock.frame

        def check(frame):
            clock.now += .03
            return "ready" if frame == 2 else None

        replay = self.make_replay([])
        metrics = {}
        with (
            patch.object(replay, "screen", side_effect=capture),
            patch("qibusha.replay.perf_counter", side_effect=lambda: clock.now),
            patch("qibusha.replay.time.monotonic", side_effect=lambda: clock.now),
        ):
            self.assertEqual(replay.wait(check, interval=.06, paced=True, metrics=metrics), "ready")
        self.assertEqual(metrics["frame_checks"], 2)
        self.assertAlmostEqual(metrics["capture_ms"], 300)
        self.assertAlmostEqual(metrics["guard_ms"], 60)

    def test_recording_input_status_counts_toward_the_settle_time(self):
        clock = SimpleNamespace(now=0.0)
        replay = self.make_replay([self.button])

        def update(event):
            if event["state"] == "sent":
                clock.now += .12

        replay.observe = update
        with (
            patch("qibusha.replay.time.monotonic", side_effect=lambda: clock.now),
            patch.object(replay, "delay") as delay,
        ):
            replay.perform([self.action | {"settle": .3}], self.locators)
        delay.assert_called_once()
        self.assertAlmostEqual(delay.call_args.args[0], .18)

    def test_optional_input_accepts_alternative_completed_screens(self):
        self.locators["final"] = self.locators["guard"].copy()
        self.locators["banner"] = self.locators["button"].copy()
        self.locators["guard"]["template"] = Image.new("RGB", (20, 20), "red")
        action = self.action | {"skip_if": [["banner"], ["final"]]}
        validate_actions([action], self.locators)
        replay = self.make_replay([])
        replay.perform([action], self.locators)
        self.assertTrue(replay.action_timings[0]["skipped"])
        self.assertEqual(self.device.taps, [])

    def test_alternate_target_layout_and_automatic_priority(self):
        self.locators["other_layout"] = self.locators["guard"].copy()
        self.locators["automatic"] = {"text": ["已自动发动"]}
        self.locators["guard"]["template"] = Image.new("RGB", (20, 20), "red")
        action = self.action | {"expect_any": [["other_layout", "button"]],
                                "skip_if": ["automatic"], "prefer_skip": True}
        validate_actions([action], self.locators)
        self.make_replay([self.button]).perform([action], self.locators)
        self.assertEqual(self.device.taps, [self.button.center])
        replay = self.make_replay([self.button, TextMatch("已自动发动", (2, 3, 4, 5))])
        replay.perform([action], self.locators)
        self.assertTrue(replay.action_timings[0]["skipped"])
        self.assertEqual(self.device.taps, [self.button.center])
        with self.assertRaises(ValueError):
            validate_actions([action | {"expect_any": [["other_layout"]]}], self.locators)

    def test_verified_failure_screen_requests_retry_without_input(self):
        self.locators["failed"] = self.locators["guard"].copy()
        self.locators["guard"]["template"] = Image.new("RGB", (20, 20), "red")
        action = self.action | {"retry_if": ["failed"]}
        validate_actions([action], self.locators)
        replay = self.make_replay([])
        with self.assertRaises(RetryStage):
            replay.perform([action], self.locators)
        self.assertTrue(replay.action_timings[0]["retry_requested"])
        self.assertEqual(self.device.taps, [])

    def test_swipe_rejects_invalid_or_mixed_operations(self):
        for key, value in (
            ("start", [-0.1, 0.5]), ("end", [0.75, 0.5]), ("milliseconds", True),
            ("milliseconds", 0), ("milliseconds", 3001),
        ):
            with self.subTest(key=key, value=value):
                action = self.make_swipe()
                action["swipe"][key] = value
                with self.assertRaises(ValueError):
                    validate_actions([action], self.locators)
        action = self.make_swipe() | {"tap": [0.5, 0.5]}
        with self.assertRaises(ValueError):
            validate_actions([action], self.locators)

    def test_trace_compiles_swipe_from_pixels(self):
        action = self.make_swipe()
        action["expect"] = ["battle_plus"]
        action["swipe"].update(start=[1440, 540], end=[480, 864])
        specification = {"frames": ".", "stage": 10, "title": "未敢忘国", "source": "示例", "steps": [action]}
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "trace.json"
            path.write_text(json.dumps(specification), encoding="utf-8")
            compiled = compile_trace(path)
        self.assertEqual(compiled["actions"][0]["swipe"], self.make_swipe()["swipe"])
