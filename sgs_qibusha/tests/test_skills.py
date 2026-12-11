"""核对技能库如何保留关卡的取牌顺序和固定槽。"""

from pathlib import Path
import unittest

from PIL import Image, ImageDraw

from qibusha.catalog import read_json
from qibusha.replay import Screen, load_locators, relax_picture_guards, retire_legacy_picture_guards
from qibusha.seats import resolve_seat_actions
from qibusha.skills import expand_skill_actions, skill_names
from qibusha.vision import Frame
from tools.refresh_live_references import applicable_templates


ROOT = Path(__file__).resolve().parents[1]


class SkillLibraryTests(unittest.TestCase):
    def test_qinzheng_recasts_only_when_the_peach_branch_has_no_wine(self):
        definitions = {}
        steps = expand_skill_actions([{
            "skill": "勤政续牌",
            "peach": "ui/stage9/s9_peach_heart_6_label.png",
            "chain": "ui/hand/card_chain_spade_j.png",
            "wine": "ui/hand/card_wine_diamond_9.png",
        }], 507, definitions)
        peach, confirm_peach, chain, recast, wine, confirm_wine = steps
        have_wine = ["battle_idle", wine["tap"]]
        for optional in (peach, confirm_peach, chain, recast):
            self.assertIn(have_wine, optional["skip_if"])
            self.assertTrue(optional["prefer_skip"])
        self.assertIn(peach["tap"], peach["expect"])
        self.assertIn("qinzheng_third_slot_raised", confirm_peach["expect"])
        self.assertEqual(recast["expect"], ["battle_recast", "qinzheng_chain_slot_raised"])
        self.assertEqual(confirm_wine["expect"], ["battle_active_confirm", "qinzheng_third_slot_raised"])
        self.assertNotIn("skip_if", confirm_wine)
        self.assertEqual(definitions[chain["tap"]]["slot_hint"], 139)

    def test_shangyi_and_duliang_use_their_lower_hand_only_picker(self):
        for skill, count in (("尚义", 2), ("督粮", 1)):
            with self.subTest(skill=skill):
                locators = {}
                take = {"label": "取得第一张牌", "target": "对手", "card": "闪",
                        "picker_slot": {"area": "hand", "slot": 1, "count": count, "layout": "single_row_lower"}}
                actions = expand_skill_actions([{"skill": skill, "take": [take]}], 486, locators)
                step, = resolve_seat_actions(actions, None)
                self.assertEqual(step["tap"], [335 / 1920, 496 / 1080])
                self.assertEqual(locators[step["expect"][0]], {
                    "countdown_layout": "judgment", "countdown_control_row": "lower",
                })

    def test_duliang_option_requires_both_buttons_and_maps_the_prescribed_option(self):
        for option, x in (("观看牌堆", 777), ("额外摸牌", 1135)):
            definitions = {}
            action, = expand_skill_actions([{"skill": "督粮选项", "option": option}], 488, definitions)
            self.assertEqual(action["tap"], [x / 1920, 705 / 1080])
            self.assertEqual(action["expect"][0], "battle_countdown")
            self.assertEqual(len(action["expect"][1:]), 2)
            self.assertTrue(all("green_button" in definitions[k] for k in action["expect"][1:]))

    def test_xiongluan_needs_the_target_outline_and_the_orange_confirm(self):
        roi = [.04, .50, .17, .55]
        definitions = {}
        select, confirm = expand_skill_actions([{"skill": "雄乱", "target": "曹操",
                                                "target_tap": [.10, .36], "target_outline": roi}], 483, definitions)
        self.assertEqual(select["skip_if"], confirm["expect"])
        button, outline = (definitions[name] for name in confirm["expect"])
        self.assertIn("orange_button", button)
        self.assertEqual(outline, {"region": roi, "selected_glow": .10})

    def test_jishe_chain_selects_the_prescribed_target_and_uses_the_standard_confirm(self):
        point = [685 / 1920, 202 / 1080]
        outline = [545 / 1920, 342 / 1080, 829 / 1920, 390 / 1080]
        definitions = {}
        select, confirm = expand_skill_actions([{
            "skill": "极奢横置", "target": "谋张角", "target_tap": point, "target_outline": outline,
        }], 495, definitions)
        self.assertEqual(select["tap"], point)
        disabled, unselected = select["expect"]
        self.assertEqual(disabled, "battle_disabled_confirm")
        self.assertEqual(definitions[unselected], {"region": outline, "unselected_glow": .10})
        active, selected = confirm["expect"]
        self.assertEqual(confirm["tap"], active)
        self.assertEqual(active, "battle_active_confirm")
        self.assertEqual(definitions[selected], {"region": outline, "selected_glow": .10})
        self.assertEqual(select["skip_if"], confirm["expect"])

    def test_zuilun_keeps_the_top_order_when_no_cards_are_awarded(self):
        definitions = {}
        step, = expand_skill_actions([{"skill": "罪论", "take": []}], 481, definitions)
        self.assertEqual(step["tap"], [960 / 1920, 803 / 1080])
        self.assertIn("green_button", definitions[step["expect"][0]])
        self.assertEqual(len(step["expect"][1:]), 3)
        self.assertTrue(all("min_brightness" in definitions[name] for name in step["expect"][1:]))

    def test_huisheng_waits_for_the_picker_layout_before_taking_the_last_card(self):
        definitions = {}
        choice, pick = expand_skill_actions([{"skill": "贿生", "slot": 4}], 480, definitions)
        self.assertEqual(pick["tap"], [1295 / 1920, 495 / 1080])
        self.assertEqual(choice["skip_if"], pick["expect"])
        self.assertEqual(definitions[choice["expect"][0]], {"countdown_layout": "single_row_picker_confirm"})
        self.assertEqual(definitions[pick["expect"][0]], {
            "countdown_layout": "judgment", "countdown_control_row": "lower",
        })

    def test_mumu_checks_the_filled_armor_slot_in_the_single_equipment_row(self):
        definitions = {}
        action, = expand_skill_actions([{"skill": "穆穆", "take": [{
            "label": "弃置藤甲", "target": "刘焉", "card": "黑桃2藤甲",
            "picker_slot": {"area": "equipment", "slot": "armor", "layout": "single_row"},
        }]}], 477, definitions)
        step, = resolve_seat_actions([action], None)
        self.assertEqual(step["tap"], [903 / 1920, 525 / 1080])
        self.assertEqual(definitions[step["expect"][0]], {"countdown_layout": "single_row_picker"})
        self.assertIn("min_brightness", definitions[step["expect"][1]])

    def test_wuyi_uses_the_requested_slash_row_and_its_own_timer(self):
        definitions = {}
        for card, row in (("普杀", 332), ("雷杀", 450), ("火杀", 568)):
            action, = expand_skill_actions([{"skill": "武翊", "card": card}], 474, definitions)
            self.assertEqual(action["tap"], [977 / 1920, row / 1080])
            self.assertEqual(definitions[action["expect"][0]], {"countdown_layout": "skill_choice"})
            self.assertIn("min_brightness", definitions[action["expect"][1]])
        with self.assertRaisesRegex(ValueError, "记录杀的种类"):
            expand_skill_actions([{"skill": "武翊", "card": "决斗"}], 474, definitions)

    def test_qingzheng_own_confirm_requires_the_requested_suit_outline(self):
        definitions = {}
        own = {"skill": "清正", "scope": "own", "suit": "方块"}
        opponent = {"skill": "清正", "scope": "opponent", "suit": "黑桃"}
        pick, confirm, discard = expand_skill_actions([own, opponent], 464, definitions)
        self.assertEqual(pick["tap"], [1190 / 1920, 638 / 1080])
        self.assertEqual(pick["skip_if"], confirm["expect"])
        self.assertEqual(discard["tap"], [646 / 1920, 316 / 1080])
        self.assertEqual(definitions[discard["expect"][0]], {"countdown_layout": "qingzheng"})

        im = Image.new("RGB", (1920, 1080), (35, 27, 17))
        draw = ImageDraw.Draw(im)
        draw.rectangle((1170, 819, 1326, 867), fill=(74, 86, 57))
        draw.rectangle((888, 820, 1032, 865), fill=(95, 108, 75))
        draw.rectangle((1016, 500, 1094, 537), fill=(225, 200, 167))
        draw.rectangle((514, 910, 1405, 919), fill=(220, 25, 30))
        screen = Screen(Frame(im.copy()), None)
        self.assertTrue(all(screen.match(definitions[name]) for name in pick["expect"]))
        self.assertFalse(all(screen.match(definitions[name]) for name in confirm["expect"]))
        draw.rectangle((985, 490, 990, 740), fill=(229, 175, 91))
        screen = Screen(Frame(im), None)
        self.assertTrue(all(screen.match(definitions[name]) for name in confirm["expect"]))
        self.assertTrue(screen.match(definitions[discard["expect"][0]]))

    def test_pojun_requires_each_preselected_slot_before_submit(self):
        armor = {"area": "equipment", "slot": "armor"}
        first = {"area": "hand", "slot": 1, "count": 2}
        second = {"area": "hand", "slot": 2, "count": 2}
        definitions = {}
        actions = expand_skill_actions([{"skill": "破军", "picks": [armor, second, first]}], 459, definitions)
        self.assertEqual([a["tap"] for a in actions], [[530 / 1920, 610 / 1080], [530 / 1920, 333 / 1080],
                                                       [335 / 1920, 333 / 1080], [960 / 1920, 795 / 1080]])
        previous_picks = [name for name in actions[-1]["expect"] if "selected_glow" in definitions[name]]
        self.assertEqual(len(previous_picks), 3)
        self.assertIn(previous_picks[0], actions[1]["expect"])
        self.assertIn(previous_picks[1], actions[2]["expect"])
        with self.assertRaisesRegex(ValueError, "槽位重复"):
            expand_skill_actions([{"skill": "破军", "picks": [first, first]}], 459, definitions)
        one_row = expand_skill_actions([{"skill": "破军", "picks": [first], "layout": "one_row"}],
                                       460, definitions)
        self.assertEqual(one_row[0]["tap"], [335 / 1920, 449 / 1080])
        self.assertEqual(one_row[-1]["tap"], [960 / 1920, 659 / 1080])
        self.assertEqual(definitions[one_row[0]["expect"][0]], {"countdown_layout": "single_row_picker_confirm"})

    def test_borrowed_sword_requires_both_distinct_targets_before_confirming(self):
        definitions = {
            "owner": {"region": [0.1, 0.5, 0.2, 0.6], "selected_glow": 0.10},
            "victim": {"region": [0.4, 0.2, 0.5, 0.3], "selected_glow": 0.10},
        }
        call = {
            "skill": "借刀杀人", "hand_slot": {"slot": 1, "count": 4},
            "weapon_owner": {"tap": [0.15, 0.4], "selected": "owner"},
            "slash_victim": {"tap": [0.45, 0.1], "selected": "victim"},
        }
        choose, owner, victim, confirm = expand_skill_actions([call], 357, definitions)
        self.assertEqual(choose["hand_slot"], {"slot": 1, "count": 4})
        self.assertIn("borrowed_sword_standard_1_4_raised", owner["expect"])
        self.assertIn("owner", victim["expect"])
        self.assertTrue({"owner", "victim", "battle_active_confirm"} <= set(confirm["expect"]))
        with self.assertRaises(ValueError):
            expand_skill_actions([{**call, "slash_victim": call["weapon_owner"]}], 357, definitions)

    def test_zhengnan_uses_remaining_choices_and_their_panel_positions(self):
        first = {"skill": "征南", "mode": "choose", "available": ["武圣", "当先", "制蛮"], "option": "当先"}
        second = {**first, "available": ["武圣", "制蛮"], "option": "武圣"}
        definitions = {}
        three, two = expand_skill_actions([first, second], 359, definitions)
        self.assertEqual(three["tap"], [960 / 1920, 705 / 1080])
        self.assertEqual(two["tap"], [760 / 1920, 705 / 1080])
        self.assertEqual(len(two["expect"]), 3)
        with self.assertRaises(ValueError):
            expand_skill_actions([{**second, "option": "当先"}], 359, definitions)

    def test_chongjian_collects_only_the_recorded_equipment(self):
        call = {"skill": "冲坚", "mode": "equipment", "target": "诸葛诞", "take": [
            {"slot": "weapon", "card": "方块A诸葛连弩"},
            {"slot": "plus_one", "card": "红桃K爪黄飞电"},
        ]}
        first, second, confirm = expand_skill_actions([call], 363, {})
        self.assertIn("chongjian_equipment_708_selected", second["expect"])
        self.assertEqual(first["tap"][0], 708 / 1920)
        self.assertEqual(second["tap"][0], 1103 / 1920)
        self.assertIn("chongjian_equipment_1103_selected", confirm["expect"])
        with self.assertRaises(ValueError):
            expand_skill_actions([{**call, "take": []}], 363, {})

    def test_zhanlie_confirms_after_each_requested_effect_is_selected(self):
        effects = ["目标+1", "伤害+1"]
        definitions = {}
        first, second, confirm = expand_skill_actions([{"skill": "战烈", "effects": effects}], 372, definitions)
        self.assertEqual(first["tap"][0], 669 / 1920)
        self.assertEqual(second["tap"][0], 1244 / 1920)
        self.assertIn("zhanlie_effect_669_423_selected", second["expect"])
        self.assertTrue({"zhanlie_effect_669_423_selected", "zhanlie_effect_1244_423_selected"}
                        <= set(confirm["expect"]))

    def test_field_move_checks_the_card_at_its_destination(self):
        definitions = {}
        move, confirm = expand_skill_actions([{
            "skill": "解围", "slot": "armor", "from_row": "top", "card": "黑桃2藤甲",
        }], 407, definitions)
        self.assertEqual(move["tap"], [560 / 1920, 351 / 1080])
        self.assertIn("field_move_armor_351_present", move["expect"])
        self.assertIn("field_move_armor_630_present", confirm["expect"])
        self.assertIn("field_move_confirm_822", confirm["expect"])
        remote_move, remote_confirm = expand_skill_actions([{
            "skill": "远谟", "slot": "plus_one", "from_row": "top", "card": "梅花5的卢",
        }], 409, definitions)
        self.assertEqual(remote_move["tap"], [980 / 1920, 280 / 1080])
        self.assertEqual(remote_confirm["tap"], [960 / 1920, 786 / 1080])
        self.assertIn("field_move_plus_one_547_present", remote_confirm["expect"])
        self.assertIn("field_move_card_picker_confirm_countdown", remote_move["expect"])

    def test_jianji_requires_the_hidden_hand_slot_and_both_target_seats(self):
        definitions = {name: {"selected_glow": .08} for name in ("self", "opponent")}
        call = {"skill": "间计", "card": "黑桃8杀", "hand_slot": {"slot": 1, "count": 3},
                "button": [.8, .86], "targets": [{"tap": [.93, .84], "selected": "self"},
                                                   {"tap": [.5, .18], "selected": "opponent"}]}
        _, choose, first, second, confirm = expand_skill_actions([call], 409, definitions)
        self.assertEqual(choose["hand_slot"], {"slot": 1, "count": 3})
        self.assertIn("jianji_standard_1_3_raised", first["expect"])
        self.assertIn("self", second["expect"])
        self.assertTrue({"self", "opponent", "battle_active_confirm"} <= set(confirm["expect"]))
        *_, reserve, submit = expand_skill_actions([
            {**call, "reserve_slot": {"slot": 4, "count": 4}},
        ], 409, definitions)
        self.assertEqual(reserve["hand_slot"], {"slot": 4, "count": 4})
        self.assertIn("pindian_active_confirm", submit["expect"])
        with self.assertRaisesRegex(ValueError, "手牌槽"):
            expand_skill_actions([{**call, "hand_slot": None}], 409, definitions)
        with self.assertRaisesRegex(ValueError, "最右侧"):
            expand_skill_actions([{**call, "reserve_slot": {"slot": 2, "count": 4}}], 409, definitions)

    def test_immediate_picker_skills_use_their_own_regions(self):
        cases = [
            ("突袭", {"area": "hand", "slot": 2, "count": 2, "layout": "single_row"}, (530, 525)),
            ("挑衅", {"area": "hand", "slot": 1, "count": 1}, (335, 363)),
            ("挑衅", {"area": "equipment", "slot": "armor"}, (530, 640)),
            ("焰洄", {"area": "hand", "slot": 3, "count": 5, "layout": "single_row_cancel"}, (725, 449)),
            ("寒冰剑", {"area": "equipment", "slot": "armor"}, (530, 640)),
            ("麒麟弓", {"area": "kirin_mount", "slot": "minus_one"}, (1098, 492)),
            ("麒麟弓", {"area": "kirin_mount", "slot": "plus_one", "layout": "single"}, (960, 492)),
            ("顺手牵羊", {"area": "judgment", "slot": 1}, (1217, 640)),
            ("反馈", {"area": "equipment", "slot": "weapon", "layout": "compact_equipment"}, (648, 500)),
            ("制蛮", {"area": "judgment", "slot": 1, "layout": "equipment_and_judgment"}, (708, 640)),
            ("贞烈", {"area": "hand", "slot": 1, "count": 3, "layout": "skill_table"}, (335, 333)),
            ("贞烈", {"area": "equipment", "slot": "weapon", "layout": "skill_table"}, (335, 610)),
            ("鞬出", {"area": "hand", "slot": 1, "count": 1, "layout": "skill_table"}, (335, 333)),
            ("鞬出", {"area": "equipment", "slot": "minus_one", "layout": "skill_table"}, (924, 610)),
        ]
        for name, slot, (x, y) in cases:
            with self.subTest(skill=name):
                locators = {}
                steps = expand_skill_actions([{"skill": name, "take": [
                    {"label": "取指定槽", "target": "目标角色", "card": "预定牌", "picker_slot": slot},
                ]}], 999, locators)
                [action] = resolve_seat_actions(steps, None)
                self.assertEqual(action["tap"], [x / 1920, y / 1080])
                self.assertEqual(len(steps), 1)
                self.assertEqual(len(steps[0]["expect"]), 2)

    def test_picker_play_waits_for_own_hand_and_does_not_toggle_an_already_chosen_target(self):
        locators = {"enemy": {"selected_glow": .07}}
        actions = expand_skill_actions([{
            "skill": "过河拆桥",
            "play": {"hand_slot": {"slot": 3, "count": 3}, "target_tap": [.64, .16], "target_selected": "enemy"},
            "take": [{"label": "拆第二张", "target": "刘备", "card": "方块J闪",
                      "picker_slot": {"area": "hand", "slot": 2, "count": 3}}],
        }], 415, locators)
        select, target, confirm, take = actions
        self.assertIn("battle_idle", select["expect"])
        self.assertIn("play_picker_standard_3_3_raised", target["expect"])
        self.assertEqual(target["skip_if"], confirm["expect"])
        self.assertEqual(take["picker_slot"], {"area": "hand", "slot": 2, "count": 3})

    def test_spear_accepts_the_shifted_neighbor_once_both_materials_are_raised(self):
        locators = {"liushan": {"selected_glow": .07}}
        _, _, _, choose_target, confirm = expand_skill_actions([{
            "skill": "丈八蛇矛", "count": 7, "cards": [{"slot": 4, "card": "方块5闪"}, {"slot": 5, "card": "方块6闪"}],
            "target": "刘禅", "target_selected": "liushan", "button": [.8, .86], "target_tap": [.47, .18],
        }], 425, locators)
        neighbor = "spear_standard_7_5_raised_next_to_4"
        self.assertEqual(locators[neighbor]["hand_slot_selected"]["group_start"], 4)
        self.assertIn(neighbor, choose_target["expect_any"][0])
        self.assertTrue({neighbor, "spear_standard_7_4_raised", "liushan"} <= set(confirm["expect_any"][0]))

    def test_picker_skills_reject_missing_or_illegal_selections(self):
        bad_calls = [
            {"skill": "突袭"},
            {"skill": "麒麟弓", "take": []},
            {"skill": "突袭", "take": [
                {"label": "取防具", "target": "目标角色", "card": "防具", "picker_slot": {"area": "equipment", "slot": "armor"}},
            ]},
            {"skill": "麒麟弓", "take": [
                {"label": "弃手牌", "target": "目标角色", "card": "背牌", "picker_slot": {"area": "hand", "slot": 1, "count": 1}},
            ]},
        ]
        for call in bad_calls:
            with self.subTest(call=call), self.assertRaisesRegex(ValueError, "第999关"):
                expand_skill_actions([call], 999, {})

    def test_occupied_regions_stay_inside_the_exposed_picker_slots(self):
        locators = {}
        calls = [{"skill": "突袭", "take": [{"label": "摸目标的背面手牌", "target": "目标角色", "card": "背牌",
                   "picker_slot": {"area": "hand", "slot": slot, "count": 20, "layout": "single_row"}}]}
                 for slot in (10, 11)]
        first, second = expand_skill_actions(calls, 999, locators)
        first_box = locators[first["expect"][1]]["region"]
        second_box = locators[second["expect"][1]]["region"]
        self.assertLess(first_box[2], second_box[0])

    def test_double_sword_requires_explicit_choice_and_uses_native_skill_name(self):
        with self.assertRaisesRegex(ValueError, "须明确是否发动"):
            expand_skill_actions([{"skill": "雌雄双股剑"}], 293, {})
        for activate, point in ((True, (904, 712)), (False, (1299, 713))):
            with self.subTest(activate=activate):
                definitions = {}
                raw = expand_skill_actions([{"skill": "雌雄双股剑", "activate": activate}], 293, definitions)
                [action] = resolve_seat_actions(raw, None)
                self.assertEqual(action["tap"], [point[0] / 1920, point[1] / 1080])
                definition = load_locators(definitions, ROOT / "data")["weapon_double_sword_offer_text"]
                board = Image.new("RGB", (1920, 1080), (42, 35, 25))
                self.assertFalse(Screen(Frame(board), None).match(definition))
                board.paste(definition["template"], (593, 769))
                self.assertTrue(Screen(Frame(board), None).match(definition))

    def test_live_reference_refresh_preserves_shared_weapon_skill_locator(self):
        locators = {}
        [action] = expand_skill_actions([{"skill": "雌雄双股剑", "activate": True}], 293, locators)
        locators["old_picture"] = {"template": "video.png", "region": [.4, .7, .5, .75]}
        action["auxiliary"] = ["old_picture"]
        self.assertEqual(dict(applicable_templates({"locators": locators}, [action])),
                         {"old_picture": {"确认发动雌雄双股剑"}})

    def test_guose_records_the_distinct_use_and_remove_options(self):
        for mode, x in (("使用乐不思蜀", 583), ("移除乐不思蜀", 999)):
            with self.subTest(mode=mode):
                definitions = {}
                [action] = expand_skill_actions([{"skill": "国色", "mode": mode}], 293, definitions)
                self.assertEqual(action["tap"], [x / 1920, 696 / 1080])
                self.assertEqual(set(action["expect"]) - {"battle_countdown"}, set(definitions))
        with self.assertRaisesRegex(ValueError, "须写明使用或移除"):
            expand_skill_actions([{"skill": "国色"}], 293, {})

    def test_wugu_uses_centered_public_reward_slots(self):
        definitions = {}
        [action] = expand_skill_actions([{"skill": "五谷丰登", "slot": 1, "count": 4,
                                         "card": "红桃2火攻"}], 299, definitions)
        self.assertEqual(action["tap"], [675 / 1920, 360 / 1080])
        self.assertEqual(definitions[action["expect"][0]], {"countdown_layout": "shared_pick"})
        with self.assertRaisesRegex(ValueError, "展示牌总数"):
            expand_skill_actions([{"skill": "五谷丰登", "slot": 5, "count": 4, "card": "火攻"}], 299, {})

    def test_qimou_uses_its_orange_confirmation(self):
        definitions = {}
        [action] = expand_skill_actions([{"skill": "奇谋", "cost": 1}], 326, definitions)
        self.assertEqual(action["tap"], [904 / 1920, 712 / 1080])
        self.assertIn("orange_button", definitions[action["expect"][1]])
        with self.assertRaisesRegex(ValueError, "1点体力"):
            expand_skill_actions([{"skill": "奇谋", "cost": 2}], 326, {})

    def test_kuanggu_requires_each_draw_prompt_and_distinguishes_consecutive_draws(self):
        definitions = {}
        first, second = expand_skill_actions([
            {"skill": "狂骨", "option": "摸1张牌", "prior_hand": 0},
            {"skill": "狂骨", "option": "摸1张牌", "prior_hand": 1},
        ], 326, definitions)
        self.assertEqual(first["tap"], [0.5, 703 / 1080])
        self.assertEqual(first["expect"][:-1], second["expect"][:-1])
        self.assertIn("max_brightness", definitions[first["expect"][-1]])
        self.assertIn("min_brightness", definitions[second["expect"][-1]])
        with self.assertRaisesRegex(ValueError, "明确选择"):
            expand_skill_actions([{"skill": "狂骨"}], 326, {})

    def test_guanxing_uses_the_deck_red_bar_and_checks_each_placed_card(self):
        definitions = {}
        first, second, confirm = expand_skill_actions([{
            "skill": "观星", "layout": "finish", "columns": 3,
            "bottom": [{"column": 2, "card": "方块8闪"}, {"column": 1, "card": "方块7闪"}],
        }], 330, definitions)
        self.assertEqual(definitions[first["expect"][0]], {"countdown_layout": "deck_reorder"})
        self.assertEqual(first["tap"][0], 950 / 1920)
        self.assertEqual(second["tap"][0], 740 / 1920)
        self.assertIn(second["expect"][-1], confirm["expect"])
        self.assertIn("留顶1张", confirm["label"])
        with self.assertRaisesRegex(ValueError, "当前上排槽"):
            expand_skill_actions([{
                "skill": "观星", "layout": "finish", "columns": 2,
                "bottom": [{"column": 2, "card": "闪"}, {"column": 2, "card": "杀"}],
            }], 330, {})

    def test_mingshi_waits_for_the_requested_raised_slot(self):
        definitions = {}
        slot = {"slot": 1, "count": 12}
        pick, confirm = expand_skill_actions([{"skill": "名仕", "hand_slot": slot,
                                               "card": "方块Q无懈可击"}], 331, definitions)
        self.assertEqual(pick["hand_slot"], slot)
        self.assertEqual(pick["skip_if"], confirm["expect"])
        self.assertEqual(definitions[confirm["expect"][1]], {"hand_slot_selected": slot})

    def test_pindian_confirms_only_with_a_card_in_the_compare_panel(self):
        definitions = {}
        slot = {"slot": 1, "count": 1}
        pick, confirm = expand_skill_actions([{"skill": "拼点", "hand_slot": slot,
                                               "card": "梅花3过河拆桥"}], 332, definitions)
        self.assertEqual(pick["hand_slot"], slot)
        self.assertEqual(pick["skip_if"], [confirm["expect"], *confirm["expect_any"]])
        self.assertEqual(definitions[confirm["expect"][0]],
                         {"countdown_layout": "single_row_picker_confirm"})
        self.assertEqual(definitions[confirm["expect_any"][0][0]], {"countdown_layout": "pindian_reward"})
        self.assertIn("min_brightness", definitions[confirm["expect"][1]])
        self.assertIn("green_button", definitions[confirm["expect"][2]])
        _, multi_confirm = expand_skill_actions([{"skill": "拼点", "hand_slot": slot, "opponents": 2,
                                                   "card": "方块3顺手牵羊"}], 357, definitions)
        single = definitions[confirm["expect"][1]]["region"]
        multiple = definitions[multi_confirm["expect"][1]]["region"]
        self.assertLess(multiple[2], single[0])
        definitions["fourth_slot"] = {"hand_slot_present": {"slot": 4, "count": 4}}
        right_pick, right_confirm = expand_skill_actions([{
            "skill": "拼点", "hand_slot": {"slot": 3, "count": 4}, "own_side": "right",
            "card": "黑桃5雷杀", "panel_guards": ["fourth_slot"],
        }], 457, definitions)
        right = definitions[right_confirm["expect"][1]]["region"]
        self.assertLess(single[2], right[0])
        self.assertIn("fourth_slot", right_pick["expect_any"][0])
        self.assertIn("fourth_slot", right_confirm["expect"])

    def test_guzheng_returns_the_requested_slot_and_requires_a_remaining_card_choice(self):
        definitions = {}
        pick, confirm = expand_skill_actions([{"skill": "固政", "slot": 2, "count": 3,
                                               "card": "方块4闪", "remaining": "获得"}], 338, definitions)
        self.assertEqual(pick["tap"], [957 / 1920, 431 / 1080])
        self.assertEqual(confirm["tap"], [800 / 1920, 635 / 1080])
        self.assertIn("selected_glow", definitions[confirm["expect"][1]])
        with self.assertRaisesRegex(ValueError, "处理方式"):
            expand_skill_actions([{"skill": "固政", "slot": 2, "count": 3,
                                   "card": "方块4闪"}], 338, {})

    def test_fire_attack_taps_self_unless_self_is_already_the_target(self):
        definitions = {"self_glow": {"region": [.86, .71, .88, .81], "selected_glow": .01}}
        tap, confirm = expand_skill_actions([{"skill": "火攻", "target": "self",
                                             "hand_slot": {"slot": 1, "count": 2},
                                             "target_selected": "self_glow"}], 339, definitions)
        self.assertEqual(tap["tap"], [1786 / 1920, 882 / 1080])
        self.assertEqual(tap["skip_if"], confirm["expect"])
        self.assertIn("self_glow", confirm["expect"])

    def test_recommendation_and_xunxun_use_their_own_panel_coordinates(self):
        definitions = {}
        [choice, confirm] = expand_skill_actions([{"skill": "荐言", "option": "红色牌"}], 347, definitions)
        self.assertEqual(choice["tap"][0], 1169 / 1920)
        self.assertEqual(choice["skip_if"], confirm["expect"])
        self.assertEqual(definitions[choice["expect"][0]], {"countdown_layout": "pindian_reward"})
        first, second, confirm = expand_skill_actions([{"skill": "恂恂", "take": [
            {"source": 3, "card": "红桃2火攻"}, {"source": 1, "card": "黑桃6青釭剑"},
        ]}], 348, definitions)
        self.assertEqual(first["swipe"]["start"][0], 1055 / 1920)
        self.assertEqual(second["swipe"]["end"][0], 845 / 1920)
        self.assertIn(second["expect"][-1], confirm["expect"])
        with self.assertRaisesRegex(ValueError, "两张牌"):
            expand_skill_actions([{"skill": "恂恂", "take": []}], 348, {})

    def test_heart_payment_and_kill_reward_use_choice_buttons(self):
        definitions = {}
        pick, give, draw = expand_skill_actions([
            {"skill": "恩怨", "hand_slot": {"slot": 2, "count": 4}, "card": "红桃5赤兔"},
            {"skill": "击杀奖励", "option": "摸2张牌"},
        ], 349, definitions)
        self.assertEqual(give["tap"], [790 / 1920, 703 / 1080])
        self.assertEqual(pick["skip_if"], give["expect"])
        self.assertEqual(draw["tap"], [0.5, 741 / 1080])
        self.assertEqual(len(draw["expect"]), 4)

    def test_crossbow_uses_each_updated_hand_count(self):
        cards = [{"hand_slot": {"slot": 2, "count": 2}, "card": "梅花6杀"},
                 {"hand_slot": {"slot": 1, "count": 1}, "card": "红桃4火杀"}]
        pick, confirm, last, last_confirm = expand_skill_actions([
            {"skill": "诸葛连弩", "target": "兀突骨", "cards": cards},
        ], 350, {})
        self.assertEqual(pick["hand_slot"], cards[0]["hand_slot"])
        self.assertEqual(last["hand_slot"], cards[1]["hand_slot"])
        self.assertEqual(confirm["expect"], last_confirm["expect"])
        with self.assertRaisesRegex(ValueError, "每次减1"):
            expand_skill_actions([{"skill": "诸葛连弩", "target": "兀突骨", "cards": [cards[0]] * 2}], 350, {})

    def test_axe_distinguishes_equipment_and_hand_costs_before_confirming(self):
        definitions = {}
        gear = {"area": "equipment", "x": 1308, "card": "红桃5赤兔"}
        hand = {"area": "hand", "hand_slot": {"slot": 4, "count": 9}, "card": "梅花2藤甲"}
        first, second, confirm = expand_skill_actions([{"skill": "贯石斧", "cards": [gear, hand]}],
                                                       351, definitions)
        self.assertEqual(first["tap"], [1308 / 1920, 945 / 1080])
        self.assertIn("orange_button", definitions[first["expect"][-1]])
        self.assertEqual(second["hand_slot"], hand["hand_slot"])
        self.assertIn("battle_active_confirm", confirm["expect"])
        with self.assertRaisesRegex(ValueError, "两张弃牌"):
            expand_skill_actions([{"skill": "贯石斧", "cards": [gear]}], 351, {})

    def test_kurou_confirms_only_after_the_prescribed_card_is_raised(self):
        definitions = {}
        slot = {"slot": 6, "count": 6}
        pick, confirm = expand_skill_actions([{"skill": "苦肉", "hand_slot": slot, "card": "黑桃A闪电"}],
                                             314, definitions)
        self.assertEqual(pick["hand_slot"], slot)
        self.assertEqual(pick["skip_if"], confirm["expect"])
        self.assertEqual(definitions[confirm["expect"][1]], {"hand_slot_selected": slot})
        self.assertEqual(confirm["control"], "battle_active_confirm")

    def test_judgment_replacement_distinguishes_rows_and_equipped_costs(self):
        locators = {}
        slot = {"slot": 2, "count": 2}
        use = {"skill": "鬼道", "row": "lower", "area": "equipment",
               "hand_slot": slot, "card": "黑桃5绝影"}
        pick, confirm = expand_skill_actions([use], 322, locators)
        self.assertEqual(pick["hand_slot"], slot)
        self.assertEqual(confirm["control"], "judgment_lower_confirm")
        self.assertIn("judgment_lower_countdown", pick["expect"])
        [upper_pick, upper_confirm] = expand_skill_actions([dict(use, row="upper", area="hand",
                                                                skill="鬼才")], 322, locators)
        self.assertEqual(upper_confirm["control"], "judgment_upper_confirm")
        self.assertEqual(locators[upper_pick["expect"][0]]["countdown_control_row"], "upper")
        with self.assertRaisesRegex(ValueError, "须指定判定栏"):
            expand_skill_actions([dict(use, skill="鬼才")], 322, {})

    def test_huaiyi_expands_different_fixed_plans(self):
        expected = {
            231: [(8, 335, 640), (9, 335, 363)],
            232: [(9, 725, 363), (10, 335, 363), (11, 335, 640)],
        }
        for stage, points in expected.items():
            with self.subTest(stage=stage):
                recipe = read_json(ROOT / "data" / "recipes" / f"{stage}.json")
                self.assertEqual(skill_names(recipe["actions"]), ("怀异",))
                locators = dict(recipe["locators"])
                actions = expand_skill_actions(recipe["actions"], stage, locators)
                actions = resolve_seat_actions(actions, recipe.get("table_size"), recipe.get("table_layout"))
                for step, x, y in points:
                    action = actions[step - 1]
                    self.assertEqual(action["tap"], [x / 1920, y / 1080])
                    self.assertTrue(set(action["expect"]).issubset(locators))
                    self.assertEqual(locators[action["expect"][0]], {"countdown_layout": "skill_card_picker"})

    def test_guixin_keeps_owner_check_between_equal_sized_panels(self):
        data = ROOT / "data"
        recipe = next(row for row in read_json(data / "rehearsed.json")["stages"] if row["stage"] == 236)
        definitions = dict(recipe["locators"])
        actions = resolve_seat_actions(expand_skill_actions(recipe["actions"], 236, definitions), None)
        definitions = read_json(data / "profile.json") | definitions
        owners = ["g236_guixin_bei_owner", "g236_guixin_quan_owner"]
        actions = retire_legacy_picture_guards(relax_picture_guards(actions, definitions), definitions)
        locators = load_locators({name: definitions[name] for name in owners}, data)
        for index, owner in enumerate(owners):
            self.assertIn(owner, actions[8 + index]["expect"])
            with Image.open(data / definitions[owner]["template"]) as reference:
                patch = reference.convert("RGB").crop((0, 18, 45, 145))
            board = Image.new("RGB", (1920, 1080), (70, 61, 46))
            board.paste(patch, (181, 335))
            screen = Screen(Frame(board), None)
            self.assertTrue(screen.match(locators[owner]))
            self.assertFalse(screen.match(locators[owners[1 - index]]))

    def test_longhun_discards_the_mount_after_confirming_two_cards(self):
        data = ROOT / "data"
        recipe = next(row for row in read_json(data / "rehearsed.json")["stages"] if row["stage"] == 238)
        locators = dict(recipe["locators"])
        actions = resolve_seat_actions(expand_skill_actions(recipe["actions"], 238, locators), None)
        self.assertEqual(actions[3]["label"], "确认双梅花龙魂闪")
        self.assertEqual(actions[4]["fixed_picker_slot"], {"area": "equipment", "slot": "plus_one"})
        self.assertIn("g238_native_picker_weapon", actions[4]["expect"])

    def test_jilue_distinguishes_three_and_two_options_and_waits_for_green(self):
        for count, choice, x in ((3, "放逐", 470), (2, "集智", 713)):
            with self.subTest(count=count):
                definitions = {}
                select, confirm = expand_skill_actions(
                    [{"skill": "极略", "choice": choice, "count": count, "slot": 1}], 241, definitions)
                self.assertEqual(select["tap"], [x / 1920, 386 / 1080])
                locators = load_locators(definitions, ROOT / "data")
                board = Image.new("RGB", (1920, 1080), (42, 35, 25))
                draw = ImageDraw.Draw(board)
                draw.rectangle((514, 715, 1403, 727), fill=(214, 16, 33))
                self.assertTrue(Screen(Frame(board), None).match(locators[select["expect"][0]]))
                button = locators[confirm["expect"][1]]
                draw.rectangle((856, 613, 1064, 683), fill=(140, 142, 140))
                self.assertFalse(Screen(Frame(board), None).match(button))
                draw.rectangle((856, 613, 1064, 683), fill=(133, 150, 94))
                self.assertTrue(Screen(Frame(board), None).match(button))

    def test_huaiyi_rejects_a_pick_without_occupied_slot_check(self):
        recipe = read_json(ROOT / "data" / "recipes" / "231.json")
        recipe["actions"][0]["take"][0]["check"] = ["plus_one_empty"]
        with self.assertRaisesRegex(ValueError, "必须核对预定的取牌槽"):
            expand_skill_actions(recipe["actions"], 231, dict(recipe["locators"]))

    def test_yeyan_checks_requested_allocations_before_confirming(self):
        definitions = {}
        first, second, confirm = expand_skill_actions([{"skill": "业炎", "allocations": [
            {"slot": 3, "seat": "north", "target": "神曹操"},
            {"slot": 1, "seat": "left", "target": "张辽"},
        ]}], 259, definitions)
        self.assertEqual(first["swipe"]["end"], [960 / 1920, 174 / 1080])
        self.assertEqual(second["swipe"]["start"], [756 / 1920, 490 / 1080])

        locators = load_locators(definitions, ROOT / "data")
        board = Image.new("RGB", (1920, 1080), (42, 35, 25))
        draw = ImageDraw.Draw(board)
        draw.rectangle((514, 719, 1403, 733), fill=(214, 16, 33))
        draw.rectangle((863, 626, 1056, 683), fill=(133, 150, 94))
        for center in (756, 960, 1167):
            draw.rectangle((center - 60, 578, center + 60, 604), fill=(240, 118, 27))

        def ready(action):
            screen = Screen(Frame(board), None)
            return all(screen.match(locators[key]) for key in action["expect"])

        self.assertTrue(ready(first))
        self.assertFalse(ready(second))
        draw.rectangle((1107, 578, 1227, 604), fill=(178, 177, 172))
        self.assertTrue(ready(second))
        self.assertFalse(ready(confirm))
        draw.rectangle((696, 578, 816, 604), fill=(178, 177, 172))
        self.assertTrue(ready(confirm))

    def test_poxi_keeps_opponent_and_self_slots_separate(self):
        definitions = {}
        steps = expand_skill_actions([{"skill": "魄袭", "picks": [
            {"row": "self", "slot": 3, "card": "梅花5的卢"},
            {"row": "self", "slot": 2, "card": "方块A朱雀羽扇"},
            {"row": "opponent", "slot": 4, "card": "黑桃5青龙偃月刀"},
            {"row": "opponent", "slot": 3, "card": "红桃3桃"},
        ]}], 264, definitions)
        self.assertEqual(steps[0]["tap"], [850 / 1920, 580 / 1080])
        self.assertEqual(steps[3]["tap"], [850 / 1920, 319 / 1080])
        self.assertIn("g264_native_poxi_self_3_selected", steps[-1]["expect"])
        self.assertIn("g264_native_poxi_opponent_3_selected", steps[-1]["expect"])
        self.assertIn("g264_native_poxi_green", steps[-1]["expect"])

    def test_poxi_seven_card_plan_selects_only_the_four_own_cards(self):
        staged = read_json(ROOT / "data" / "rehearsed.json")
        recipe = next(row for row in staged["stages"] if row["stage"] == 265)
        call = next(action for action in recipe["actions"] if action.get("skill") == "魄袭")
        definitions = dict(recipe["locators"])
        steps = expand_skill_actions([call], 265, definitions)
        self.assertEqual([step["tap"] for step in steps[:-1]],
                         [[x / 1920, 580 / 1080] for x in (360, 556, 752, 1340)])
        self.assertEqual(steps[-1]["expect"], [
            "g265_native_poxi_countdown",
            *(f"g265_native_poxi_self_{slot}_selected" for slot in (1, 2, 3, 6)),
            "g265_native_poxi_green",
        ])

    def test_shifei_uses_the_requested_slots_for_each_invocation(self):
        staged = read_json(ROOT / "data" / "rehearsed.json")
        expected = {234: [(11, 530)], 235: [(2, 530), (4, 335)]}
        for stage, slots in expected.items():
            with self.subTest(stage=stage):
                recipe = next(row for row in staged["stages"] if row["stage"] == stage)
                locators = dict(recipe["locators"])
                actions = resolve_seat_actions(expand_skill_actions(recipe["actions"], stage, locators), None)
                self.assertEqual(skill_names(recipe["actions"]), ("饰非",))
                for step, x in slots:
                    action = actions[step - 1]
                    self.assertEqual(action["tap"], [x / 1920, 363 / 1080])
                    self.assertEqual(locators[action["expect"][0]], {"countdown_layout": "skill_card_picker"})
