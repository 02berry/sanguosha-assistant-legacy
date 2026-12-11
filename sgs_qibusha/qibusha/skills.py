"""将关卡内预置的技能调用展开成可执行的固定步骤。"""

from .seats import fixed_hand_point, fixed_picker_point


def _brightness(box, *, occupied, floor):
    x0, y0, x1, y1 = box
    return {"region": [x0 / 1920, y0 / 1080, x1 / 1920, y1 / 1080],
            "min_brightness" if occupied else "max_brightness": floor if occupied else .39}


_SKILL_PICKER_SLOTS = {
    "weapon": ("weapon", (265, 526, 415, 610), True, .54),
    "weapon_empty": ("weapon_empty", (265, 526, 415, 610), False, .54),
    "armor": ("armor", (465, 526, 615, 610), True, .54),
    "armor_empty": ("armor_empty", (465, 526, 615, 610), False, .54),
    "plus_one": ("horse", (665, 526, 815, 610), True, .54),
    "plus_one_empty": ("horse_empty", (665, 526, 815, 610), False, .54),
    "minus_one": ("minus_one", (856, 526, 1006, 610), True, .54),
    "minus_one_empty": ("minus_one_empty", (856, 526, 1006, 610), False, .54),
    "hand_1": ("hand", (260, 265, 408, 342), True, .51),
    "hand_1_empty": ("first_empty", (260, 265, 408, 342), False, .51),
    "hand_2": ("second", (450, 265, 610, 342), True, .51),
    "hand_2_empty": ("second_empty", (450, 265, 610, 342), False, .51),
    "hand_3": ("card_3", (650, 265, 780, 342), True, .51),
    "hand_3_empty": ("card_3_empty", (650, 265, 780, 342), False, .51),
    "hand_4": ("card_4", (845, 265, 975, 342), True, .51),
    "hand_4_empty": ("card_4_empty", (845, 265, 975, 342), False, .51),
}


def _add_locator(locators, name, definition):
    if locators.setdefault(name, definition) != definition:
        raise ValueError(f"技能定位器与关卡定位器冲突（{name}）")
    return name


_TABLE_PICKER_SKILLS = {
    "突袭": (frozenset({"hand"}), 2),
    "谋溃": (frozenset({"hand", "equipment"}), 1),
    "尚义": (frozenset({"hand"}), 1),
    "督粮": (frozenset({"hand"}), 1),
    "反馈": (frozenset({"hand", "equipment"}), 1),
    "顺手牵羊": (frozenset({"hand", "equipment", "judgment"}), 1),
    "过河拆桥": (frozenset({"hand", "equipment", "judgment"}), 1),
    "利驭": (frozenset({"hand", "equipment", "judgment"}), 1),
    "制蛮": (frozenset({"equipment", "judgment"}), 1),
    "贞烈": (frozenset({"hand", "equipment"}), 1),
    "刚烈": (frozenset({"hand", "equipment"}), 1),
    "挑衅": (frozenset({"hand", "equipment"}), 1),
    "穆穆": (frozenset({"equipment"}), 1),
    "焰洄": (frozenset({"hand"}), 1),
    "却敌": (frozenset({"hand"}), 1),
    "鞬出": (frozenset({"hand", "equipment"}), 1),
    "饮战": (frozenset({"hand", "equipment"}), 1),
    "寒冰剑": (frozenset({"hand", "equipment"}), 2),
    "麒麟弓": (frozenset({"kirin_mount"}), 1),
}


def _table_picker(call, stage, locators):
    """按技能约束展开立即结算的取牌或弃牌。"""
    name = call["skill"]
    areas, limit = _TABLE_PICKER_SKILLS[name]
    takes, trigger = call.get("take"), call.get("trigger", [])
    if not isinstance(takes, list) or not 1 <= len(takes) <= limit:
        raise ValueError(f"第{stage}关{name}须补录实际选择的牌槽，预期1至{limit}次")
    if not isinstance(trigger, list) or any(not isinstance(action, dict) or "skill" in action for action in trigger):
        raise ValueError(f"第{stage}关{name}的发动步骤无效")

    def selection(choice):
        if not isinstance(choice, dict) or any(not isinstance(choice.get(key), str) or not choice[key].strip()
                                               for key in ("target", "card", "label")):
            raise ValueError(f"第{stage}关{name}的选牌须写明角色、槽位和预定牌")
        slot = choice.get("picker_slot")
        if not isinstance(slot, dict) or not isinstance(slot.get("area"), str) or slot["area"] not in areas:
            raise ValueError(f"第{stage}关{name}不允许操作该区域")
        x, y = fixed_picker_point(slot)
        layout = slot.get("layout", "standard")
        if name == "突袭" and layout != "single_row":
            raise ValueError(f"第{stage}关突袭必须使用单排手牌区")
        if name == "制蛮" and layout != "equipment_and_judgment":
            raise ValueError(f"第{stage}关制蛮须使用装备及判定面板")
        if name in ("贞烈", "刚烈", "鞬出", "饮战") and layout != "skill_table":
            raise ValueError(f"第{stage}关{name}须使用手牌和装备的技能面板")

        if slot["area"] == "kirin_mount":
            if layout == "single":
                occupied = _add_locator(locators, "kirin_single_mount_present",
                                        _brightness((927, 384, 983, 436), occupied=True, floor=.5))
            else:
                occupied = f"kirin_{slot['slot']}_present"
            expect = ["kirin_mount_panel", occupied]
        else:
            timers = {"standard": "card_picker", "single_row": "single_row_picker",
                      "single_row_cancel": "single_row_picker_confirm",
                      "single_row_lower": "judgment",
                      "compact_equipment": "judgment", "equipment_and_judgment": "skill_card_picker",
                      "skill_table": "skill_card_picker"}
            timer = {"countdown_layout": timers[layout]}
            if layout in ("compact_equipment", "single_row_lower"):
                timer["countdown_control_row"] = "lower"
            progress = _add_locator(locators, f"g{stage}_table_picker_{layout}_progress", timer)
            # 卡顶的固定亮区可在点击前确认槽位占用，背面牌也适用。
            span = 72
            if slot["area"] == "hand" and slot["count"] > 1:
                neighbor = slot["slot"] + (1 if slot["slot"] < slot["count"] else -1)
                neighbor_x, _ = fixed_picker_point({**slot, "slot": neighbor})
                span = min(span, (abs(neighbor_x - x) - 12) // 2)
            region = (x - span, y - 102, x + span, y - 34)
            occupied = _add_locator(locators, f"g{stage}_table_picker_{x}_{y}_{span}_present",
                                    _brightness(region, occupied=True, floor=.52))
            expect = [progress, occupied]

        extra = choice.get("expect", [])
        if not isinstance(extra, list) or any(not isinstance(key, str) for key in extra):
            raise ValueError(f"第{stage}关{name}的补充条件须列出定位器名称")
        step = {"label": choice["label"], "picker_slot": slot, "settle": choice.get("settle", 0),
                "timeout": choice.get("timeout", 14), "expect": [*expect, *extra]}
        for field in ("skip_if", "prefer_skip", "auxiliary"):
            if field in choice:
                step[field] = choice[field]
        return step

    play = call.get("play")
    if play is not None:
        if name not in ("顺手牵羊", "过河拆桥") or trigger:
            raise ValueError(f"第{stage}关{name}的出牌参数只能替代原有发动步骤")
        trigger = _play_picker_card(play, stage, locators, name)
    return [*trigger, *(selection(choice) for choice in takes)]


def _play_picker_card(play, stage, locators, name):
    if not isinstance(play, dict):
        raise ValueError(f"第{stage}关{name}的出牌参数须为对象")
    slot, tap, target = (play.get(key) for key in ("hand_slot", "target_tap", "target_selected"))
    if (not isinstance(slot, dict) or not isinstance(tap, list) or len(tap) != 2 or not isinstance(target, str)
            or "selected_glow" not in locators.get(target, {})):
        raise ValueError(f"第{stage}关{name}须记录己方手牌槽和用于选牌的目标座位")
    fixed_hand_point(slot)
    prefix = f"play_picker_{slot.get('layout', 'standard')}_{slot['slot']}_{slot['count']}"
    ready = _add_locator(locators, f"{prefix}_ready", {"hand_slot_ready": slot})
    raised = _add_locator(locators, f"{prefix}_raised", {"hand_slot_selected": slot})
    confirm = ["battle_active_confirm", raised, target]
    timing = {"timeout": 18, "settle": 0}
    return [
        {"label": f"{slot['slot']}/{slot['count']}选{name}", "hand_slot": slot,
         "expect": ["battle_idle", ready], "skip_if": [raised], "prefer_skip": True, **timing},
        {"label": f"{name}选择预置目标", "tap": tap, "expect": ["battle_cancel_button", raised],
         "skip_if": confirm, "prefer_skip": True, **timing},
        {"label": f"确认{name}的目标", "control": "battle_active_confirm", "expect": confirm, **timing},
    ]


def _double_sword_offer(call, stage, locators):
    if "response" in call:
        if "activate" in call or call["response"] != "令对手摸1张牌":
            raise ValueError(f"第{stage}关雌雄双股剑的受方选项须写明令对手摸1张牌")
        discard = _add_locator(locators, "double_sword_receiver_discard", {
            "region": [589 / 1920, 668 / 1080, 850 / 1920, 737 / 1080], "green_button": .24,
        })
        draw = _add_locator(locators, "double_sword_receiver_draw", {
            "region": [931 / 1920, 668 / 1080, 1337 / 1920, 737 / 1080], "green_button": .24,
        })
        return [{"label": "雌雄双股剑选择令对手摸1张牌", "tap": [1134 / 1920, 703 / 1080],
                 "expect": [discard, draw], "auxiliary": call.get("auxiliary", []),
                 "timeout": 14, "settle": 0}]
    activate = call.get("activate")
    if type(activate) is not bool:
        raise ValueError(f"第{stage}关雌雄双股剑须明确是否发动")
    prompt = _add_locator(locators, "weapon_double_sword_offer_text", {
        "region": [593 / 1920, 769 / 1080, 800 / 1920, 806 / 1080],
        "template": "ui/double_sword_offer_text.png", "cyan_text": True, "max_distance": .30,
    })
    control = "battle_active_confirm" if activate else "guide_cancel"
    action = {"label": "确认发动雌雄双股剑" if activate else "取消发动雌雄双股剑",
              "control": control, "expect": ["battle_countdown", "battle_active_confirm", prompt],
              "timeout": 12, "settle": 0}
    if "skip_if" in call:
        action.update(skip_if=call["skip_if"], prefer_skip=True)
    return [action]


def _feather_fan_offer(call, stage, locators):
    convert = call.get("convert")
    if type(convert) is not bool:
        raise ValueError(f"第{stage}关朱雀羽扇须记录是否转换为火杀")
    prompt = _add_locator(locators, "feather_fan_offer_text", {
        "region": [735 / 1920, 770 / 1080, 903 / 1920, 803 / 1080],
        "template": "ui/feather_fan_convert_text.png", "cyan_text": True, "max_distance": .30,
    })
    control = "battle_active_confirm" if convert else "guide_cancel"
    return [{"label": "确认朱雀羽扇将杀转为火杀" if convert else "取消朱雀羽扇转换",
             "control": control, "expect": ["battle_countdown", "battle_active_confirm", prompt],
             "timeout": 14, "settle": 0, "auxiliary": call.get("auxiliary", [])}]


def _guose_option(call, stage, locators):
    choices = {"使用乐不思蜀": 583, "移除乐不思蜀": 999}
    mode = call.get("mode")
    if not isinstance(mode, str) or mode not in choices:
        raise ValueError(f"第{stage}关国色须写明使用或移除乐不思蜀")
    buttons = []
    for suffix, x in (("use", 583), ("remove", 999), ("cancel", 1415)):
        buttons.append(_add_locator(locators, f"guose_{suffix}_option", {
            "region": [(x - 104) / 1920, 666 / 1080, (x + 104) / 1920, 735 / 1080], "green_button": .24,
        }))
    return [{"label": f"国色选择{mode}", "tap": [choices[mode] / 1920, 696 / 1080],
             "expect": ["battle_countdown", *buttons], "timeout": 12, "settle": 0}]


def _wugu_pick(call, stage, locators):
    slot, count, card = call.get("slot"), call.get("count"), call.get("card")
    if (type(slot) is not int or type(count) is not int or not 1 <= slot <= count <= 8
            or not isinstance(card, str) or not card.strip()):
        raise ValueError(f"第{stage}关五谷丰登须记录展示牌总数、牌槽及预定牌")
    spacing = min(190, 1300 / max(count - 1, 1))
    x = round(960 + (slot - (count + 1) / 2) * spacing)
    timer = _add_locator(locators, "wugu_shared_pick_progress", {"countdown_layout": "shared_pick"})
    occupied = _add_locator(locators, f"wugu_card_{slot}_{count}_present",
                            _brightness((x - 66, 268, x + 66, 336), occupied=True, floor=.53))
    opponents = call.get("opponent_wait")
    if opponents is not None:
        if isinstance(opponents, str):
            opponents = [opponents]
        if not isinstance(opponents, list) or not opponents or any(
            not isinstance(opponent, str) or not opponent.strip() for opponent in opponents
        ):
            raise ValueError(f"第{stage}关五谷丰登须记录正在选牌的对手名")
        _add_locator(locators, "battle_shared_pick_opponent_wait", {
            "region": [830 / 1920, 550 / 1080, 1086 / 1920, 608 / 1080],
            "text": [f"{opponent.strip()}正在选牌" for opponent in opponents], "scale": 1.65, "exact": True,
        })
    step = {"label": f"五谷丰登选{slot}/{count}{card}", "tap": [x / 1920, 360 / 1080],
            "expect": [timer, occupied], "auxiliary": call.get("auxiliary", []), "timeout": 15, "settle": 0}
    if skip := call.get("skip_if"):
        step.update(skip_if=skip, prefer_skip=True)
    return [step]


def _kurou_discard(call, stage, locators):
    slot, card = call.get("hand_slot"), call.get("card")
    if not isinstance(card, str) or not card.strip() or not isinstance(slot, dict):
        raise ValueError(f"第{stage}关苦肉须记录弃牌槽和预定牌")
    fixed_hand_point(slot)
    prefix = f"kurou_{slot.get('layout', 'standard')}_{slot['slot']}_{slot['count']}"
    ready = _add_locator(locators, f"{prefix}_ready", {"hand_slot_ready": slot})
    selected = _add_locator(locators, f"{prefix}_selected", {"hand_slot_selected": slot})
    confirming = ["battle_active_confirm", selected]
    return [
        {"label": f"苦肉选{slot['slot']}/{slot['count']}{card}作弃牌", "hand_slot": slot,
         "expect": ["battle_disabled_confirm", "battle_cancel_button", ready], "skip_if": confirming,
         "prefer_skip": True, "timeout": 15, "settle": 0, "auxiliary": call.get("auxiliary", [])},
        {"label": f"确认苦肉弃置{card}", "control": "battle_active_confirm", "expect": confirming,
         "timeout": 15, "settle": 0},
    ]


def _judgment_replace(call, stage, locators):
    name = call["skill"]
    row, slot, card, area = (call.get(key) for key in ("row", "hand_slot", "card", "area"))
    areas = ("hand", "equipment") if name == "鬼道" else ("hand",)
    if (row not in ("upper", "lower") or area not in areas or not isinstance(slot, dict)
            or not isinstance(card, str) or not card.strip()):
        raise ValueError(f"第{stage}关{name}须指定判定栏、改判区域和预定牌")
    fixed_hand_point(slot)
    prefix = f"judgment_cost_{slot.get('layout', 'standard')}_{slot['slot']}_{slot['count']}"
    ready = _add_locator(locators, f"{prefix}_ready", {"hand_slot_ready": slot})
    selected = _add_locator(locators, f"{prefix}_selected", {"hand_slot_selected": slot})
    countdown = "judgment_lower_countdown"
    if row == "upper":
        countdown = _add_locator(locators, "judgment_upper_countdown", {
            "countdown_layout": "judgment", "countdown_control_row": "upper",
        })
    control = f"judgment_{row}_confirm"
    confirming = [countdown, control, selected]
    region = "手牌区" if area == "hand" else "装备区"
    return [
        {"label": f"{name}选{region}{slot['slot']}/{slot['count']}{card}改判", "hand_slot": slot,
         "expect": [countdown, ready], "skip_if": confirming, "prefer_skip": True,
         "timeout": 15, "settle": 0, "auxiliary": call.get("auxiliary", [])},
        {"label": f"确认{name}用{card}替换判定牌", "control": control,
         "expect": confirming, "timeout": 15, "settle": 0},
    ]


def _qimou_confirm(call, stage, locators):
    if type(call.get("cost")) is not int or call["cost"] != 1:
        raise ValueError(f"第{stage}关奇谋须指定已经校准的1点体力选项")
    orange = _add_locator(locators, "qimou_orange_confirm", {
        "region": [0.403, 0.633, 0.535, 0.686], "orange_button": .23,
    })
    return [{"label": "确认奇谋失去1点体力", "tap": [904 / 1920, 712 / 1080],
             "expect": ["battle_countdown", orange], "auxiliary": call.get("auxiliary", []),
             "timeout": 14, "settle": 0}]


def _kuanggu_option(call, stage, locators):
    choices = {"回1体力": 618, "摸1张牌": 960, "取消": 1305}
    option = call.get("option")
    if not isinstance(option, str) or option not in choices:
        raise ValueError(f"第{stage}关狂骨须明确选择回复体力、摸牌或取消")
    buttons = [
        _add_locator(locators, f"kuanggu_option_{x}", {
            "region": [(x - 104) / 1920, 675 / 1080, (x + 104) / 1920, 729 / 1080],
            "green_button": .24,
        })
        for x in choices.values()
    ]
    expect = ["battle_countdown", *buttons]
    if "prior_hand" in call:
        hand = call["prior_hand"]
        if type(hand) is not int or hand not in (0, 1):
            raise ValueError(f"第{stage}关狂骨的连续摸牌只校准了空手或已有1张牌的局面")
        expect.append(_add_locator(locators, f"kuanggu_prior_hand_{hand}", {
            "region": [167 / 1920, 822 / 1080, 270 / 1920, 851 / 1080],
            **({"min_brightness": .34} if hand else {"max_brightness": .33}),
        }))
    action = {"label": call.get("label", f"狂骨选择{option}"), "tap": [choices[option] / 1920, 703 / 1080],
              "expect": expect, "auxiliary": call.get("auxiliary", []), "timeout": 14, "settle": 0}
    if "skip_if" in call:
        action.update(skip_if=call["skip_if"], prefer_skip=True)
    return [action]


def _guanxing_order(call, stage, locators):
    columns, moves = call.get("columns"), call.get("bottom")
    layout = call.get("layout")
    timing = {"preparation": (0, "card_picker_confirm"), "finish": (32, "deck_reorder")}
    if (type(columns) is not int or not 1 <= columns <= 7 or not isinstance(moves, list)
            or not isinstance(layout, str) or layout not in timing):
        raise ValueError(f"第{stage}关观星须记录面板布局、总列数和置底顺序")
    shift, bar = timing[layout]
    timer = _add_locator(locators, f"guanxing_{layout}_countdown", {"countdown_layout": bar})
    confirm = _add_locator(locators, f"guanxing_{layout}_green_confirm", {
        "region": [866 / 1920, (781 + shift) / 1080, 1050 / 1920, (822 + shift) / 1080],
        "green_button": .24,
    })

    def center(column):
        return 950 + 105 * (2 * column - columns - 1)

    def occupied(row, column):
        x = center(column)
        y = (198 if row == "top" else 475) + shift
        return _add_locator(locators, f"guanxing_{layout}_{columns}_{row}_{column}", {
            "region": [(x - 50) / 1920, y / 1080, (x + 50) / 1920, (y + 26) / 1080],
            "min_brightness": .50,
        })

    steps, placed = [], []
    remaining = columns
    for move in moves:
        if not isinstance(move, dict):
            raise ValueError(f"第{stage}关观星置底步骤须写明上排槽和牌名")
        column, card = move.get("column"), move.get("card")
        if type(column) is not int or not 1 <= column <= remaining or not isinstance(card, str) or not card.strip():
            raise ValueError(f"第{stage}关观星置底步骤须写明当前上排槽和牌名")
        steps.append({"label": f"观星点上排{column}/{remaining}{card}置底",
                      "tap": [center(column) / 1920, (310 + shift) / 1080],
                      "expect": [timer, confirm, occupied("top", column), *placed],
                      "auxiliary": move.get("auxiliary", []), "timeout": 14, "settle": 0})
        placed.append(occupied("bottom", len(placed) + 1))
        remaining -= 1
    steps.append({"label": f"确认观星牌序，置底{len(placed)}张、留顶{remaining}张",
                  "tap": [960 / 1920, (800 + shift) / 1080], "expect": [timer, confirm, *placed],
                  "auxiliary": call.get("auxiliary", []), "timeout": 14, "settle": 0})
    return steps


def _ganglie_option(call, stage, locators):
    if "take" in call:
        return _table_picker(call, stage, locators)
    if "discard" in call:
        return _ganglie_discard(call, stage, locators)
    option = call.get("option")
    choices = {"弃2张手牌": 790, "受1点伤害": 1130}
    if not isinstance(option, str) or option not in choices:
        raise ValueError(f"第{stage}关刚烈须写明弃2张手牌或受1点伤害")
    buttons = [
        _add_locator(locators, f"ganglie_option_{x}", {
            "region": [(x - 90) / 1920, 670 / 1080, (x + 90) / 1920, 727 / 1080],
            "green_button": .24,
        })
        for x in choices.values()
    ]
    return [{"label": f"刚烈选择{option}", "tap": [choices[option] / 1920, 703 / 1080],
             "expect": ["battle_countdown", *buttons], "auxiliary": call.get("auxiliary", []),
             "timeout": 14, "settle": 0}]


def _ganglie_discard(call, stage, locators):
    return _hand_payment(call, stage, locators, name="刚烈", key="ganglie", field="discard",
                         sizes=(2,), verb="弃", required=("battle_cancel_button",))


def _junbing(call, stage, locators):
    target = call.get("target")
    if not isinstance(target, str) or not target.strip():
        raise ValueError(f"第{stage}关郡兵须记录返还角色")
    return _hand_payment(call, stage, locators, name="郡兵", key="junbing", field="give",
                         sizes=range(1, 21), verb=f"给{target}返还")


def _spear(call, stage, locators):
    target, selected = call.get("target"), call.get("target_selected")
    point, seat = call.get("button"), call.get("target_tap")
    if (not isinstance(target, str) or not target.strip() or not isinstance(selected, str)
            or "selected_glow" not in locators.get(selected, {})
            or not isinstance(point, list) or len(point) != 2 or not isinstance(seat, list) or len(seat) != 2):
        raise ValueError(f"第{stage}关丈八蛇矛须记录发动位置和选中目标")
    *picks, payment = _hand_payment(call, stage, locators, name="丈八蛇矛", key="spear", field="cards",
                                    sizes=(2,), verb="选", required=("battle_cancel_button",))
    paid = payment["expect"][1:]
    poses = [paid]
    higher, lower = (locators[name]["hand_slot_selected"] for name in paid)
    if higher["slot"] == lower["slot"] + 1:
        group = _add_locator(locators, f"{paid[0]}_next_to_{lower['slot']}", {
            "hand_slot_selected": {**higher, "group_start": lower["slot"]},
        })
        both = [group, paid[1]]
        poses.append(both)
        for pick in picks:
            current = pick["skip_if"]
            pick["skip_if"] = [current, ["battle_countdown", "battle_cancel_button", *both]]
    confirming = [["battle_active_confirm", *pose, selected] for pose in poses]
    target_alternatives = [["battle_countdown", *pose] for pose in poses[1:]]
    return [
        {"label": "发动丈八蛇矛", "tap": point, "expect": ["battle_countdown", "battle_idle"],
         "timeout": 14, "settle": 0},
        *picks,
        {"label": f"丈八蛇矛选择{target}为杀的目标", "tap": seat, "expect": ["battle_countdown", *paid],
         **({"expect_any": target_alternatives} if target_alternatives else {}),
         "skip_if": confirming, "prefer_skip": True, "timeout": 14, "settle": 0},
        {"label": f"确认丈八蛇矛的杀攻击{target}", "control": "battle_active_confirm", "expect": confirming[0],
         **({"expect_any": confirming[1:]} if len(confirming) > 1 else {}),
         "timeout": 14, "settle": 0, "auxiliary": call.get("auxiliary", [])},
    ]


def _fangquan(call, stage, locators):
    slot, card = call.get("hand_slot"), call.get("card")
    target, selected, point = call.get("target"), call.get("target_selected"), call.get("target_tap")
    if (not isinstance(slot, dict) or not isinstance(card, str) or not card.strip()
            or not isinstance(target, str) or not target.strip()
            or not isinstance(selected, str) or "selected_glow" not in locators.get(selected, {})
            or not isinstance(point, list) or len(point) != 2):
        raise ValueError(f"第{stage}关放权须记录弃牌槽和获得额外回合的角色")
    fixed_hand_point(slot)
    prefix = f"fangquan_{slot.get('layout', 'standard')}_{slot['slot']}_{slot['count']}"
    ready = _add_locator(locators, f"{prefix}_ready", {"hand_slot_ready": slot})
    raised = _add_locator(locators, f"{prefix}_raised", {"hand_slot_selected": slot})
    ready_to_target = ["battle_countdown", "battle_cancel_button", raised]
    confirming = ["battle_active_confirm", raised, selected]
    return [
        {"label": "确认发动放权", "control": "battle_active_confirm",
         "expect": ["battle_countdown", "battle_active_confirm"], "timeout": 14, "settle": 0},
        {"label": f"放权弃{slot['slot']}/{slot['count']}{card}", "hand_slot": slot,
         "expect": ["battle_countdown", "battle_disabled_confirm", ready],
         "skip_if": [raised], "prefer_skip": True, "timeout": 14, "settle": 0},
        {"label": f"放权给{target}额外回合", "tap": point,
         "expect": ready_to_target, "skip_if": confirming, "prefer_skip": True, "timeout": 14, "settle": 0},
        {"label": f"确认放权给{target}", "control": "battle_active_confirm",
         "expect": confirming, "timeout": 14, "settle": 0, "auxiliary": call.get("auxiliary", [])},
    ]


def _hand_payment(call, stage, locators, *, name, key, field, sizes, verb, required=()):
    cards = call.get(field)
    count = call.get("count")
    if (type(count) is not int or not isinstance(cards, list) or len(cards) not in sizes
            or any(not isinstance(card, dict) or type(card.get("slot")) is not int
                   or not isinstance(card.get("card"), str) or not card["card"].strip() for card in cards)
            or len({card["slot"] for card in cards}) != len(cards)):
        raise ValueError(f"第{stage}关{name}须记录当前手牌数和所有不同的选牌槽")
    panel = ["battle_countdown", *required]
    steps, selected = [], []
    for choice in sorted(cards, key=lambda card: card["slot"], reverse=True):
        slot = {"slot": choice["slot"], "count": count, "layout": call.get("layout", "standard")}
        fixed_hand_point(slot)
        prefix = f"{key}_{slot['layout']}_{count}_{slot['slot']}"
        ready = _add_locator(locators, f"{prefix}_ready", {"hand_slot_ready": slot})
        raised = _add_locator(locators, f"{prefix}_raised", {"hand_slot_selected": slot})
        steps.append({"label": f"{name}{verb}{slot['slot']}/{count}{choice['card']}", "hand_slot": slot,
                      "expect": [*panel, "battle_disabled_confirm", *selected, ready],
                      "skip_if": [*panel, *selected, raised], "prefer_skip": True, "timeout": 14, "settle": 0})
        selected.append(raised)
    return [*steps, {"label": f"确认{name}{verb}{len(cards)}张手牌", "control": "battle_active_confirm",
                     "expect": ["battle_active_confirm", *selected], "timeout": 14, "settle": 0,
                     "auxiliary": call.get("auxiliary", [])}]


def _battle_payment(call, stage, locators, *, key, name, verb, response=("battle_countdown",)):
    card, slot = call.get("card"), call.get("hand_slot")
    if not isinstance(card, str) or not card.strip() or not isinstance(slot, dict):
        raise ValueError(f"第{stage}关{name}须记录要{verb}的手牌槽和牌名")
    fixed_hand_point(slot)
    prefix = f"{key}_{slot.get('layout', 'standard')}_{slot['slot']}_{slot['count']}"
    ready = _add_locator(locators, f"{prefix}_ready", {"hand_slot_ready": slot})
    selected = _add_locator(locators, f"{prefix}_selected", {"hand_slot_selected": slot})
    confirming = ["battle_active_confirm", selected]
    return [
        {"label": f"{name}选{slot['slot']}/{slot['count']}{card}", "hand_slot": slot,
         "expect": [*response, "battle_disabled_confirm", ready],
         "skip_if": confirming, "prefer_skip": True, "timeout": 18, "settle": 0,
         "auxiliary": call.get("auxiliary", [])},
        {"label": f"确认{name}{verb}{card}", "control": "battle_active_confirm",
         "expect": confirming, "timeout": 18, "settle": 0},
    ]


def _mingshi_payment(call, stage, locators):
    return _battle_payment(call, stage, locators, key="mingshi", name="名仕", verb="交出")


def _ex_nihilo(call, stage, locators):
    actions = _battle_payment({**call, "card": "无中生有"}, stage, locators, key="ex_nihilo",
                              name="无中生有", verb="使用", response=("battle_idle",))
    select, confirm = actions
    select["label"] = f"{call['hand_slot']['slot']}/{call['hand_slot']['count']}选择无中生有"
    confirm["label"] = "确定使用无中生有"
    return actions


def _equip_card(call, stage, locators):
    return _battle_payment(call, stage, locators, key="equip", name="装备", verb="使用",
                           response=("battle_idle",))


def _xiaoji_draw(call, stage, locators):
    count = call.get("result_hand_count")
    slot = {"slot": count, "count": count, "layout": call.get("layout", "standard")}
    try:
        fixed_hand_point(slot)
    except ValueError as error:
        raise ValueError(f"第{stage}关枭姬须记录摸牌后的手牌数") from error
    filled = _add_locator(locators, f"xiaoji_{slot['layout']}_{count}_present", {"hand_slot_present": slot})
    return [{"label": "确认发动枭姬摸2张牌", "control": "battle_active_confirm",
             "expect": ["battle_countdown", "battle_cancel_button", "battle_active_confirm"],
             "skip_if": ["battle_idle", filled], "prefer_skip": True, "timeout": 14, "settle": 0,
             "auxiliary": call.get("auxiliary", [])}]


def _xiangle_payment(call, stage, locators):
    return _battle_payment(call, stage, locators, key="xiangle", name="享乐", verb="弃置",
                           response=("battle_cancel_button",))


def _discard_phase(call, stage, locators):
    phase = _add_locator(locators, "discard_phase_color", {
        "region": [10 / 1920, 636 / 1080, 148 / 1920, 678 / 1080], "orange_button": .10,
    })
    green = _add_locator(locators, "discard_phase_submit", {
        "region": [766 / 1920, 676 / 1080, 1034 / 1920, 748 / 1080], "green_button": .30,
    })
    *picks, confirm = _hand_payment(call, stage, locators, name="弃牌阶段", key="discard_phase", field="cards",
                                    sizes=range(1, 21), verb="选", required=(phase,))
    for pick in picks:
        pick["expect"].remove("battle_disabled_confirm")
    confirm.pop("control")
    confirm["tap"] = [904 / 1920, 712 / 1080]
    confirm["expect"] = [phase, green, *confirm["expect"][1:]]
    return [*picks, confirm]


def _qingjian_give(call, stage, locators):
    target, tap, selected = (call.get(key) for key in ("target", "target_tap", "target_selected"))
    if (not isinstance(target, str) or not target.strip() or not isinstance(tap, list) or len(tap) != 2
            or not isinstance(selected, str) or "selected_glow" not in locators.get(selected, {})):
        raise ValueError(f"第{stage}关清俭须记录交出的牌槽和接收者座位")
    *picks, confirm = _hand_payment(call, stage, locators, name="清俭", key="qingjian", field="cards",
                                    sizes=range(1, 21), verb="交出")
    paid = confirm["expect"][1:]
    confirm["expect"].append(selected)
    confirm["label"] = f"确认将清俭牌交给{target}"
    return [*picks, {"label": f"清俭选择{target}为接收者", "tap": tap,
                     "expect": ["battle_countdown", *paid], "skip_if": confirm["expect"],
                     "prefer_skip": True, "timeout": 14, "settle": 0}, confirm]


def _nanman_decline(call, stage, locators):
    slot, card, prompt = (call.get(key) for key in ("keep_slot", "card", "prompt"))
    if (not isinstance(slot, dict) or not isinstance(card, str) or not card.strip()
            or not isinstance(prompt, str) or not locators.get(prompt, {}).get("cyan_text")):
        raise ValueError(f"第{stage}关须记录南蛮响应的实机青字提示和要保留的杀所在槽")
    fixed_hand_point(slot)
    return [{"label": f"南蛮响应点取消，保留{slot['slot']}/{slot['count']}{card}", "control": "guide_cancel",
             "expect": ["battle_countdown", "battle_cancel_button", prompt],
             "timeout": 18, "settle": 0, "auxiliary": call.get("auxiliary", [])}]


def _zhulie_mark(call, stage, locators):
    return _battle_payment(call, stage, locators, key="zhulie", name="注烈", verb="标记",
                           response=("battle_cancel_button",))


def _two_battle_options(call, stage, locators):
    if call["skill"] == "督粮选项":
        options, prefix, label = {"观看牌堆": 777, "额外摸牌": 1135}, "duliang", "督粮"
    else:
        options, prefix, label = {"摸2张牌": 777, "清空毅标记": 1135}, "hongyi", "弘毅"
    choice = call.get("option")
    if not isinstance(choice, str) or choice not in options:
        raise ValueError(f"第{stage}关须记录{label}的选项")
    buttons = [_add_locator(locators, f"{prefix}_option_{x}", {
        "region": [(x - 110) / 1920, 681 / 1080, (x + 110) / 1920, 736 / 1080], "green_button": .24,
    }) for x in options.values()]
    return [{"label": f"{label}选择{choice}", "tap": [options[choice] / 1920, 705 / 1080],
             "expect": ["battle_countdown", *buttons], "timeout": 14, "settle": 0,
             "auxiliary": call.get("auxiliary", [])}]


def _farmer_reward(call, stage, locators):
    options = {"回复1点体力": 615, "摸2张牌": 958}
    choice = call.get("option")
    rows = {"upper": 703, "lower": 734}
    layout = call.get("layout", "lower")
    if not isinstance(choice, str) or choice not in options or not isinstance(layout, str) or layout not in rows:
        raise ValueError(f"第{stage}关须记录同伴阵亡后的选项及按钮排布")
    y = rows[layout]
    suffix = "" if layout == "lower" else f"_{layout}"
    buttons = [_add_locator(locators, f"farmer_reward_{x}{suffix}", {
        "region": [(x - 116) / 1920, (y - 30) / 1080, (x + 116) / 1920, (y + 30) / 1080], "green_button": .23,
    }) for x in options.values()]
    return [{"label": f"同伴阵亡后选择{choice}", "tap": [options[choice] / 1920, y / 1080],
             "expect": buttons, "timeout": 20, "settle": 0, "auxiliary": call.get("auxiliary", [])}]


def _liangzhu_option(call, stage, locators):
    options = {"自己摸1张": 615, "令其摸2张": 956}
    choice = call.get("option")
    if not isinstance(choice, str) or choice not in options:
        raise ValueError(f"第{stage}关良助须记录自己摸牌或令回复体力者摸牌")
    buttons = [_add_locator(locators, f"liangzhu_option_{x}", {
        "region": [(x - 116) / 1920, 661 / 1080, (x + 116) / 1920, 738 / 1080], "green_button": .23,
    }) for x in options.values()]
    return [{"label": f"良助选择{choice}牌", "tap": [options[choice] / 1920, 700 / 1080],
             "expect": buttons, "timeout": 16, "settle": 0, "auxiliary": call.get("auxiliary", [])}]


def _skill_order(call, stage, locators):
    options, first = call.get("options"), call.get("first")
    if (not isinstance(options, list) or len(options) != 2
            or any(not isinstance(option, str) or not option.strip() for option in options)
            or options[0] == options[1] or first not in options):
        raise ValueError(f"第{stage}关须记录从左到右的两个技能及先发动的一项")
    centers = (790, 1130)
    buttons = [_add_locator(locators, f"skill_order_{x}", {
        "region": [(x - 112) / 1920, 663 / 1080, (x + 112) / 1920, 743 / 1080], "green_button": .24,
    }) for x in centers]
    return [{"label": f"技能顺序先发动{first}", "tap": [centers[options.index(first)] / 1920, 704 / 1080],
             "expect": ["battle_countdown", *buttons], "timeout": 14, "settle": 0,
             "auxiliary": call.get("auxiliary", [])}]


def _feijing(call, stage, locators):
    mode, choice = call.get("mode"), call.get("option")
    if mode == "colour":
        positions = {"红色": 622, "黑色": 960, "取消": 1302}
        if not isinstance(choice, str) or choice not in positions:
            raise ValueError(f"第{stage}关飞径须记录追加目标的颜色或取消")
        buttons = [_add_locator(locators, f"feijing_colour_{x}", {
            "region": [(x - 112) / 1920, 666 / 1080, (x + 112) / 1920, 736 / 1080], "green_button": .22,
        }) for x in {622, 1302, positions[choice]}]
        return [{"label": f"飞径选{choice}", "tap": [positions[choice] / 1920, 704 / 1080],
                 "expect": buttons, "timeout": 16, "settle": 0, "auxiliary": call.get("auxiliary", [])}]
    directions = {"左": 826, "右": 1095}
    if mode != "route" or not isinstance(choice, str) or choice not in directions:
        raise ValueError(f"第{stage}关飞径须记录选择的路径方向")
    x = directions[choice]
    arrow = _add_locator(locators, f"feijing_route_arrow_{x}", {
        "region": [(x - 35) / 1920, 545 / 1080, (x + 39) / 1920, 598 / 1080], "orange_button": .05,
    })
    cancel = _add_locator(locators, "feijing_route_cancel", {
        "region": [1164 / 1920, 690 / 1080, 1328 / 1920, 738 / 1080], "green_button": .18,
    })
    confirm = _add_locator(locators, "feijing_route_confirm", {
        "region": [858 / 1920, 678 / 1080, 1064 / 1920, 752 / 1080], "green_button": .19,
    })
    return [
        {"label": f"飞径点{choice}向路径", "tap": [x / 1920, 570 / 1080],
         "expect": [arrow, cancel], "timeout": 16, "settle": 0},
        {"label": f"确认飞径的{choice}向路径", "tap": [960 / 1920, 714 / 1080],
         "expect": [cancel, confirm], "timeout": 16, "settle": 0, "auxiliary": call.get("auxiliary", [])},
    ]


def _weipo_option(call, stage, locators):
    mode = call.get("mode", "choose")
    if mode == "obtain":
        return _battle_payment(call, stage, locators, key="weipo", name="危迫", verb="弃置",
                               response=("battle_cancel_button",))
    if mode != "choose":
        raise ValueError(f"第{stage}关危迫须记录选牌名或弃杀取牌")
    card = call.get("card")
    cards = {"过河拆桥": 643, "无中生有": 854, "无懈可击": 1065, "兵临城下": 1275}
    if not isinstance(card, str) or card not in cards:
        raise ValueError(f"第{stage}关危迫须记录四项牌名中的一项")
    # 牌名面板会压暗底层红条。检查面板两端卡面位置和中下方取消控件。
    edges = [_add_locator(locators, f"weipo_card_face_{x}",
                          _brightness((x - 44, 384, x + 44, 442), occupied=True, floor=.58))
             for x in (643, 1275)]
    cancel = _add_locator(locators, "weipo_panel_cancel", {
        "region": [881 / 1920, 675 / 1080, 1039 / 1920, 719 / 1080], "green_button": .15,
    })
    return [{"label": f"危迫从四项中选择{card}", "tap": [cards[card] / 1920, 449 / 1080],
             "expect": [*edges, cancel], "timeout": 14, "settle": 0, "auxiliary": call.get("auxiliary", [])}]


def _pindian_select(call, stage, locators):
    slot, card = call.get("hand_slot"), call.get("card")
    opponents = call.get("opponents", 1)
    side = call.get("own_side", "left")
    if (not isinstance(card, str) or not card.strip() or not isinstance(slot, dict)
            or type(opponents) is not int or opponents not in (1, 2)
            or side not in ("left", "right") or (side == "right" and opponents != 1)):
        raise ValueError(f"第{stage}关拼点须记录手牌槽、预定牌及一至两名对手")
    fixed_hand_point(slot)
    timer = _add_locator(locators, "pindian_selection_countdown", {"countdown_layout": "single_row_picker_confirm"})
    shifted = _add_locator(locators, "pindian_confirmation_countdown", {"countdown_layout": "pindian_reward"})
    left, right = (778, 914) if opponents == 1 else (518, 646)
    marker = f"pindian_own_card_present_{opponents}"
    if side == "right":
        left, right = 1120, 1259
        marker += "_right"
    populated = _add_locator(locators, marker, {
        "region": [left / 1920, 344 / 1080, right / 1920, 408 / 1080], "min_brightness": .48,
    })
    active = _add_locator(locators, "pindian_active_confirm", {
        "region": [867 / 1920, 621 / 1080, 1053 / 1920, 671 / 1080], "green_button": .24,
    })
    prefix = f"pindian_{slot.get('layout', 'standard')}_{slot['slot']}_{slot['count']}"
    ready = _add_locator(locators, f"{prefix}_ready", {"hand_slot_ready": slot})
    panel_guards = call.get("panel_guards", [])
    if not isinstance(panel_guards, list) or any(not isinstance(key, str) or key not in locators
                                                 for key in panel_guards):
        raise ValueError(f"第{stage}关拼点的面板条件须引用已定义的原生定位器")
    confirming = [[countdown, populated, active, *panel_guards] for countdown in (timer, shifted)]
    return [
        {"label": f"拼点选{slot['slot']}/{slot['count']}{card}", "hand_slot": slot,
         "expect": [timer, ready, *panel_guards], "expect_any": [[shifted, ready, *panel_guards]],
         "skip_if": confirming, "prefer_skip": True, "timeout": 14, "settle": 0,
         "auxiliary": call.get("auxiliary", [])},
        {"label": f"确认以{card}拼点", "tap": [960 / 1920, 650 / 1080], "expect": confirming[0],
         "expect_any": confirming[1:], "timeout": 14, "settle": 0},
    ]


def _jianji(call, stage, locators):
    slot, card = call.get("hand_slot"), call.get("card")
    button, targets, reserve = call.get("button"), call.get("targets"), call.get("reserve_slot")
    if (not isinstance(slot, dict) or not isinstance(card, str) or not card.strip()
            or not isinstance(button, list) or len(button) != 2
            or not isinstance(targets, list) or len(targets) != 2 or any(
                not isinstance(target, dict) or not isinstance(target.get("tap"), list)
                or len(target["tap"]) != 2 or not isinstance(target.get("selected"), str)
                or "selected_glow" not in locators.get(target["selected"], {}) for target in targets
            ) or targets[0]["selected"] == targets[1]["selected"]):
        raise ValueError(f"第{stage}关间计须记录要暗选的手牌槽和两名不同的拼点角色")
    fixed_hand_point(slot)
    if reserve is not None and (not isinstance(reserve, dict)
                                or any(type(reserve.get(key)) is not int for key in ("slot", "count"))
                                or reserve["slot"] != reserve["count"] or reserve["count"] != slot["count"] + 1):
        raise ValueError(f"第{stage}关间计牌须记录包含临时牌的最右侧槽位")
    x, y = button
    skill = _add_locator(locators, f"jianji_button_{round(x * 1920)}_{round(y * 1080)}", {
        "region": [x - 53 / 1920, y - 25 / 1080, x + 53 / 1920, y + 25 / 1080], "green_button": .20,
    })
    prefix = f"jianji_{slot.get('layout', 'standard')}_{slot['slot']}_{slot['count']}"
    available = _add_locator(locators, f"{prefix}_ready", {"hand_slot_ready": slot})
    raised = _add_locator(locators, f"{prefix}_raised", {"hand_slot_selected": slot})
    panel = ["battle_countdown", "battle_cancel_button", skill]
    first, second = (target["selected"] for target in targets)
    timing = {"timeout": 14, "settle": 0}
    actions = [
        {"label": "发动间计", "tap": button, "expect": ["battle_countdown", "battle_idle", skill], **timing},
        {"label": f"间计暗选{slot['slot']}/{slot['count']}{card}", "hand_slot": slot,
         "expect": [*panel, available], "skip_if": [*panel, raised], "prefer_skip": True, **timing},
        {"label": "间计选择第一名拼点角色", "tap": targets[0]["tap"], "expect": [*panel, raised],
         "skip_if": [*panel, raised, first], "prefer_skip": True, **timing},
        {"label": "间计选择第二名拼点角色", "tap": targets[1]["tap"], "expect": [*panel, raised, first],
         "skip_if": [*panel, raised, first, second], "prefer_skip": True, **timing},
        {"label": "确认间计的两名拼点角色和暗选牌", "control": "battle_active_confirm",
         "expect": [*panel, raised, first, second, "battle_active_confirm"], **timing},
    ]
    if reserve is not None:
        actions.extend(_pindian_select({"hand_slot": reserve, "card": f"间计牌（暗选{card}）"}, stage, locators))
    return actions


def _guzheng_return(call, stage, locators):
    slot, count, card, remaining = (call.get(key) for key in ("slot", "count", "card", "remaining"))
    options = {"获得": 800, "弃置": 1119}
    if (type(slot) is not int or type(count) is not int or not 1 <= slot <= count <= 7
            or not isinstance(card, str) or not card.strip()
            or not isinstance(remaining, str) or remaining not in options):
        raise ValueError(f"第{stage}关固政须记录归还牌槽和剩余牌的处理方式")
    x = round(957 + (slot - (count + 1) / 2) * 196)
    timer = _add_locator(locators, "guzheng_picker_countdown", {"countdown_layout": "single_row_picker_confirm"})
    present = _add_locator(locators, f"guzheng_{slot}_{count}_present",
                           _brightness((x - 64, 328, x + 64, 372), occupied=True, floor=.50))
    selected = _add_locator(locators, f"guzheng_{slot}_{count}_selected", {
        "region": [(x - 71) / 1920, 313 / 1080, (x + 73) / 1920, 321 / 1080],
        "selected_glow": .16,
    })
    button_x = options[remaining]
    button = _add_locator(locators, f"guzheng_remaining_{button_x}", {
        "region": [(button_x - 110) / 1920, 609 / 1080, (button_x + 110) / 1920, 659 / 1080],
        "green_button": .23,
    })
    confirming = [timer, selected, button]
    return [
        {"label": f"固政选{slot}/{count}{card}归还", "tap": [x / 1920, 431 / 1080],
         "expect": [timer, present], "skip_if": confirming, "prefer_skip": True,
         "auxiliary": call.get("auxiliary", []), "timeout": 14, "settle": 0},
        {"label": f"固政{remaining}剩余牌", "tap": [button_x / 1920, 635 / 1080],
         "expect": confirming, "timeout": 14, "settle": 0},
    ]


def _fire_attack(call, stage, locators):
    if call.get("mode") == "discard":
        return _battle_payment(call, stage, locators, key="fire_attack", name="火攻", verb="弃置",
                               response=("battle_countdown", "battle_cancel_button"))
    slot, selected = call.get("hand_slot"), call.get("target_selected")
    if (call.get("target") != "self" or not isinstance(slot, dict)
            or not isinstance(selected, str) or selected not in locators
            or "selected_glow" not in locators[selected]):
        raise ValueError(f"第{stage}关自用火攻须记录已选牌槽和自己的选中描边")
    fixed_hand_point(slot)
    name = f"self_fire_{slot.get('layout', 'standard')}_{slot['slot']}_{slot['count']}_raised"
    raised = _add_locator(locators, name, {"hand_slot_selected": slot})
    confirming = ["battle_active_confirm", raised, selected]
    return [
        {"label": "点自己为火攻目标", "tap": [1786 / 1920, 882 / 1080],
         "expect": ["battle_countdown", "battle_cancel_button", raised],
         "skip_if": confirming, "prefer_skip": True, "timeout": 14, "settle": 0},
        {"label": "确认火攻自己的选中目标", "control": "battle_active_confirm",
         "expect": confirming, "timeout": 14, "settle": 0, "auxiliary": call.get("auxiliary", [])},
    ]


def _borrowed_sword(call, stage, locators):
    slot = call.get("hand_slot")
    targets = [call.get("weapon_owner"), call.get("slash_victim")]
    if not isinstance(slot, dict) or any(
        not isinstance(target, dict)
        or not isinstance(target.get("tap"), list) or len(target["tap"]) != 2
        or target.get("selected") not in locators
        or "selected_glow" not in locators[target["selected"]]
        for target in targets
    ):
        raise ValueError(f"第{stage}关借刀杀人须记录手牌槽、持武器者和被杀者的座位和选中描边")
    if targets[0]["selected"] == targets[1]["selected"]:
        raise ValueError(f"第{stage}关借刀杀人的两个座位必须不同")
    fixed_hand_point(slot)
    prefix = f"borrowed_sword_{slot.get('layout', 'standard')}_{slot['slot']}_{slot['count']}"
    ready = _add_locator(locators, f"{prefix}_ready", {"hand_slot_ready": slot})
    raised = _add_locator(locators, f"{prefix}_raised", {"hand_slot_selected": slot})
    owner, victim = (target["selected"] for target in targets)
    countdown = ["battle_countdown", raised]
    confirming = ["battle_active_confirm", raised, owner, victim]
    return [
        {"label": f"借刀杀人选{slot['slot']}/{slot['count']}手牌", "hand_slot": slot,
         "expect": ["battle_countdown", "battle_disabled_confirm", ready],
         "skip_if": [raised], "prefer_skip": True, "timeout": 18, "settle": 0},
        {"label": "借刀杀人选择持武器者", "tap": targets[0]["tap"],
         "expect": countdown, "skip_if": [*countdown, owner], "prefer_skip": True, "timeout": 18, "settle": 0},
        {"label": "借刀杀人选择被杀者", "tap": targets[1]["tap"],
         "expect": [*countdown, owner], "skip_if": confirming, "prefer_skip": True, "timeout": 18, "settle": 0},
        {"label": "借刀杀人确认两个目标", "control": "battle_active_confirm",
         "expect": confirming, "timeout": 18, "settle": 0, "auxiliary": call.get("auxiliary", [])},
    ]


def _huxiao_option(call, stage, locators):
    choices = {"造成火焰伤害": 366, "使用牌无距离限制": 824, "背水": 1252, "取消": 1594}
    option = call.get("option")
    if not isinstance(option, str) or option not in choices:
        raise ValueError(f"第{stage}关虎啸须明确记录所选选项")
    x = choices[option]
    button = _add_locator(locators, f"huxiao_option_{x}", {
        "region": [(x - 104) / 1920, 665 / 1080, (x + 104) / 1920, 738 / 1080], "green_button": .24,
    })
    cancel = _add_locator(locators, "huxiao_option_1594", {
        "region": [1490 / 1920, 665 / 1080, 1698 / 1920, 738 / 1080], "green_button": .24,
    })
    return [{"label": f"虎啸选择{option}", "tap": [x / 1920, 704 / 1080],
             "expect": ["battle_countdown", *dict.fromkeys((button, cancel))],
             "timeout": 14, "settle": 0, "auxiliary": call.get("auxiliary", [])}]


def _zhengnan(call, stage, locators):
    mode = call.get("mode")
    if mode == "accept":
        return [{"label": "确认发动征南", "control": "battle_active_confirm",
                 "expect": ["battle_countdown", "battle_active_confirm"],
                 "timeout": 14, "settle": 0, "auxiliary": call.get("auxiliary", [])}]
    skills = ("武圣", "当先", "制蛮")
    available, choice = call.get("available"), call.get("option")
    positions = {1: (960,), 2: (760, 1260), 3: (620, 960, 1300)}
    if (mode != "choose" or not isinstance(available, list) or len(available) not in positions
            or available != [skill for skill in skills if skill in available] or choice not in available):
        raise ValueError(f"第{stage}关征南须按面板顺序记录所有剩余技能及所选技能")
    centers = positions[len(available)]
    return _battle_option_group(call, locators, key="zhengnan", name="征南", centers=centers,
                                index=available.index(choice), choice=choice)


def _zhuji(call, stage, locators):
    options = ("摸2张牌", "回复体力", "获得护甲")
    choice = call.get("option")
    if choice not in options:
        raise ValueError(f"第{stage}关筑墼须记录所选结算奖励")
    return _battle_option_group(call, locators, key="zhuji", name="筑墼", centers=(620, 960, 1300),
                                index=options.index(choice), choice=choice)


def _miaolue(call, stage, locators):
    choices = ("摸2张牌", "获得智囊", "取消")
    choice = call.get("option")
    if choice not in choices:
        raise ValueError(f"第{stage}关妙略须预置选择的选项")
    route = _battle_option_group(call, locators, key="miaolue", name="妙略", centers=(620, 960, 1300),
                                 index=choices.index(choice), choice=choice)
    if choice != "获得智囊":
        return route
    card, slot = call.get("card"), call.get("card_slot")
    if not isinstance(card, str) or not card.strip() or type(slot) is not int or not 1 <= slot <= 3:
        raise ValueError(f"第{stage}关妙略须记录所选智囊及其从左数的槽位")
    centers = (786, 960, 1134)
    tiles = [_add_locator(locators, f"miaolue_tactic_{index}", {
        "region": [(x - 41) / 1920, 354 / 1080, (x + 41) / 1920, 390 / 1080], "min_brightness": .61,
    }) for index, x in enumerate(centers, start=1)]
    route.append({"label": f"妙略取{slot}/3槽{card}", "tap": [centers[slot - 1] / 1920, 476 / 1080],
                  "expect": tiles, "timeout": 14, "settle": 0,
                  "auxiliary": call.get("picker_auxiliary", [])})
    return route


def _sijian(call, stage, locators):
    options = ("其他角色使用牌后弃牌", "当前回合角色摸牌")
    dying = call.get("dying", False)
    if type(dying) is not bool:
        raise ValueError(f"第{stage}关死谏须标明是否为濒死时的三选项面板")
    choices = (*options, "取消") if dying else (*options, "背水", "取消")
    centers = (536, 1095, 1519) if dying else (368, 911, 1342, 1682)
    choice = call.get("option")
    if choice not in choices:
        raise ValueError(f"第{stage}关死谏须预置选择的选项")
    return _battle_option_group(call, locators, key="sijian", name="死谏", centers=centers,
                                index=choices.index(choice), choice=choice)


def _battle_option_group(call, locators, *, key, name, centers, index, choice):
    buttons = [
        _add_locator(locators, f"{key}_choice_{x}", {
            "region": [(x - 64) / 1920, 670 / 1080, (x + 64) / 1920, 731 / 1080],
            "green_button": .23,
        }) for x in centers
    ]
    x = centers[index]
    return [{"label": f"{name}选择{choice}", "tap": [x / 1920, 705 / 1080],
             "expect": ["battle_countdown", *buttons],
             "timeout": 14, "settle": 0, "auxiliary": call.get("auxiliary", [])}]


def _field_move(call, stage, locators):
    skill, card = call["skill"], call.get("card")
    position, row = call.get("slot"), call.get("from_row")
    draw = call.get("draw")
    columns = {"weapon": 350, "armor": 560, "minus_one": 770, "plus_one": 980,
               "judgment_1": 1262, "judgment_2": 1472, "judgment_3": 1683}
    if skill == "远谟":
        rows = {"top": 280, "bottom": 547}
        countdown_layout, confirm_y = "card_picker_confirm", 786
        card_face_offset = -72
    else:
        rows = {"top": 351, "bottom": 630}
        countdown_layout, confirm_y = "field_card_picker", 822
        card_face_offset = -102
    if (not isinstance(position, str) or position not in columns or not isinstance(row, str) or row not in rows
            or not isinstance(card, str) or not card.strip()):
        raise ValueError(f"第{stage}关{skill}须记录起始排、牌的区域槽位和牌名")
    if draw is not None and (skill != "远谟" or not isinstance(draw, str) or not draw.strip()):
        raise ValueError(f"第{stage}关仅远谟可记录移牌后的摸牌角色")
    x = columns[position]
    y = rows[row]
    to_y = rows["bottom" if row == "top" else "top"]
    timer = _add_locator(locators, f"field_move_{countdown_layout}_countdown", {"countdown_layout": countdown_layout})
    def occupied(row_y):
        top = row_y + card_face_offset
        return _brightness((x - 55, top, x + 55, top + 47), occupied=True, floor=.51)

    source = _add_locator(locators, f"field_move_{position}_{y}_present",
                          occupied(y))
    destination = _add_locator(locators, f"field_move_{position}_{to_y}_present",
                               occupied(to_y))
    green = _add_locator(locators, f"field_move_confirm_{confirm_y}", {
        "region": [867 / 1920, (confirm_y - 32) / 1080, 1052 / 1920, (confirm_y + 31) / 1080],
        "green_button": .25,
    })
    actions = [
        {"label": f"{skill}点牌移动{card}", "tap": [x / 1920, y / 1080],
         "expect": [timer, source], "skip_if": [timer, destination, green], "prefer_skip": True,
         "timeout": 16, "settle": 0},
        {"label": f"确认{skill}已移动{card}", "tap": [960 / 1920, confirm_y / 1080],
         "expect": [timer, destination, green], "timeout": 16, "settle": 0,
         "auxiliary": call.get("auxiliary", [])},
    ]
    if draw is not None:
        actions.append({"label": f"确认远谟令{draw}摸一张牌", "control": "battle_active_confirm",
                        "expect": ["battle_countdown", "battle_cancel_button", "battle_active_confirm"],
                        "skip_if": ["battle_idle"], "prefer_skip": True, "timeout": 12, "settle": 0})
    return actions


def _wusheng(call, stage, locators):
    return _conversion_slash(call, stage, locators, key="wusheng", skill="武圣")


def _ganjue(call, stage, locators):
    if call.get("area") != "equipment":
        raise ValueError(f"第{stage}关敢决须记录作为素材的装备牌")
    return _conversion_slash(call, stage, locators, key="ganjue", skill="敢决")


def _shanxi_duel(call, stage, locators):
    slot, card, button, target, seat = (call.get(key) for key in
                                       ("hand_slot", "card", "button", "target_selected", "target_tap"))
    if (not isinstance(slot, dict) or not isinstance(card, str) or not card.strip()
            or not isinstance(button, list) or len(button) != 2 or not isinstance(seat, list) or len(seat) != 2
            or not isinstance(target, str) or "selected_glow" not in locators.get(target, {})):
        raise ValueError(f"第{stage}关闪袭须记录应机牌槽、技能按钮和决斗的目标座位")
    fixed_hand_point(slot)
    prefix = f"shanxi_{slot.get('layout', 'standard')}_{slot['slot']}_{slot['count']}"
    ready = _add_locator(locators, f"{prefix}_ready", {"hand_slot_ready": slot})
    raised = _add_locator(locators, f"{prefix}_raised", {"hand_slot_selected": slot})
    confirming = ["battle_active_confirm", raised, target]
    timing = {"timeout": 16, "settle": 0}
    return [
        {"label": "发动闪袭", "tap": button, "expect": ["battle_idle"], **timing},
        {"label": f"闪袭选择{slot['slot']}/{slot['count']}{card}当决斗", "hand_slot": slot,
         "expect": ["battle_cancel_button", ready], "skip_if": ["battle_cancel_button", raised],
         "prefer_skip": True, **timing},
        {"label": "选择闪袭决斗目标", "tap": seat, "expect": ["battle_cancel_button", raised],
         "skip_if": confirming, "prefer_skip": True, **timing},
        {"label": "确认闪袭的应机牌和决斗目标", "control": "battle_active_confirm", "expect": confirming,
         "auxiliary": call.get("auxiliary", []), **timing},
    ]


def _conversion_slash(call, stage, locators, *, key, skill):
    slot, card, mode = call.get("hand_slot"), call.get("card"), call.get("mode")
    area, point = call.get("area"), call.get("button")
    if (not isinstance(slot, dict) or not isinstance(card, str) or not card.strip()
            or mode not in ("play", "response") or area not in ("hand", "equipment")
            or not isinstance(point, list) or len(point) != 2):
        raise ValueError(f"第{stage}关{skill}须记录发动点、使用时机、牌的区域和点击槽位")
    fixed_hand_point(slot)
    x, y = point
    button = _add_locator(locators, f"{key}_{round(x * 1920)}_{round(y * 1080)}_button", {
        "region": [x - 52 / 1920, y - 37 / 1080, x + 52 / 1920, y + 37 / 1080], "green_button": .23,
    })
    prefix = f"{key}_{slot.get('layout', 'standard')}_{slot['slot']}_{slot['count']}"
    ready = _add_locator(locators, f"{prefix}_ready", {"hand_slot_ready": slot})
    raised = _add_locator(locators, f"{prefix}_raised", {"hand_slot_selected": slot})
    converted = ["battle_cancel_button", button]
    confirming = ["battle_active_confirm", raised, button]
    before = "battle_idle"
    if mode == "play":
        selected, target = call.get("target_selected"), call.get("target")
        if (not isinstance(target, str) or not target.strip() or not isinstance(selected, str)
                or "selected_glow" not in locators.get(selected, {})):
            raise ValueError(f"第{stage}关{skill}出杀须记录目标和选中描边")
        confirming.append(selected)
    else:
        before = "battle_cancel_button"
    area_label = "手牌" if area == "hand" else "装备"
    return [
        {"label": f"发动{skill}", "tap": point, "expect": ["battle_countdown", before, button],
         "timeout": 14, "settle": 0, "auxiliary": call.get("auxiliary", [])},
        {"label": f"{skill}选{slot['slot']}/{slot['count']}{area_label}{card}", "hand_slot": slot,
         "expect": [*converted, "battle_disabled_confirm", ready],
         "skip_if": [*converted, raised], "prefer_skip": True,
         "timeout": 14, "settle": 0},
        {"label": f"确认{skill}将{card}当杀", "control": "battle_active_confirm",
         "expect": confirming, "timeout": 14, "settle": 0},
    ]


def _xionghuo(call, stage, locators):
    target, selected = call.get("target"), call.get("target_selected")
    point, seat = call.get("button"), call.get("target_tap")
    if (not isinstance(target, str) or not target.strip() or not isinstance(selected, str)
            or "selected_glow" not in locators.get(selected, {})
            or not isinstance(point, list) or len(point) != 2 or not isinstance(seat, list) or len(seat) != 2):
        raise ValueError(f"第{stage}关凶镬须记录发动点和要加暴戾的座位与选中描边")
    ready = ["battle_countdown", "battle_cancel_button"]
    confirming = ["battle_active_confirm", selected]
    return [
        {"label": "发动凶镬", "tap": point, "expect": ["battle_countdown", "battle_idle"],
         "timeout": 14, "settle": 0, "auxiliary": call.get("auxiliary", [])},
        {"label": f"凶镬选择{target}", "tap": seat, "expect": [*ready, "battle_disabled_confirm"],
         "skip_if": confirming, "prefer_skip": True, "timeout": 14, "settle": 0},
        {"label": f"确认给{target}添加暴戾", "control": "battle_active_confirm",
         "expect": confirming, "timeout": 14, "settle": 0},
    ]


def _chongjian(call, stage, locators):
    if call.get("mode") == "equipment":
        return _chongjian_equipment(call, stage, locators)
    options = {"杀": (854, 391), "雷杀": (1098, 391), "火杀": (854, 509), "酒": (1098, 509)}
    option, slot = call.get("option"), call.get("hand_slot")
    if not isinstance(option, str) or option not in options or not isinstance(slot, dict):
        raise ValueError(f"第{stage}关冲坚须记录装备牌槽与转换结果")
    fixed_hand_point(slot)
    x, y = options[option]
    raised = _add_locator(locators, f"chongjian_{slot['slot']}_{slot['count']}_raised", {
        "hand_slot_selected": slot,
    })
    panel = _add_locator(locators, "chongjian_countdown", {"countdown_layout": "single_row_picker"})
    choice = _add_locator(locators, f"chongjian_option_{x}_{y}", {
        "region": [(x - 56) / 1920, (y - 18) / 1080, (x + 56) / 1920, (y + 18) / 1080],
        "min_brightness": .46,
    })
    return [{"label": f"冲坚选{option}", "tap": [x / 1920, y / 1080],
             "expect": [panel, raised, choice], "timeout": 14, "settle": 0,
             "auxiliary": call.get("auxiliary", [])}]


def _chongjian_equipment(call, stage, locators):
    columns = {"weapon": 708, "armor": 905, "plus_one": 1103, "minus_one": 1300}
    picks, target = call.get("take"), call.get("target")
    if (not isinstance(target, str) or not target.strip() or not isinstance(picks, list) or not 1 <= len(picks) <= 4
            or any(not isinstance(pick, dict) or not isinstance(pick.get("slot"), str) or pick["slot"] not in columns
                   or not isinstance(pick.get("card"), str) or not pick["card"].strip() for pick in picks)
            or len({pick["slot"] for pick in picks}) != len(picks)):
        raise ValueError(f"第{stage}关冲坚须记录对象与每件装备的不同槽位")
    timer = _add_locator(locators, "chongjian_equipment_countdown", {
        "countdown_layout": "single_row_picker_confirm",
    })
    green = _add_locator(locators, "chongjian_equipment_confirm", {
        "region": [862 / 1920, 625 / 1080, 1058 / 1920, 683 / 1080], "green_button": .23,
    })
    steps, picked = [], []
    for pick in picks:
        x = columns[pick["slot"]]
        present = _add_locator(locators, f"chongjian_equipment_{x}_present",
                               _brightness((x - 56, 354, x + 56, 411), occupied=True, floor=.50))
        selected = _add_locator(locators, f"chongjian_equipment_{x}_selected", {
            "region": [(x - 65) / 1920, 324 / 1080, (x + 65) / 1920, 342 / 1080], "selected_glow": .03,
        })
        steps.append({"label": f"冲坚选{target}装备区的{pick['card']}", "tap": [x / 1920, 452 / 1080],
                      "expect": [timer, present, *picked], "skip_if": [timer, *picked, selected],
                      "prefer_skip": True, "timeout": 14, "settle": 0})
        picked.append(selected)
    return [*steps, {"label": f"确认冲坚获取{len(picked)}件装备", "tap": [960 / 1920, 654 / 1080],
                     "expect": [timer, green, *picked], "timeout": 14, "settle": 0,
                     "auxiliary": call.get("auxiliary", [])}]


def _zhenfeng(call, stage, locators):
    if call.get("mode") == "open":
        button = _add_locator(locators, "zhenfeng_battle_button", {
            "region": [1290 / 1920, 871 / 1080, 1420 / 1920, 926 / 1080], "green_button": .22,
        })
        return [{"label": "点击已亮起的振锋", "tap": [1350 / 1920, 896 / 1080],
                 "expect": ["battle_countdown", "battle_idle", button], "timeout": 14, "settle": 0}]
    if call.get("mode") == "offer":
        return _zhenfeng_offer(call, stage, locators)
    columns = {"酣战": 670, "战烈": 1248}
    rows = {"当前体力值": 402, "已损失体力值": 507, "存活角色数": 611}
    changes = call.get("changes")
    if "changes" not in call and isinstance(skill := call.get("target_skill"), str):
        changes = {skill: call.get("option")}
    if (not isinstance(changes, dict) or not changes
            or any(skill not in columns or not isinstance(option, str) or option not in rows
                   for skill, option in changes.items())):
        raise ValueError(f"第{stage}关振锋须记录技能列与所选数值")
    timer = _add_locator(locators, "zhenfeng_modifier_countdown", {"countdown_layout": "skill_modifier"})
    green = _add_locator(locators, "zhenfeng_modifier_confirm", {
        "region": [860 / 1920, 705 / 1080, 1065 / 1920, 766 / 1080], "green_button": .28,
    })
    return [
        *({"label": f"振锋把{skill}改为{option}", "tap": [columns[skill] / 1920, rows[option] / 1080],
           "expect": [timer], "timeout": 14, "settle": .08} for skill, option in changes.items()),
        {"label": "确认振锋的技能修改", "tap": [960 / 1920, 735 / 1080],
         "expect": [timer, green], "timeout": 14, "settle": 0, "auxiliary": call.get("auxiliary", [])},
    ]


def _zhenfeng_offer(call, stage, locators):
    options = {"回复2点体力": 620, "修改技能": 988, "取消": 1326}
    choice = call.get("option")
    if not isinstance(choice, str) or choice not in options:
        raise ValueError(f"第{stage}关振锋须记录所选菜单动作")
    x = options[choice]
    buttons = []
    for center in dict.fromkeys((988, x)):
        buttons.append(_add_locator(locators, f"zhenfeng_offer_{center}", {
            "region": [(center - 54) / 1920, 681 / 1080, (center + 54) / 1920, 730 / 1080],
            "green_button": .25,
        }))
    step = {"label": f"振锋选择{choice}", "tap": [x / 1920, 704 / 1080],
            "expect": ["battle_countdown", *buttons], "timeout": 14, "settle": 0,
            "auxiliary": call.get("auxiliary", [])}
    if choice == "取消" and call.get("optional") is True:
        step.update(skip_if=["battle_idle"], prefer_skip=True)
    return [step]


def _zhanlie(call, stage, locators):
    options = {
        "目标+1": (669, 423), "伤害+1": (1244, 423),
        "需额外弃置一张牌响应": (669, 525), "结算结束后摸2张牌": (1244, 525),
    }
    effects = call.get("effects", [call.get("option")])
    if (not isinstance(effects, list) or not effects
            or any(not isinstance(effect, str) or effect not in options for effect in effects)
            or len(set(effects)) != len(effects)):
        raise ValueError(f"第{stage}关战烈须记录所有不同的额外效果")
    timer = _add_locator(locators, "zhanlie_effect_countdown", {"countdown_layout": "single_row_picker_confirm"})
    green = _add_locator(locators, "zhanlie_effect_green", {
        "region": [856 / 1920, 622 / 1080, 1059 / 1920, 694 / 1080], "green_button": .26,
    })
    steps, selected = [], []
    for effect in effects:
        x, y = options[effect]
        marked = _add_locator(locators, f"zhanlie_effect_{x}_{y}_selected", {
            "region": [(x - 190) / 1920, (y - 46) / 1080, (x + 190) / 1920, (y - 38) / 1080],
            "selected_glow": .04,
        })
        steps.append({"label": f"战烈选择{effect}", "tap": [x / 1920, y / 1080],
                      "expect": [timer, *selected], "skip_if": [timer, *selected, marked], "prefer_skip": True,
                      "timeout": 14, "settle": 0})
        selected.append(marked)
    return [*steps, {"label": f"确认战烈选择{'、'.join(effects)}", "tap": [960 / 1920, 659 / 1080],
                     "expect": [timer, green, *selected], "timeout": 14, "settle": 0,
                     "auxiliary": call.get("auxiliary", [])}]


def _jianyan_option(call, stage, locators):
    option = call.get("option")
    columns = {"基本牌": 539, "锦囊牌": 749, "装备牌": 959, "红色牌": 1169, "黑色牌": 1379}
    if not isinstance(option, str) or option not in columns:
        raise ValueError(f"第{stage}关荐言须记录牌类别或颜色")
    x = columns[option]
    bar = _add_locator(locators, "jianyan_picker_countdown", {"countdown_layout": "pindian_reward"})
    occupied = _add_locator(locators, f"jianyan_option_{x}_present", {
        "region": [(x - 59) / 1920, 343 / 1080, (x + 59) / 1920, 395 / 1080], "min_brightness": .48,
    })
    selected = _add_locator(locators, f"jianyan_option_{x}_selected", {
        "region": [(x - 84) / 1920, 326 / 1080, (x + 84) / 1920, 339 / 1080], "selected_glow": .11,
    })
    green = _add_locator(locators, "jianyan_active_confirm", {
        "region": [865 / 1920, 640 / 1080, 1055 / 1920, 703 / 1080], "green_button": .24,
    })
    confirmation = [bar, selected, green]
    return [
        {"label": f"荐言选择{option}", "tap": [x / 1920, 457 / 1080],
         "expect": [bar, occupied], "skip_if": confirmation, "prefer_skip": True,
         "auxiliary": call.get("auxiliary", []), "timeout": 14, "settle": 0},
        {"label": f"确认荐言选择{option}", "tap": [960 / 1920, 674 / 1080],
         "expect": confirmation, "timeout": 14, "settle": 0},
    ]


def _deck_take_rows(call, stage, locators):
    skill = call["skill"]
    if skill == "罪论":
        first_x, top_head, bottom_head, top_y, bottom_y, confirm_y = 741, 188, 470, 308, 568, 803
        prefix, timer_layout, max_source = "zuilun", "card_picker_confirm", 3
    else:
        first_x, top_head, bottom_head, top_y, bottom_y, confirm_y = 635, 219, 500, 323, 603, 832
        prefix, timer_layout, max_source = "xunxun", "deck_reorder", 4
    takes = call.get("take")
    if not isinstance(takes, list) or len(takes) not in ((0, 2) if skill == "罪论" else (2,)):
        raise ValueError(f"第{stage}关{skill}须记录要移入下排的两张牌")
    timer = _add_locator(locators, f"{prefix}_reorder_timer", {"countdown_layout": timer_layout})
    green = _add_locator(locators, f"{prefix}_active_confirm", {
        "region": [866 / 1920, (confirm_y - 29) / 1080, 1053 / 1920, (confirm_y + 26) / 1080], "green_button": .24,
    })

    def center(index):
        return first_x + (index - 1) * 210

    def occupied(row, index, top):
        x = center(index)
        return _add_locator(locators, f"{prefix}_{row}_{index}_present",
                            _brightness((x - 65, top, x + 65, top + 30), occupied=True, floor=.48))

    if not takes:
        top_cards = [occupied("top", index, top_head) for index in (1, 2, 3)]
        return [{"label": "罪论保留上排牌序并确认获得零张", "tap": [960 / 1920, confirm_y / 1080],
                 "expect": [green, *top_cards], "timeout": 14, "settle": 0}]

    steps, selected = [], []
    for position, take in enumerate(takes, 1):
        if not isinstance(take, dict):
            raise ValueError(f"第{stage}关{skill}须记录上排列号和牌名")
        source, card = take.get("source"), take.get("card")
        if type(source) is not int or not 1 <= source <= max_source or not isinstance(card, str) or not card.strip():
            raise ValueError(f"第{stage}关{skill}须记录上排列号和牌名")
        steps.append({"label": f"{skill}把上排第{source}槽{card}拖到下排第{position}槽",
                      "swipe": {"start": [center(source) / 1920, top_y / 1080],
                                "end": [center(position) / 1920, bottom_y / 1080], "milliseconds": 300},
                      "expect": [timer, occupied("top", source, top_head), *selected],
                      "auxiliary": take.get("auxiliary", []), "timeout": 14, "settle": 0})
        selected.append(occupied("bottom", position, bottom_head))
    return [*steps, {"label": f"确认{skill}取得下排两张牌", "tap": [960 / 1920, confirm_y / 1080],
                     "expect": [timer, green, *selected], "timeout": 14, "settle": 0}]


def _outlined_skill_target(call, stage, locators):
    skill = call["skill"]
    prefix = {"雄乱": "xiongluan", "匡弼": "kuangbi", "极奢横置": "jishe_chain"}[skill]
    target, point, roi = (call.get(key) for key in ("target", "target_tap", "target_outline"))
    if not isinstance(target, str) or not target or not isinstance(point, list) or not isinstance(roi, list):
        raise ValueError(f"第{stage}关{skill}须记录目标点位和头像边框范围")
    selected = _add_locator(locators, f"{prefix}_{target}_selected", {"region": roi, "selected_glow": .10})
    unselected = _add_locator(locators, f"{prefix}_{target}_unselected", {"region": roi, "unselected_glow": .10})
    confirm = "battle_active_confirm"
    if skill == "雄乱":
        confirm = _add_locator(locators, "xiongluan_orange_confirm", {
            "region": [767 / 1920, 678 / 1080, 1033 / 1920, 749 / 1080], "orange_button": .30,
        })
    ready = [confirm, selected]
    return [
        {"label": f"{skill}选择{target}", "tap": point, "expect": ["battle_disabled_confirm", unselected],
         "timeout": 18, "settle": 0, "skip_if": ready, "prefer_skip": True},
        {"label": f"确认{skill}指定{target}", "tap": confirm, "expect": ready, "timeout": 18, "settle": 0},
    ]


def _huisheng_pick(call, stage, locators):
    slot = call.get("slot")
    if type(slot) is not int or not 1 <= slot <= 4:
        raise ValueError(f"第{stage}关贿生须记录四张明牌的目标槽位")
    choice_timer = _add_locator(locators, "huisheng_choice_timer", {"countdown_layout": "single_row_picker_confirm"})
    take = _add_locator(locators, "huisheng_take_button", {
        "region": [567 / 1920, 605 / 1080, 935 / 1920, 694 / 1080], "green_button": .30,
    })
    picker_timer = _add_locator(locators, "huisheng_picker_timer", {
        "countdown_layout": "judgment", "countdown_control_row": "lower",
    })
    x = 707 + 196 * (slot - 1)
    occupied = _add_locator(locators, f"huisheng_revealed_{slot}",
                            _brightness((x - 58, 394, x + 58, 442), occupied=True, floor=.52))
    return [
        {"label": "贿生选择获得其中一张牌", "tap": take, "expect": [choice_timer, take],
         "timeout": 18, "settle": 0, "skip_if": [picker_timer, occupied], "prefer_skip": True},
        {"label": call.get("label", f"贿生选择{slot}/4明牌"), "tap": [x / 1920, 495 / 1080],
         "expect": [picker_timer, occupied], "timeout": 18, "settle": 0},
    ]


def _wuyi_slash(call, stage, locators):
    card = call.get("card")
    rows = {"普杀": 332, "雷杀": 450, "火杀": 568}
    timer = _add_locator(locators, "wuyi_native_timer", {"countdown_layout": "skill_choice"})
    if card == "取消":
        button = _add_locator(locators, "wuyi_native_cancel", {
            "region": [1354 / 1920, 680 / 1080, 1521 / 1920, 731 / 1080], "green_button": .24,
        })
        step = {"label": "退出武翊选牌窗", "tap": button, "expect": [timer, button], "timeout": 18, "settle": 0}
        if skip := call.get("skip_if"):
            step.update(skip_if=skip, prefer_skip=True)
        return [step]
    if not isinstance(card, str) or card not in rows:
        raise ValueError(f"第{stage}关武翊须记录杀的种类")
    y = rows[card]
    option = _add_locator(locators, f"wuyi_card_{y}",
                          _brightness((881, y - 27, 1055, y + 24), occupied=True, floor=.50))
    return [{"label": f"武翊选择{card}", "tap": [977 / 1920, y / 1080],
             "expect": [timer, option], "timeout": 18, "settle": 0}]


def _qingzheng_suit(call, stage, locators):
    suit = call.get("suit")
    target = call.get("scope")
    quadrants = {"黑桃": (446, 160), "梅花": (990, 160), "红桃": (446, 482), "方块": (990, 482)}
    if not isinstance(suit, str) or suit not in quadrants or target not in ("own", "opponent"):
        raise ValueError(f"第{stage}关清正须记录花色和牌的归属")
    x, y = quadrants[suit]
    occupied = _add_locator(locators, f"qingzheng_{suit}_occupied",
                            _brightness((x + 26, y + 18, x + 104, y + 55), occupied=True, floor=.51))
    timer = _add_locator(locators, "qingzheng_timer", {"countdown_layout": "qingzheng"})
    label = call.get("label", f"清正选择{suit}组")
    if target == "opponent":
        return [{"label": label, "tap": [(x + 200) / 1920, (y + 156) / 1080],
                 "expect": [timer, occupied], "timeout": 12, "settle": 0}]
    cancel = _add_locator(locators, "qingzheng_own_cancel", {
        "region": [1170 / 1920, 819 / 1080, 1326 / 1920, 867 / 1080], "green_button": .35,
    })
    confirm = _add_locator(locators, "qingzheng_own_confirm", {
        "region": [888 / 1920, 820 / 1080, 1032 / 1920, 865 / 1080], "green_button": .30,
    })
    selected = _add_locator(locators, f"qingzheng_{suit}_selected", {
        "region": [(x - 5) / 1920, (y + 8) / 1080, (x + 10) / 1920, (y + 258) / 1080],
        "selected_glow": .055,
    })
    ready = [cancel, occupied, selected, confirm]
    return [
        {"label": label, "tap": [(x + 200) / 1920, (y + 156) / 1080],
         "expect": [cancel, occupied], "skip_if": ready, "prefer_skip": True, "timeout": 12, "settle": 0},
        {"label": call.get("confirm_label", f"确认弃自己的{suit}组"), "tap": confirm,
         "expect": ready, "timeout": 12, "settle": 0},
    ]


def _enyuan_payment(call, stage, locators):
    slot, card = call.get("hand_slot"), call.get("card")
    if not isinstance(slot, dict) or not isinstance(card, str) or not card.strip():
        raise ValueError(f"第{stage}关恩怨须记录要交出的红桃牌及其槽位")
    fixed_hand_point(slot)
    name = f"enyuan_{slot.get('layout', 'standard')}_{slot['slot']}_{slot['count']}"
    selected = _add_locator(locators, f"{name}_selected", {"hand_slot_selected": slot})
    give = _add_locator(locators, "enyuan_give_heart", {
        "region": [657 / 1920, 660 / 1080, 922 / 1920, 737 / 1080], "green_button": .24,
    })
    lose = _add_locator(locators, "enyuan_lose_hp", {
        "region": [1003 / 1920, 660 / 1080, 1264 / 1920, 737 / 1080], "green_button": .24,
    })
    panel = ["battle_countdown", lose]
    confirming = [*panel, give, selected]
    return [
        {"label": f"恩怨选{slot['slot']}/{slot['count']}{card}", "hand_slot": slot,
         "expect": panel, "skip_if": confirming, "prefer_skip": True, "timeout": 14, "settle": 0,
         "auxiliary": call.get("auxiliary", [])},
        {"label": f"恩怨选择交出{card}", "tap": [790 / 1920, 703 / 1080], "expect": confirming,
         "timeout": 14, "settle": 0},
    ]


def _kill_reward_option(call, stage, locators):
    choices = {"回复1点体力": 620, "摸2张牌": 960, "取消": 1300}
    option = call.get("option")
    if not isinstance(option, str) or option not in choices:
        raise ValueError(f"第{stage}关击杀奖励须记录明确的选项")
    buttons = [
        _add_locator(locators, f"kill_reward_option_{x}", {
            "region": [(x - 96) / 1920, 711 / 1080, (x + 96) / 1920, 771 / 1080], "green_button": .24,
        })
        for x in choices.values()
    ]
    return [{"label": f"击杀奖励选择{option}", "tap": [choices[option] / 1920, 741 / 1080],
             "expect": ["battle_countdown", *buttons], "timeout": 14, "settle": 0,
             "auxiliary": call.get("auxiliary", [])}]


def _crossbow_slash_chain(call, stage, locators):
    cards, target = call.get("cards"), call.get("target")
    if not isinstance(cards, list) or not cards or not isinstance(target, str) or not target.strip():
        raise ValueError(f"第{stage}关诸葛连弩须记录唯一目标和每张杀的槽位")
    steps, previous_count = [], None
    for item in cards:
        if not isinstance(item, dict):
            raise ValueError(f"第{stage}关诸葛连弩须记录每张杀的槽位")
        slot, card = item.get("hand_slot"), item.get("card")
        if not isinstance(slot, dict) or not isinstance(card, str) or not card.strip():
            raise ValueError(f"第{stage}关诸葛连弩须记录每张杀的槽位和牌名")
        fixed_hand_point(slot)
        if previous_count is not None and slot["count"] != previous_count - 1:
            raise ValueError(f"第{stage}关诸葛连弩的连续出杀手牌数须按每次减1记录")
        previous_count = slot["count"]
        steps.append({"label": f"诸葛连弩选{slot['slot']}/{slot['count']}{card}", "hand_slot": slot,
                      "expect": ["battle_idle", "battle_disabled_confirm"], "timeout": 14, "settle": 0,
                      "auxiliary": item.get("auxiliary", [])})
        steps.append({"label": f"确认对{target}使用{card}", "control": "battle_active_confirm",
                      "expect": ["battle_active_confirm"], "timeout": 14, "settle": 0})
    return steps


def _jili_draw(call, stage, locators):
    action = {"label": "确认发动蒺藜摸牌", "control": "battle_active_confirm",
              "expect": ["battle_countdown", "battle_active_confirm"], "timeout": 14, "settle": 0,
              "auxiliary": call.get("auxiliary", [])}
    if "skip_if" in call:
        action.update(skip_if=call["skip_if"], prefer_skip=True)
    return [action]


def _fenyin_draw(call, stage, locators):
    prompt = _add_locator(locators, "fenyin_cyan_prompt", {
        "region": [1025 / 1920, 772 / 1080, 1114 / 1920, 808 / 1080], "cyan_text": .11,
    })
    return [{"label": f"确认奋音摸牌{call.get('detail', '')}", "control": "battle_active_confirm",
             "expect": ["battle_countdown", "battle_active_confirm", prompt], "timeout": 14, "settle": 0,
             "auxiliary": call.get("auxiliary", [])}]


def _axe_payment(call, stage, locators):
    cards = call.get("cards")
    if not isinstance(cards, list) or len(cards) != 2:
        raise ValueError(f"第{stage}关贯石斧须记录两张弃牌")
    steps = []
    panel = ["battle_countdown", "battle_cancel_button", "battle_disabled_confirm"]
    for choice in cards:
        if not isinstance(choice, dict) or not isinstance(card := choice.get("card"), str) or not card.strip():
            raise ValueError(f"第{stage}关贯石斧须记录每张代价牌的区域、位置和牌名")
        area = choice.get("area")
        step = {"label": f"贯石斧选{card}作弃牌", "settle": 0, "timeout": 14,
                "auxiliary": choice.get("auxiliary", [])}
        if area == "equipment":
            x = choice.get("x")
            if type(x) is not int or not 250 <= x <= 1610:
                raise ValueError(f"第{stage}关贯石斧须给出装备代价格的位置")
            marker = _add_locator(locators, f"axe_equipment_{x}_present", {
                "region": [(x - 40) / 1920, 925 / 1080, (x + 25) / 1920, 971 / 1080],
                "orange_button": .33,
            })
            step.update(tap=[x / 1920, 945 / 1080], expect=[*panel, marker])
        elif area == "hand":
            slot = choice.get("hand_slot")
            fixed_hand_point(slot)
            name = f"axe_hand_{slot.get('layout', 'standard')}_{slot['slot']}_{slot['count']}"
            ready = _add_locator(locators, f"{name}_ready", {"hand_slot_ready": slot})
            selected = _add_locator(locators, f"{name}_selected", {"hand_slot_selected": slot})
            step.update(hand_slot=slot, expect=[*panel, ready], skip_if=[["battle_countdown", selected],
                        ["battle_countdown", "battle_active_confirm"]], prefer_skip=True)
        else:
            raise ValueError(f"第{stage}关贯石斧须区分手牌和装备区")
        steps.append(step)
    return [*steps, {"label": "确认贯石斧弃置两张牌", "control": "battle_active_confirm", "settle": 0,
                     "expect": ["battle_countdown", "battle_active_confirm"], "timeout": 14}]


def _gushe_reward(call, stage, locators):
    if call.get("option") != "摸1张牌":
        raise ValueError(f"第{stage}关鼓舌的拼点结算须记录摸1张牌选项")
    positions = []
    for label, x in (("discard", 730), ("draw", 1184)):
        positions.append(_add_locator(locators, f"gushe_result_{label}", {
            "region": [(x - 141) / 1920, 666 / 1080, (x + 141) / 1920, 734 / 1080], "green_button": .24,
        }))
    return [{"label": "鼓舌结算选择摸1张牌", "tap": [1184 / 1920, 703 / 1080],
             "expect": ["battle_countdown", *positions], "timeout": 14, "settle": 0,
             "auxiliary": call.get("auxiliary", [])}]


def _jici_confirm(call, stage, locators):
    effect = call.get("effect")
    if effect not in ("再发动鼓舌", "提高拼点数"):
        raise ValueError(f"第{stage}关激词须写明再发动鼓舌或提高拼点数")
    bar = _add_locator(locators, "jici_countdown", {"countdown_layout": "pindian_reward"})
    active = _add_locator(locators, "jici_active_confirm", {
        "region": [867 / 1920, 641 / 1080, 1053 / 1920, 693 / 1080], "green_button": .24,
    })
    return [{"label": f"确认激词{effect}", "tap": [960 / 1920, 668 / 1080],
             "expect": [bar, active], "timeout": 14, "settle": 0, "auxiliary": call.get("auxiliary", [])}]


def _skill_picker_step(choice, skill, stage, locators, countdown, *, row_offset=0):
    if not isinstance(choice, dict) or any(not isinstance(choice.get(key), str) or not choice[key].strip()
                                           for key in ("target", "card", "label")):
        raise ValueError(f"第{stage}关{skill}须指定取牌角色和预定牌")
    slot = choice.get("picker_slot")
    fixed_picker_point(slot)
    required = slot["slot"] if slot["area"] == "equipment" else f"hand_{slot['slot']}"
    checks = choice.get("check")
    if (not isinstance(checks, list) or any(not isinstance(check, str) or check not in _SKILL_PICKER_SLOTS
                                            for check in checks) or required not in checks):
        raise ValueError(f"第{stage}关{skill}必须核对预定的取牌槽（{choice['label']}）")
    expect = [countdown]
    prefix = "guixin" if row_offset else "picker"
    for check in checks:
        suffix, box, occupied, floor = _SKILL_PICKER_SLOTS[check]
        if row_offset:
            left, top, right, bottom = box
            box = (left, top + row_offset, right, bottom + row_offset)
        expect.append(_add_locator(locators, f"g{stage}_native_{prefix}_{suffix}",
                                   _brightness(box, occupied=occupied, floor=floor)))
    return {"label": choice["label"], "timeout": choice.get("timeout", 14), "settle": 0,
            "expect": expect, "picker_slot": slot}


def _huaiyi(call, stage, locators):
    """按预写顺序发动、选颜色、选目标，再在各自面板取指定牌。"""
    trigger, color, targets, takes = (call.get(key) for key in ("trigger", "color", "targets", "take"))
    if (not all(isinstance(group, list) for group in (trigger, color, targets, takes))
            or len(trigger) != 2 or len(color) != 2 or not 1 <= len(takes) < len(targets)
            or len(targets) != len(takes) + 1
            or any(not isinstance(action, dict) or "skill" in action for action in trigger + color + targets)):
        raise ValueError(f"第{stage}关怀异必须依序写明发动、选色、目标和取牌")

    countdown = _add_locator(locators, f"g{stage}_native_huaiyi_picker", {"countdown_layout": "skill_card_picker"})
    seen = set()
    steps = [*trigger, *color, *targets]
    for take in takes:
        step = _skill_picker_step(take, "怀异", stage, locators, countdown)
        if take["target"] in seen:
            raise ValueError(f"第{stage}关怀异每次取牌都须指定不同的角色及预定牌")
        seen.add(take["target"])
        steps.append(step)
    return steps


def _shifei(call, stage, locators):
    trigger = call.get("trigger")
    if not isinstance(trigger, dict) or "skill" in trigger:
        raise ValueError(f"第{stage}关饰非须指定发动步骤")
    countdown = _add_locator(locators, f"g{stage}_native_shifei_picker", {"countdown_layout": "skill_card_picker"})
    return [trigger, _skill_picker_step(call.get("discard"), "饰非", stage, locators, countdown)]


def _guixin(call, stage, locators):
    trigger, takes = call.get("trigger"), call.get("take")
    if not isinstance(trigger, dict) or "skill" in trigger or not isinstance(takes, list) or not takes:
        raise ValueError(f"第{stage}关归心须指定发动步骤和每个取牌目标")
    countdown = _add_locator(locators, f"g{stage}_native_guixin_picker", {"countdown_layout": "card_picker"})
    steps = [trigger]
    seen = set()
    for take in takes:
        step = _skill_picker_step(take, "归心", stage, locators, countdown, row_offset=29)
        owner = take.get("owner")
        if not isinstance(owner, str) or owner in seen or locators.get(owner, {}).get("panel_owner") is not True:
            raise ValueError(f"第{stage}关归心须核对本次取牌面板上的角色名（{take['target']}）")
        step["expect"].append(owner)
        steps.append(step)
        seen.add(owner)
    return steps


def _longhun(call, stage, locators):
    trigger = call.get("trigger")
    if not isinstance(trigger, list) or len(trigger) != 4 or any(
        not isinstance(action, dict) or "skill" in action for action in trigger
    ):
        raise ValueError(f"第{stage}关双牌龙魂须包含发动、两次选牌和确认")
    countdown = _add_locator(locators, f"g{stage}_native_longhun_picker", {"countdown_layout": "skill_card_picker"})
    return [*trigger, _skill_picker_step(call.get("discard"), "龙魂", stage, locators, countdown)]


def _jilue(call, stage, locators):
    """按剩余选项数定位极略技能，再等确定键变绿。"""
    slots = {2: (713, 1207), 3: (470, 960, 1450)}
    count, slot = call.get("count"), call.get("slot")
    skill = call.get("choice")
    if (type(count) is not int or count not in slots or type(slot) is not int or not 1 <= slot <= count
            or skill not in ("放逐", "集智", "制衡", "鬼才", "完杀")):
        raise ValueError(f"第{stage}关极略须指定技能和选择槽位")
    rows = [
        _add_locator(locators, f"g{stage}_native_jilue_{layout}", {"countdown_layout": layout})
        for layout in ("single_row_picker_confirm", "single_row_picker")
    ]
    confirm = _add_locator(locators, f"g{stage}_native_jilue_confirm", {
        "region": [856 / 1920, 613 / 1080, 1064 / 1920, 683 / 1080],
        "green_button": .26,
    })
    return [
        {"label": f"极略选择{slot}/{count}槽{skill}", "tap": [slots[count][slot - 1] / 1920, 386 / 1080],
         "expect": [rows[0]], "expect_any": [[rows[1]]], "settle": 0},
        {"label": f"极略确认获得{skill}", "tap": [960 / 1920, 648 / 1080],
         "expect": [rows[0], confirm], "expect_any": [[rows[1], confirm]], "settle": 0},
    ]


def _yeyan(call, stage, locators):
    seats = {"left": (216, 383), "north": (960, 174), "right": (1785, 385)}
    slots = {1: 756, 2: 960, 3: 1167}
    allocations = call.get("allocations")
    references = call.get("auxiliary", [])
    if not isinstance(allocations, list) or not 1 <= len(allocations) <= len(slots):
        raise ValueError(f"第{stage}关业炎须预定火焰槽和目标")
    prefix = f"g{stage}_native_yeyan"
    countdown = _add_locator(locators, f"{prefix}_countdown", {"countdown_layout": "single_row_picker_confirm"})
    green = _add_locator(locators, f"{prefix}_green", {
        "region": [863 / 1920, 626 / 1080, 1056 / 1920, 683 / 1080], "green_button": .24,
    })
    empty, assigned = {}, {}
    for slot, x in slots.items():
        label = [(x - 62) / 1920, 574 / 1080, (x + 62) / 1920, 606 / 1080]
        # 未分配的提示为橙色，分配后变成浅色的目标名与点数。
        empty[slot] = _add_locator(locators, f"{prefix}_{slot}_open", {"region": label, "selected_glow": .02})
        assigned[slot] = _add_locator(locators, f"{prefix}_{slot}_assigned", {"region": label, "unselected_glow": .02})
    steps = []
    allocated = set()
    for choice in allocations:
        if not isinstance(choice, dict):
            raise ValueError(f"第{stage}关业炎的火焰分配应为对象")
        slot, seat, target = (choice.get(key) for key in ("slot", "seat", "target"))
        if (type(slot) is not int or slot not in slots or slot in allocated
                or not isinstance(seat, str) or seat not in seats or not isinstance(target, str) or not target.strip()):
            raise ValueError(f"第{stage}关业炎的火焰槽须唯一，并指定有效座位和角色")
        x, y = seats[seat]
        steps.append({"label": f"业炎将第{slot}枚火焰分给{target}", "settle": 0, "auxiliary": references,
                      "expect": [countdown, empty[slot], *(assigned[i] for i in sorted(allocated))],
                      "swipe": {"start": [slots[slot] / 1920, 490 / 1080],
                                "end": [x / 1920, y / 1080], "milliseconds": 300}})
        allocated.add(slot)
    steps.append({"label": "核对火焰分配后确认业炎", "tap": [960 / 1920, 659 / 1080],
                  "settle": 0, "auxiliary": references, "expect": [countdown, green,
                    *(assigned[i] if i in allocated else empty[i] for i in slots)]})
    return steps


def _poxi(call, stage, locators):
    rows = {"opponent": (319, 186, "上排"), "self": (580, 448, "下排")}
    layouts = {"standard": (458, 6), "seven": (360, 7)}
    layout = call.get("layout", "standard")
    if not isinstance(layout, str) or layout not in layouts:
        raise ValueError(f"第{stage}关魄袭引用了未知的牌槽排布")
    first_x, row_capacity = layouts[layout]
    picks = call.get("picks")
    reference = call.get("auxiliary", [])
    if not isinstance(picks, list) or len(picks) != 4:
        raise ValueError(f"第{stage}关魄袭必须预写四张手牌")
    prefix = f"g{stage}_native_poxi"
    countdown = _add_locator(locators, f"{prefix}_countdown", {"countdown_layout": "card_picker_confirm"})
    confirm = _add_locator(locators, f"{prefix}_green", {
        "region": [630 / 1920, 777 / 1080, 830 / 1920, 827 / 1080], "green_button": .25,
    })
    steps, selected = [], []
    for pick in picks:
        if not isinstance(pick, dict):
            raise ValueError(f"第{stage}关魄袭手牌槽应为对象")
        row, slot, card = (pick.get(key) for key in ("row", "slot", "card"))
        if (not isinstance(row, str) or row not in rows or type(slot) is not int or not 1 <= slot <= row_capacity
                or not isinstance(card, str) or not card.strip()):
            raise ValueError(f"第{stage}关魄袭须写明上排或下排的槽位及牌名")
        x = first_x + (slot - 1) * 196
        y, top, row_label = rows[row]
        area = [(x - 62) / 1920, top / 1080, (x + 62) / 1920, (top + 12) / 1080]
        marked = _add_locator(locators, f"{prefix}_{row}_{slot}_selected", {"region": area, "selected_glow": .10})
        if marked in selected:
            raise ValueError(f"第{stage}关魄袭的手牌槽重复")
        waiting = _add_locator(locators, f"{prefix}_{row}_{slot}_available", {"region": area, "unselected_glow": .10})
        steps.append({"label": f"魄袭选{row_label}第{slot}槽{card}", "auxiliary": reference,
                      "tap": [x / 1920, y / 1080], "expect": [countdown, *selected, waiting], "settle": 0,
                      "skip_if": [countdown, *selected, marked], "prefer_skip": True})
        selected.append(marked)
    steps.append({"label": "核对四花色后确认魄袭", "tap": [728 / 1920, 800 / 1080],
                  "expect": [countdown, *selected, confirm], "settle": 0, "auxiliary": reference})
    return steps


def _multi_card_selection(call, stage, locators):
    """按面板固定槽选择多张牌，核对全部金框后提交。"""
    skill = call["skill"]
    key = "pojun" if skill == "破军" else "tanfeng"
    picks = call.get("picks")
    if not isinstance(picks, list) or not picks:
        raise ValueError(f"第{stage}关{skill}须指定要选择的手牌或装备槽")
    row = call.get("layout", "two_row")
    layouts = {"one_row": ("single_row_cancel", "single_row_picker_confirm", 659),
               "two_row": ("skill_table", "card_picker_confirm", 795)}
    if not isinstance(row, str) or row not in layouts:
        raise ValueError(f"第{stage}关{skill}面板须使用已校准的单排或双排")
    layout, countdown, confirm_y = layouts[row]
    timer = _add_locator(locators, f"{key}_{row}_countdown", {"countdown_layout": countdown})
    confirm = _add_locator(locators, f"{key}_{row}_green", {
        "region": [861 / 1920, (confirm_y - 27) / 1080, 1059 / 1920, (confirm_y + 28) / 1080],
        "green_button": .23,
    })
    equipment_names = {"weapon": "武器", "armor": "防具", "plus_one": "加一马", "minus_one": "减一马"}
    steps = []
    selected = []
    for slot in picks:
        if (not isinstance(slot, dict) or slot.get("area") not in ("hand", "equipment")
                or (row == "one_row" and slot["area"] != "hand")):
            raise ValueError(f"第{stage}关{skill}面板只能选择手牌或装备区的牌")
        x, y = fixed_picker_point({**slot, "layout": layout})
        prefix = f"{key}_native_{x}_{y}"
        edges = [(x - 98) / 1920, (y - 112) / 1080, (x - 78) / 1920, (y + 95) / 1080]
        marked = _add_locator(locators, f"{prefix}_selected", {"region": edges, "selected_glow": .06})
        if marked in selected:
            raise ValueError(f"第{stage}关{skill}的选牌槽位重复")
        clear = _add_locator(locators, f"{prefix}_not_selected", {"region": edges, "unselected_glow": .06})
        present = _add_locator(locators, f"{prefix}_occupied", _brightness(
            (x - 57, y - 97, x + 57, y - 56), occupied=True, floor=.50,
        ))
        position = (f"手牌区{slot['slot']}/{slot['count']}"
                    if slot["area"] == "hand" else f"装备区{equipment_names[slot['slot']]}槽")
        steps.append({"label": f"{skill}选择{position}", "tap": [x / 1920, y / 1080],
                      "expect": [timer, present, clear, *selected], "skip_if": [timer, marked, *selected],
                      "prefer_skip": True, "settle": 0, "timeout": 9})
        selected.append(marked)
    steps.append({"label": f"确认{skill}面板已选中的{len(picks)}张牌", "tap": [960 / 1920, confirm_y / 1080],
                  "expect": [timer, confirm, *selected], "settle": 0, "timeout": 9})
    return steps


def _qinzheng_wine(call, stage, locators):
    """牌堆已核对时，先用得到的桃，再重铸铁索摸酒。"""
    cards = {}
    for name, hint in (("peach", 516), ("chain", 139), ("wine", 516)):
        sample = call.get(name)
        if not isinstance(sample, str) or not sample:
            raise ValueError(f"第{stage}关勤政须记录桃、铁索和酒的牌面")
        cards[name] = tuple(
            _add_locator(locators, f"qinzheng_{name}_{state}", {
                "hand_template": sample, "hand_state": state, "slot_hint": hint, "video_compatible": True,
            }) for state in ("ready", "raised")
        )

    idle, active = "battle_idle", "battle_active_confirm"
    peach, peach_raised = cards["peach"]
    chain, chain_raised = cards["chain"]
    wine, wine_raised = cards["wine"]
    third_raised = _add_locator(locators, "qinzheng_third_slot_raised", {
        "hand_slot_selected": {"slot": 3, "count": 4},
    })
    chain_slot_raised = _add_locator(locators, "qinzheng_chain_slot_raised", {
        "hand_slot_selected": {"slot": 1, "count": 3},
    })
    selected_wine = [[active, third_raised, wine], [active, wine_raised]]
    ready_to_drink = [[idle, wine], *selected_wine]
    timing = {"settle": 0, "timeout": 6}
    return [
        {"label": "勤政摸到桃时，选择红桃6桃", "tap": peach, "expect": [idle, peach],
         "skip_if": [*ready_to_drink, [active, third_raised, peach], [active, peach_raised]],
         "prefer_skip": True, **timing},
        {"label": "勤政摸到桃时，确认使用桃", "tap": active, "expect": [active, third_raised],
         "skip_if": ready_to_drink, "prefer_skip": True, **timing},
        {"label": "勤政仍无酒时，选择黑桃J铁索", "tap": chain, "expect": [idle, chain],
         "skip_if": [*ready_to_drink, ["battle_recast", chain_raised], ["battle_recast", chain_slot_raised, chain]],
         "prefer_skip": True, **timing},
        {"label": "重铸黑桃J铁索，摸牌堆顶的酒", "tap": "battle_recast",
         "expect": ["battle_recast", chain_slot_raised], "skip_if": ready_to_drink, "prefer_skip": True, **timing},
        {"label": "勤政查到方块9酒后选择酒", "tap": wine, "expect": [idle, wine],
         "skip_if": selected_wine, "prefer_skip": True, **timing},
        {"label": "确认使用方块9酒，留杀给陈宫", "tap": active,
         "expect": [active, third_raised], **timing},
    ]


_SKILLS = {
    "怀异": _huaiyi,
    "饰非": _shifei,
    "归心": _guixin,
    "龙魂": _longhun,
    "极略": _jilue,
    "业炎": _yeyan,
    "魄袭": _poxi,
    "破军": _multi_card_selection,
    "探锋": _multi_card_selection,
    "雌雄双股剑": _double_sword_offer,
    "朱雀羽扇": _feather_fan_offer,
    "国色": _guose_option,
    "五谷丰登": _wugu_pick,
    "苦肉": _kurou_discard,
    "鬼道": _judgment_replace,
    "鬼才": _judgment_replace,
    "奇谋": _qimou_confirm,
    "狂骨": _kuanggu_option,
    "观星": _guanxing_order,
    "郡兵": _junbing,
    "丈八蛇矛": _spear,
    "放权": _fangquan,
    "名仕": _mingshi_payment,
    "无中生有": _ex_nihilo,
    "装备": _equip_card,
    "枭姬": _xiaoji_draw,
    "享乐": _xiangle_payment,
    "弃牌阶段": _discard_phase,
    "清俭": _qingjian_give,
    "南蛮取消应杀": _nanman_decline,
    "弘毅": _two_battle_options,
    "督粮选项": _two_battle_options,
    "注烈": _zhulie_mark,
    "危迫": _weipo_option,
    "农民队友阵亡奖励": _farmer_reward,
    "良助": _liangzhu_option,
    "技能发动顺序": _skill_order,
    "飞径": _feijing,
    "拼点": _pindian_select,
    "间计": _jianji,
    "固政": _guzheng_return,
    "火攻": _fire_attack,
    "借刀杀人": _borrowed_sword,
    "虎啸": _huxiao_option,
    "征南": _zhengnan,
    "筑墼": _zhuji,
    "妙略": _miaolue,
    "死谏": _sijian,
    "解围": _field_move,
    "远谟": _field_move,
    "武圣": _wusheng,
    "敢决": _ganjue,
    "闪袭": _shanxi_duel,
    "凶镬": _xionghuo,
    "冲坚": _chongjian,
    "振锋": _zhenfeng,
    "战烈": _zhanlie,
    "荐言": _jianyan_option,
    "恂恂": _deck_take_rows,
    "罪论": _deck_take_rows,
    "清正": _qingzheng_suit,
    "武翊": _wuyi_slash,
    "贿生": _huisheng_pick,
    "雄乱": _outlined_skill_target,
    "匡弼": _outlined_skill_target,
    "极奢横置": _outlined_skill_target,
    "勤政续牌": _qinzheng_wine,
    "恩怨": _enyuan_payment,
    "击杀奖励": _kill_reward_option,
    "诸葛连弩": _crossbow_slash_chain,
    "蒺藜": _jili_draw,
    "奋音": _fenyin_draw,
    "贯石斧": _axe_payment,
    "鼓舌": _gushe_reward,
    "激词": _jici_confirm,
    **dict.fromkeys(_TABLE_PICKER_SKILLS, _table_picker),
    "刚烈": _ganglie_option,
}


def skill_names(actions):
    return tuple(dict.fromkeys(action["skill"] for action in actions if "skill" in action))


def expand_skill_actions(actions, stage, locators):
    """在校验与回放前展开技能调用，保留每个触屏步骤的独立编号。"""
    if not isinstance(actions, list):
        return actions
    expanded = []
    for action in actions:
        if not isinstance(action, dict) or "skill" not in action:
            expanded.append(action)
            continue
        name = action["skill"]
        if not isinstance(name, str) or name not in _SKILLS:
            raise ValueError(f"第{stage}关引用了未知技能（{name}）")
        expanded.extend(_SKILLS[name](action, stage, locators))
    return expanded
