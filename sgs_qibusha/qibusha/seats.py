"""七步杀桌面固定操作点，人数含本方，坐标基于 1920×1080 实机截图。"""

from .hand import MAX_HAND_CARDS, hand_slot_point

_NATIVE_WIDTH = 1920
_NATIVE_HEIGHT = 1080
_SELF = (1786, 882)
_LEFT = (210, 397)
_RIGHT = (1785, 390)
_NORTH = (960, 170)
_NORTHWEST = (693, 172)
_NORTHEAST = (1235, 170)

_PICKER_HAND_LEFT = 242
_PICKER_HAND_Y = 363
_SINGLE_ROW_PICKER_HAND_Y = 525
_PICKER_HAND_STRIDE = 195
_PICKER_HAND_SPAN = 1304
_PICKER_EQUIPMENT_POINTS = {
    "weapon": (335, 640),
    "armor": (530, 640),
    "plus_one": (728, 640),
    "minus_one": (924, 640),
}
_PICKER_EQUIPMENT_NAMES = tuple(_PICKER_EQUIPMENT_POINTS)
_KIRIN_MOUNT_POINTS = {"plus_one": (903, 492), "minus_one": (1098, 492)}

BATTLE_CONTROLS = {
    "battle_active_confirm": (904, 712),
    "battle_idle": (1300, 709),
    "guide_cancel": (1299, 713),
    "judgment_upper_confirm": (960, 523),
    "judgment_upper_cancel": (1249, 523),
    "judgment_lower_confirm": (960, 610),
    "judgment_lower_cancel": (1249, 610),
    "active_skill_lower_left": (1547, 938),
}

SEAT_LAYOUTS = {
    2: {"north": _NORTH},
    3: {"northwest": _NORTHWEST, "northeast": _NORTHEAST},
    4: {"left": _LEFT, "north": _NORTH, "right": _RIGHT},
    5: {"left": _LEFT, "northwest": _NORTHWEST, "northeast": _NORTHEAST, "right": _RIGHT},
    6: {"left": _LEFT, "northwest": (550, 260), "north": _NORTH, "northeast": (1370, 260),
        "right": _RIGHT},
}


_ALTERNATE_LAYOUTS = {
    (4, "left_and_upper_pair"): {"left": _LEFT, "north": (915, 173), "northeast": _NORTHEAST},
    (8, "fan"): {
        "left": (144, 394), "northwest": (418, 269), "north_left": (685, 190),
        "north": (960, 191), "north_right": (1230, 205), "northeast": (1508, 262),
        "right": (1775, 395),
    },
}


def fixed_hand_point(value):
    if not isinstance(value, dict) or not {"count", "slot"} <= value.keys() <= {"count", "slot", "layout"}:
        raise ValueError("固定手牌槽应包含当前手牌数和从左数的槽次")
    return hand_slot_point(value["count"], value["slot"], value.get("layout", "standard"))


def fixed_picker_point(value):
    """取选牌面板的手牌、装备、判定或麒麟弓坐骑槽位。"""
    if not isinstance(value, dict):
        raise ValueError("选牌面板应指定操作区域和槽位")
    area = value.get("area")
    slot = value.get("slot")
    hand_fields = {"area", "slot", "count"}
    if area == "hand" and hand_fields <= value.keys() <= hand_fields | {"layout"}:
        count = value["count"]
        if type(count) is not int or type(slot) is not int or not 1 <= slot <= count <= MAX_HAND_CARDS:
            raise ValueError("选牌面板手牌数或槽位超出范围")
        layout = value.get("layout", "standard")
        if layout not in ("standard", "single_row", "single_row_cancel", "single_row_lower", "skill_table"):
            raise ValueError("选牌面板手牌布局无效")
        # 少量原生牌的位置已核对。牌较多时按可见跨度推算，避开右侧牌的覆盖。
        stride = min(_PICKER_HAND_STRIDE, _PICKER_HAND_SPAN / max(count - 1, 1))
        offset = min(93, stride / 2)
        y = {"standard": _PICKER_HAND_Y, "single_row": _SINGLE_ROW_PICKER_HAND_Y,
             "single_row_cancel": 449, "single_row_lower": 496, "skill_table": 333}[layout]
        return round(_PICKER_HAND_LEFT + (slot - 1) * stride + offset), y
    if (area == "equipment" and {"area", "slot"} <= value.keys() <= {"area", "slot", "layout"}
            and isinstance(slot, str) and slot in _PICKER_EQUIPMENT_POINTS):
        layout = value.get("layout", "standard")
        if layout == "standard":
            return _PICKER_EQUIPMENT_POINTS[slot]
        index = _PICKER_EQUIPMENT_NAMES.index(slot)
        if layout == "compact_equipment":
            return 648 + index * 196, 500
        if layout == "equipment_and_judgment":
            return 708 + index * 196, 363
        if layout == "single_row":
            return 707 + index * 196, 525
        if layout == "skill_table":
            x, y = _PICKER_EQUIPMENT_POINTS[slot]
            return x, y - 30
    if (area == "judgment" and {"area", "slot"} <= value.keys() <= {"area", "slot", "layout"}
            and type(slot) is int and 1 <= slot <= 3):
        layout = value.get("layout", "standard")
        if layout == "standard":
            return 1217 + (slot - 1) * 196, 640
        if layout == "equipment_and_judgment":
            return 708 + (slot - 1) * 196, 640
    if (area == "kirin_mount" and {"area", "slot"} <= value.keys() <= {"area", "slot", "layout"}
            and isinstance(slot, str) and slot in _KIRIN_MOUNT_POINTS):
        layout = value.get("layout", "standard")
        if layout == "standard":
            return _KIRIN_MOUNT_POINTS[slot]
        if layout == "single":
            return 960, 492
    raise ValueError("选牌面板需要有效的区域和槽位")


def resolve_seat_actions(actions, table_size, variant=None):
    """载入预写解法时把座位、控制按钮和牌槽换成点击坐标。"""
    if table_size is None and variant is None:
        layout = {}
    elif type(table_size) is int and variant is None and table_size in SEAT_LAYOUTS:
        layout = SEAT_LAYOUTS[table_size]
    elif type(table_size) is int and isinstance(variant, str) and (table_size, variant) in _ALTERNATE_LAYOUTS:
        layout = _ALTERNATE_LAYOUTS[table_size, variant]
    else:
        raise ValueError(f"没有 {table_size} 人桌面的座位布局 {variant or ''}".strip())
    if not isinstance(actions, list):
        return actions

    resolved = []
    for action in actions:
        if not isinstance(action, dict):
            resolved.append(action)
            continue
        positions = {"seat", "control", "hand_slot", "picker_slot"} & action.keys()
        swipe = action.get("swipe")
        if isinstance(swipe, dict) and "hand_slot" in swipe:
            if positions or "tap" in action or "start" in swipe:
                raise ValueError("拖牌的开始位置只能指定一次")
            value = swipe["hand_slot"]
            x, y = fixed_hand_point(value)
            drag = {name: item for name, item in swipe.items() if name != "hand_slot"}
            drag["start"] = [x / _NATIVE_WIDTH, y / _NATIVE_HEIGHT]
            resolved.append({**action, "swipe": drag, "fixed_hand_slot": dict(value)})
            continue
        if not positions:
            resolved.append(action)
            continue
        label = action.get("label", "")
        if len(positions) != 1 or "tap" in action or "swipe" in action:
            raise ValueError(f"固定操作点须单独指定（{label}）")
        key = positions.pop()
        value = action[key]
        if key == "control" and isinstance(value, str) and value in BATTLE_CONTROLS:
            x, y = BATTLE_CONTROLS[value]
        elif key == "hand_slot":
            x, y = fixed_hand_point(value)
        elif key == "picker_slot":
            x, y = fixed_picker_point(value)
        elif key == "seat" and value == "self" and layout:
            x, y = _SELF
        elif key == "seat" and isinstance(value, str) and value in layout:
            x, y = layout[value]
        elif key == "seat":
            raise ValueError(f"该人数没有座位 {value}（{label}）")
        else:
            raise ValueError(f"该布局没有位置 {value}（{label}）")
        coordinates = {
            **{name: data for name, data in action.items() if name != key},
            "tap": [x / _NATIVE_WIDTH, y / _NATIVE_HEIGHT],
        }
        if key == "hand_slot":
            coordinates["fixed_hand_slot"] = dict(value)
        elif key == "picker_slot":
            coordinates["fixed_picker_slot"] = dict(value)
        elif key == "control":
            coordinates["fixed_control"] = value
        resolved.append(coordinates)
    return resolved
