"""旧预置的顺手、过拆只在唯一上排手牌明确时改用固定槽。"""

import re

from .replay import _guard_variants, load_locators, validate_actions
from .seats import fixed_picker_point


_TITLE = re.compile(r"(?:^|_)(snatch|steal|dismantle)(?:_[a-z0-9]+)*_(?:panel|title)(?:_title)?$")
_ONLY = ("唯一", "仅有一张", "最后一张", "只剩一张", "只有一张")
_HAND = ("手牌", "上排", "手中", "手里", "牌背")
_SNATCH = "guide_snatch_title"
_DISMANTLE = "packed_unique_picker_dismantle_title"
_COUNTDOWN = "packed_unique_picker_countdown"
_FIRST_FULL = "packed_unique_picker_first_full"
_SECOND_EMPTY = "packed_unique_picker_second_empty"
_SINGLE_ROW = {
    "picker_single_row_countdown": {"countdown_layout": "single_row_picker"},
    "picker_single_row_first_full": {
        "region": [255 / 1920, 406 / 1080, 411 / 1920, 459 / 1080], "min_brightness": .57,
    },
    "picker_single_row_second_empty": {
        "region": [449 / 1920, 406 / 1080, 607 / 1920, 459 / 1080], "max_brightness": .44,
    },
}
_GUARDS = {
    _DISMANTLE: {
        "region": [813 / 1920, 176 / 1080, 1108 / 1920, 224 / 1080],
        "template": "ui/stage98/g98_dismantle_panel_title.png", "max_distance": .087,
    },
    _COUNTDOWN: {"countdown_layout": "card_picker"},
    _FIRST_FULL: {"region": [247 / 1920, 270 / 1080, 412 / 1920, 315 / 1080], "min_brightness": .60},
    _SECOND_EMPTY: {"region": [442 / 1920, 270 / 1080, 607 / 1920, 315 / 1080], "max_brightness": .48},
}


def add_unique_hand_geometry(locators, *, single_row=False):
    if single_row:
        locators.update(_SINGLE_ROW)
        return list(_SINGLE_ROW)
    names = [_COUNTDOWN, _FIRST_FULL, _SECOND_EMPTY]
    for name in names:
        locators[name] = _GUARDS[name]
    return names


def _title_kind(name):
    match = _TITLE.search(name)
    if match:
        return _DISMANTLE if match[1] == "dismantle" else _SNATCH
    return None


def _target_point(action, locators):
    tap = action.get("tap")
    if isinstance(tap, str):
        locator = locators[tap]
        if "tap_point" in locator:
            return locator["tap_point"]
        if area := locator.get("region"):
            left, top, right, bottom = area
            return ((left + right) / 2, (top + bottom) / 2)
        return None
    return tap


def _first_hand_slot(point):
    return point is not None and 242 <= point[0] * 1920 <= 429 and 267 <= point[1] * 1080 <= 524


def _local_card_anchor(name, locators):
    locator = locators[name]
    if "template" not in locator or "region" not in locator:
        return False
    left, top, right, bottom = locator["region"]
    midpoint = ((left + right) / 2, (top + bottom) / 2)
    return (right - left) * 1920 <= 215 and (bottom - top) * 1080 <= 260 and _first_hand_slot(midpoint)


def upgrade_unique_hand_pickers(original, resolved, locators, *, directory=None):
    """保留原阶段和跳过条件，只为能证实唯一手牌的旧预置替换点位。"""
    upgraded = []
    for source, action in zip(original, resolved, strict=True):
        label = source["label"]
        if ("fixed_picker_slot" in source or "swipe" in source
                or not any(word in label for word in _ONLY) or not any(word in label for word in _HAND)
                or not _first_hand_slot(_target_point(source, locators))):
            upgraded.append(action)
            continue
        groups = [source["expect"], *_guard_variants(source.get("expect_any"))]
        # 已有面板几何或单排分支时，沿用原控件和坐标，避免把不同排布压成双排。
        if any(name in {_FIRST_FULL, _SECOND_EMPTY}
               or locators[name].get("countdown_layout", "").startswith("single_row_picker")
               for group in groups for name in group):
            upgraded.append(action)
            continue
        kinds = [{kind for name in group if (kind := _title_kind(name))} for group in groups]
        if len(kinds[0]) != 1 or any(group != kinds[0] for group in kinds[1:]):
            upgraded.append(action)
            continue
        title = next(iter(kinds[0]))
        if title == _SNATCH and title not in locators:
            upgraded.append(action)
            continue
        common = [title, _COUNTDOWN, _SECOND_EMPTY]
        fallback = []
        for group in groups:
            remaining = [name for name in group if _title_kind(name) is None]
            if any(_local_card_anchor(name, locators) for name in remaining):
                guarded = list(dict.fromkeys([*common, *remaining]))
                if guarded not in fallback:
                    fallback.append(guarded)
        if not fallback:
            upgraded.append(action)
            continue
        slot = {"area": "hand", "slot": 1, "count": 1}
        x, y = fixed_picker_point(slot)
        result = {**action, "tap": [x / 1920, y / 1080], "fixed_picker_slot": slot,
                  "expect": [title, _COUNTDOWN, _FIRST_FULL, _SECOND_EMPTY], "expect_any": fallback}
        required = {name for group in [result["expect"], *fallback] for name in group}
        auxiliary = [name for name in result.pop("auxiliary", ()) if name not in required]
        if auxiliary:
            result["auxiliary"] = auxiliary
        add_unique_hand_geometry(locators)
        if title == _DISMANTLE and title not in locators:
            definition = {title: _GUARDS[title]}
            locators.update(load_locators(definition, directory) if directory is not None else definition)
        validate_actions([result], locators)
        upgraded.append(result)
    return upgraded
