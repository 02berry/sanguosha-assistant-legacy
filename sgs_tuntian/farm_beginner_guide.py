"""根据新手引导的可见文字、指示和对象执行已经实测的步骤。"""

from dataclasses import dataclass
from functools import lru_cache
from math import hypot
from pathlib import Path
import re
from time import monotonic
from typing import Any

import cv2
import numpy as np

from farm_calendar_reward import calendar_banner_visible, ready_calendar
from farm_native_raster import find_sprite


_ASSETS = Path(__file__).with_name("assets") / "beginner"
_CROPS = dict(zip(("小麦", "水稻", "大豆", "甘蔗", "玉米", "南瓜"),
                  ("wheat", "rice", "soy", "cane", "corn", "pumpkin")))
_TEXTS = {
    "choose_ripe": ("选择有成熟作物的田地。", (290, 93, 649, 155)),
    "harvest": ("用镰刀在田地上滑动收割。", (151, 94, 477, 156)),
    "dialog_harvest_done": ("收割结束后的剧情。", (362, 410, 689, 481)),
    "choose_chicken": ("哈！鸡犬相闻，别有意趣。", (125, 62, 451, 115)),
    "open_feed": ("我带你去鸡舍看看吧。", (129, 185, 409, 242)),
    "dialog_hungry": ("这些小鸡许是饿了。", (153, 91, 448, 157)),
    "feed_chickens": ("将草料拖滑到小鸡处喂养。", (152, 93, 462, 156)),
    "collect_eggs": ("滑过鸡蛋进行收获。", (152, 94, 395, 156)),
    "dialog_mill": ("若有面粉，搭配鸡蛋可烹饪多种糕点。", (372, 409, 676, 478)),
    "open_build": ("打开建造列表。", (662, 347, 854, 425)),
    "open_build_reputation": ("声望可用于开垦更多土地。", (552, 355, 850, 421)),
    "choose_build_mill": ("点选磨坊。", (339, 44, 470, 100)),
    "place_build_mill": ("选择一块合适的空地。", (545, 347, 796, 421)),
    "choose_mill": ("准备齐全，只待磨面。", (391, 345, 648, 411)),
    "open_mill": ("前往生产。", (240, 186, 394, 252)),
    "queue_flour": ("将面粉原料放入，开始研磨。", (151, 92, 467, 157)),
    "mill_wait": ("磨坊已开始生产，等待倒计时。", (484, 329, 786, 409)),
    "board_title": ("布告栏引导演示。", (379, 234, 594, 298)),
    "board_locked": ("去看看尚未开启的布告栏。", (361, 330, 680, 409)),
    "board_unlock": ("等级达标即可解锁布告栏。", (321, 144, 642, 190)),
    "dialog_board": ("开启布告栏后的剧情。", (364, 333, 681, 409)),
    "choose_board": ("人们有需求的物品时，会在布告栏处发布任务。", (364, 333, 681, 409)),
    "open_board": ("看看我们能帮上什么忙。", (94, 115, 354, 167)),
    "submit_board": ("用现有3份小麦完成小乔的新手布告。", (403, 362, 720, 443)),
    "close_board": ("离开新手布告栏。", (489, 73, 797, 151)),
}


@dataclass(frozen=True)
class BeginnerGuide:
    kind: str
    stage: str = ""
    text: str = ""
    action: str | None = None
    point: tuple[int, int] | None = None
    path: tuple[tuple[int, int], ...] = ()
    target: str | None = None
    done: int | None = None
    total: int | None = None


@dataclass(frozen=True)
class BeginnerStep:
    view: Any
    guide: BeginnerGuide
    acted: bool = False
    blocked_reason: str = ""


@lru_cache(maxsize=None)
def _template(name):
    path = _ASSETS / f"{name}.png"
    if path.is_file():
        return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
    return None


def _match(frame, name, bounds, threshold=.93):
    template = _template(name)
    left, top, right, bottom = bounds
    sample = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    if template is None or any(size > limit for size, limit in zip(template.shape, sample.shape)):
        return None
    scores = cv2.matchTemplate(sample, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    if score >= threshold:
        return left + x + template.shape[1] // 2, top + y + template.shape[0] // 2
    return None


@lru_cache(maxsize=1)
def _vision():
    from farm_vision import FarmVision

    return FarmVision()


def _arrow(frame, bounds, *, up=False, sideways=False):
    left, top, right, bottom = bounds
    sample = frame[top:bottom, left:right]
    if up:
        sample = cv2.flip(sample, -1)
    if sideways:
        sample = cv2.rotate(sample, cv2.ROTATE_90_CLOCKWISE)
    b, g, r = np.moveaxis(sample, 2, 0).astype(np.int16)
    yellow = np.uint8((r >= 238) & (g >= 175) & (g <= 238) & (b <= 100) & (r - g >= 15))
    _, _, stats, _ = cv2.connectedComponentsWithStats(yellow)
    matches = []
    for x, y, width, height, area in stats[1:]:
        if not (46 <= width <= 67 and 65 <= height <= 82 and .46 <= area / (width * height) <= .65):
            continue
        margin = 8
        rect = max(0, x-margin), max(0, y-margin), min(sample.shape[1], x+width+margin), min(sample.shape[0], y+height+margin)
        native = find_sprite(sample, "beginner_arrow", rect, (.53, .56, .60, .64, .66, .68, .70), .70,
                             opacity=210)
        if native is not None and abs(native[1][0] - (x + width / 2)) <= (9 if width > 62 else 5):
            tip = (native[1][0], int(y + height - 1))
            if up:
                matches.append((right - 1 - tip[0], bottom - 1 - tip[1]))
            elif sideways:
                matches.append((left + tip[1], bottom - 1 - tip[0]))
            else:
                matches.append((left + tip[0], top + tip[1]))
    return matches[0] if len(matches) == 1 else None


def _chicken_panel(frame, vision):
    return bool(vision._find(frame, "pen_close", (802, 111, 852, 158), .94) and (
        vision._find(frame, "pen_chicken", (435, 93, 524, 132), .90)
        or _match(frame, "chicken_title_right", (458, 89, 532, 138), .94)
    ))


def _known_action(frame, vision, stage, text):
    def verified(action, point, path=(), target=None):
        return BeginnerGuide("tutorial", stage, text, action, point, tuple(path), target)

    if stage in ("choose_ripe", "harvest"):
        from farm_harvest import _crop, _highlighted_crop, _path

        ready, _, _ = vision._plots(frame, "map")
        crops = tuple(crop for marker in ready if (crop := _crop(vision, frame, marker)) is not None
                      and not crop.big and 345 < crop.ground[0] < 590 and 212 < crop.ground[1] < 382)
        if stage == "choose_ripe":
            tip = _arrow(frame, (344, 149, 566, 265))
            if tip:
                below = [crop for crop in crops if abs(tip[0] - crop.marker[0]) <= 7
                         and 5 <= crop.marker[1] - tip[1] <= 29]
                if len(below) == 1:
                    return verified("tap", below[0].ground, target="wheat")
                if not below:
                    # 箭头动画落在小镰刀的上缘时，以同轴的成熟麦穗核对田格。
                    target_crop = _crop(vision, frame, (tip[0], tip[1] + 18))
                    if target_crop is not None and not target_crop.big:
                        ground = target_crop.ground
                        if abs(ground[0] - tip[0]) <= 5 and 43 <= ground[1] - tip[1] <= 61:
                            return verified("tap", ground, target="wheat")
        else:
            selected = _highlighted_crop(frame, crops)
            tool_frame = _match(frame, "sickle_edge", (386, 395, 459, 521), .93)
            hand = find_sprite(frame, "beginner_pointer", (435, 412, 548, 518), (.63, .67, .70, .73, .77), .88)
            if selected is not None and tool_frame is not None and hand is not None:
                route = _path(crops, selected)
                return verified("drag", (tool_frame[0] + 59, tool_frame[1] + 3),
                                (crop.ground for crop in route), "wheat")
    elif stage in ("dialog_harvest_done", "dialog_mill"):
        cat = "dialog_cat" if stage == "dialog_harvest_done" else "dialog_mill_cat"
        if _match(frame, cat, (293, 386, 411, 494), .91):
            return verified("tap", (479, 450))
    elif stage == "choose_chicken":
        pointer = _arrow(frame, (383, 34, 568, 127))
        roof = _match(frame, "coop_roof", (402, 127, 582, 215), .93)
        if pointer and roof and abs(pointer[0] - roof[0]) <= 19 and 38 <= roof[1] - pointer[1] <= 70:
            return verified("tap", (pointer[0], roof[1] + 74), target="chicken")
    elif stage == "open_feed":
        pointer = _arrow(frame, (388, 174, 498, 278), up=True)
        feed = _match(frame, "feed_button", (405, 110, 481, 178), .93)
        if pointer and feed and abs(pointer[0] - feed[0]) <= 7 and 34 <= pointer[1] - feed[1] <= 52:
            return verified("tap", (feed[0], feed[1] + 2), target="chicken")
    elif stage in ("dialog_hungry", "feed_chickens", "collect_eggs") and _chicken_panel(frame, vision):
        if stage == "dialog_hungry":
            return BeginnerGuide("guide_unverified", stage, text)
        if stage == "feed_chickens":
            from farm_livestock import _feed_count

            bowls = vision._find(frame, "pen_chicken_bowl", (330, 282, 630, 338), .89, multiple=True)
            card = _match(frame, "feed_card_left", (408, 443, 459, 534), .93)
            pointer = find_sprite(frame, "beginner_pointer", (433, 400, 536, 491), (.63, .67, .70, .73, .77), .88)
            if card and pointer and len(bowls) == 3 and _feed_count(vision, frame, "chicken") == 3:
                return verified("drag", (481, 463), sorted((x - 1, y - 4) for x, y in bowls), "chicken")
        else:
            left = _match(frame, "egg_left", (333, 302, 373, 341), .91)
            middle = _match(frame, "egg", (451, 302, 509, 344), .92)
            right = _match(frame, "egg", (558, 302, 619, 344), .92)
            if left and middle and right:
                return verified("drag", (left[0] + 16, left[1]), (middle, right), "chicken")
    elif stage in ("open_build", "open_build_reputation"):
        pointer = _arrow(frame, (850, 336, 951, 432))
        control = _match(frame, "build_action", (851, 430, 950, 533), .93)
        if pointer is not None and stage == "open_build_reputation" and control is None:
            if hit := _match(frame, "reputation_hammer", (862, 437, 941, 520), .93):
                control = hit[0] + 2, hit[1] + 2
        if pointer is not None and control is None and "growth_build_map_hammer_plain" in vision.templates:
            if plain := vision._find(frame, "growth_build_map_hammer_plain", (851, 430, 950, 533), .94):
                control = plain[0] + 3, plain[1] + 5
        if pointer is not None and control is None:
            # 徽标数字及光圈会动。独立核对原生锤子和该光圈下的建造文字。
            hammer = find_sprite(frame, "ctl_map_build", (851, 430, 950, 533),
                                 (.48, .51, .54, .57, .60, .63, .66, .69, .72), .72, opacity=240)
            caption = _match(frame, "build_caption", (867, 493, 935, 533), .90)
            if caption is None and stage == "open_build_reputation":
                caption = (_match(frame, "reputation_caption", (867, 493, 935, 533), .92)
                           or _match(frame, "reputation_caption_alt", (867, 493, 935, 533), .92))
            if hammer and caption and abs(hammer[1][0] - caption[0]) <= 5 and 23 <= caption[1] - hammer[1][1] <= 34:
                control = hammer[1][0] + 3, hammer[1][1] - 4
        if pointer and control and abs(pointer[0] - control[0]) <= 9 and 48 <= control[1] - pointer[1] <= 70:
            return verified("tap", control)
    elif stage in ("choose_build_mill", "place_build_mill"):
        return BeginnerGuide("task", "build_mill", text, "build_mill", target="mill")
    elif stage == "choose_mill":
        pointer = _arrow(frame, (382, 74, 573, 167))
        mill = _match(frame, "mill_map_body", (416, 155, 576, 274), .93)
        if pointer and mill and abs(pointer[0] - mill[0]) <= 22 and 35 <= mill[1] - pointer[1] <= 72:
            return verified("tap", (pointer[0], mill[1] + 33), target="mill")
    elif stage == "open_mill":
        pointer = _arrow(frame, (388, 174, 498, 278), up=True)
        control = _match(frame, "mill_button", (404, 111, 479, 179), .93)
        if pointer and control and abs(pointer[0] - control[0]) <= 7 and 34 <= pointer[1] - control[1] <= 52:
            return verified("tap", (control[0], control[1] + 5), target="mill")
    elif stage in ("queue_flour", "mill_wait"):
        title = _match(frame, "mill_panel_title", (427, 174, 532, 223), .93)
        if title:
            producing = _match(frame, "mill_producing", (221, 199, 334, 253), .93)
            if producing:
                return BeginnerGuide("guide_unverified", "mill_producing", "面粉正在加工，等待自然完成。")
            if stage == "mill_wait" and _finished_mill(frame):
                # 实拍确认制作完成后，原加速位已空；点亮圈只能推进引导，不能点击仍亮的加速按钮。
                return BeginnerGuide("tutorial", "mill_prompt_expired", "磨坊加速项已消失，继续引导。", "tap", (276, 367))
            if stage == "queue_flour":
                flour = _match(frame, "flour_tile", (391, 391, 475, 475), .93)
                basket = _match(frame, "queue_basket", (368, 244, 437, 328), .93)
                hand = find_sprite(frame, "beginner_pointer", (376, 262, 478, 348), (.63, .67, .70, .73, .77), .88)
                if flour and basket and hand:
                    return verified("drag", flour, ((basket[0] + 21, basket[1] + 3),), "flour")
    elif stage in ("board_locked", "choose_board"):
        locked = stage == "board_locked"
        pointer = _arrow(frame, (416, 30 if locked else 63, 544, 134 if locked else 165))
        face = (_match(frame, "board_overgrown_edge", (498, 136, 568, 250), .92) if locked
                else _match(frame, "board_front", (432, 128, 571, 261), .93))
        if pointer and face and abs(pointer[0] - face[0]) <= (60 if locked else 34) and 54 <= face[1] - pointer[1] <= 89:
            return verified("tap", (pointer[0] + 3, face[1] + (24 if locked else -2)), target="board")
    elif stage == "board_unlock":
        pointer = _arrow(frame, (272, 341, 365, 436), sideways=True)
        badge = _match(frame, "board_unlock_badge", (432, 207, 529, 313), .94)
        edge = _match(frame, "board_unlock_edge", (360, 357, 443, 424), .93)
        if pointer and badge and edge and 33 <= edge[0] - pointer[0] <= 58 and abs(edge[1] - pointer[1]) <= 8:
            # 可见要求栏只有等级徽标3/3；额外的材料或付费货币都会改变空白受控区。
            sides = np.hstack((frame[198:311, 252:430], frame[198:311, 530:706]))
            if np.mean(np.max(np.abs(sides.astype(np.int16) - (207, 231, 239)), axis=2) <= 9) >= .98:
                return verified("tap", (edge[0] + 78, edge[1]), target="board")
    elif stage == "dialog_board":
        if _match(frame, "board_cat", (297, 316, 397, 420), .92):
            return verified("tap", (480, 376))
    elif stage == "open_board":
        pointer = _arrow(frame, (354, 99, 453, 197), up=True)
        button = _match(frame, "board_entry_button", (358, 32, 443, 108), .91)
        if pointer and button and abs(pointer[0] - button[0]) <= 7 and 33 <= pointer[1] - button[1] <= 48:
            return verified("tap", button, target="board")
    elif stage == "submit_board":
        pointer = _arrow(frame, (711, 350, 800, 444))
        edge = _match(frame, "board_order_edge", (630, 442, 706, 508), .93)
        title = _match(frame, "board_order_title", (560, 57, 739, 94), .94)
        wheat = _match(frame, "board_order_wheat", (574, 110, 676, 212), .94)
        reward = _match(frame, "board_order_reward", (559, 316, 862, 371), .94)
        if pointer and edge and title and wheat and reward and 74 <= pointer[0] - edge[0] <= 98:
            quantity = _match(frame, "board_wheat_8of3", (596, 177, 650, 211), .96)
            coins = _match(frame, "board_reward_6", (623, 329, 654, 363), .96)
            xp = _match(frame, "board_reward_3", (777, 329, 810, 363), .96)
            if quantity and coins and xp:
                return verified("tap", (edge[0] + 85, edge[1] + 3), target="tutorial_wheat_order")
    elif stage == "close_board":
        pointer = _arrow(frame, (784, 74, 880, 150), sideways=True)
        button = _match(frame, "board_close", (880, 79, 949, 150), .92)
        if pointer and button and 36 <= button[0] - pointer[0] <= 52 and abs(button[1] - pointer[1]) <= 7:
            return verified("tap", button, target="board")
    return BeginnerGuide("guide_unverified", stage, text)


def _finished_mill(frame):
    left_of_dialog = frame[351:382, 235:322].astype(np.int16)
    blue, green, red = np.moveaxis(left_of_dialog, 2, 0)
    green_control = (green >= 149) & (green - blue >= 55) & (green - red >= 13)
    return (_match(frame, "flour_ready", (236, 77, 320, 155), .94) is not None
            and _match(frame, "mill_acceleration", (225, 347, 332, 389), .87) is None
            and np.mean(green_control) <= .03)


def _first_mill_receipt(frame, view, vision):
    if view.screen != "unknown":
        return None
    if _match(frame, "mill_panel_title", (427, 174, 532, 223), .93) and _finished_mill(frame):
        close = _match(frame, "mill_close", (727, 133, 806, 201), .93)
        if close is not None:
            return BeginnerGuide("tutorial", "leave_finished_mill", "面粉已制成，退出磨坊领取地图浮标。", "tap", close)
    if vision._find(frame, "map_back", (883, 2, 950, 65), .89) is None:
        return None
    flour = _match(frame, "map_flour", (424, 141, 533, 218), .93)
    base = _match(frame, "map_mill_base", (416, 233, 562, 334), .92)
    if flour and base and abs(flour[0] - base[0]) <= 8 and 93 <= base[1] - flour[1] <= 114:
        from farm_beginner_progress import read_beginner_level

        if read_beginner_level(frame, vision) == 2:
            return BeginnerGuide("tutorial", "collect_map_flour", "领取磨坊浮标中的面粉。", "tap", flour, target="flour")
    return None


def parse_task(text):
    """只从可读任务获取目标，不依据 OCR 自动消费或去未核验的面板。"""
    text = "".join(text.split()).replace("（", "(").replace("）", ")")
    progress = re.search(r"\(([0-9]{1,4})[/／]([0-9]{1,4})\)$", text)
    count, total = map(int, progress.groups()) if progress else (None, None)
    if total is not None and not 0 <= count <= total:
        count = total = None
    body = text[:progress.start()] if progress else text
    for label, command in (("播种", "sow"), ("种植", "sow"), ("收获", "harvest"), ("收割", "harvest")):
        if body.startswith(label):
            crop = next((key for name, key in _CROPS.items() if body.count(name) == 1), None)
            if crop and sum(name in body for name in _CROPS) == 1:
                return BeginnerGuide("task", command, text, target=crop, done=count, total=total)
    command = next((value for prefix, value in (("屯田等级达到", "level"), ("建造", "build"), ("升级", "upgrade"))
                    if body.startswith(prefix)), "")
    return BeginnerGuide("task", command, text, done=count, total=total)


def inspect_beginner(frame, view, *, vision=None):
    if frame is None or frame.shape != (540, 960, 3) or frame.dtype != np.uint8:
        return BeginnerGuide("none")
    vision = vision or _vision()
    point = view.controls.get("interrupt_action") if view.screen == "level_up" else None
    if point is None and view.screen == "unknown":
        from farm_interruptions import _green_button, _match as interruption_match

        heading = interruption_match(frame, "level_heading", (310, 62, 541, 124), .91)
        tower = _match(frame, "level_tower", (171, 175, 448, 375), .93)
        if heading and tower:
            point = interruption_match(frame, "level_confirm", (353, 443, 608, 518), .92)
            if point is not None and not _green_button(frame, point, 73):
                point = None
    if point is not None:
        return BeginnerGuide("level_up", "level_up", "屯田升级奖励", "tap", point)
    if view.screen in ("map", "unknown", "seed", "sickle", "pen_chicken", "build_catalog", "workshop", "bulletin"):
        for stage, (text, bounds) in _TEXTS.items():
            if _match(frame, stage, bounds, .91) is not None:
                return _known_action(frame, vision, stage, text)
        if first_mill := _first_mill_receipt(frame, view, vision):
            return first_mill
        if view.screen == "unknown" and any(_match(frame, name, bounds, .91) for name, bounds in (
            ("intro_cat", (245, 69, 374, 170)), ("coach_cat", (77, 63, 216, 177)),
            ("dialog_cat", (293, 386, 411, 494)),
        )):
            return BeginnerGuide("guide_unverified", "unknown", "出现尚未核验的引导对白。")
    map_screen = view.screen == "map" or (view.screen == "unknown" and
                 vision._find(frame, "map_back", (883, 2, 950, 65), .82) is not None)
    if map_screen:
        if point := ready_calendar(frame):
            return BeginnerGuide("reward", "calendar", "四时册历可领奖。", "tap", point)
        if calendar_banner_visible(frame):
            from farm_bulletin import _ocr

            return parse_task(_ocr(frame[160:182, 89:335]))
    return BeginnerGuide("none")


def _same(first, second):
    return ((first.kind, first.stage, first.action) == (second.kind, second.stage, second.action)
            and first.point is not None and second.point is not None and len(first.path) == len(second.path)
            and all(hypot(x-a, y-b) <= 5 for (x, y), (a, b) in zip((first.point, *first.path), (second.point, *second.path))))


def _claim_reward(session, view, guide):
    from farm_calendar_claim import _same_task, _task_ink, claim_ready_calendar

    actions = session.recovery_actions
    prior = actions.calendar_attempt
    if view.screen == "map":
        view = claim_ready_calendar(session, view)
        return BeginnerStep(view, inspect_beginner(session.last_frame, view, vision=session.vision),
                            acted=actions.calendar_attempt is not prior)
    # 新号没有编辑按钮。返回按钮、册历图标和高亮正文仍足以在两帧之间确认同一笔可领奖任务。
    original = _task_ink(session.last_frame)
    session.wait(.17)
    view = session.inspect()
    current = inspect_beginner(session.last_frame, view, vision=session.vision)
    task = _task_ink(session.last_frame)
    if not _same(guide, current) or np.count_nonzero(task) < 50 or not _same_task(original, task):
        return BeginnerStep(view, current, blocked_reason="册历领奖提示尚未稳定。")
    now = monotonic()
    if prior is not None and now - prior[0] < 90 and _same_task(prior[1], task):
        return BeginnerStep(view, current, blocked_reason="同一册历任务已点击，等待领奖结果。")
    actions.calendar_attempt = now, task
    session.tap(current.point)
    session.wait(.2)
    view = session.inspect()
    return BeginnerStep(view, inspect_beginner(session.last_frame, view, vision=session.vision), True)


def advance_beginner(session, view):
    """同一步两帧确认后发一次手势；等待可见步骤变化后才允许继续。"""
    guide = inspect_beginner(session.last_frame, view, vision=session.vision)
    previous = getattr(session, "_beginner_guide_pending", None)
    if guide.action not in ("tap", "drag"):
        return BeginnerStep(view, guide, blocked_reason=guide.text if guide.kind == "guide_unverified" else "")
    if previous and (guide.kind, guide.stage) == previous:
        return BeginnerStep(view, guide, blocked_reason="本步已执行，等待界面核实下一步。")
    if guide.kind == "reward":
        return _claim_reward(session, view, guide)
    session.wait(.17)
    current = session.inspect()
    confirmed = inspect_beginner(session.last_frame, current, vision=session.vision)
    if not _same(guide, confirmed):
        return BeginnerStep(current, confirmed, blocked_reason="引导指向尚未稳定。")
    if confirmed.action == "drag" and not getattr(session.emulator, "fast_touch", False):
        return BeginnerStep(current, confirmed, blocked_reason="引导需要连续触摸，等待触控恢复。")
    session._beginner_guide_pending = confirmed.kind, confirmed.stage
    session.log(f"已核对新手引导：{confirmed.text}")
    if confirmed.action == "drag":
        session.drag(confirmed.point, confirmed.path)
    else:
        session.tap(confirmed.point)
    session.wait(.2)
    current = session.inspect()
    updated = inspect_beginner(session.last_frame, current, vision=session.vision)
    if updated.kind != "none" and (updated.kind, updated.stage) != session._beginner_guide_pending:
        session._beginner_guide_pending = None
    return BeginnerStep(current, updated, True)
