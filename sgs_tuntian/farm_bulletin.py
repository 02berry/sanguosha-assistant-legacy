"""读取布告栏和通用目标奖励，按任务类别与食材成本处理。"""
from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
import json
import re
from time import monotonic

import cv2
import numpy as np

from farm_bulletin_value import decide_ordinary, value_policy
from farm_inventory import _compare_shape, _glyphs, _read_flat, _tight
from farm_telemetry import observe_board
from farm_v2_supply import protection_for, remember_stock


_ASSETS = Path(__file__).resolve().parent / "assets" / "vision"
_CARD_X = (134, 226, 318, 410, 502)
_CARD_Y = (87, 278)
_ORDER = ("journey", "midautumn", "scholar")
_PRIORITY = {kind: rank for rank, kind in enumerate(_ORDER)}
_KINDS_CN = {"journey": "西游", "midautumn": "中秋", "scholar": "名仕", "ordinary": "普通"}
_RECOGNIZED_FOOD = {
    "tofu": "豆腐", "corn": "玉米", "cake": "糯米糕", "wine": "马奶酒", "milk": "马奶",
    "peach": "蜜桃引", "bean_milk": "豆浆", "malt": "麦芽糖", "fermented_rice": "甜酒酿",
    "fermented_beans": "豆豉", "pumpkin_cake": "南瓜发糕", "wool": "羊毛", "egg_pancake": "鸡蛋饼",
    "egg": "鸡蛋", "rice_flour": "米粉", "pumpkin": "南瓜",
}
_GOAL_KEYS = ("upper", "lower")
_SPECIAL_SECONDS = 16
_SPECIAL_MAX_SUBMITS = 12
_SPECIAL_REVISIT = 20
_ORDINARY_SECONDS = 13
_SUPPLY_REVISIT = 120


@dataclass(frozen=True)
class Requirement:
    name: str | None
    held: int | None
    required: int | None
    sufficient: bool


@dataclass(frozen=True)
class BulletinTask:
    slot: int
    point: tuple[int, int]
    kind: str
    state: str
    refresh_seconds: int | None = None
    requirements: tuple[Requirement, ...] = ()
    coins: int | None = None
    experience: int | None = None
    bonus: int | None = None
    title: str | None = None


@dataclass(frozen=True)
class BulletinSnapshot:
    tasks: tuple[BulletinTask, ...]
    selected: int | None
    close: tuple[int, int]
    complete: tuple[int, int] | None
    refresh: tuple[int, int] | None
    chest: tuple[int, int] | None


@dataclass(frozen=True)
class BulletinMaterialPlan:
    orders: tuple[BulletinTask, ...]
    requested: dict[str, int]
    available: dict[str, int]
    missing: dict[str, int]
    complete: bool
    reservations_complete: bool
    reservation_unknown_quantity: int | None = None


@dataclass(frozen=True)
class GoalState:
    threshold: int | None
    state: str
    point: tuple[int, int] | None


@dataclass(frozen=True)
class _Delivery:
    task: BulletinTask
    title: np.ndarray
    portrait: np.ndarray
    wallet: int | None


@lru_cache(maxsize=32)
def _asset(name):
    path = _ASSETS / f"bulletin_{name}.png"
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR) if path.is_file() else None


def _score(frame, name, rect):
    asset = _asset(name)
    if asset is None:
        return 0.0, None
    x, y, right, bottom = rect
    patch = frame[y:bottom, x:right]
    h, w = asset.shape[:2]
    if h > patch.shape[0] or w > patch.shape[1]:
        return 0.0, None
    result = cv2.matchTemplate(patch, asset, cv2.TM_CCOEFF_NORMED)
    _, score, _, (a, b) = cv2.minMaxLoc(result)
    return float(score), (x + a + w // 2, y + b + h // 2)


def _match(frame, name, rect, threshold=.93):
    score, point = _score(frame, name, rect)
    return point if score >= threshold else None


def _game_frame(frame):
    return frame is not None and frame.shape[:2] == (540, 960)


def bulletin_entrance(frame):
    if not _game_frame(frame):
        return None
    post = _match(frame, "hud", (693, 458, 761, 512), .93)
    label = _match(frame, "hud_label", (693, 496, 762, 527), .93)
    if post is not None and label is not None:
        return post
    from farm_native_raster import find_sprite

    candidate = find_sprite(frame, "ctl_map_bulletin", (684, 445, 771, 530),
                            (.68, .70, .71, .72, .73, .74, .76), .91, opacity=210, saturation=35)
    return candidate[1] if candidate else None


def _board_outline(frame):
    if not _game_frame(frame) or _match(frame, "title", (97, 18, 235, 66), .94) is None:
        return None
    if frame[75, 842, 2] < 220:
        return None
    return _match(frame, "close", (878, 81, 941, 141), .94)


def _yellow_selection(frame, x, y):
    band = frame[y-5:y+7, x-26:x+27]
    b, g, r = np.moveaxis(band.astype(np.int16), 2, 0)
    return np.mean((r >= 235) & (g >= 200) & (b < 150) & (g - b >= 45)) > .12


@lru_cache(maxsize=96)
def _ocr_text(pixels, shape):
    from farm_native_ocr import available, _recognize, Language, OcrEngine

    if not available():
        return ""
    patch = np.frombuffer(pixels, np.uint8).reshape(shape)

    async def read():
        engine = OcrEngine.try_create_from_language(Language("zh-Hans-CN"))
        if not engine:
            return ""
        samples = []
        for interpolation, zoom in ((cv2.INTER_CUBIC, 3), (cv2.INTER_LINEAR, 5)):
            scaled = cv2.resize(patch, None, fx=zoom, fy=zoom, interpolation=interpolation)
            scaled = cv2.copyMakeBorder(scaled, 13, 13, 17, 17, cv2.BORDER_CONSTANT, value=255)
            samples.append(await _recognize(engine, scaled))
        return samples[0] if samples[0] and samples[0] == samples[1] else ""

    try:
        return asyncio.run(read())
    except (OSError, RuntimeError, ValueError):
        return ""


def _ocr(patch):
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
    return _ocr_text(np.ascontiguousarray(gray).tobytes(), gray.shape)


def _task_kind(frame, x, y, state):
    if state == "waiting":
        return "unknown"
    badge_bounds = (x-45, y-2, x-15, y+56)
    badges = sorted((
        max(_score(frame, key, badge_bounds)[0] for key in (kind, f"{kind}_selected", f"{kind}_unavailable")), kind
    ) for kind in _ORDER)
    if badges[-1][0] >= .89 and badges[-1][0] - badges[-2][0] >= .12:
        return badges[-1][1]
    # 对白会盖住上字。保留橙色标签下半的视觉证据，并与其他类型对比。
    text_box = (x-45, y+25, x-14, y+53)
    endings = sorted((_score(frame, f"{kind}_text", text_box)[0], kind) for kind in _ORDER)
    mark = frame[y+29:y+48, x-39:x-19].astype(np.int16)
    blue, green, red = np.moveaxis(mark, 2, 0)
    orange = np.mean((red >= 200) & (red - green >= 26) & (green - blue >= 39))
    if orange >= .28 and endings[-1][0] >= .84 and endings[-1][0] - endings[-2][0] >= .20:
        return endings[-1][1]
    # 上缘未挂标签时，两段都是统一的卡面色。遇到异色或文字一律按未知。
    panel = frame[y+7:y+17, x-29:x-18].astype(np.int16)
    b, g, r = np.moveaxis(panel, 2, 0)
    plain = ((b >= 121) & (b <= 164) & (g >= 194) & (g <= 221) & (r >= 174) & (r <= 212) & (r <= g+5))
    beige = (b >= 168) & (b <= 196) & (g >= 202) & (g <= 225) & (r-g >= 12) & (r-g <= 25)
    if state != "unknown" and np.mean(plain | beige) >= .90 and panel.std(axis=(0, 1)).max() <= 9.0:
        return "ordinary"
    badge = frame[y+5:y+54, x-40:x-15]
    hsv = cv2.cvtColor(badge, cv2.COLOR_BGR2HSV)
    light = cv2.inRange(hsv, (0, 0, 169), (179, 105, 255))
    text = np.hstack((255 - light[:24], 255 - light[24:48])) if light.shape[0] >= 48 else None
    if text is None:
        return "unknown"
    lookup = {title: key for key, title in _KINDS_CN.items() if key != "ordinary"}
    lookup["名士"] = "scholar"
    return lookup.get(_ocr(text), "unknown")


def _card_state(frame, x, y):
    tick = _match(frame, "ready", (x+2, y-7, x+46, y+31), .90)
    if tick:
        return "ready"
    if _match(frame, "waiting", (x-43, y+30, x+43, y+128), .92):
        return "waiting"
    panel = frame[y+8:y+19, x-9:x+10].astype(np.int16)
    blue, green, red = np.moveaxis(panel, 2, 0)
    # 缺料时卡面米黄，完成按钮本身仍可能为绿色。
    beige = ((blue >= 169) & (blue <= 195) & (green >= 203) & (green <= 222)
             & (red - green >= 12) & (red - green <= 23))
    if np.mean(beige) >= .90 and panel.std(axis=(0, 1)).max() <= 7:
        return "unavailable"
    return "unknown"


def _ink(frame, border=219, spread=103):
    return np.clip((border - frame[:, :, 1].astype(np.float32)) / spread, 0, 1)


@lru_cache(maxsize=3)
def _board_digits(kind):
    sheet = _asset(f"{kind}_digits")
    if sheet is None:
        return {digit: () for digit in range(10)}
    chart = sheet[:, :, 0].astype(np.float32) / 255
    return {digit: tuple(glyph for row in range(0, chart.shape[0], 20)
                         if (glyph := _tight(chart[row:row+20, digit*20:digit*20+20])).size)
            for digit in range(10)}


def _digit(glyph, styles):
    scores = []
    styles = [_board_digits(name.removeprefix("board_")) if name.startswith("board_") else _glyphs(name)
              for name in styles]
    for d in range(10):
        parts = [item for style in styles for item in style[d]]
        if parts:
            scores.append((min(_compare_shape(glyph, item) for item in parts), d))
    scores.sort()
    return scores[0][1] if scores[0][0] <= .14 and scores[1][0] - scores[0][0] >= .020 else None


def _clock(frame, x, y):
    patch = frame[y+122:y+143, x-38:x+38]
    mask = _ink(patch)
    cols = np.flatnonzero((mask > .42).any(axis=0))
    spans = np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1)
    digits = []
    for group in spans:
        if not len(group):
            return None
        symbol = _tight(mask[:, group[0]:group[-1]+1], .42)
        if symbol.shape[0] >= 8 and symbol.shape[1] >= 3:
            digits.append(_digit(symbol, ("board_clock", "seed", "sale_count")))
    if len(digits) == 6 and all(digit is not None for digit in digits):
        hour, minute, second = [10 * digits[i] + digits[i+1] for i in (0, 2, 4)]
        if minute < 60 and second < 60:
            return 3600*hour + 60*minute + second
    text = _ocr(patch)
    found = re.fullmatch(r"(\d{2})[:：](\d{2})[:：](\d{2})", text)
    if found is not None:
        hour, minute, second = map(int, found.groups())
        return 3600*hour + 60*minute + second if minute < 60 and second < 60 else None
    return None


@lru_cache(maxsize=1)
def _requirement_digits():
    sheet = _asset("requirement_digits")
    chart = sheet[:, :, 0].astype(np.float32) / 255
    variants = {}
    for digit in range(10):
        samples = []
        for y in range(0, chart.shape[0], 20):
            glyph = _tight(chart[y:y+20, digit*20:digit*20+20])
            if glyph.size and glyph.shape[1] >= 4:
                samples.append(glyph)
        variants[digit] = samples or _glyphs("stock")[digit]
    return variants


def _red_held_mask(patch):
    blue, green, red = np.moveaxis(patch.astype(np.int16), 2, 0)
    return ((red - green > 30) & (np.abs(green - blue) < 17)
            & (green < 151) & (red > 110)).astype(np.float32)


@lru_cache(maxsize=1)
def _red_held_glyphs():
    sheet = _asset("requirement_red_digits")
    if sheet is None:
        return {}
    return {digit: sample for digit in range(10)
            if (sample := _tight(sheet[:, 20*digit:20*digit+20, 0].astype(np.float32) / 255)).size}


def _read_red_held(patch, divider):
    ink = _red_held_mask(patch[3:17, :divider+1])
    columns = np.flatnonzero(ink.any(axis=0))
    if not len(columns):
        return None
    glyphs = _red_held_glyphs()
    if len(glyphs) < 2:
        return None
    digits = []
    for span in np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1):
        glyph = _tight(ink[:, span[0]:span[-1]+1])
        if not (10 <= glyph.shape[0] <= 14 and 5 <= glyph.shape[1] <= 13):
            return None
        matches = sorted((_compare_shape(glyph, sample), digit) for digit, sample in glyphs.items())
        if matches[0][0] > .14 or matches[1][0] - matches[0][0] < .10:
            return None
        digits.append(str(matches[0][1]))
    if not 1 <= len(digits) <= 3 or (len(digits) > 1 and digits[0] == "0"):
        return None
    return int("".join(digits))


def _read_needs(frame, x, y):
    patch = frame[y+54:y+74, x-34:x+34]
    mask = _ink(patch)
    slash = _ink(_asset("slash"))
    result = cv2.matchTemplate(mask, slash, cv2.TM_CCORR_NORMED)
    _, confidence, _, (divider, _) = cv2.minMaxLoc(result)
    if confidence < .748:
        return None, None
    matches = []
    for digit, glyphs in _requirement_digits().items():
        for glyph in glyphs:
            errors = cv2.matchTemplate(mask, glyph, cv2.TM_SQDIFF_NORMED)
            for row, col in zip(*np.where(errors <= .27)):
                if 2 <= row <= 6:
                    matches.append((errors[row, col], digit, col, col+glyph.shape[1]))

    def read_side(forward):
        edge = divider + slash.shape[1] if forward else divider
        digits = []
        for _ in range(3):
            # 斜线与描边的列可以重叠，只从两侧的贴邻完整字符读数。
            ranked = {}
            for match in sorted(matches):
                _, digit, start, end = match
                fits = 0 <= start-edge <= 4 if forward else -4 <= end-edge <= 2
                if fits:
                    ranked.setdefault(digit, match)
            choices = sorted(ranked.values())
            if not choices or (len(choices) > 1 and choices[1][0]-choices[0][0] <= .04):
                break
            _, digit, start, end = choices[0]
            edge = end if forward else start
            digits.append(digit)
        remainder = mask[4:16, edge+2:] if forward else mask[4:16, :max(0, edge-2)]
        if not digits or np.count_nonzero(remainder > .56) > 10:
            return None
        order = digits if forward else reversed(digits)
        text = "".join(map(str, order))
        return int(text) if len(text) == 1 or text[0] != "0" else None

    held = _read_red_held(patch, divider)
    return held if held is not None else read_side(False), read_side(True)


@lru_cache(maxsize=1)
def _native_material_templates():
    from farm_native_raster import _scaled

    items = json.loads((_ASSETS.parent / "sale_quote_candidates.json").read_text(encoding="utf-8"))["items"]
    templates = []
    for item in items:
        for scale in (.66, .71, .78):
            raw = _scaled(f'inventory_item_{item["item_id"]}', scale, 170)
            if raw is None:
                continue
            pixels, alpha, _ = raw
            top, bottom = round(len(pixels) * .24), round(len(pixels) * .88)
            templates.append((item["name"], pixels[top:bottom], alpha[top:bottom]))
    return tuple(templates)


def _native_material(frame, x, y):
    """只用图标中段，避开右上角绿勾和底部数量。"""
    area = frame[y+3:y+54, x-36:x+38]
    scores = {}
    for label, pixels, mask in _native_material_templates():
        height, width = pixels.shape[:2]
        if height > area.shape[0] or width > area.shape[1]:
            continue
        values = cv2.matchTemplate(area, pixels, cv2.TM_CCOEFF_NORMED, mask=mask)
        values = np.nan_to_num(values, nan=-1, posinf=-1, neginf=-1)
        _, quality, _, (left, top) = cv2.minMaxLoc(values)
        if abs(left+width/2-36) <= 9 and abs(top+height/2+3-32) <= 13:
            scores[label] = max(scores.get(label, -1), quality)
    if len(scores) < 2:
        return None
    (score, label), (runner_up, _) = sorted(((score, label) for label, score in scores.items()), reverse=True)[:2]
    return label if score >= .80 and score-runner_up >= .13 else None


def _requirements(frame):
    items = []
    for y in (128, 219):
        for x in (623, 715, 807):
            core = frame[y+14:y+49, x-27:x+27]
            hsv = cv2.cvtColor(core, cv2.COLOR_BGR2HSV)
            saturated = np.count_nonzero(hsv[:, :, 1] > 109)
            textured = float(np.std(hsv[:, :, 2]))
            tick = bool(_match(frame, "require_ready", (x+4, y-15, x+46, y+19), .93))
            held, needed = _read_needs(frame, x, y)
            if not tick and held is None and needed is None and (saturated < 100 or textured < 13):
                continue
            possibilities = sorted(
                (max(_score(frame, f"food_{asset}", (x-38, y+2, x+40, y+58))[0]
                     for asset in (key, f"{key}_short")), name)
                for key, name in _RECOGNIZED_FOOD.items()
            )
            quality, name = possibilities[-1]
            label = name if quality >= .89 and quality - possibilities[-2][0] >= .13 else None
            if label is None and needed is not None:
                label = _native_material(frame, x, y)
            items.append(Requirement(label, held, needed, tick))
    return tuple(items)


def _number(frame, box, *, length=5):
    x, y, right, bottom = box
    patch = frame[y:bottom, x:right]
    reward = _ink(patch, border=220, spread=104)
    columns = np.flatnonzero((reward > .43).any(axis=0))
    spans = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
    glyphs = [_tight(reward[:, part[0]:part[-1]+1], .43) for part in spans if len(part)]
    if 0 < len(glyphs) <= length and all(10 <= g.shape[0] <= 16 and 3 <= g.shape[1] <= 13 for g in glyphs):
        digits = [_digit(glyph, ("board_reward",)) for glyph in glyphs]
        if all(digit is not None for digit in digits):
            if len(digits) == 1 or digits[0] != 0:
                return int("".join(map(str, digits)))
    mask = _ink(patch, border=228, spread=110)
    for style in ("sale_count", "seed"):
        amount = _read_flat(mask, max_length=length, style=style)
        if amount is not None:
            return amount
    text = _ocr(frame[y:bottom, x:right])
    return int(text) if text.isdecimal() and len(text) <= length else None


def inspect_bulletin(frame, *, detail=True):
    close = _board_outline(frame)
    if close is None:
        return None
    selected = None
    tasks = []
    for y in _CARD_Y:
        for x in _CARD_X:
            slot = len(tasks)
            if _yellow_selection(frame, x, y):
                selected = slot if selected is None else -1
            state = _card_state(frame, x, y)
            kind = _task_kind(frame, x, y, state)
            seconds = _clock(frame, x, y) if state == "waiting" and detail else None
            tasks.append(BulletinTask(slot, (x, y+88), kind, state, seconds))
    selected = selected if selected is not None and selected >= 0 else None
    can_complete = _match(frame, "deliver", (701, 456, 793, 494), .92)
    if can_complete:
        patch = frame[456:465, 670:838].astype(np.int16)
        b, g, r = np.moveaxis(patch, 2, 0)
        if np.mean((g-r>=11) & (g-b>=43) & (g>=151)) < .70:
            can_complete = None
    can_refresh = _match(frame, "refresh", (563, 448, 631, 502), .94)
    if can_refresh is None:
        from farm_native_raster import find_sprite

        candidate = find_sprite(frame, "ctl_board_refresh", (567, 450, 625, 496),
                                (.64, .68, .72, .76, .80), .90)
        if candidate and 583 <= candidate[1][0] <= 611 and 463 <= candidate[1][1] <= 484:
            can_refresh = candidate[1]
    chest = _match(frame, "chest_hud", (5, 347, 65, 411), .84)
    if detail and selected is not None and tasks[selected].state != "waiting" and (
        tasks[selected].state in ("ready", "unavailable") or tasks[selected].kind in _ORDER or can_refresh is not None
    ):
        task = tasks[selected]
        rewards = (_number(frame, (607, 334, 674, 355)), _number(frame, (758, 334, 825, 355)),
                   _number(frame, (606, 404, 687, 425)) if task.kind in _ORDER else None)
        title = _ocr(frame[64:91, 591:848])
        tasks[selected] = replace(task, requirements=_requirements(frame), title=title or None,
                                  coins=rewards[0], experience=rewards[1], bonus=rewards[2])
    return BulletinSnapshot(tuple(tasks), selected, close, can_complete, can_refresh, chest)


def _free_refresh_quote(frame):
    if not _game_frame(frame):
        return None
    if not _match(frame, "free_message", (310, 209, 658, 272), .96):
        return None
    if not _match(frame, "free_cancel", (328, 320, 461, 372), .94):
        return None
    # 已核实的免费确认在问题和控制之间没有报价或货币图标。
    if frame[271:311, 310:650].std(axis=(0, 1)).max() > 4:
        return None
    return _match(frame, "free_confirm", (499, 320, 636, 372), .94)


def _no_prompt_option(frame):
    """已确认为免费换单弹窗时，按单独的「今日不再提醒」文字定位勾选框。"""
    if _free_refresh_quote(frame) is None:
        return None
    template = _asset("free_skip_text")[:, :, 0]
    patch = frame[409:440, 434:570].astype(np.int16)
    blue, green, red = np.moveaxis(patch, 2, 0)
    text_mask = ((red >= 164) & (green >= 128) & (green - blue >= 18) & (red - green <= 62))
    scores = cv2.matchTemplate(text_mask.astype(np.uint8) * 255, template, cv2.TM_CCOEFF_NORMED)
    _, confidence, _, (x, y) = cv2.minMaxLoc(scores)
    if confidence < .59 or not (4 <= x <= 15 and 3 <= y <= 11):
        return None
    box = (434 + x - 19, 409 + y + 8)
    bx, by = box
    b, g, r = np.moveaxis(frame[by-7:by+8, bx-7:bx+8].astype(np.int16), 2, 0)
    checked = np.count_nonzero((g >= 134) & (g - r >= 10) & (g - b >= 28)) >= 19
    return box, bool(checked)


def _title_mark(frame):
    return cv2.cvtColor(frame[65:89, 591:853], cv2.COLOR_BGR2GRAY).copy()


def _portrait_mark(frame, task):
    x, y = task.point
    return frame[y-40:y+72, x-28:x+29].copy()


def _portrait_difference(left, right):
    return float(np.mean(np.max(cv2.absdiff(left, right), axis=2) > 42))


def _short_on_material(task):
    return any(not item.sufficient and (task.state == "unavailable"
               or item.held is not None and item.required is not None and item.held < item.required)
               for item in task.requirements)


def _loaded_task(snapshot, task):
    if snapshot.selected != task.slot or task.kind == "unknown" or not task.requirements:
        return False
    if _short_on_material(task):
        return task.state != "ready"
    return (task.state in ("ready", "unknown") and snapshot.complete is not None
            and all(item.sufficient for item in task.requirements))


def _terms(task):
    return (tuple((item.name, item.required) for item in task.requirements),
            task.coins, task.experience, task.bonus)


def _changed_terms(previous, current):
    if len(previous.requirements) != len(current.requirements):
        return True
    for first, second in zip(previous.requirements, current.requirements):
        if (first.name is not None and second.name is not None and first.name != second.name
                or first.required is not None and second.required is not None and first.required != second.required):
            return True
    return any(a is not None and b is not None and a != b for a, b in zip(_terms(previous)[1:], _terms(current)[1:]))


def _replacement(frame, board, delivery):
    old = delivery.task
    current = board.tasks[old.slot]
    if current.state == "waiting":
        return ("waiting",)
    if not _loaded_task(board, current):
        return None
    title = _title_mark(frame)
    portrait = _portrait_mark(frame, current)
    if (current.kind != old.kind or np.mean(cv2.absdiff(delivery.title, title)) > 2.4
            or _portrait_difference(delivery.portrait, portrait) >= .14
            or _changed_terms(old, current)):
        return current.kind, current.state, _terms(current), title, portrait
    return None


def _stable_replacement(left, right):
    return (left is not None and left[:3] == right[:3]
            and (len(right) == 1 or (np.mean(cv2.absdiff(left[3], right[3])) <= 1.1
                                     and _portrait_difference(left[4], right[4]) < .05)))


def _board_state(session, *, detail=True):
    current = inspect_bulletin(session.last_frame, detail=detail)
    if current is None:
        raise RuntimeError("未确认布告栏画面，保持现有任务。")
    from farm_capacity import observe_bulletin

    observe_bulletin(session, session.last_frame, current)
    return current


def _observed_task(session, board):
    if board.selected is None:
        return
    task = board.tasks[board.selected]
    if task.kind == "unknown" or not task.requirements:
        return
    observe_board(session, task)
    _, held = _task_materials(task)
    if held:
        remember_stock(session, held)


def _select(session, snapshot, task, *, detail=True):
    if snapshot.selected != task.slot:
        session.tap(task.point)
        def selected(current):
            panel = inspect_bulletin(session.last_frame, detail=False)
            return panel is not None and panel.selected == task.slot
        session.expect(selected, "布告栏未确认所选任务。", timeout=3.0)
    board = _board_state(session, detail=detail)
    if detail:
        _observed_task(session, board)
    return board


def _finish_task(session, snapshot, task, *, decision=None):
    from farm_yield_meter import read_tuntian_coins

    if not (task.kind in _ORDER or task.kind == "ordinary" and decision is not None and decision.action == "deliver"):
        return snapshot, False
    if (not _loaded_task(snapshot, task)
            or not all(item.sufficient for item in task.requirements)
            or _station_stock_conflict(session, task)):
        return snapshot, False
    receipts = getattr(session, "bulletin_pending_receipts", None)
    if receipts is None:
        receipts = session.bulletin_pending_receipts = {}
    previous = receipts.get(task.slot)
    if previous is not None:
        if _replacement(session.last_frame, snapshot, previous) is None:
            # 上次提交的结果不明。仅在明确原款未入账时重新尝试这一单。
            wallet = read_tuntian_coins(session.last_frame)
            if wallet is None or previous.wallet is None or wallet != previous.wallet:
                return snapshot, False
        receipts.pop(task.slot)
    delivery = _Delivery(task, _title_mark(session.last_frame), _portrait_mark(session.last_frame, task),
                         read_tuntian_coins(session.last_frame))
    settled = None
    lost_selection = False
    receipts[task.slot] = delivery
    source = session.last_frame.copy()
    session.tap(snapshot.complete)

    def changed(current):
        nonlocal settled, lost_selection
        now = inspect_bulletin(session.last_frame, detail=False)
        if now is None:
            settled = None
            return False
        card = now.tasks[task.slot]
        if now.selected != task.slot and card.state != "waiting":
            lost_selection = True
            settled = None
            return False
        now = _board_state(session) if card.state != "waiting" else now
        evidence = _replacement(session.last_frame, now, delivery)
        if evidence is None and lost_selection and task.coins:
            wallet = read_tuntian_coins(session.last_frame)
            replacement = now.tasks[task.slot]
            # 极少数任务会同名同配方。确认原槽曾消失、足额进账且新详情加载才允许再次交付。
            if (delivery.wallet is not None and wallet == delivery.wallet + task.coins
                    and _loaded_task(now, replacement)):
                evidence = (replacement.kind, replacement.state, _terms(replacement),
                            _title_mark(session.last_frame), _portrait_mark(session.last_frame, replacement))
        match = evidence is not None and _stable_replacement(settled, evidence)
        settled = evidence
        return match

    try:
        session.expect(changed, "布告栏已提交一次，未确认任务更替。", timeout=5.5)
        current = _board_state(session)
    except RuntimeError:
        current = _board_state(session, detail=False)
        card = current.tasks[task.slot]
        # 个别更替会丢失选中框。只重新选择该槽，等完整详情后才允许后续提交。
        if current.selected != task.slot and card.kind != "unknown":
            try:
                _select(session, current, card)
                session.expect(changed, "重新选中后仍未确认新任务。", timeout=2.4)
                current = _board_state(session)
            except RuntimeError:
                current = _board_state(session, detail=False)
                session.log("已提交一次，原槽任务更替待复核。")
                return current, False
        else:
            session.log("已提交一次，原槽任务更替待复核。")
            return current, False
    receipts.pop(task.slot, None)
    quantities, held = _task_materials(task)
    if quantities is not None:
        remember_stock(session, {name: held[name] - amount for name, amount in quantities.items()})
    replacement = current.tasks[task.slot]
    observe_board(session, task, phase="delivered", before=source, after=session.last_frame,
                  prior=replacement if replacement.requirements else None,
                  evidence={"same_slot_replacement": True,
                            "valuation": decision.evidence() if decision is not None else None})
    from farm_daily_chests import note_progress

    note_progress(session, "bulletin")
    _observed_task(session, current)
    pieces = []
    if task.coins is not None:
        pieces.append(f"{task.coins}屯田币")
    if task.experience is not None:
        pieces.append(f"{task.experience}经验")
    if task.bonus is not None:
        pieces.append(f"额外奖励{task.bonus}件")
    award = f"（{', '.join(pieces)}）" if pieces else ""
    session.log(f"已确认完成布告栏{_KINDS_CN[task.kind]}第{task.slot+1}格{award}。")
    return current, True


def _refresh_task(session, snapshot, task):
    if task.kind != "ordinary" or snapshot.selected != task.slot or snapshot.refresh is None:
        return snapshot
    if task.state != "ready" and not (task.state == "unavailable" or _short_on_material(task)):
        return snapshot
    from farm_orchard_shop import read_ingots

    source = session.last_frame.copy()
    previous_order = _Delivery(task, _title_mark(source), _portrait_mark(source, task), None)
    replacement_signal = None
    before_ingots = read_ingots(source, bulletin=True)
    if before_ingots is None:
        session.log(f"普通布告第{task.slot+1}格刷新前元宝余额未识别，留待复查。")
        return snapshot
    # 只点无价格的已识别刷新标志；后续若弹出面板，只认实拍同形的免费确认。
    session.tap(snapshot.refresh)

    def changed(require_confirm):
        nonlocal replacement_signal
        live = inspect_bulletin(session.last_frame, detail=False)
        if live is not None:
            card = live.tasks[task.slot]
            if card.state == "waiting" or card.kind in _ORDER:
                return True
            if live.selected == task.slot and card.kind == "ordinary":
                detailed = _board_state(session)
                current = _replacement(session.last_frame, detailed, previous_order)
                matched = current is not None and _stable_replacement(replacement_signal, current)
                replacement_signal = current
                if matched:
                    return True
        return not require_confirm and _free_refresh_quote(session.last_frame) is not None

    try:
        session.expect(lambda _: changed(False), "未确认免费更换提示或新任务。", timeout=3.0)
    except RuntimeError:
        board = inspect_bulletin(session.last_frame, detail=False)
        if board is None:
            observe_board(session, task, phase="refresh_pending", before=source, after=session.last_frame,
                          evidence={"dialog_unrecognized": True})
            session.save_snapshot("ordinary_refresh_unrecognized")
            raise RuntimeError("普通任务刷新出现未识别弹窗，等待复查报价。")
        session.log(f"普通布告第{task.slot+1}格未见免费提示或冷却，稍后再查。")
        return board
    point = _free_refresh_quote(session.last_frame)
    if point is not None:
        from datetime import date

        today = date.today()
        option = _no_prompt_option(session.last_frame)
        if option is not None and getattr(session, "bulletin_skip_reminder_day", None) != today:
            box, checked = option
            if not checked:
                session.tap(box)
                session.wait(.12)
                session.inspect()
            confirmed_option = _no_prompt_option(session.last_frame)
            if confirmed_option is not None and confirmed_option[1]:
                session.bulletin_skip_reminder_day = today
                session.log("布告栏已勾选「今日不再提醒」，继续本笔免费更换。")
            point = _free_refresh_quote(session.last_frame)
            if point is None:
                session.save_snapshot("ordinary_refresh_option_changed")
                raise RuntimeError("切换今日提醒后未重新识别免费确认按钮。")
        session.tap(point)
        try:
            session.expect(lambda _: changed(True), "布告栏免费更换后未确认倒计时或新任务。", timeout=4.0)
        except RuntimeError:
            board = _board_state(session, detail=False)
            observe_board(session, task, phase="refresh_pending", before=source, after=session.last_frame)
            session.log(f"普通布告第{task.slot+1}格已确认免费更换一次，等下一轮核对结果。")
            return board
    now = _board_state(session)
    after_ingots = read_ingots(session.last_frame, bulletin=True)
    if after_ingots != before_ingots:
        observe_board(session, task, phase="refresh_pending", before=source, after=session.last_frame,
                      evidence={"balance_not_verified": True})
        if after_ingots is not None:
            session.save_snapshot("ordinary_refresh_wallet_changed")
            raise RuntimeError("普通布告刷新前后元宝余额出现变化，已停止刷新待核。")
        session.log(f"普通布告第{task.slot+1}格换单变化可见，元宝余量尚待复核。")
        return now
    replacement = now.tasks[task.slot]
    seconds = replacement.refresh_seconds
    if seconds is not None:
        session.bulletin_last_cooldown = getattr(session, "bulletin_last_cooldown", {})
        session.bulletin_last_cooldown[task.slot] = seconds
    observe_board(session, task, phase="refreshed", before=source, after=session.last_frame,
                  prior=replacement if replacement.requirements else None,
                  evidence={"same_ingot_balance": after_ingots, "old_material_blocked": task.state == "unavailable",
                            "cooldown_seconds": seconds, "replacement_kind": replacement.kind})
    _observed_task(session, now)
    if seconds is not None:
        session.log(f"已免费更换布告栏普通第{task.slot+1}格，实读{seconds}秒后刷新。")
    else:
        session.log(f"已免费更换布告栏普通第{task.slot+1}格，已看到刷新状态。")
    return now


def _goal_progress(frame):
    patch = frame[146:172, 338:627]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (35, 51, 60), (95, 255, 255)).astype(np.float32) / 255
    columns = np.flatnonzero((mask > .42).any(axis=0))
    if not len(columns):
        return None
    spans = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
    if len(spans) > 3:
        return None
    digits = [_digit(_tight(mask[:, span[0]:span[-1]+1]), ("board_goal", "seed", "sale_count"))
              for span in spans]
    return int("".join(map(str, digits))) if all(digit is not None for digit in digits) else None


def _goal_threshold(frame, y, *, read_counts):
    kinds = (("board_4", 4), ("station_3", 3)) if y == 230 else (("board_15", 15), ("station_6", 6))
    scores = sorted((_score(frame, f"goal_label_{name}", (252, y-46, 462, y-15))[0], value)
                    for name, value in kinds)
    if scores[-1][0] >= .93 and scores[-1][0] - scores[0][0] >= .10:
        return scores[-1][1]
    if read_counts:
        text = _ocr(frame[y-43:y-19, 251:581])
        required = re.search(r"完成(\d+)", text)
        return int(required.group(1)) if required else None
    return None


def _goals(frame, *, read_counts=False, station=False):
    title = _match(frame, "goals_title", (215, 84, 407, 141), .92)
    close = _match(frame, "goals_close", (697, 89, 748, 141), .92)
    if title is None or close is None:
        return None
    progress = _goal_progress(frame) if read_counts else None
    if progress is None and read_counts:
        text = _ocr(frame[148:173, 338:627])
        matched = re.search(r"今日已完成(\d+)", text)
        progress = int(matched.group(1)) if matched else None
    rows = []
    for y in (230, 334):
        threshold = _goal_threshold(frame, y, read_counts=read_counts)
        check = _match(frame, "goal_claimed", (628, y-25, 699, y+24), .93)
        if check:
            rows.append(GoalState(threshold, "claimed", None))
            continue
        if threshold is None or progress is None:
            rows.append(GoalState(threshold, "pending", None))
            continue
        if progress < threshold:
            rows.append(GoalState(threshold, "unavailable", None))
            continue
        point = None
        if station and y == 230 and threshold == 3 and _match(
            frame, "goal_label_station_3", (252, y-46, 462, y-15), .95,
        ):
            # 驿站第1档实拍是金色领取键，完整文字和按钮底纹一起匹配。
            point = _match(frame, "station_goal_claim", (596, y-19, 709, y+20), .95)
        if point is None:
            button = frame[y-19:y+20, 609:710]
            b, g, r = np.moveaxis(button.astype(np.int16), 2, 0)
            lime = np.mean((g-r>=13) & (g-b>=46) & (g>=150))
            if lime >= .43 and _ocr(button[10:30, 17:87]) in ("领取", "可领取"):
                point = (660, y)
        if point is not None:
            rows.append(GoalState(threshold, "claimable", point))
        else:
            rows.append(GoalState(threshold, "pending", None))
    return close, tuple(rows)


def claim_goal_chests(session, view, *, inspect_host, chest_points, daily=None, station=False):
    """只点击尚未确认已领取的目标行，保存各行实拍回执。"""
    if not chest_points or not inspect_host(session.last_frame) or daily is not None and not daily.should_check():
        return view
    session.tap(chest_points[0])
    session.expect(lambda _: _goals(session.last_frame) is not None,
                   "未确认箱子打开的是目标面板。", timeout=3.5)
    for index in range(len(_GOAL_KEYS)):
        _, rows = _goals(session.last_frame, read_counts=True, station=station)
        state = rows[index]
        if daily is not None and state.state == "claimed":
            daily.confirm_row(index)
        if state.state != "claimable" or state.point is None or daily is not None and daily.claimed_row(index):
            continue
        session.tap(state.point)
        def claimed(current):
            goals = _goals(session.last_frame)
            return goals is not None and goals[1][index].state == "claimed"
        session.expect(claimed, "已点击一次目标奖励，未核对到该行领取结果。", timeout=4.0)
        if daily is not None:
            daily.confirm_row(index)
        session.log(f"已领取第{index+1}档目标宝箱。")
    close, rows = _goals(session.last_frame, read_counts=daily is not None, station=station)
    if daily is not None:
        daily.observe_rows([row.state for row in rows])
    session.tap(close)
    return session.expect(lambda _: bool(inspect_host(session.last_frame)),
                          "关闭目标后未确认回到原设施。", timeout=3.5)


def _material_plan(orders, complete):
    orders = tuple(orders)
    requested, available = Counter(), {}
    reserves = complete
    unknown_quantity = 0 if complete else None
    for task in orders:
        if not task.requirements:
            reserves = False
            unknown_quantity = None
        for material in task.requirements:
            if material.required is None or material.required <= 0:
                reserves = False
                unknown_quantity = None
                continue
            if material.name is None:
                reserves = False
                if unknown_quantity is not None:
                    unknown_quantity += material.required
                continue
            name = material.name
            requested[name] += material.required
            if material.held is None or material.held < 0:
                complete = False
                continue
            available[name] = min(available.get(name, material.held), material.held)
    missing = {name: count - available[name] for name, count in requested.items()
               if name in available and count > available[name]}
    return BulletinMaterialPlan(orders, dict(requested), available, missing, complete and reserves, reserves,
                                unknown_quantity)


def _publish_material_plan(session, material):
    previous = getattr(session, "bulletin_material_plan", None)
    session.bulletin_material_plan = material
    if previous is None or previous.missing != material.missing:
        if material.missing:
            demand = "、".join(f"{name}{amount}" for name, amount in material.missing.items())
            session.log(f"特殊布告保留待补料，已核缺口{demand}。")


def _special_reservations(session, board):
    from farm_services import facility_should_yield

    orders = []
    complete = not any(card.kind == "unknown" and card.state != "waiting" for card in board.tasks)
    slots = [card.slot for kind in _ORDER for card in board.tasks if card.kind == kind]
    for slot in slots:
        if facility_should_yield(session):
            classified = {task.slot for task in orders}
            previous = getattr(session, "bulletin_material_plan", None)
            if previous:
                orders.extend(task for task in previous.orders
                              if task.slot not in classified and board.tasks[task.slot].kind == task.kind)
            complete = False
            break
        try:
            active = _select(session, board, board.tasks[slot])
        except RuntimeError:
            board = _board_state(session, detail=False)
            complete = False
            continue
        part = active.tasks[slot]
        if active.selected == slot and part.kind in _ORDER:
            orders.append(part)
        else:
            complete = False
        board = active
    material = _material_plan(orders, complete)
    _publish_material_plan(session, material)
    return board, material.requested if material.reservations_complete else None


def _task_materials(task):
    used, on_hand = Counter(), {}
    complete = bool(task.requirements)
    for entry in task.requirements:
        if entry.name is not None and entry.held is not None and entry.held >= 0:
            on_hand[entry.name] = min(on_hand.get(entry.name, entry.held), entry.held)
        if entry.name is None or entry.held is None or entry.required is None or entry.required < 1:
            complete = False
            continue
        used[entry.name] += entry.required
    return (dict(used) if complete else None), on_hand


def _station_stock_conflict(session, task):
    used, on_hand = _task_materials(task)
    return used is None or not protection_for(session, stock=on_hand).can_spend(used, purpose="board")


def _special_probe_needed(card):
    return card.kind in _ORDER and card.state in ("ready", "unknown")


def _run_specials(session, deadline, observed):
    from farm_services import facility_should_yield

    submitted = 0
    incomplete, material_blocked = set(), set()
    preferred = None
    while True:
        board = _board_state(session, detail=False)
        choices = sorted((card for card in board.tasks if _special_probe_needed(card)),
                         key=lambda card: (_PRIORITY[card.kind], card.slot != preferred, card.slot))
        pending = [card for card in choices if card.slot in incomplete]
        priority_limit = _PRIORITY[pending[0].kind] if pending else len(_ORDER)
        ready = [card for card in choices if _PRIORITY[card.kind] <= priority_limit
                 and card.slot not in incomplete and card.slot not in material_blocked]
        if not ready:
            return (board, "verification", tuple(card.slot for card in pending)) if pending else (board, None, ())
        if facility_should_yield(session):
            return board, "orchard", tuple(card.slot for card in ready)
        if monotonic() >= deadline or submitted >= _SPECIAL_MAX_SUBMITS:
            return board, "timeslice", tuple(card.slot for card in ready)
        candidate = ready[0]
        try:
            active = _select(session, board, candidate)
        except RuntimeError:
            _board_state(session, detail=False)
            incomplete.add(candidate.slot)
            continue
        task = active.tasks[candidate.slot]
        if task.kind != candidate.kind or active.selected != candidate.slot:
            # 同槽在选中前已更换时，按新一轮快照的类别重新排优先级。
            if task.kind == candidate.kind:
                incomplete.add(candidate.slot)
            continue
        reserve_blocked = _station_stock_conflict(session, task)
        if _short_on_material(task) or reserve_blocked:
            observed[task.slot] = task
            material_blocked.add(task.slot)
            if reserve_blocked:
                session.log(f"布告栏第{task.slot+1}格的可用库存或驿站及最低预留待核，暂缓提交。")
            continue
        observed.pop(task.slot, None)
        board, completed = _finish_task(session, active, task)
        if completed:
            submitted += 1
            preferred = task.slot
            replacement = board.tasks[task.slot]
            if _loaded_task(board, replacement) and replacement.kind in _ORDER:
                observed[task.slot] = replacement
            continue
        incomplete.add(task.slot)


def _defer_specials(session, reason, slots, observed):
    current = _board_state(session)
    if current.selected is not None and current.selected not in slots:
        selected = current.tasks[current.selected]
        if selected.kind in _ORDER and _loaded_task(current, selected):
            observed[selected.slot] = selected
    orders = (task for slot, task in observed.items() if current.tasks[slot].kind == task.kind)
    _publish_material_plan(session, _material_plan(orders, False))
    session.bulletin_continuation_reason = reason
    session.bulletin_pending_slots = slots
    delay = 3 if reason == "orchard" else _SPECIAL_REVISIT
    session.bulletin_next_check = monotonic() + delay
    positions = "、".join(str(slot + 1) for slot in slots)
    message = {"timeslice": "本次时间片已用完", "verification": "仍在核对交付条件或回执",
               "orchard": "等待处理到期果园"}[reason]
    session.log(f"特殊布告第{positions}格{message}，约{delay}秒后可续办。")
    return current


def _close_board(session, board):
    session.tap(board.close)
    return session.expect(lambda current: current.screen == "map" and _board_outline(session.last_frame) is None,
                          "关闭布告栏尚未确认回到地图。", timeout=3.5)


def run_bulletin(session, view):
    """先处理特殊任务，再按价值和库存风险评估普通任务。"""
    from farm_daily_chests import bind_chests
    from farm_services import facility_should_yield

    board_visible = _board_outline(session.last_frame) is not None
    chests = bind_chests(session, "bulletin", map_visible=view.screen == "map" and not board_visible)
    if not board_visible:
        point = bulletin_entrance(session.last_frame) if view.screen == "map" else None
        if point is None:
            raise RuntimeError("未确认地图上的布告栏入口。")
        session.tap(point)
        session.expect(lambda _: _board_outline(session.last_frame) is not None,
                       "打开后未确认布告栏。", timeout=3.5)
    board = _board_state(session, detail=False)
    session.bulletin_continuation_reason = None
    session.bulletin_pending_slots = ()
    previous = getattr(session, "bulletin_material_plan", None)
    observed = {task.slot: task for task in previous.orders if board.tasks[task.slot].kind == task.kind} if previous else {}
    deadline = monotonic() + _SPECIAL_SECONDS
    board, interrupted, slots = _run_specials(session, deadline, observed)
    if interrupted:
        board = _defer_specials(session, interrupted, slots, observed)
    else:
        board, _ = _special_reservations(session, board)
    count = len(board.tasks)
    cursor = getattr(session, "bulletin_refresh_cursor", 0) % count
    ordinary_deadline = monotonic() + _ORDINARY_SECONDS
    refresh_due = _SPECIAL_REVISIT if interrupted else None

    def visit_priority(slot):
        task = board.tasks[slot]
        if task.state == "unavailable":
            return 0
        if task.state == "unknown":
            return 1
        return 2

    ordered = sorted(((cursor + offset) % count for offset in range(count)), key=visit_priority)
    for slot in ordered:
        if interrupted == "orchard" or facility_should_yield(session):
            session.bulletin_refresh_cursor = slot
            refresh_due = 3
            break
        card = board.tasks[slot]
        if interrupted and card.state == "ready":
            continue
        if card.kind in ("ordinary", "unknown") and card.state in ("ready", "unavailable", "unknown"):
            if monotonic() >= ordinary_deadline:
                refresh_due = _SPECIAL_REVISIT
                session.bulletin_refresh_cursor = slot
                session.log(f"普通布告本轮到时，约20秒后从第{slot+1}格续查。")
                break
            try:
                board = _select(session, board, card, detail=True)
            except RuntimeError:
                board = _board_state(session, detail=False)
                refresh_due = min(refresh_due or _SUPPLY_REVISIT, _SUPPLY_REVISIT)
            else:
                current = board.tasks[slot]
                if current.kind == "unknown" or current.state == "unknown":
                    # 气泡可能盖住卡面顶角，等点选后的独立画面再决定。
                    session.wait(.22)
                    session.inspect()
                    board = _board_state(session)
                    current = board.tasks[slot]
                material_short = current.state == "unavailable" or _short_on_material(current)
                if current.kind == "ordinary" and current.state != "waiting" and (not interrupted or material_short):
                    demand, stock = _task_materials(current)
                    decision = decide_ordinary(session, current, demand, stock)
                    observe_board(session, current, phase="valuation", evidence=decision.evidence())
                    session.log(f"普通布告第{slot+1}格判定 {decision.action}/{decision.reason}，"
                                f"净币{decision.net_coins}，经验/材料价值{decision.xp_per_coin}。")
                    if decision.action == "deliver":
                        board, confirmed = _finish_task(session, board, current, decision=decision)
                        delay = _SPECIAL_REVISIT if confirmed else _SUPPLY_REVISIT
                        refresh_due = min(refresh_due or delay, delay)
                    elif decision.action == "refresh":
                        board = _refresh_task(session, board, current)
                        if board.tasks[slot].state != "waiting":
                            delay = _SPECIAL_REVISIT if board.tasks[slot].requirements else _SUPPLY_REVISIT
                            refresh_due = min(refresh_due or delay, delay)
                    else:
                        delay = value_policy().unknown_recheck_seconds
                        refresh_due = min(refresh_due or delay, delay)
                if not interrupted and _special_probe_needed(board.tasks[slot]):
                    board, interrupted, locations = _run_specials(session, max(deadline, monotonic() + 3), observed)
                    if interrupted:
                        board = _defer_specials(session, interrupted, locations, observed)
                        refresh_due = min(refresh_due or _SPECIAL_REVISIT, _SPECIAL_REVISIT)
                    else:
                        board, _ = _special_reservations(session, board)
        session.bulletin_refresh_cursor = (slot + 1) % count
    waiting = [item for item in _board_state(session).tasks if item.state == "waiting"]
    waits = [max(5, item.refresh_seconds) if item.refresh_seconds is not None else 600 for item in waiting]
    materials = session.bulletin_material_plan
    if materials.orders and (materials.missing or not materials.complete):
        waits.append(_SUPPLY_REVISIT)
    if refresh_due is not None:
        waits.append(refresh_due)
    session.bulletin_next_check = monotonic() + min(waits) if waits else None
    if board.chest is not None and not facility_should_yield(session) and chests.should_check():
        view = claim_goal_chests(session, view, inspect_host=_board_outline, chest_points=(board.chest,),
                                 daily=chests)
        board = inspect_bulletin(session.last_frame, detail=False)
    return _close_board(session, board)
