"""核对工坊只读配方详情中的原料图标和拥有/所需数量。"""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np

from farm_inventory import _compare_shape, _glyphs, _tight
from farm_native_raster import find_sprite


@lru_cache(maxsize=1)
def _item_ids():
    data = Path(__file__).with_name("assets") / "sale_quote_candidates.json"
    return {row["name"]: row["item_id"] for row in json.loads(data.read_text(encoding="utf-8"))["items"]}


@lru_cache(maxsize=1)
def _digits():
    styles = [_glyphs(style) for style in ("flat", "recipe", "recipe_observed", "stock", "ingots")]
    return tuple(tuple(glyph for style in styles for glyph in style[number]) for number in range(10))


def visible_recipe_detail(frame, point):
    """只检查配方上方竖直对齐的浅色说明框。"""
    center, _ = point
    blue, green, red = np.moveaxis(frame[271:374, center-36:center+36].astype(np.int16), 2, 0)
    cream = (red >= 225) & (green >= 202) & (blue >= 167) & (red - blue >= 24)
    return np.mean(cream) >= .52


def _magnifiers(frame, point, count):
    center, _ = point
    left, right = center - 220, center + 220
    hsv = cv2.cvtColor(frame[292:324, left:right], cv2.COLOR_BGR2HSV)
    cyan = cv2.inRange(hsv, (83, 55, 65), (108, 240, 255))
    _, _, stats, centroids = cv2.connectedComponentsWithStats(cyan)
    points = sorted((round(x + left), round(y + 292))
                    for (_, _, width, height, area), (x, y) in zip(stats[1:], centroids[1:])
                    if 95 <= area <= 460 and 10 <= width <= 23 and 10 <= height <= 23 and 302 <= y + 292 <= 309)
    if (len(points) != count or abs(sum(x for x, _ in points) / count - center - 6) > 4
            or any(not 105 <= second[0] - first[0] <= 111 for first, second in zip(points, points[1:]))):
        return ()
    return points


def _slash(glyph):
    height, width = glyph.shape
    if not 13 <= height <= 17 or not 6 <= width <= 12:
        return False
    top = np.argwhere(glyph[:4] > .45)
    bottom = np.argwhere(glyph[-4:] > .45)
    return bool(len(top) and len(bottom) and np.median(top[:, 1]) - np.median(bottom[:, 1]) >= 3)


def _number(glyph):
    height, width = glyph.shape
    if not 8 <= height <= 13 or not 3 <= width <= 12:
        return None
    scores = sorted((min(_compare_shape(glyph, sample) for sample in digits), number)
                    for number, digits in enumerate(_digits()) if digits)
    return scores[0][1] if scores[0][0] <= .115 and scores[1][0] - scores[0][0] >= .018 else None


def _reading(ink, threshold, required):
    columns = np.flatnonzero((ink > threshold).any(axis=0))
    if not len(columns):
        return None
    spans = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
    # 宽度1的最左侧笔画可能是左侧原料图标边缘。数字行仍须从放大镜左侧起读完整。
    if spans[0].size == 1 and spans[0][0] == 0:
        spans = spans[1:]
    if not spans or not 1 <= spans[0][0] <= 7:
        return None
    complete = []
    for span in spans:
        if complete and span[0] - complete[-1][0][-1] > 7:
            break
        complete.append((span, _tight(ink[:, span[0]:span[-1]+1], threshold)))
    glyphs = [glyph for _, glyph in complete]
    dividers = [index for index, glyph in enumerate(glyphs) if _slash(glyph)]
    if len(dividers) != 1 or not 1 <= dividers[0] <= 4:
        return None
    cut = dividers[0]
    digits = [_number(glyph) for glyph in glyphs[:cut] + glyphs[cut+1:]]
    if any(digit is None for digit in digits) or len(digits[cut:]) != len(str(required)):
        return None
    if ''.join(map(str, digits[cut:])) != str(required) or (cut > 1 and digits[0] == 0):
        return None
    return int(''.join(map(str, digits[:cut])))


def _held(frame, x, y, required):
    raw = frame[y+12:y+32, x-7:x+72].astype(np.float32)
    _, green, red = np.moveaxis(raw, 2, 0)
    ink = np.clip((231 - green) / 98, 0, 1) * (red - green > 23)
    votes = Counter(number for threshold in (.43, .47, .50)
                    if (number := _reading(ink, threshold, required)) is not None)
    if len(votes) == 1:
        number, repeats = votes.popitem()
        if repeats >= 2:
            return number
    return None


def read_ingredients(frame, point, requirements):
    """同一卡片范围、独立图标和配方所需量同时吻合才读已有原料。"""
    if not requirements or not visible_recipe_detail(frame, point):
        return {}
    positions = _magnifiers(frame, point, len(requirements))
    if not positions:
        return {}
    ids = _item_ids()
    result = {}
    used = set()
    for x, y in positions:
        candidates = []
        for ingredient in requirements:
            if ingredient not in ids:
                continue
            hit = find_sprite(frame, f"inventory_item_{ids[ingredient]}", (x-56, y-13, x+1, y+40),
                              (.36,.39,.42,.45,.48,.51,.54,.57,.60,.63,.66), .70, opacity=170)
            if hit and abs(hit[1][0] - x + 30) <= 6 and abs(hit[1][1] - y - 15) <= 6:
                candidates.append((hit[0], ingredient))
        candidates.sort(reverse=True)
        if not candidates or candidates[0][0] < .75 or (len(candidates) > 1 and candidates[0][0] - candidates[1][0] < .08):
            return {}
        ingredient = candidates[0][1]
        if ingredient in used:
            return {}
        used.add(ingredient)
        if (known := _held(frame, x, y, requirements[ingredient])) is not None:
            result[ingredient] = known
    return result
