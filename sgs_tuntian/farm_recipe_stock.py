"""读取工坊底部配方卡片上的现有库存，按配方顺序返回。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from farm_inventory import _compare_shape, _glyphs, _tight


@lru_cache(maxsize=1)
def _coin_icon():
    path = Path(__file__).with_name("assets") / "vision" / "inventory_recipe_coin.png"
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("工坊配方库存的图标模板无法读取。")
    return image


@lru_cache(maxsize=1)
def _recipe_glyphs():
    styles = [_glyphs(style) for style in ("recipe", "recipe_observed", "flat")]
    return {digit: [glyph for style in styles for glyph in style[digit]] for digit in range(10)}


def _read_card(frame, point):
    x, y = map(round, point)
    if not (120 <= x <= 840 and 425 <= y <= 445):
        return None
    icon = _coin_icon()
    height, width = icon.shape[:2]
    left, top = x - 37, y + 32
    region = frame[top:y + 58, left:x + 10]
    response = cv2.matchTemplate(region, icon, cv2.TM_CCOEFF_NORMED)
    _, score, _, (dx, dy) = cv2.minMaxLoc(response)
    matched = region[dy:dy + height, dx:dx + width]
    if score < 0.92 or cv2.absdiff(icon, matched).mean() > 15:
        return None
    top += dy
    # 数字随位数左移。用同一行的库存图标定位开头，避免漏掉前导数字。
    raw = frame[top - 1:top + 17, left + dx + width:x + 39, 1].astype(np.float32)
    ink = np.clip((219 - raw) / 102, 0, 1)
    columns = np.flatnonzero((ink > 0.43).any(axis=0))
    if not len(columns) or columns[0] == 0 or columns[-1] == ink.shape[1] - 1:
        return None
    groups = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
    if len(groups) > 4:
        return None

    digits = []
    bank = _recipe_glyphs()
    for group in groups:
        glyph = _tight(ink[:, group[0]:group[-1] + 1])
        if not (8 <= glyph.shape[0] <= 14 and 3 <= glyph.shape[1] <= 12):
            return None
        ranked = sorted(
            (min(_compare_shape(glyph, candidate) for candidate in candidates), digit)
            for digit, candidates in bank.items() if candidates
        )
        if ranked[0][0] > 0.10 or ranked[1][0] - ranked[0][0] < 0.020:
            return None
        digits.append(str(ranked[0][1]))
    if len(digits) > 1 and digits[0] == "0":
        return None
    return int("".join(digits))


def read_recipe_stocks(frame, recipes):
    """返回与 recipes 等长的整数或 None；无法确认的卡片不推测库存。"""
    if frame is None or frame.shape != (540, 960, 3):
        return tuple(None for _ in recipes)
    return tuple(_read_card(frame, point) for point in recipes)
