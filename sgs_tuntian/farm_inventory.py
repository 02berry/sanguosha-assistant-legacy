"""识别屯田仓库的小麦库存和出售数量。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


_ASSETS = Path(__file__).resolve().parent / "assets" / "vision"
_CELL = 20


def _tight(mask, cutoff=0.43):
    rows, cols = np.where(mask > cutoff)
    if not cols.size:
        return mask[:0, :0]
    return mask[rows.min():rows.max() + 1, cols.min():cols.max() + 1]


@lru_cache(maxsize=8)
def _glyphs(style):
    data = (_ASSETS / f"inventory_{style}.png").read_bytes()
    sheet = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if sheet is None or sheet.shape[1] != 10 * _CELL or sheet.shape[0] % _CELL:
        raise ValueError(f"屯田数字模板损坏：{style}")
    glyphs = {}
    for digit in range(10):
        glyphs[digit] = []
        for row in range(0, sheet.shape[0], _CELL):
            patch = sheet[row:row + _CELL, digit * _CELL:(digit + 1) * _CELL]
            patch = _tight(patch.astype(np.float32) / 255)
            if patch.size:
                glyphs[digit].append(patch)
    source = {"sale_count": "flat", "sale_price": "flat", "capacity_flat": "flat",
              "orchard_seed_stock": "seed"}.get(style)
    if source is not None:
        for digit, variants in _glyphs(source).items():
            glyphs[digit].extend(variants)
    return glyphs


def _stock_mask(image):
    _, green, red = cv2.split(image)
    green = green.astype(np.float32)
    return np.clip((197 - green) / 82, 0, 1) * (red - green < 33)


def _match_stock(mask):
    # 物品角标右对齐。允许不同数字字宽，以及边相接后分列的两种取法。
    candidates = []
    for digit, variants in _glyphs("stock").items():
        for glyph in variants:
            scores = cv2.matchTemplate(mask, glyph, cv2.TM_SQDIFF_NORMED)
            for y, x in zip(*np.where(scores <= 0.29)):
                candidates.append((int(x), int(x + glyph.shape[1]), int(y), digit, float(scores[y, x])))
    if not candidates:
        return None

    def extend(right, previous_y, digits, errors):
        if len(digits) > 4:
            return
        # 第一行偶有物品图片擦过数字顶端。仅用数字下半部分寻找漏读的前缀。
        if digits and np.count_nonzero(mask[5:14, max(0, right - 15):max(0, right - 2)] > 0.44) < 6:
            if digits[-1] != '0' or len(digits) == 1:
                number = ''.join(reversed(digits))
                options[number] = min(options.get(number, 1.0), errors / len(digits))
        for left, end, y, digit, score in candidates:
            if -1 <= right - end <= 2 and abs(y - previous_y) <= 1:
                extend(left, y, digits + (str(digit),), errors + score)

    options = {}
    for right in (44, 45, 46):
        extend(right, 1, (), 0.0)
    ranked = sorted((dist, number) for number, dist in options.items())
    if not ranked or ranked[0][0] > 0.22:
        return None
    best, number = ranked[0]
    for other, alternative in ranked[1:]:
        if other - best >= 0.032:
            break
        # 三位库存若只有一位有歧义，整串平均距离会把这一位的置信差稀释三倍。
        # 长度变化或整串匹配较差仍采用原有的保守间距。
        if len(alternative) != len(number) or best > 0.10:
            return None
        changed = sum(a != b for a, b in zip(number, alternative))
        if (other - best) * len(number) < 0.04 * changed:
            return None
    return int(number)


def _read_stock_rows(frame, right, y):
    patch = frame[y - 1:y + 15, right - 44:right + 3]
    return _match_stock(_stock_mask(patch))


def read_stock(frame):
    """读取仓库左上角已核对为小麦的格子数量。"""
    return _read_stock_rows(frame, 303, 190)


def _compare_shape(left, right):
    ratio_left = left.shape[1] / left.shape[0]
    ratio_right = right.shape[1] / right.shape[0]
    ratio_penalty = abs(ratio_left - ratio_right) * 0.50
    left = cv2.resize(left, (12, 16), interpolation=cv2.INTER_LINEAR)
    right = cv2.resize(right, (12, 16), interpolation=cv2.INTER_LINEAR)
    # 分数包含宽高比，区分形状相近但笔画宽度不同的数字。
    shape_distance = np.square(left - right).mean()
    return float(shape_distance) + ratio_penalty


def _read_flat(mask, *, max_length, style="flat"):
    columns = np.flatnonzero((mask > 0.42).any(axis=0))
    if not len(columns) or columns[0] == 0 or columns[-1] == mask.shape[1] - 1:
        return None
    glyph_columns = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
    if len(glyph_columns) > max_length:
        return None
    digits = []
    for cols in glyph_columns:
        glyph = _tight(mask[:, cols[0]:cols[-1] + 1], cutoff=0.42)
        if glyph.shape[0] < 8 or glyph.shape[1] > 14:
            return None
        ranked = sorted((min(_compare_shape(glyph, variant) for variant in variants), digit)
                        for digit, variants in _glyphs(style).items() if variants)
        if not ranked or ranked[0][0] > 0.13 or ranked[1][0] - ranked[0][0] < 0.025:
            return None
        digits.append(str(ranked[0][1]))
    if len(digits) > 1 and digits[0] == "0":
        return None
    return int(''.join(digits))


@lru_cache(maxsize=3)
def _quote_anchor(name):
    return cv2.imdecode(np.frombuffer((_ASSETS / f"inventory_wheat_offer{name}.png").read_bytes(),
                                     dtype=np.uint8), cv2.IMREAD_COLOR)


def _anchor_right(frame, rect, name):
    left, top, right, bottom = rect
    candidates = ("_coin", "_coin_170") if name == "_coin" else (name,)
    matches = []
    for template in candidates:
        image = _quote_anchor(template)
        result = cv2.matchTemplate(frame[top:bottom, left:right], image, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, _) = cv2.minMaxLoc(result)
        matches.append((score, left + x + image.shape[1]))
    score, edge = max(matches)
    return edge if score >= .90 else None


@dataclass(frozen=True)
class _QuoteDigits:
    choices: tuple[frozenset[int], ...] | None
    hint: str

    @property
    def exact(self):
        if not self.choices or any(len(options) != 1 for options in self.choices):
            return None
        label = "".join(str(next(iter(options))) for options in self.choices)
        return None if len(label) > 1 and label[0] == "0" else int(label)

    def allows(self, expected):
        if self.choices is None:
            return True
        text = str(expected)
        return len(text) == len(self.choices) and all(
            int(digit) in options for digit, options in zip(text, self.choices)
        )


@dataclass(frozen=True)
class SaleOfferCheck:
    amount: int | None
    evidence: str


def _quote_digits(mask, style):
    columns = np.flatnonzero((mask > .42).any(axis=0))
    if len(columns) == 0:
        return _QuoteDigits(None, "没有分离出笔画")
    if columns[0] == 0 or columns[-1] == mask.shape[1] - 1:
        return _QuoteDigits(None, "数字区域边缘有遮挡")
    spans = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
    if len(spans) > 4:
        return _QuoteDigits(None, "数字列未完整分隔")
    variants = _glyphs(style)
    choices = []
    for span in spans:
        glyph = _tight(mask[:, span[0]:span[-1] + 1], .42)
        if not (8 <= glyph.shape[0] <= 17 and 3 <= glyph.shape[1] <= 14):
            return _QuoteDigits(None, "数字列未完整分隔")
        ranked = sorted(
            (min(_compare_shape(glyph, template) for template in samples), digit)
            for digit, samples in variants.items() if samples
        )
        best, digit = ranked[0]
        if best <= .13 and ranked[1][0] - best >= .025:
            choices.append(frozenset({digit}))
        elif best <= .15:
            choices.append(frozenset(value for gap, value in ranked if gap <= best + .041))
        else:
            choices.append(frozenset(range(10)))
    return _QuoteDigits(tuple(choices), "有数字未确定")


def _offer_rows(frame):
    blank = _QuoteDigits(None, "图标未确认")
    grain = _anchor_right(frame, (221, 325, 279, 364), "")
    coin = _anchor_right(frame, (247, 383, 293, 419), "_coin")
    quantity, proceeds = blank, blank
    if grain is not None:
        pixels = frame[333:352, grain + 1:320, 1].astype(np.float32)
        quantity = _quote_digits(np.clip((219 - pixels) / 102, 0, 1), "sale_count")
    if coin is not None:
        pixels = frame[388:408, coin + 1:344, 0].astype(np.float32)
        proceeds = _quote_digits(np.clip((pixels - 90) / 108, 0, 1), "sale_price")
    return quantity, proceeds


def check_sale_offer(frame, stock):
    """根据数量、金额与每份小麦的单价核对报价，允许两行互相消除字形歧义。"""
    if frame is None or frame.shape[:2] != (540, 960):
        return SaleOfferCheck(None, "未取得标准报价截图")
    quantity, proceeds = _offer_rows(frame)
    exact_quantity, exact_payment = quantity.exact, proceeds.exact
    if stock is None:
        amount = exact_quantity if exact_quantity and exact_quantity * 2 == exact_payment else None
    else:
        allowed = {count for count in (stock // 2, (stock + 1) // 2) if count > 0}
        consistent = [count for count in allowed
                      if (exact_quantity == count or exact_payment == count * 2)
                      and quantity.allows(count) and proceeds.allows(count * 2)]
        amount = consistent[0] if len(consistent) == 1 else None
    if amount is None and stock is not None and quantity.choices and proceeds.choices:
        # 字形相近时，两行各自可能不唯一。例如 11? 与 2?6 只有 118 / 236 同时成立。
        # 在整串数字范围中先解出唯一值，再核对库存半量，避免仅凭库存直接猜数。
        clear = all(any(len(digits) == 1 for digits in row.choices) for row in (quantity, proceeds))
        if clear:
            lower = 1 if len(quantity.choices) == 1 else 10 ** (len(quantity.choices) - 1)
            upper = 10 ** len(quantity.choices)
            matches = [n for n in range(lower, upper) if quantity.allows(n) and proceeds.allows(2*n)]
            if len(matches) == 1 and matches[0] in allowed:
                amount = matches[0]
    q = f"数量{exact_quantity}" if exact_quantity is not None else f"数量{quantity.hint}"
    p = f"收益{exact_payment}" if exact_payment is not None else f"收益{proceeds.hint}"
    return SaleOfferCheck(amount, f"{q}、{p}")


def read_sale_amount(frame, stock=None):
    return check_sale_offer(frame, stock).amount
