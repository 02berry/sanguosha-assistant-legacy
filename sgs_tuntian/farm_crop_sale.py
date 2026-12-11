"""满仓时核对普通作物图标、报价与扣数。"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from farm_inventory import _quote_digits, _read_flat, _read_stock_rows


_ASSETS = Path(__file__).resolve().parent / "assets" / "vision"
_CROPS = {"wheat": "小麦", "rice": "水稻", "soy": "大豆", "cane": "甘蔗", "corn": "玉米", "pumpkin": "南瓜"}
_COL_X = (266, 365, 465, 565, 665, 764)
_STOCK_X = (303, 403, 502, 602, 701, 801)
_SALE_TARGET = 20


class WarehouseSaleDeferred(RuntimeError):
    """没有发送成交触点，本次保留库存。"""


class WarehouseSaleUnconfirmed(RuntimeError):
    """已经发送成交触点，仓库扣数未核实。"""


@dataclass(frozen=True)
class Stock:
    key: str
    point: tuple[int, int]
    count: int | None


@dataclass(frozen=True)
class _QuoteKey:
    key: str
    unit_coins: int
    # 坐标以匹配的品名模板中心为原点，菜单左右对齐变化不影响这些位置。
    quantity: tuple[int, int, int, int]
    proceeds: tuple[int, int, int, int]
    button: tuple[int, int]


# 单价均来自现场同一品种的出售预览，用数量和屯田币金额交叉验证。
_QUOTES = {
    name: _QuoteKey(name, price, (-49, 82, 41, 102), (-32, 138, 72, 160), (1, 149))
    for name, price in {"rice": 6, "soy": 8, "cane": 14, "corn": 18, "pumpkin": 30}.items()
}


@lru_cache(maxsize=22)
def _template(name):
    path = _ASSETS / f"{name}.png"
    if not path.is_file():
        return None
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def _find(frame, template, rect):
    if template is None:
        return None, 0.0
    x, y, right, bottom = rect
    area = frame[max(y, 0):min(bottom, 540), max(x, 0):min(right, 960)]
    h, w = template.shape[:2]
    if h > area.shape[0] or w > area.shape[1]:
        return None, 0.0
    response = cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (dx, dy) = cv2.minMaxLoc(response)
    return (max(x, 0) + dx + w // 2, max(y, 0) + dy + h // 2), float(score)


def _quote_control(frame, template, rect, threshold):
    point, score = _find(frame, template, rect)
    if point is None or score >= threshold:
        return point
    if score < .80:
        return None
    # 报价文字整体居中，位数变化后字号不变，但按钮元素可落在半像素位置。
    # 只围绕原峰细配准，复用原判定阈值和整数读数坐标。
    height, width = template.shape[:2]
    x = point[0] - width // 2
    y = point[1] - height // 2
    left, top, right, bottom = rect
    left, top = max(0, left, x - 2), max(0, top, y - 2)
    right, bottom = min(frame.shape[1], right, x + width + 2), min(frame.shape[0], bottom, y + height + 2)
    area = cv2.resize(frame[top:bottom, left:right], None, fx=4, fy=4, interpolation=cv2.INTER_LINEAR)
    target = cv2.resize(template, None, fx=4, fy=4, interpolation=cv2.INTER_LINEAR)
    response = cv2.matchTemplate(area, target, cv2.TM_CCOEFF_NORMED)
    _, refined, _, (dx, dy) = cv2.minMaxLoc(response)
    if refined >= threshold and abs(left + dx / 4 - x) <= 1 and abs(top + dy / 4 - y) <= 1:
        return point
    return None


def stocks(frame):
    """在第一排逐格以图标识别物品，排序变化时重新定位。"""
    if frame is None or frame.shape[:2] != (540, 960):
        return {}
    _, title = _find(frame, _template("warehouse_title"), (440, 42, 593, 111))
    _, all_tab = _find(frame, _template("inventory_all_tab"), (69, 133, 200, 175))
    if title < 0.93 or all_tab < 0.95:
        return {}
    result = {}
    duplicates = set()
    for x, edge in zip(_COL_X, _STOCK_X):
        scores = []
        bounds = (x - 38, 126, x + 40, 192)
        for key in _CROPS:
            _, confidence = _find(frame, _template(f"inventory_icon_{key}"), bounds)
            scores.append((confidence, key))
        scores.sort(reverse=True)
        (confidence, key), (other, _) = scores[:2]
        if confidence < 0.92 or confidence - other < 0.10:
            continue
        if key in result:
            duplicates.add(key)
        result[key] = Stock(key, (x, 162), _read_stock_rows(frame, edge, 190))
    return {key: item for key, item in result.items() if key not in duplicates}


def wheat_exhausted(frame):
    current = stocks(frame)
    if "wheat" in current:
        return current["wheat"].count == 0
    # 第一格若确认为另一普通作物，且同排其他普通作物顺序吻合，则小麦已从首行退出。
    first_row = sorted(current.values(), key=lambda item: item.point[0])
    order = list(_CROPS)
    return (len(first_row) >= 3 and first_row[0].point[0] == _COL_X[0] and
            [order.index(item.key) for item in first_row] == sorted(order.index(item.key) for item in first_row))


def capacity_numbers(frame):
    """根据容量文字读取已用和总格数。"""
    point, score = _find(frame, _template("inventory_capacity_slash"), (460, 468, 533, 491))
    if point is None or score < 0.92:
        return None
    x0 = 455
    raw = frame[473:487, x0:555, 1].astype(np.float32)
    def read(floor, style):
        glyph = np.clip((raw - floor) / 90, 0, 1)
        columns = np.flatnonzero((glyph > .42).any(axis=0))
        labels = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
        slash = next((part for part in labels if len(part) > 0 and part[0] <= point[0] - x0 <= part[-1]), None)
        if slash is None:
            return None
        used = _read_flat(glyph[:, :slash[0]], max_length=4, style=style)
        total = _read_flat(glyph[:, slash[-1] + 1:], max_length=4, style=style)
        return (used, total) if used is not None and total is not None and 0 <= used <= total else None

    exact = read(126, "flat")
    if exact is not None:
        return exact
    # “8”的中线较浅，用仓容专用字形和两个以上分割档核实，拒绝不一致的读数。
    readings = [value for floor in (123, 126, 132) if (value := read(floor, "capacity_flat")) is not None]
    return readings[0] if len(readings) >= 2 and len(set(readings)) == 1 else None


def remaining_capacity(frame):
    """根据容量文字读取确切可用格数。"""
    values = capacity_numbers(frame)
    return values[1] - values[0] if values is not None else None


def verified_wheat_quote(frame, stock, *, expected_amounts=None):
    """从小麦与货币图标各自读取数字，交叉核对任意已调整的报价。"""
    from farm_inventory import _offer_rows

    quantity, proceeds = _offer_rows(frame)
    if not quantity.choices or not proceeds.choices:
        return None
    if not any(len(digits) == 1 for digits in proceeds.choices):
        return None
    quantity_has_exact_digit = any(len(digits) == 1 for digits in quantity.choices)
    proceeds_are_exact = all(len(digits) == 1 for digits in proceeds.choices)
    # 默认半量可用完整的货币读数消除数量字形歧义。手调报价仍要求两列各有确定数字。
    if not quantity_has_exact_digit and (expected_amounts is None or not proceeds_are_exact):
        return None
    length = len(quantity.choices)
    low = 1 if length == 1 else 10 ** (length - 1)
    high = min(stock, 10 ** length - 1)
    possible = range(low, high + 1) if expected_amounts is None else expected_amounts
    candidates = [count for count in possible
                  if low <= count <= high and quantity.allows(count) and proceeds.allows(2 * count)]
    return candidates[0] if len(candidates) == 1 else None


def _quote_number_rows(frame, anchor, bounds, *, money):
    x0, y0, x1, y1 = bounds
    x, y = anchor
    patch = frame[y + y0:y + y1, x + x0:x + x1]
    if not patch.size:
        return ()
    if money:
        mask = np.clip((patch[:, :, 0].astype(np.float32) - 90) / 108, 0, 1)
    else:
        mask = np.clip((219 - patch[:, :, 1].astype(np.float32)) / 102, 0, 1)
    # 两类出售框使用同样的数量/金额字型。移动到另一仓位后，字形可能落在半像素位置。
    styles = ("crop_sale", "sale_price" if money else "sale_count")
    return tuple(_quote_digits(mask, style) for style in styles)


def _quote_number_strength(rows, expected):
    exact = {row.exact for row in rows if row.exact is not None}
    if exact:
        return 2 if exact == {expected} else 0
    return int(any(row.choices and row.allows(expected)
                   and all(len(digits) <= 3 for digits in row.choices)
                   and any(len(digits) == 1 for digits in row.choices) for row in rows))


def _quote(frame, key, original, *, expected_amount=None):
    spec = _QUOTES.get(key)
    if spec is None:
        return None
    anchor = _quote_control(frame, _template(f"inventory_quote_{key}"), (194, 234, 849, 272), .96)
    if anchor is None:
        return None
    button = (anchor[0] + spec.button[0], anchor[1] + spec.button[1])
    caption_point = _quote_control(frame, _template(f"inventory_quote_caption_{key}"),
                                   (button[0] - 72, button[1] - 21, button[0] + 35, button[1] + 17), .90)
    if caption_point is None:
        return None
    symbol = _template(f"inventory_quote_coin_{key}")
    coin_point = _quote_control(frame, symbol, (caption_point[0] + 13, button[1] - 16,
                                               button[0] + 47, button[1] + 16), .91)
    if coin_point is None:
        return None
    mini = _template(f"inventory_quote_qicon_{key}")
    nearby = _quote_control(frame, mini, (anchor[0] - 62, anchor[1] + spec.quantity[1] - 7,
                                         anchor[0] + 41, anchor[1] + spec.quantity[3] + 8), .92)
    if nearby is None:
        return None
    _, top, right, bottom = spec.quantity
    amount_left = nearby[0] - anchor[0] + mini.shape[1] // 2
    quantity = _quote_number_rows(frame, anchor, (amount_left, top, right, bottom), money=False)
    _, top, right, bottom = spec.proceeds
    left = coin_point[0] - anchor[0] + symbol.shape[1] // 2
    proceeds = _quote_number_rows(frame, anchor, (left, top, right, bottom), money=True)
    allowed = ({original // 2, (original + 1) // 2} if expected_amount is None else {expected_amount})
    verified = []
    for amount in allowed:
        if not 0 < amount <= original:
            continue
        coins = amount * spec.unit_coins
        amount_strength = _quote_number_strength(quantity, amount)
        coin_strength = _quote_number_strength(proceeds, coins)
        if min(amount_strength, coin_strength) >= 1 and max(amount_strength, coin_strength) == 2:
            verified.append((amount, coins, button))
    return verified[0] if len(verified) == 1 else None


def sale_success_visible(frame):
    return _quote_control(frame, _template("inventory_sale_success"), (300, 117, 663, 164), .92) is not None


def _sale_candidates(visible, minimum, *, preflight):
    choices = []
    for item in visible.values():
        count = item.count
        if count is None or count <= _SALE_TARGET and not preflight:
            continue
        surplus = count - minimum[item.key]
        if 0 < (count + 1) // 2 <= surplus:
            choices.append((item, surplus))
    return sorted(choices, key=lambda row: (row[1], row[0].count), reverse=True)


def _read_default_offer(session, view, item):
    from farm_warehouse import _default_wheat_offer

    if item.key == "wheat":
        if view.wheat_count != item.count or "wheat_row" not in view.controls:
            raise WarehouseSaleDeferred("小麦库存或图标待复核。")
        current, amount = _default_wheat_offer(session, view, item.count)
        return amount, amount * 2, current.controls["sale_confirm"]
    quote = None

    def ready(current):
        nonlocal quote
        candidate = _quote(session.last_frame, item.key, item.count) if current.screen == "warehouse" else None
        if candidate is not None and stocks(session.last_frame).get(item.key) != item:
            candidate = None
        stable = candidate is not None and quote == candidate
        quote = candidate
        return stable

    session.tap(item.point)
    try:
        session.expect(ready, f"{_CROPS[item.key]}的默认半量或报价待核。", timeout=3.0)
    except RuntimeError as error:
        if type(error) is not RuntimeError:
            raise
        raise WarehouseSaleDeferred(str(error)) from error
    return quote


def _confirm_default_sale(session, item, quote):
    from farm_telemetry import checkpoint, record_action
    from farm_v2_supply import remember_stock

    amount, coins, button = quote
    name = _CROPS[item.key]
    remaining = item.count - amount
    source = session.last_frame.copy()
    before_capacity = remaining_capacity(source)
    marker = checkpoint(session)
    session.tap(button)

    def confirmed(current):
        if item.key == "wheat" and current.screen in ("sale", "warehouse"):
            if current.wheat_count is not None:
                return current.wheat_count == remaining
            if before_capacity is not None and remaining_capacity(session.last_frame) == before_capacity + amount:
                return True
        if current.screen != "warehouse":
            return False
        after = stocks(session.last_frame).get(item.key)
        return after is not None and after.count == remaining

    try:
        final = session.expect(confirmed, f"未确认{name}库存准确扣减{amount}，已停止，避免重复出售。")
    except RuntimeError as error:
        if type(error) is not RuntimeError:
            raise
        getattr(session, "supply_stock", {}).pop(name, None)
        record_action(session, "sale", item=name, before=source, after=session.last_frame,
                      stock_before=item.count, since=marker, confidence="pending", reason="stock_not_confirmed")
        raise WarehouseSaleUnconfirmed(str(error)) from error
    remember_stock(session, {name: remaining})
    record_action(session, "sale", item=name, quantity=amount, unit="份", since=marker,
                  before=source, after=session.last_frame, stock_before=item.count, stock_after=remaining,
                  extra={"quoted_coins": coins})
    session.log(f"已核对半量出售{name}{amount}份，获得{coins}屯田币，剩余{remaining}份。")
    return final, remaining


def sell_ordinary_crop(session, view, *, protected=None, unread_reserve=None, preflight=False):
    """按可售余量选出作物，逐笔核实默认半量报价和成交，直到库存进入目标范围。"""
    from farm_v2_supply import protection_for, remember_stock
    from farm_warehouse import _close, _open

    protected = protected or {}
    special = getattr(session, "bulletin_material_plan", None)
    visible = stocks(session.last_frame)
    observed = {_CROPS[item.key]: item.count for item in visible.values() if item.count is not None}
    remember_stock(session, observed)
    protection = protection_for(session, stock=observed)
    special_extra = 0 if special is None or special.reservations_complete else getattr(
        special, "reservation_unknown_quantity", None,
    )
    if special_extra is None or (unread_reserve is None and not protection.station_known):
        raise WarehouseSaleDeferred("仓满，部分驿站或特殊任务需求未读清，暂停出售。")
    rolling = getattr(getattr(session, "v2_supply_plan", None), "safety", {})
    minimum = {key: max(rolling.get(name, 0), protection.protected.get(name, 0), protected.get(name, 0),
                        protection.targets.get(name, 0) if preflight else 0) + (unread_reserve or 0) + special_extra
               for key, name in _CROPS.items()}
    options = _sale_candidates(visible, minimum, preflight=preflight)
    if not options:
        raise WarehouseSaleDeferred("当前现货中没有能安全按半量出售的普通作物。")
    session.log("腾仓作物库存可售余量 " + "、".join(f"{_CROPS[item.key]}{surplus}/{item.count}份"
                                                  for item, surplus in options) + "。")
    for item, _ in options:
        name = _CROPS[item.key]
        try:
            quote = _read_default_offer(session, view, item)
        except WarehouseSaleDeferred as error:
            session.log(str(error))
            view = session.inspect()
            if view.screen == "sale":
                view = _open(session, _close(session, view))
            if view.screen != "warehouse":
                raise
            continue
        break
    else:
        raise WarehouseSaleDeferred("没有核对到一笔安全的默认半量报价。")

    keep = minimum[item.key]
    if unread_reserve or special_extra:
        session.log(f"{name}为任务和未读货箱预留至少{keep}份。")
    while True:
        if item.count - quote[0] < keep:
            raise WarehouseSaleDeferred(f"出售{name}会侵占预留，暂停确认。")
        view, left = _confirm_default_sale(session, item, quote)
        if preflight or left <= _SALE_TARGET:
            return view
        if left - (left + 1) // 2 < keep:
            session.log(f"{name}剩余{left}份，下一笔半量会低于{keep}份预留，继续收获。")
            return view

        def ready(current):
            item_now = stocks(session.last_frame).get(item.key) if current.screen == "warehouse" else None
            return item_now is not None and item_now.count == left and not sale_success_visible(session.last_frame)

        if view.screen == "sale":
            view = _open(session, _close(session, view))
        try:
            view = session.expect(ready, f"{name}成交后的库存行暂未复核。", timeout=3.8, delay=.17)
            item = stocks(session.last_frame)[item.key]
            quote = _read_default_offer(session, view, item)
        except RuntimeError as error:
            if type(error) not in (RuntimeError, WarehouseSaleDeferred):
                raise
            session.log(f"{error}已确认前笔成交，先使用腾出的仓位。")
            return session.inspect()
