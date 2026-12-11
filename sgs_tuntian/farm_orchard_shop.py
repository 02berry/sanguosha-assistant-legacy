"""识别屯田果园补种所用的元宝计数。"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from farm_inventory import _read_flat


_ASSETS = Path(__file__).resolve().parent / "assets" / "vision"


@lru_cache(maxsize=48)
def _asset(name):
    path = _ASSETS / f"{name}.png"
    if not path.is_file():
        return None
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def _match(frame, name, bounds, threshold):
    template = _asset(name)
    if frame is None or frame.shape[:2] != (540, 960) or template is None:
        return None
    x0, y0, x1, y1 = bounds
    area = frame[y0:y1, x0:x1]
    height, width = template.shape[:2]
    if area.shape[0] < height or area.shape[1] < width:
        return None
    scores = cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (dx, dy) = cv2.minMaxLoc(scores)
    return (x0 + dx + width // 2, y0 + dy + height // 2) if score >= threshold else None


def read_ingots(frame, *, bulletin=False):
    """有元宝图标和一致的数字识别结果时，返回当前屯田元宝余额。"""
    def golden_mask(image):
        return cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), (4, 126, 161), (40, 255, 255))

    if frame is None or frame.shape[:2] != (540, 960):
        return None
    gold = _asset("orchard_ingot_header")
    if gold is None:
        return None
    scores = cv2.matchTemplate(
        golden_mask(frame[10:52, 681:749]), golden_mask(gold[2:31, 2:44]), cv2.TM_CCORR_NORMED
    )
    _, score, _, (location, line) = cv2.minMaxLoc(scores)
    # 布告面板的元宝图标边缘经过遮罩，图形位置固定且仍须两档数字一致。
    board_badge = bulletin and score >= .86 and 8 <= location <= 14 and 4 <= line <= 11
    marker = (681 + location + 21, 31) if score >= .90 or board_badge else _match(
        frame, "orchard_ingot_header_dark", (681, 10, 749, 52), .91
    )
    if marker is None:
        return None
    x = marker[0]

    gray = cv2.cvtColor(frame[19:43, x + 21:x + 93], cv2.COLOR_BGR2GRAY).astype(np.float32)
    plausible = []
    for floor in (132, 142, 150, 157):
        mask = np.clip((gray - floor) / (235 - floor), 0, 1)
        count = _read_flat(mask, max_length=5, style="ingots")
        if count is not None:
            plausible.append(count)
    return plausible[0] if len(plausible) >= 2 and len(set(plausible)) == 1 else None




@dataclass(frozen=True)
class MoonOffer:
    quantity: int
    ingots: int
    quota: int
    balance: int
    button: tuple[int, int]


def _shop(frame):
    return _match(frame, "orchard_shop_title", (410, 55, 537, 113), .94)


def activity_open(frame):
    return bool(_shop(frame) and (
        _match(frame, "orchard_shop_daily_event", (45, 134, 142, 172), .96)
        or _match(frame, "orchard_shop_event_active", (32, 121, 156, 180), .94)
    ))


def moon_offer(frame):
    """读活动页首格的月牙儿五件包，核对折后80元宝和剩余额度。"""
    if not activity_open(frame):
        return None
    expected = (
        ("orchard_shop_moon_title", (207, 131, 298, 160)),
        ("orchard_shop_moon_item", (223, 160, 283, 214)),
        ("orchard_shop_moon_five", (261, 195, 305, 223)),
        ("orchard_shop_ingot_price", (201, 246, 247, 280)),
        ("orchard_shop_price_80", (237, 249, 271, 279)),
    )
    if not all(_match(frame, name, bounds, .94) for name, bounds in expected):
        return None
    bright = frame[253:274, 239:269, 0].astype(np.float32)
    price = _read_flat(np.clip((bright - 90) / 108, 0, 1), max_length=2, style="ingots")
    quota_ink = frame[217:235, 282:313, 2].astype(np.float32)
    quota = _read_flat(np.clip((226 - quota_ink) / 92, 0, 1), max_length=3, style="ingots")
    balance = read_ingots(frame)
    if price != 80 or quota is None or balance is None:
        return None
    return MoonOffer(5, price, quota, balance, (254, 264))


def open_orchard_shop(session, view):
    """从主地图打开屯田商店，并切到活动页。"""
    if not _shop(session.last_frame):
        if view.screen != "map":
            raise RuntimeError("未确认屯田地图，无法打开果园商城。")
        button = session.vision._find(session.last_frame, "map_shop", (613, 447, 688, 524), .90)
        if button is None:
            raise RuntimeError("没有识别到屯田商店按钮。")
        session.tap(button)
        session.expect(lambda _: _shop(session.last_frame) is not None, "商店打开后没有确认页面。")
    frame = session.last_frame
    if not activity_open(frame):
        activity = _match(frame, "orchard_shop_event_tab", (43, 122, 143, 178), .93)
        if activity is None:
            raise RuntimeError("商店中没有找到活动分类。")
        session.tap(activity)
        session.expect(
            lambda _: activity_open(session.last_frame),
            "点击活动分类后没有确认活动商店。",
        )


def close_orchard_shop(session):
    if not _shop(session.last_frame):
        raise RuntimeError("没有确认当前是屯田商店。")
    close = _match(session.last_frame, "orchard_shop_close", (804, 96, 881, 179), .94)
    if close is None:
        raise RuntimeError("没有识别到屯田商店关闭按钮。")
    session.tap(close)
    return session.expect(lambda current: current.screen == "map", "退出商城后没有回到屯田地图。")




@dataclass(frozen=True)
class MoonQuote:
    owned: int
    packs: int
    quota: int
    total: int
    balance: int
    confirm: tuple[int, int]
    close: tuple[int, int]


def _number(frame, rect, settings):
    x0, y0, x1, y1 = rect
    part = frame[y0:y1, x0:x1]
    if part.size == 0:
        return None
    candidates = set()
    for style, channel, base, span, sign in settings:
        values = part[:, :, channel].astype(np.float32)
        glyph = np.clip(sign * (values - base) / span, 0, 1)
        parsed = _read_flat(glyph, max_length=4, style=style)
        if parsed is not None:
            candidates.add(parsed)
    return candidates.pop() if len(candidates) == 1 else None


def moon_quote(frame):
    """商品、币种和每包80元宝均吻合才读取购买确认。"""
    templates = (
        ("orchard_confirm_title", (312, 88, 402, 135)),
        ("orchard_confirm_name", (438, 242, 525, 281)),
        ("orchard_confirm_moon", (448, 170, 515, 240)),
        ("orchard_confirm_five", (484, 224, 522, 250)),
        ("orchard_confirm_unit", (297, 146, 361, 182)),
        ("orchard_confirm_caption", (399, 369, 476, 408)),
    )
    if not all(_match(frame, name, bounds, .94) for name, bounds in templates):
        return None
    label = _match(frame, "orchard_confirm_owned", (590, 146, 692, 182), .94)
    close = _match(frame, "orchard_confirm_close", (691, 85, 754, 147), .94)
    gold = _match(frame, "orchard_confirm_gold", (446, 367, 524, 410), .92)
    if label is None or close is None or gold is None:
        return None
    owned = _number(frame, (label[0] + 21, 154, 712, 175), (
        ("flat", 0, 164, 90, -1), ("flat", 0, 175, 95, -1), ("flat", 1, 210, 90, -1),
    ))
    packs = _number(frame, (455, 299, 505, 328), (
        ("flat", 0, 175, 95, -1), ("flat", 1, 210, 90, -1),
    ))
    quota = _number(frame, (492, 332, 526, 352), (
        ("ingots", 0, 175, 95, -1), ("ingots", 0, 195, 90, -1),
    ))
    total = _number(frame, (gold[0] + 14, 376, 556, 405), (
        ("ingots", 0, 90, 108, 1), ("ingots", 2, 140, 90, 1),
    ))
    balance = read_ingots(frame)
    if any(value is None for value in (owned, packs, quota, total, balance)):
        return None
    if packs != 1 or total != 80:
        return None
    return MoonQuote(owned, packs, quota, total, balance, (480, 390), close)


def _await_moon_quote(session):
    latest = None

    def visible(_):
        nonlocal latest
        latest = moon_quote(session.last_frame)
        return latest is not None

    session.expect(visible, "没有同时确认月牙儿一包5个、80元宝和当前拥有数。")
    return latest


def restock_moon(session, view, *, needed):
    """为已确认的果园空格补月牙儿，逐包确认，返回地图及确认过的拥有数。"""
    if not 1 <= needed <= 25:
        raise ValueError("月牙儿补货需要1–25个已确认的果园空格。")
    if getattr(session, "_moon_payment_pending", False):
        raise RuntimeError("前一次月牙儿付款未核对，请先检查元宝和拥有数。")
    open_orchard_shop(session, view)
    owned = None
    for _ in range(5):
        card = moon_offer(session.last_frame)
        if card is None:
            raise RuntimeError("活动商店没有确认到月牙儿5个的80元宝报价。")
        session.tap(card.button)
        quote = _await_moon_quote(session)
        if quote.balance != card.balance or quote.quota != card.quota:
            raise RuntimeError("月牙儿卡片与购买确认页的余额或限购数量不符。")
        owned = quote.owned
        if owned >= needed or not quote.quota or quote.balance < quote.total:
            session.tap(quote.close)
            session.expect(lambda _: _shop(session.last_frame) is not None, "不能确认关闭月牙儿购买确认。")
            break

        session._moon_payment_pending = True
        session.tap(quote.confirm)
        after = None

        def charged(_):
            nonlocal after
            if read_ingots(session.last_frame) != quote.balance - quote.total:
                return False
            after = moon_quote(session.last_frame)
            newer_card = moon_offer(session.last_frame)
            return bool((after and after.owned == owned + 5 and after.quota == quote.quota - 1)
                        or (newer_card and newer_card.quota == quote.quota - 1))

        session.expect(charged, "月牙儿购买后没有核对到元宝扣款和限购减少，已停止重复购买。")
        if after is None:
            newer_card = moon_offer(session.last_frame)
            session.tap(newer_card.button)
            after = _await_moon_quote(session)
        if (after.balance != quote.balance - quote.total or after.owned != owned + 5
                or after.quota != quote.quota - 1):
            raise RuntimeError("元宝曾扣款，但月牙儿数量未准确增加5个，已停止重复购买。")
        session._moon_payment_pending = False
        owned = after.owned
        session.log(f"月牙儿购买核对完成，元宝{quote.balance}→{after.balance}，拥有{owned}个。")
        session.tap(after.close)
        session.expect(lambda _: _shop(session.last_frame) is not None, "确认购买后未回到屯田商城。")
        if owned >= needed:
            break
    if owned is None:
        raise RuntimeError("没有确认月牙儿拥有数。")
    session.log(f"果园确认{needed}个空格，月牙儿核对拥有{owned}个。")
    return close_orchard_shop(session), owned

