"""领取经目录和确认窗共同核实的每日屯田商城免费品。"""
from dataclasses import dataclass
from time import monotonic

import numpy as np

from farm_daily_chests import bind_chests, map_account
from farm_orchard_shop import (
    _match, _number, _shop, activity_open, close_orchard_shop, open_orchard_shop, read_ingots,
)
from farm_telemetry import record_action
from farm_yield_meter import read_tuntian_coins


@dataclass(frozen=True)
class _DailyItem:
    name: str
    limit: int
    reference_x: int
    name_roi: tuple
    icon_roi: tuple
    pack_template: str
    pack_roi: tuple
    free_template: str
    free_roi: tuple


_ITEMS = (
    _DailyItem("月牙儿", 2, 251, (216, 132, 289, 159), (228, 160, 274, 214),
               "item_one", (267, 198, 296, 221), "free_word", (217, 246, 284, 280)),
    _DailyItem("任务神速符(30)", 1, 403, (333, 132, 475, 159), (379, 159, 427, 212),
               "speed_one", (418, 197, 448, 220), "speed_free_word", (371, 245, 431, 279)),
)
_KEYS = ("moon", "speed")
_SLOTS = (251, 403, 554, 706)
_DIGIT_SETTINGS = (("flat", 0, 175, 95, -1), ("flat", 1, 210, 90, -1), ("flat", 0, 164, 90, -1))


@dataclass(frozen=True)
class FreeOffer:
    index: int
    quota: int
    point: tuple[int, int]


@dataclass(frozen=True)
class FreeQuote:
    confirm: tuple[int, int]
    cancel: tuple[int, int]


def _store_open(frame):
    return _shop(frame) is not None and frame[65:107, 419:525, 2].mean() >= 160


def _catalog(frame):
    return _store_open(frame) and activity_open(frame)


def _template(frame, name, bounds, threshold=.94):
    result = _match(frame, f"orchard_daily_{name}", bounds, threshold)
    if result is None and name in ("speed_name", "speed_icon", "speed_one", "speed_free_word"):
        # 领完第一格并重进目录，免费神速符横移一格，渲染文字与图样略变。
        result = _match(frame, f"orchard_daily_{name}_first", bounds, threshold)
    return result


def _shift(rect, dx):
    x, y, right, bottom = rect
    return x + dx, y, right + dx, bottom


def _slot_with_name(frame, index):
    item = _ITEMS[index]
    key = _KEYS[index]
    points = []
    for center in _SLOTS:
        offset = center - item.reference_x
        if (_template(frame, key + "_name", _shift(item.name_roi, offset))
                and _template(frame, key + "_icon", _shift(item.icon_roi, offset))):
            points.append(center)
    return points


def _quota(frame, center):
    bounds = (center + 37, 215, center + 57, 238)
    if _template(frame, "quota_one", bounds, .96):
        return 1
    if _template(frame, "quota_two", bounds, .96):
        return 2
    return _number(frame, bounds, _DIGIT_SETTINGS)


def free_offer(frame, index):
    """目录中仅白名单物品×1、免费文案、剩余额度均匹配时给出触点。"""
    if not _catalog(frame):
        return None
    item = _ITEMS[index]
    options = []
    for center in _slot_with_name(frame, index):
        offset = center - item.reference_x
        if (not _template(frame, item.pack_template, _shift(item.pack_roi, offset))
                or not _template(frame, item.free_template, _shift(item.free_roi, offset), .96)):
            continue
        quota = _quota(frame, center)
        if quota is not None and 1 <= quota <= item.limit:
            options.append(FreeOffer(index, quota, (center, 264)))
    return options[0] if len(options) == 1 else None


def _sold_out(frame, index):
    if not _catalog(frame):
        return False
    item = _ITEMS[index]
    for center in _slot_with_name(frame, index):
        if (_template(frame, item.pack_template, _shift(item.pack_roi, center - item.reference_x))
                and _template(frame, "sold_out", _shift((214, 241, 290, 274), center - 251), .96)):
            return True
    return False


def _receipt(frame):
    return _template(frame, "claim_success", (420, 122, 538, 159), .94) is not None


def _moon_dialog_close(frame):
    moon = (
        ("orchard_confirm_title", (312, 88, 402, 135)),
        ("orchard_confirm_name", (438, 242, 525, 281)),
        ("orchard_confirm_moon", (448, 170, 515, 240)),
    )
    if all(_match(frame, name, box, .94) for name, box in moon):
        return _match(frame, "orchard_confirm_close", (691, 85, 754, 147), .94)
    return None


def free_quote(frame, expected):
    """月牙儿数量窗必须明确写免费。神速符只接受已核对免费卡引出的同品名确认框。"""
    if expected.index == 0:
        limit = {1: "confirm_limit_one", 2: "confirm_limit"}.get(expected.quota)
        if (limit is None or not _template(frame, limit, (441, 329, 517, 353), .97)
                or not _template(frame, "confirm_free", (443, 371, 517, 409), .96)
                or not _template(frame, "confirm_moon_pack", (492, 226, 520, 252), .96)
                or _match(frame, "orchard_confirm_gold", (447, 367, 524, 410), .90)
                or not _template(frame, "confirm_one", (466, 299, 491, 326), .96)):
            return None
        close = _moon_dialog_close(frame)
        return FreeQuote((480, 388), close) if close else None
    if expected.index == 1 and expected.quota == 1:
        if not _template(frame, "speed_confirm", (327, 228, 636, 259), .97):
            return None
        confirm = _template(frame, "speed_confirm_button", (529, 327, 604, 361), .96)
        cancel = _template(frame, "speed_cancel", (360, 327, 431, 361), .96)
        if confirm and cancel:
            return FreeQuote(confirm, cancel)
    return None


def due_daily_shop(session):
    return (monotonic() >= getattr(session, "daily_shop_identity_retry", 0.)
            and bind_chests(session, "shop", map_visible=True).should_check())


def _wait_offer_and_balances(session, index):
    previous = None

    def ready(_):
        nonlocal previous
        frame = session.last_frame
        if not _catalog(frame) or _receipt(frame):
            previous = None
            return False
        if _sold_out(frame, index):
            current = None, None
        else:
            offer = free_offer(frame, index)
            balances = read_ingots(frame), read_tuntian_coins(frame)
            if offer is None or any(value is None for value in balances):
                previous = None
                return False
            current = offer, balances
        consistent = previous is None or previous == current
        previous = current
        return consistent

    session.expect(ready, "商城商品与两种余额未能连续核对。", timeout=3.5, delay=.24)
    return previous


def _wait_after_claim(session, offer, before):
    receipt_seen = False

    def confirmed(_):
        nonlocal receipt_seen
        frame = session.last_frame
        if not _catalog(frame):
            return False
        receipt_seen |= _receipt(frame)
        if (read_ingots(frame), read_tuntian_coins(frame)) != before:
            return False
        next_offer = free_offer(frame, offer.index)
        if next_offer:
            return next_offer.quota == offer.quota - 1
        if offer.quota == 1:
            return _sold_out(frame, offer.index) or receipt_seen
        return False

    return session.expect(confirmed, "免费领取后未能同时复核额度与两种余额，暂停当天本轮领取。", timeout=4.8)


def claim_daily_shop_rewards(session, view):
    """每天最多领取月牙儿两件、任务神速符一件，只处理已证实的免费项。"""
    day = bind_chests(session, "shop", map_visible=True)
    if not day.should_check():
        return view
    package = getattr(session.emulator, "_package", "")
    previous = day.account
    # 回图和公告淡出时，先等本次地图的账号读数稳定，再判断当天是否已经领完。
    for _ in range(2):
        session.wait(.22)
        view = session.inspect()
        account = map_account(session.last_frame, package) if view.screen == "map" else None
        if account and account == previous:
            break
        previous = account
    else:
        session.daily_shop_identity_retry = monotonic() + 180
        session.log("商城开店前的账号未稳定，保留其他开场事项，稍后在地图复查。")
        return view
    day = bind_chests(session, "shop", map_visible=True)
    if not day.should_check():
        session.log("已核对当天的商城免费领取记录，本轮跳过进店。")
        return view
    from farm_field_trace import save_evidence

    save_evidence(session, "daily_shop_map_before", session.last_frame)
    # 同次连接遇到识别失败时退避，未证实领到的项目保持未完成。
    day.retry_at = monotonic() + 45 * 60
    pending = None
    try:
        open_orchard_shop(session, view)
        session.inspect()
        frame = session.last_frame
        if (_catalog(frame) and _template(frame, "paid_opening_moon", (185, 239, 315, 287), .97)
                and _template(frame, "paid_opening_coins", (337, 239, 465, 287), .97)
                and all(free_offer(frame, index) is None for index in range(len(_ITEMS)))):
            session.log("屯田商城活动页当前无免费额度可领，已跳过。")
            return close_orchard_shop(session)
        for index, item in enumerate(_ITEMS):
            if day.claimed_row(index):
                continue
            for _ in range(item.limit):
                try:
                    offer, balances = _wait_offer_and_balances(session, index)
                except RuntimeError as error:
                    session.log(f"暂缓领取{item.name}。{error}")
                    break
                if offer is None:
                    day.confirm_row(index)
                    session.log(f"已核对{item.name}的今日免费额度售罄。")
                    break
                pending = offer
                session.tap(offer.point)
                quote = None

                def ready(_):
                    nonlocal quote
                    quote = free_quote(session.last_frame, offer)
                    return quote is not None

                session.expect(ready, f"没有确认到{item.name}的免费领取窗口。", timeout=3.5)
                session.tap(quote.confirm)
                _wait_after_claim(session, offer, balances)
                pending = None
                if offer.quota == 1:
                    day.confirm_row(index)
                if index == 0:
                    session.orchard_seed_retry_at = 0.0
                    session.orchard_next_check = monotonic()
                wallet = {"ingots": balances[0], "coins": balances[1]}
                record_action(
                    session, "daily_shop_reward", item=item.name, quantity=1, before=wallet,
                    after=wallet, confidence="receipt", evidence={"quota_before": offer.quota,
                    "paid": False, "daily_limit": item.limit},
                )
                session.log(f"商城免费领取{item.name}×1，元宝{balances[0]}、五铢钱{balances[1]}均未扣减。")
        if day.claimed != 3:
            save_evidence(session, "daily_shop_unconfirmed", session.last_frame)
            session.log("商城免费品本轮已检查，界面未确认剩余额度的项目稍后复查。")
    except RuntimeError as error:
        quote = free_quote(session.last_frame, pending) if pending is not None else None
        cancel = quote.cancel if quote else (
            _moon_dialog_close(session.last_frame) if pending is not None and pending.index == 0 else None
        )
        if cancel is not None:
            session.tap(cancel)
            session.expect(lambda _: _catalog(session.last_frame), "取消免费确认后未回到商店目录。", timeout=3.5)
        if _store_open(session.last_frame):
            session.log(f"商城免费品暂缓复核。{error}")
        elif session.vision.inspect(session.last_frame).screen == "map":
            session.log(f"商城免费品暂缓复核。{error}")
            return session.inspect()
        else:
            raise
    return close_orchard_shop(session)
