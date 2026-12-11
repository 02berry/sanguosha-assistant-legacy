"""核对新号建造价、普通货币及新设施摆放回执。"""
from dataclasses import dataclass, replace
from time import monotonic
import re

import cv2
import numpy as np

from farm_bulletin import _ocr
from farm_interruptions import _match as interruption_match
from farm_orchard_shop import _match as wallet_match, read_ingots
from farm_yield_meter import read_experience, read_tuntian_coins


@dataclass(frozen=True)
class GrowthBuildQuote:
    target: str
    price: int
    currency: str
    point: tuple[int, int]


@dataclass(frozen=True)
class GrowthBuildView:
    page: str = "unknown"
    quotes: tuple[GrowthBuildQuote, ...] = ()
    balance: int | None = None
    ingots: int | None = None
    level: int | None = None
    open_at: tuple[int, int] | None = None
    farm_tab: tuple[int, int] | None = None
    workshop_tab: tuple[int, int] | None = None
    close_at: tuple[int, int] | None = None
    field_count: tuple[int, int] | None = None
    field_point: tuple[int, int] | None = None
    hint_close_at: tuple[int, int] | None = None
    landmark_tab: tuple[int, int] | None = None
    materials_at: tuple[int, int] | None = None
    honor: int | None = None


@dataclass(frozen=True)
class GrowthBuildResult:
    target: str
    status: str
    cost: int | None = None
    confirmed: bool = False
    reason: str = ""
    remaining_seconds: int | None = None


@dataclass(frozen=True)
class OrchardGrowthSlot:
    site: tuple[int, int] | None
    point: tuple[int, int]
    state: str
    required_level: int | None = None


@dataclass(frozen=True)
class _PendingBuild:
    target: str
    quote: GrowthBuildQuote
    balance_after: int
    ingots: int
    field_count: tuple[int, int] | None = None
    field_point: tuple[int, int] | None = None
    before: np.ndarray | None = None
    target_point: tuple[int, int] | None = None
    charged: bool = False
    delivery_sent: bool = False
    materials_sent: bool = False
    honor: int | None = None


_WHITELIST = {"mill", "cutter", "cottage", "field", "orchard"}
_UNLOCK_LEVEL = {"mill": 2, "cutter": 3, "cottage": 4, "orchard": 6}
_WORKSHOPS = {"mill", "cutter"}
_PAGE_SIZE = (540, 960)


def _find(session, name, bounds, score=.90, *, scales=(1.,)):
    key = f"growth_build_{name}"
    if key not in session.vision.templates:
        return None
    return session.vision._find(session.last_frame, key, bounds, score, scales=scales)


def _number(frame, bounds, thresholds=(175, 189, 199)):
    x, y, right, bottom = bounds
    gray = cv2.cvtColor(frame[y:bottom, x:right], cv2.COLOR_BGR2GRAY)
    readings = []
    for floor in thresholds:
        mask = cv2.threshold(gray, floor, 255, cv2.THRESH_BINARY_INV)[1]
        text = _ocr(mask)
        if re.fullmatch(r"(0|[1-9]\d{0,6})", text):
            readings.append(int(text))
    return readings[0] if len(readings) >= 2 and len(set(readings)) == 1 else None


def _ingot_balance(session, frame):
    value = read_ingots(frame)
    if value is not None:
        return value
    badge = (_find(session, "ingot_hud", (685, 11, 740, 49), .89)
             or wallet_match(frame, "orchard_ingot_header", (680, 7, 750, 55), .86)
             or wallet_match(frame, "orchard_ingot_header_dark", (680, 7, 750, 55), .86))
    return _number(frame, (731, 19, 812, 39), (126, 160, 175)) if badge else None


def _read_level(frame):
    normal = read_experience(frame)
    if normal is not None and normal.level is not None:
        return normal.level
    region = frame[48:70, 167:225]
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    found = set()
    for floor in (134, 145, 156, 168, 182):
        content = _ocr(cv2.threshold(gray, floor, 255, cv2.THRESH_BINARY_INV)[1])
        if match := re.fullmatch(r"[iIlL][vV][.,．]?(\d{1,3})", content):
            found.add(int(match[1]))
    return found.pop() if len(found) == 1 else None


def _facility(session, target, *, preview=False):
    zone = (408, 116, 551, 273) if preview else (59, 116, 908, 399)
    if target == "mill":
        return _find(session, "mill_ground", zone, .89, scales=(.85, .94, 1., 1.1, 1.2))
    if target == "cutter":
        scales = (.85, .94, 1., 1.1, 1.2)
        return (_find(session, "cutter_installed", zone, .91, scales=scales)
                or session.vision._find(session.last_frame, "workshop_map_cutter_base", zone, .91, scales=scales))
    if target == "cottage":
        asset = "cottage_pre" if preview else "cottage_installed"
        if preview:
            zone = (399, 119, 562, 285)
        return _find(session, asset, zone, .91, scales=(.85, .94, 1., 1.1, 1.2))
    return None


def _catalog_quotes(session):
    frame = session.last_frame
    result = []
    for target in ("mill", "cutter", "cottage", "field"):
        title = _find(session, f"catalog_{target}", (155, 127, 889, 171), .93)
        if title is None:
            continue
        x = title[0]
        free = _find(session, "catalog_free", (x - 58, 379, x + 58, 417), .92) if target == "field" else None
        if free is not None:
            blue, green, red = np.moveaxis(frame[348:372, x - 53:x + 61], 2, 0).astype(np.int16)
            if np.count_nonzero((red >= 190) & (red - green >= 61) & (green - blue >= 9)) <= 8:
                result.append(GrowthBuildQuote("field", 0, "free", free))
            continue
        marker = _find(session, "catalog_coin", (x - 65, 382, x + 18, 419), .89)
        if marker is None:
            continue
        price = _number(frame, (marker[0] + 12, 384, min(x + 43, 886), 412), (145, 160, 175, 189, 199))
        if price is not None:
            px, py = marker[0] + 23, marker[1]
            blue, green, red = np.moveaxis(frame[py - 4:py + 5, (px - 49, px + 49)], 2, 0).astype(np.int16)
            if np.mean((green >= 151) & (green - blue >= 50) & (green - red >= 14)) < .80:
                continue
            tutorial = (target == "mill" and _find(session, "mill_hint", (340, 48, 472, 90), .92)
                        or target == "cottage" and _find(session, "cottage_hint", (344, 47, 568, 92), .92))
            result.append(GrowthBuildQuote(target, price, "coins", (x, 280) if tutorial else (px, py)))
    return tuple(result)


def inspect_growth_orchard(session):
    """当前镜头识别真实果树和锁牌，裸土及未识别格留待核实。"""
    from farm_orchard_grid import _safe, pose, read

    frame = session.last_frame
    if frame is None or frame.shape[:2] != _PAGE_SIZE:
        return ()
    camera = pose(frame)
    cells, observed = read(frame, camera) if camera is not None else ({}, {})
    available = {"成熟": "unlocked_ripe", "再生": "unlocked_growing", "空地": "exposed_soil"}
    slots = {site: OrchardGrowthSlot(site, point, available.get(observed.get(site), "unread"))
             for site, point in sorted(cells.items()) if _safe(*point)}
    unregistered = []
    if getattr(session, "vision", None) is not None:
        zones = tuple((left, 100, right, 438) for left, right in ((0, 340), (265, 605), (530, 870), (795, 960)))
        first = next((point for zone in zones if (point := _find(
            session, "orchard_first_lock", zone, .92, scales=(.88, 1., 1.12))) is not None), None)
        markers = {point for zone in zones for point in session.vision._find(
            frame, "growth_build_orchard_lock_shape", zone, .93, multiple=True, scales=(.88, 1., 1.12))}
        for x, y in markers:
            ground = (x, y + 68)
            site = min(cells, key=lambda key: (cells[key][0] - ground[0]) ** 2 +
                                              (cells[key][1] - ground[1]) ** 2, default=None)
            level = 6 if first is not None and abs(x - first[0]) < 12 and abs(y - first[1]) < 20 else None
            if site not in slots or abs(cells[site][0] - ground[0]) > 22 or abs(cells[site][1] - ground[1]) > 22:
                unregistered.append(OrchardGrowthSlot(None, (x, y), "locked", level))
            elif slots[site].state not in ("unlocked_ripe", "unlocked_growing"):
                slots[site] = OrchardGrowthSlot(site, (x, y), "locked", level)
    return (*slots.values(), *unregistered)


def _field_preview_center(frame):
    hsv = cv2.cvtColor(frame[222:314, 395:565], cv2.COLOR_BGR2HSV)
    arrow = cv2.inRange(hsv, (24, 84, 211), (37, 221, 255))
    for x, y in ((428, 245), (532, 245), (428, 296), (532, 296)):
        x, y = x - 395, y - 222
        if np.mean(arrow[y - 13:y + 14, x - 17:x + 18] > 0) < .47:
            return None
    edge = cv2.dilate(cv2.inRange(hsv, (18, 93, 177), (38, 255, 255)), np.ones((3, 3), np.uint8))
    vertices = np.float32(((85, 18), (135, 44), (85, 70), (35, 44)))
    count = 0
    for start, end in zip(vertices, np.roll(vertices, -1, axis=0)):
        x, y = (start + np.linspace(.19, .81, 23)[:, None] * (end - start)).T.astype(np.intp)
        count += np.mean(edge[y, x] > 0) >= .65
    hue, saturation, value = hsv[44, 85]
    return (480, 266) if count >= 3 and 14 <= hue <= 22 and 100 <= saturation <= 195 and value >= 117 else None


def _field_preview(session):
    frame = session.last_frame
    cancel = _find(session, "field_cancel", (403, 439, 477, 508), .90)
    label = (_find(session, "field_count_label", (420, 181, 502, 223), .92)
             or _find(session, "field_count_level4", (420, 181, 502, 223), .88))
    if cancel is None or label is None:
        return None
    point = _field_preview_center(frame)
    if point is None:
        return None
    _, y = label
    count = _field_count(frame, y) or _field_count(frame, y - 2)
    green = _find(session, "field_accept", (482, 438, 555, 508), .90)
    quotes = ()
    if green is not None and count is not None and 0 <= count[0] < count[1]:
        quotes = (GrowthBuildQuote("field", 0, "free", green),)
    return GrowthBuildView("field_placement", quotes, read_tuntian_coins(frame), _ingot_balance(session, frame),
                           close_at=cancel, field_count=count, field_point=point)


def _field_count(frame, y):
    for left, top, right, bottom in (
        (487, y - 11, 536, y + 13), (487, y - 9, 541, y + 14), (483, y - 13, 538, y + 13),
    ):
        gray = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
        readings = []
        for floor in (183, 194, 198, 202, 207, 215):
            value = _ocr(cv2.threshold(gray, floor, 255, cv2.THRESH_BINARY_INV)[1])
            if match := re.fullmatch(r"[：:]?\s*(\d{1,3})[／/](\d{1,3})", value):
                readings.append(tuple(map(int, match.groups())))
        if len(readings) >= 2 and len(set(readings)) == 1:
            return readings[0]
    return None


def _honor(session):
    if not (_find(session, "honor_hud", (237, 10, 268, 47), .90)
            or _find(session, "honor_hud_base", (237, 10, 268, 47), .90)):
        return None
    values = [value for value in (50, 60) if _find(
        session, f"honor_{value}", (255, 14, 291, 43), .91) is not None]
    return values[0] if len(values) == 1 else None


def _cottage_material_panel(session):
    title = _find(session, "cottage_material_title", (302, 82, 414, 135), .93)
    heading = _find(session, "cottage_material_heading", (415, 146, 548, 188), .93)
    wood = _find(session, "cottage_material_wood", (436, 210, 522, 279), .93)
    done = _find(session, "cottage_material_finish", (374, 365, 588, 419), .90)
    if title is not None and heading is not None and wood is not None:
        return GrowthBuildView("cottage_materials", materials_at=done)
    return None


def inspect_growth_build(session, *, selected=None):
    frame = session.last_frame
    if frame is None or frame.shape[:2] != _PAGE_SIZE:
        return GrowthBuildView()
    if materials := _cottage_material_panel(session):
        return materials
    close = interruption_match(frame, "build_catalog_close", (860, 53, 946, 130), .92)
    if close is not None:
        farm = (_find(session, "catalog_farm_tab", (16, 161, 129, 218), .88)
                or _find(session, "catalog_farm_tab_active", (16, 161, 129, 218), .88))
        workshop = (_find(session, "catalog_workshop_tab", (16, 228, 131, 282), .88)
                    or _find(session, "catalog_workshop_tab_inactive", (16, 228, 131, 282), .88))
        landmark = (_find(session, "catalog_landmark_tab", (16, 294, 131, 347), .88)
                    or _find(session, "catalog_landmark_off", (16, 294, 131, 347), .88))
        if farm or workshop:
            tooltip = (_find(session, "catalog_tooltip_corner", (242, 281, 290, 332), .93)
                       or _find(session, "catalog_field_tooltip_corner", (242, 281, 290, 332), .93))
            return GrowthBuildView("catalog", _catalog_quotes(session), read_tuntian_coins(frame),
                                   _ingot_balance(session, frame), farm_tab=farm, workshop_tab=workshop,
                                   close_at=close, hint_close_at=(685, 104) if tooltip is not None else None,
                                   landmark_tab=landmark)
    if field_preview := _field_preview(session):
        return field_preview
    cancel = _find(session, "placement_cancel", (374, 442, 437, 508), .92)
    if cancel is not None:
        marker = _find(session, "placement_coin", (449, 419, 510, 447), .92)
        green = (_find(session, "placement_green", (528, 442, 585, 506), .88)
                 or _find(session, "placement_green_pulse", (528, 442, 585, 506), .89))
        quote = ()
        if marker is not None and green is not None:
            price = _number(frame, (marker[0] + 12, 424, 552, 444))
            candidates = tuple(target for target in ("mill", "cutter", "cottage")
                               if _facility(session, target, preview=True) is not None)
            target = candidates[0] if len(candidates) == 1 else None
            if price is not None and target is not None:
                quote = (GrowthBuildQuote(target, price, "coins", green),)
        return GrowthBuildView("placement", quote, read_tuntian_coins(frame), _ingot_balance(session, frame),
                               close_at=cancel)
    hammer = (_find(session, "map_hammer", (857, 439, 943, 520), .86)
              or _find(session, "map_hammer_plain", (855, 439, 949, 522), .89)
              or _find(session, "map_hammer_level4", (855, 439, 949, 522), .90))
    placement_done = _find(session, "cutter_done", (78, 145, 267, 200), .95)
    if (hammer is not None or placement_done is not None
            ) and session.vision._find(frame, "map_back", (882, 2, 950, 70), .85):
        return GrowthBuildView("map", balance=read_tuntian_coins(frame), ingots=_ingot_balance(session, frame),
                               level=_read_level(frame), open_at=hammer, honor=_honor(session))
    return GrowthBuildView()


def _inspect_until(session, test, *, timeout=3.8):
    """建造列表是这里的目标界面，避免通用 expect 把它识别成弹窗关闭。"""
    deadline = monotonic() + timeout
    prior = None
    while monotonic() < deadline:
        session.wait(.18)
        result = session.inspect()
        found = test(result)
        if found:
            if found == prior:
                return result, found
            prior = found
        else:
            prior = None
    return result, None


def _allowed(quote, view, reserve_coins, max_cost):
    return (quote is not None and (quote.currency == "coins" and quote.price >= 0
                                   or quote.currency == "free" and quote.price == 0)
            and view.balance is not None and view.ingots is not None
            and view.balance - quote.price >= reserve_coins
            and (max_cost is None or quote.price <= max_cost))


def _target_quote(card, target):
    return next((quote for quote in card.quotes if quote.target == target), None)


def _project_receipt(session, pending, point):
    from farm_camera import viewport_transform
    from farm_plot_motion import _stationary_view

    frame = session.last_frame
    if _stationary_view(pending.before, frame):
        return point
    matrix = viewport_transform(pending.before, frame)
    return tuple(round(part) for part in matrix @ (*point, 1)) if matrix is not None else None


def _scaffold(session, anchor):
    x, y = anchor
    badge = _find(session, "cutter_scaffold", (max(0, x - 100), max(30, y - 151),
                                                min(960, x + 59), y - 45), .93)
    clock = _find(session, "cutter_clock", (max(0, x - 124), y + 10, x - 40, min(540, y + 83)), .88)
    if badge is None or clock is None:
        return False, None
    left, top = clock[0] + 20, clock[1] - 15
    area = cv2.cvtColor(session.last_frame[top:top + 29, left:left + 82], cv2.COLOR_BGR2GRAY)
    content = _ocr(area)
    if not content:
        content = _ocr(cv2.threshold(area, 145, 255, cv2.THRESH_BINARY_INV)[1])
    match = re.fullmatch(r"(\d{0,2})分([0-5]?\d)秒", content)
    remaining = int(match[1] or 0) * 60 + int(match[2]) if match else None
    return True, remaining


def _cutter_site(session):
    if not _find(session, "cutter_task", (82, 145, 308, 195), .92):
        return None
    matches = []
    for zone in ((145, 62, 520, 377), (480, 62, 866, 365)):
        if point := _find(session, "cutter_body", zone, .93, scales=(.90, 1., 1.10)):
            matches.append(point)
    if len(set(matches)) != 1:
        return None
    x, y = matches[0]
    return x + 116, y + 51


def _delivery_button(session, anchor):
    x, y = anchor
    support = _find(session, "cutter_body", (max(0, x - 166), max(24, y - 117),
                                            min(960, x - 54), y + 5), .91, scales=(.90, 1., 1.10))
    if support is None:
        return None
    return _find(session, "cutter_delivery", (x - 105, max(28, y - 175), x + 45, y - 55), .93,
                 scales=(.90, 1., 1.10))


def _cottage_delivery(session, anchor=None):
    if anchor is None:
        if _find(session, "cottage_delivery_hint", (205, 63, 423, 110), .92) is None:
            return None
        anchor = (480, 203)
    x, y = anchor
    body = _find(session, "cottage_scaffold", (max(0, x - 113), y - 56, x + 10, y + 79), .91)
    if body is None:
        return None
    point = _find(session, "cottage_badge", (x - 79, max(30, y - 99), x + 74, y + 14), .92)
    return (anchor, point) if point is not None else None


def guided_build_target(session):
    """只读返回受教程或在场明确工序指引的建设目标。"""
    card = inspect_growth_build(session)
    if card.page == "field_placement":
        return "field"
    if card.page == "cottage_materials":
        return "cottage"
    pending = getattr(session, "growth_build_pending", None)
    if card.page == "map":
        if pending is not None and pending.target in ("cottage", "cutter"):
            return pending.target
        if _cottage_delivery(session) is not None:
            return "cottage"
        if _cutter_site(session) is not None:
            return "cutter"
    if card.page == "placement" and _target_quote(card, "cottage") is not None and _find(
            session, "cottage_preview_hint", (548, 355, 792, 408), .90) is not None:
        return "cottage"
    if card.page == "catalog":
        guide_labels = (
            ("mill", "mill_hint", (340, 48, 472, 90)),
            ("cottage", "cottage_hint", (344, 47, 568, 92)),
            ("field", "field_expand_hint", (350, 52, 631, 104)),
        )
        for target, label, bounds in guide_labels:
            if _target_quote(card, target) is not None and _find(session, label, bounds, .92) is not None:
                return target
    return None


def _purchase_receipt(session, pending):
    current = inspect_growth_build(session)
    paid = current.balance == pending.balance_after and current.ingots == pending.ingots
    if pending.target == "field":
        if not paid:
            return None
        placed, limit = pending.field_count
        if current.page == "field_placement":
            return current if current.field_count == (placed + 1, limit) else None
        if current.page != "map" or placed + 1 != limit:
            return None
        from farm_harvest import _confirmed_empty

        frame = session.last_frame
        projected = _project_receipt(session, pending, pending.field_point)
        if projected is not None and _confirmed_empty(frame, (), projected) is not None:
            return "confirmed"
    elif current.page == "map" and (paid or pending.charged):
        facility = _facility(session, pending.target)
        if pending.target == "mill":
            return "confirmed" if facility is not None else None
        anchor = (_project_receipt(session, pending, pending.target_point)
                  if pending.target_point is not None else None)
        if pending.target == "cottage":
            if pending.materials_sent and facility is not None:
                local = anchor is not None and abs(anchor[0] - facility[0]) <= 38 and abs(anchor[1] - facility[1]) <= 47
                known_modal = pending.target_point is None and current.honor is not None
                honor_ok = pending.honor is None or current.honor == pending.honor + 10
                if (local or known_modal) and honor_ok and (pending.ingots is None or current.ingots == pending.ingots):
                    return "confirmed"
            if anchor is not None and _cottage_delivery(session, anchor) is not None:
                return "materials_ready"
            return None
        if anchor is not None:
            if facility is not None and abs(anchor[0] - facility[0]) <= 44 and abs(anchor[1] - facility[1]) <= 55:
                return "confirmed"
            if _delivery_button(session, anchor) is not None:
                return "delivery_ready"
            if _scaffold(session, anchor)[0]:
                return "constructing"
    return None


def run_growth_build(session, view, *, target, reserve_coins=0, max_cost=None, map_probe=None):
    """按选定目标尝试一次建造。余额未知或已有待核回执时保留现场。"""
    if target not in _WHITELIST or reserve_coins < 0 or (max_cost is not None and max_cost < 0):
        raise ValueError("建设目标或预算无效")

    def finish(status, reason, price=None, remaining=None):
        return view, GrowthBuildResult(target, status, price, status == "confirmed", reason, remaining)

    def completion_reason():
        if target == "cutter" and _find(session, "cutter_done", (78, 145, 267, 200), .95) is not None:
            return "已核对原位铡刀坊与建造任务1/1"
        if target == "cottage":
            return "已核对草庐实物和木材交付后的声望"
        return "已核对余额和新设施"

    def deferred(pending):
        session.growth_build_pending = replace(pending, charged=True)
        anchor = _project_receipt(session, pending, pending.target_point)
        _, remaining = _scaffold(session, anchor) if anchor is not None else (False, None)
        timing = f"，剩约{remaining}秒" if remaining is not None else ""
        charged = f"已实付{pending.quote.price}屯田币，" if pending.quote else ""
        return finish("constructing", f"{charged}铡刀坊正在自然施工{timing}",
                      pending.quote.price if pending.quote else None, remaining)

    def deliver(pending):
        nonlocal view
        from farm_beginner_guide import inspect_beginner

        price = pending.quote.price if pending.quote else None
        if pending.delivery_sent:
            return finish("pending", "已经提交竣工，等待地图或升级回执", price)
        anchor = _project_receipt(session, pending, pending.target_point)
        point = _delivery_button(session, anchor) if anchor is not None else None
        if point is None:
            return finish("pending", "未能重新确认同一施工棚的竣工勾", price)
        pending = replace(pending, charged=True, delivery_sent=True)
        session.growth_build_pending = pending
        session.tap(point)
        def delivery_receipt(page):
            if inspect_beginner(session.last_frame, page, vision=session.vision).kind == "level_up":
                return "level_up"
            return _purchase_receipt(session, pending) == "confirmed"

        view, receipt = _inspect_until(session, delivery_receipt)
        if receipt is True:
            session.growth_build_pending = None
            return finish("confirmed", completion_reason(), price)
        return finish("delivery_pending", "已点同址施工棚的竣工勾，等待升级及竣工回执", price)

    def cottage_materials(pending, card):
        nonlocal view
        price = pending.quote.price if pending.quote else None
        if pending.materials_sent:
            return finish("pending", "已提交草庐材料，等待实物回执", price)
        if card.page != "cottage_materials":
            anchor = _project_receipt(session, pending, pending.target_point)
            entry = _cottage_delivery(session, anchor) if anchor is not None else None
            if entry is None:
                return finish("pending", "未确认原位草庐的木材交付入口", price)
            pending = replace(pending, honor=card.honor)
            session.growth_build_pending = pending
            session.tap(entry[1])
            view, card = _inspect_until(session, lambda _: state if (
                state := inspect_growth_build(session)).page == "cottage_materials" else None)
        if card is None or card.materials_at is None:
            return finish("blocked", "草庐木材面板或完成按钮尚未确认", price)
        pending = replace(pending, charged=True, materials_sent=True)
        session.growth_build_pending = pending
        session.tap(card.materials_at)
        view, receipt = _inspect_until(session, lambda _: _purchase_receipt(session, pending) == "confirmed")
        if not receipt:
            return finish("pending", "草庐已提交木材，等待实物和声望回执", price)
        session.growth_build_pending = None
        return finish("confirmed", completion_reason(), price)

    session.wait(0)
    pending = getattr(session, "growth_build_pending", None)
    if pending is not None:
        price = pending.quote.price if pending.quote else None
        receipt = _purchase_receipt(session, pending) if pending.target == target else None
        if receipt == "constructing":
            return deferred(pending)
        if receipt == "delivery_ready":
            return deliver(pending)
        if receipt == "materials_ready" or pending.target == target == "cottage" and _cottage_material_panel(session):
            return cottage_materials(pending, inspect_growth_build(session))
        if receipt is None:
            return finish("pending", "前一笔提交的回执待核对", price)
        session.growth_build_pending = None
        return finish("confirmed", completion_reason(), price)

    card = inspect_growth_build(session)
    catalog_quote = None
    if target == "orchard":
        if card.level is not None and card.level < _UNLOCK_LEVEL[target]:
            return finish("blocked", "屯田等级未达到")
        return finish("blocked", "没有核对到果地价、所需等级与对应解锁确认按钮")
    if target == "cutter" and card.page == "map" and (site := _cutter_site(session)) is not None:
        pending = _PendingBuild("cutter", None, None, card.ingots, before=session.last_frame,
                                target_point=site, charged=True)
        if _delivery_button(session, site) is not None:
            return deliver(pending)
        if _scaffold(session, site)[0]:
            return deferred(pending)
        return finish("pending", "已看到铡刀坊施工棚，等待竣工提示")
    if target == "cottage":
        site = _cottage_delivery(session) if card.page == "map" else None
        if site is not None or card.page == "cottage_materials":
            pending = _PendingBuild("cottage", None, card.balance, card.ingots, before=session.last_frame,
                                    target_point=site[0] if site is not None else None, charged=True, honor=card.honor)
            return cottage_materials(pending, card)
    if card.page == "map" and card.open_at is not None and (
            view.screen == "map" or map_probe is not None and map_probe(session, view)):
        level = card.level
        if level is not None and level < _UNLOCK_LEVEL.get(target, 0):
            return finish("blocked", "屯田等级未达到")
        session.tap(card.open_at)
        view, card = _inspect_until(session, lambda _: state if (
            state := inspect_growth_build(session)).page == "catalog" else None)
        if card is None:
            return finish("blocked", "未确认打开建造列表")
    if card.page == "catalog":
        if card.hint_close_at is not None:
            session.tap(card.hint_close_at)
            view, card = _inspect_until(session, lambda _: state if (
                state := inspect_growth_build(session)).page == "catalog" and state.hint_close_at is None else None)
            if card is None:
                return finish("blocked", "建造说明尚未退出，等待重新核对报价")
        catalog_quote = _target_quote(card, target)
        tab = (card.workshop_tab if target in _WORKSHOPS else
               card.landmark_tab if target == "cottage" else card.farm_tab)
        if catalog_quote is None and tab is not None:
            session.tap(tab)
            view, card = _inspect_until(session, lambda _: state if (
                state := inspect_growth_build(session)).page == "catalog" and _target_quote(state, target) else None)
            catalog_quote = _target_quote(card, target) if card else None
        if not catalog_quote:
            return finish("blocked", "建造项目未开放、已满额或报价尚未核对")
        if not _allowed(catalog_quote, card, reserve_coins, max_cost):
            return finish("blocked", "余额、币种或预算未通过核对", catalog_quote.price)
        session.tap(catalog_quote.point)
        want = "field_placement" if target == "field" else "placement"
        view, card = _inspect_until(session, lambda _: state if (
            state := inspect_growth_build(session, selected=target)).page == want else None)
        if card is None:
            return finish("blocked", "未确认进入摆放预览", catalog_quote.price)
    if card.page != ("field_placement" if target == "field" else "placement"):
        return finish("blocked", "未发现已核对的建设界面")
    quote = _target_quote(card, target)
    if quote is None:
        return finish("blocked", "缺相同的设施预览、普通屯田币报价或有效绿勾")
    if catalog_quote is not None and catalog_quote.price != quote.price:
        return finish("blocked", "列表和摆放报价不一致", quote.price)
    if not _allowed(quote, card, reserve_coins, max_cost):
        return finish("blocked", "余额、币种或预算未通过核对", quote.price)
    target_point = _facility(session, target, preview=True) if target in _WORKSHOPS | {"cottage"} else None
    pending = _PendingBuild(target, quote, card.balance - quote.price, card.ingots, card.field_count,
                            card.field_point, session.last_frame, target_point)
    session.growth_build_pending = pending
    session.tap(quote.point)
    view, accepted = _inspect_until(session, lambda _: _purchase_receipt(session, pending))
    if accepted is None:
        return finish("pending", "已提交摆放，等待扣币和地图回执", quote.price)
    if accepted == "constructing":
        return deferred(pending)
    if accepted == "delivery_ready":
        return deliver(pending)
    if accepted == "materials_ready":
        session.growth_build_pending = replace(pending, charged=True, honor=inspect_growth_build(session).honor)
        return finish("materials_ready", "草庐已支付屯田币，下一步核对木材交付", quote.price)
    session.growth_build_pending = None
    session.log(f"新号建设{target}，实际消耗{quote.price}屯田币，元宝余额保持{pending.ingots}。")
    return finish("confirmed", "已核对余额和新设施", quote.price)
