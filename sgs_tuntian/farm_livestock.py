"""识别畜养栏位，收集已成熟产物并用现有饲料补空碗。"""

from collections import defaultdict
from dataclasses import dataclass
from math import ceil, hypot
from time import monotonic

import cv2
import numpy as np

from farm_inventory import _read_flat


_BARN_NAMES = {"sheep": "羊圈", "chicken": "鸡舍", "horse": "马厩"}
_PRODUCTS = {"sheep": "羊毛", "chicken": "鸡蛋", "horse": "马奶"}
_FEEDS = {"sheep": "羊草料", "chicken": "鸡草料", "horse": "马草料"}
_READY_ICON = {"sheep": "pen_fat", "chicken": "pen_egg", "horse": "pen_milk"}
_CHICKEN_BOWL_X = (209, 317, 425, 533, 641, 750)
_MAX_PENS = 12
_PEN_SAMPLE_SECONDS = 120.


@dataclass(frozen=True)
class PenView:
    key: tuple
    ready: tuple
    bowls: tuple
    feed: tuple | None
    stock: int | None


def _label(frame, x, right):
    # 两侧邻圈标签随圈号变化，亮色字掩膜避开半透明按钮背景。
    patch = frame[244:266, x:right]
    mask = np.min(patch, axis=2) > 145
    if not 20 <= np.count_nonzero(mask) <= 390:
        return None
    return np.packbits(mask).tobytes()


def _feed_count(vision, frame, kind):
    coin = vision._find(frame, "pen_stock_token", (443, 496, 506, 528), 0.94)
    if coin is None:
        return None
    # 数量与饲料图标整体居中，图标右沿随数字宽度移动。
    left = coin[0] + 9
    green = frame[501:522, left:526, 1].astype(np.float32)
    glyph = np.clip((236 - green) / 102, 0, 1)
    readings = {_read_flat(glyph, max_length=3, style=style) for style in ("flat", "ingots")}
    readings.discard(None)
    if readings:
        return readings.pop() if len(readings) == 1 else None
    # 饲料栏的 8 有较细的中间连笔，通用数字会与 9 接近。
    stock = _read_flat(glyph, max_length=3, style="pen_stock")
    if stock is not None or kind not in ("horse", "chicken"):
        return stock
    if not vision._find(frame, f"pen_feed_{kind}", (450, 437, 510, 496), 0.94):
        return None
    # 马料与鸡料的0在普通模板中笔形不明确，两档暗色笔画须与另一套字形表一致。
    check = _read_flat(glyph, max_length=3, style="recipe")
    if check is None:
        return None
    if all(_read_flat(np.clip((threshold - green) / 102, 0, 1), max_length=3, style="ingots") == check
           for threshold in (210, 218)):
        return check
    return None


def _angled_chicken_bowls(vision, frame, bowls, ready):
    """仅补查六个鸡位上因转向而改变轮廓的空碗。"""
    added = []
    for center in _CHICKEN_BOWL_X:
        if any(abs(x - center) < 26 for x, _ in (*ready, *bowls)):
            continue
        point = vision._find(frame, "pen_chicken_bowl", (center-32, 284, center+33, 331), .83)
        if point is None or abs(point[0] - center) > 5 or not 302 <= point[1] <= 310:
            continue
        x, y = point
        hsv = cv2.cvtColor(frame[y-8:y+15, x-13:x+14], cv2.COLOR_BGR2HSV)
        terracotta = cv2.inRange(hsv, (8, 140, 105), (21, 255, 248))
        if all(np.mean(part != 0) >= .9 for part in (terracotta[:7], terracotta[8:])):
            added.append(point)
    return tuple(added)


def inspect_pen(vision, frame):
    if frame is None or frame.shape[:2] != (540, 960):
        return None
    find = vision._find
    if not find(frame, "pen_close", (802, 111, 852, 158), 0.94):
        return None
    kind = next((name for name in _BARN_NAMES
                 if find(frame, f"pen_{name}", (435, 93, 524, 132), 0.94)), None)
    if kind is None:
        from farm_native_raster import find_sprite

        titles = {"horse": "horse_pen_title", "chicken": "animal_title_chicken", "sheep": "animal_title_sheep"}
        found = []
        for name, raster in titles.items():
            candidate = find_sprite(frame, raster, (418, 82, 543, 142),
                                    (.70, .725, .75, .775, .80), .91)
            if candidate:
                found.append((candidate[0], name))
        found.sort(reverse=True)
        if not found or len(found) > 1 and found[0][0] - found[1][0] < .08:
            return None
        kind = found[0][1]
    previous = _label(frame, 3, 86)
    following = _label(frame, 875, 958)
    if previous is None or following is None:
        return None
    key = (kind, previous, following)
    ready_area = (156, 206, 800, 282) if kind == "sheep" else (155, 291, 800, 358)
    ready = find(frame, _READY_ICON[kind], ready_area, 0.89, multiple=True)
    if kind == "horse":
        from farm_native_raster import find_sprites

        bottles = find_sprites(frame, "horse_bottle", ready_area, (.31, .325, .34, .355, .37), .75)
        ready = (*ready, *(point for _, point in bottles
                          if all(hypot(point[0]-x, point[1]-y) > 24 for x, y in ready)))
    if kind == "sheep":
        # 脸部模板靠上，收取时拖过羊身中线。
        ready = tuple((x, y + 20) for x, y in ready)
    bowls = find(frame, "pen_chicken_bowl" if kind == "chicken" else "pen_bowl",
                 (156, 284, 802, 347), 0.93, multiple=True)
    if kind == "chicken":
        bowls += _angled_chicken_bowls(vision, frame, bowls, ready)
    feed = find(frame, f"pen_feed_{kind}", (450, 437, 510, 496), 0.94)
    return PenView(key, tuple(sorted(ready)), tuple(sorted(bowls)), feed,
                   _feed_count(vision, frame, kind) if feed else None)


def _same_pen(first, second):
    if first is None or second is None or first[0] != second[0]:
        return False
    for left, right in zip(first[1:], second[1:]):
        a = np.unpackbits(np.frombuffer(left, np.uint8))
        b = np.unpackbits(np.frombuffer(right, np.uint8))
        visible = np.count_nonzero(a | b)
        if not visible or np.count_nonzero(a ^ b) > 0.14 * visible:
            return False
    return True


def _await_pen(session, accept, message, *, timeout=6.0):
    observed = None
    previous_key = None

    def matches(view):
        nonlocal observed, previous_key
        if view.screen == "full":
            raise RuntimeError("畜养操作遇到仓满，待腾仓后继续。")
        current = inspect_pen(session.vision, session.last_frame)
        if current is None or not accept(current):
            previous_key = None
            observed = None
            return False
        same = _same_pen(current.key, previous_key)
        observed = current
        previous_key = current.key
        return same

    session.expect(matches, message, timeout=timeout)
    return observed


def _waiting_points(previous, current):
    return tuple(point for point in previous
                 if any(hypot(point[0] - x, point[1] - y) < 20 for x, y in current))


def _available_feed(session, feed, stock):
    """可直接交付的草料留给车单和特殊布告，其余草料可用于生产蛋、奶或羊毛。"""
    from farm_v2_supply import protection_for

    protected = protection_for(session)
    special = getattr(getattr(session, "bulletin_material_plan", None), "requested", {})
    reserved = protected.minimum.get(feed, 0) + protected.station_direct.get(feed, 0) + special.get(feed, 0)
    return max(0, stock - reserved)


def _track_feed(session, pen, confirmed=(), *, now=None):
    """同一动物只保留一个下次用料时间。收后空碗与投喂回执可以分次到达。"""
    from farm_recipe_catalog import load_catalog
    from farm_v2_supply import remember_stock

    now = monotonic() if now is None else now
    feed = _FEEDS[pen.key[0]]
    period = load_catalog()[_PRODUCTS[pen.key[0]]].seconds
    records = getattr(session, "pen_feed_schedule", None)
    if records is None:
        records = session.pen_feed_schedule = {}
    key = next((key for key in records if key == pen.key or _same_pen(key, pen.key)), pen.key)
    slots = records.setdefault(key, {})
    before = dict(slots)
    previous_stock = getattr(session, "supply_stock", {}).get(feed)
    # 动物在固定栏位横向相隔约108像素；头像、产物和空碗的中心略有偏移。
    visible = {x for x, _ in (*pen.ready, *pen.bowls)}
    for x in visible:
        slot = min(slots, key=lambda old: abs(old - x), default=x)
        if abs(slot - x) > 34:
            slot = x
        due = slots.get(slot, now)
        slots[slot] = min(due, now) if due >= now - period else now
    for x, _ in confirmed:
        slot = min(slots, key=lambda old: abs(old - x), default=x)
        slots[slot if abs(slot - x) <= 34 else x] = now + period
    if pen.stock is not None:
        remember_stock(session, {feed: pen.stock})
        # 只清理在本栏已到期、当前无待领/待喂迹象的旧记录。
        for x, due in tuple(slots.items()):
            if due <= now and all(abs(x - other) > 34 for other in visible):
                del slots[x]
    if before != slots or (pen.stock is not None and pen.stock != previous_stock):
        session.production_demand_changed = True
        times = sorted(due for key, entries in records.items() if key[0] == pen.key[0]
                       for due in entries.values() if due >= now - period)
        if pen.stock is not None:
            available = _available_feed(session, feed, pen.stock)
            if available < len(times):
                start_by = max(now, times[available] - _feed_lead(feed, len(times) - available))
                session.workshop_next_output = min(start_by, getattr(session, "workshop_next_output", float("inf")))
        future = [due for due in slots.values() if due > now]
        if future:
            session.livestock_next_output = min(*future, getattr(session, "livestock_next_output", float("inf")))


def _feed_lead(feed, quantity):
    from farm_recipe_catalog import load_catalog

    catalog = load_catalog()
    recipe = catalog[feed]
    grow = max(catalog[item].seconds for item in recipe.inputs)
    return grow + ceil(quantity / recipe.output) * recipe.seconds


def imminent_feed_targets(session, *, horizon_seconds=None, now=None):
    """按已见空碗或投喂后的到期时间合并全场需求，给上游预留种植和制料时间。"""
    from farm_recipe_catalog import load_catalog

    now = monotonic() if now is None else now
    due_by_feed = defaultdict(list)
    catalog = load_catalog()
    for key, slots in getattr(session, "pen_feed_schedule", {}).items():
        duration = catalog[_PRODUCTS[key[0]]].seconds
        due_by_feed[_FEEDS[key[0]]].extend(due for due in slots.values() if due >= now - duration)
    result = {}
    for feed, due in due_by_feed.items():
        horizon = horizon_seconds
        if horizon is None:
            horizon = _feed_lead(feed, len(due))
        count = sum(when <= now + horizon for when in due)
        if count:
            result[feed] = count
    return result


def _publish_pen_times(session, now, *, opening=False):
    from farm_facility_patrol import publish_reviews

    publish_reviews(session, "livestock", now, opening=opening)
    # 每只动物的开工回执均可单独到期，当前栏的第一次到期不能吃掉别栏或同栏下一只。
    future = (due for slots in getattr(session, "pen_feed_schedule", {}).values()
              for due in slots.values() if due > now)
    earliest = min(future, default=float("inf"))
    session.livestock_next_output = min(session.livestock_next_output, earliest)
    session._livestock_published_review = session.livestock_next_output


def _record_pen_review(session, pen, now):
    from farm_capacity import livestock_values
    from farm_facility_patrol import remember_review

    keys = getattr(session, "pen_feed_schedule", {})
    slots = next((value for key, value in keys.items() if _same_pen(key, pen.key)), {})
    future = [due for due in slots.values() if due > now]
    active = livestock_values(session.last_frame, pen)["animals"]
    # 满栏但没见到本次投喂的动物可能先于已有计时产出。
    due = min(future, default=float("inf"))
    if active == len(future) and future:
        basis = "observed_feed"
    else:
        due = min(due, now + _PEN_SAMPLE_SECONDS)
        basis = "pen_probe"
    remember_review(session, "livestock", pen.key, _same_pen, due, basis)
    _publish_pen_times(session, now)


def _collect(session, pen):
    from farm_services import facility_should_yield
    from farm_telemetry import record_action

    unavailable = []
    swept = False
    name = _BARN_NAMES[pen.key[0]]
    for _ in range(7):
        available = tuple(point for point in pen.ready if not _waiting_points((point,), unavailable))
        if not available:
            break
        if facility_should_yield(session):
            session.facility_panel_incomplete = True
            break
        start, *others = available
        batch = bool(others) and pen.key[0] != "horse" and not swept
        targets = available if batch else (start,)
        before = session.last_frame
        if batch:
            session.drag(start, others)
            swept = True
        else:
            session.tap(start)

        def seen(item):
            return _same_pen(item.key, pen.key) and len(_waiting_points(targets, item.ready)) < len(targets)

        try:
            current = _await_pen(session, seen, "收取后未确认对应畜养产物减少。", timeout=1.8)
        except RuntimeError:
            current = _await_pen(session, lambda item: _same_pen(item.key, pen.key),
                                 "收取畜养产物后无法核对原畜养页面。", timeout=1.7)
        count = len(targets) - len(_waiting_points(targets, current.ready))
        if count:
            record_action(session, "livestock_collect", item=_PRODUCTS[pen.key[0]], quantity=count,
                          before=before, after=session.last_frame,
                          unit="confirmed_animal_slots", confidence="visual")
            session.log(f"{name}收取{count}格产物。")
        elif not batch:
            unavailable.append(start)
            session.log(f"{name}单格未确认领取，继续检查同栏其余产物。")
        pen = current
    return pen


def _feed(session, pen):
    from farm_services import facility_should_yield
    from farm_telemetry import record_action

    retry = 0
    _track_feed(session, pen)
    for _ in range(10):
        if not pen.bowls:
            return pen
        if facility_should_yield(session):
            session.facility_panel_incomplete = True
            return pen
        if not pen.feed or not pen.stock:
            reason = "无库存" if pen.stock == 0 else "饲料图标或库存未读清"
            name = _BARN_NAMES[pen.key[0]]
            session.log(f"{name}有{len(pen.bowls)}碗待喂，{reason}。")
            snapshot = session.save_snapshot(f"{pen.key[0]}_feed_unread")
            if snapshot:
                session.log(f"待喂截图 {snapshot}")
            return pen
        available = _available_feed(session, _FEEDS[pen.key[0]], pen.stock)
        if not available:
            session.log(f"{_BARN_NAMES[pen.key[0]]}有{len(pen.bowls)}碗待喂，当前草料已预留，等铡刀坊补货。")
            return pen
        targets = pen.bowls[:available]
        if retry == 1:
            targets = targets[::-1]
        shift = (0, 0, 7, -7)[retry]
        path = [(x, y + shift) for x, y in targets]
        before = session.last_frame
        session.drag(pen.feed, path)
        try:
            current = _await_pen(
                session,
                lambda item: _same_pen(item.key, pen.key) and item.stock is not None
                and item.stock < pen.stock and len(_waiting_points(targets, item.bowls)) < len(targets),
                "投喂后未同时确认空碗和饲料减少。",
                timeout=2.6,
            )
        except RuntimeError:
            current = _await_pen(session, lambda item: _same_pen(item.key, pen.key),
                                 "投喂后丢失畜养页面。")
            fed = len(targets) - len(_waiting_points(targets, current.bowls))
            if fed and current.stock is None:
                session.log(f"{_BARN_NAMES[pen.key[0]]} 有{fed}个空碗消失，饲料余量待核。")
                session.inventory_recheck = True
                return current
            if not fed and current.stock is not None and current.stock < pen.stock:
                session.log(f"{_BARN_NAMES[pen.key[0]]} 饲料已减少，空碗画面有待核对，暂停补扫。")
                _track_feed(session, current)
                session.inventory_recheck = True
                return current
            if not fed:
                retry += 1
                pen = current
                if retry < 4:
                    continue
                session.log(f"{_BARN_NAMES[pen.key[0]]} 补扫后仍有{len(pen.bowls)}碗待喂，饲料库存{pen.stock}。")
                snapshot = session.save_snapshot(f"{pen.key[0]}_feed_pending")
                if snapshot:
                    session.log(f"待喂截图 {snapshot}")
                return pen
        waiting = set(_waiting_points(targets, current.bowls))
        filled = tuple(point for point in targets if point not in waiting)
        fed = len(filled)
        if fed and current.stock is not None and pen.stock - current.stock == fed:
            from farm_recipe_catalog import load_catalog

            due = monotonic() + load_catalog()[_PRODUCTS[pen.key[0]]].seconds
            session.livestock_next_output = min(getattr(session, "livestock_next_output", float("inf")), due)
            _track_feed(session, current, filled)
            if getattr(session, "livestock_feed_only", False):
                # 饲料确实减少才提前复查仓容。若果园已到期，先回地图核容，再由正常调度决定能否入园。
                session.warehouse_clear_retry_at = 0.0
                session.allow_orchard_yield = getattr(session, "mature_continuous", False) is True
            record_action(session, "livestock_feed", item=_FEEDS[pen.key[0]], quantity=fed,
                          before=before, after=session.last_frame, stock_before=pen.stock,
                          stock_after=current.stock, unit="confirmed_filled_bowls",
                          confidence="visual")
            session.log(f"{_BARN_NAMES[pen.key[0]]} 已投喂{fed}碗，饲料{pen.stock}→{current.stock}。")
        else:
            _track_feed(session, current)
            session.inventory_recheck = True
            session.log(f"{_BARN_NAMES[pen.key[0]]} 空碗减少{fed}，饲料变化待核，稍后复查。")
            return current
        pen = current
        retry = 0
    return pen


def find_sheep_entrance(session):
    """定位普通地图上可直接点击的羊圈水槽。"""
    frame = session.last_frame
    if frame is None:
        return None
    for name in ("pen_trough_home", "pen_trough"):
        trough = session.vision._find(
            frame, name, (35, 117, 937, 447), 0.89,
            scales=(0.67, 0.75, 0.82, 0.90, 0.96, 1.0, 1.06, 1.14, 1.23, 1.34, 1.46),
        )
        if trough is None:
            continue
        x, y = trough
        if not ((x < 340 and 145 <= y <= 198) or (x < 305 and y < 130)):
            return trough
    return None


def pen_open_control(vision, frame):
    """核对畜养按钮和旁边的翻转图标；翻转只作为背景证据。"""
    find = vision._find
    hit = find(frame, "pen_open", (28, 65, 924, 412), .95, offset=(0, -1))
    if hit is not None:
        return hit
    hit = find(frame, "pen_open_context", (28, 65, 924, 412), .935)
    if hit is None:
        return None
    x, y = hit
    adjacent = find(frame, "pen_flip_context", (x+43, y-35, min(960, x+116), y+35), .935)
    if adjacent is not None and 68 <= adjacent[0]-x <= 88 and abs(adjacent[1]-y) <= 4:
        return x, y


def run_livestock(session, view):
    """找视野里的羊圈，从该圈开始沿右箭头走完一轮后回原地图。"""
    if view.screen != "map":
        return view
    session.livestock_output_read_error = True
    _publish_pen_times(session, monotonic(), opening=True)
    button = pen_open_control(session.vision, session.last_frame)
    if button is None:
        trough = find_sheep_entrance(session)
        if trough is None:
            raise RuntimeError("未核实当前地图上的羊圈入口。")
        session.tap(trough)

        def can_open(_):
            nonlocal button
            button = pen_open_control(session.vision, session.last_frame)
            return button is not None

        session.expect(can_open, "点到羊圈后未确认畜养按钮。")
    session.tap(button)
    pen = _await_pen(session, lambda current: current.key[0] == "sheep", "未打开羊圈畜养页。")
    return _run_pens(session, pen)


def _run_pens(session, pen):
    from farm_capacity import capture_panel, finish_cycle, livestock_values
    from farm_facility_patrol import FacilityPatrol, trace_panel
    from farm_services import facility_should_yield

    feed_only = getattr(session, "livestock_feed_only", False)
    if not feed_only and getattr(session, "livestock_collection_deferred", False):
        # 只喂不收时走过的栏位仍可能留有产物；仓容恢复后从实况核对一次。
        session.livestock_patrol = None
        session.livestock_collection_deferred = False
    patrol = FacilityPatrol.resume(session, "livestock")
    find = session.vision._find
    panel_index = patrol.index(pen.key, _same_pen)
    direction = patrol.direction(session, panel_index, _same_pen)
    visited = set()
    pending = patrol.empty_bowls
    previous_pending = getattr(session, "livestock_output_pending", 0)
    while panel_index not in visited and len(visited) < _MAX_PENS:
        visited.add(panel_index)
        session.facility_panel_incomplete = False
        if not patrol.has(pen.key, _same_pen) and not facility_should_yield(session):
            trace_panel(session, "livestock", pen.key, _same_pen, "before", species=pen.key[0],
                        empty_bowls=len(pen.bowls), ready=len(pen.ready), feed_stock=pen.stock)
            if feed_only:
                if pen.ready:
                    session.livestock_collection_deferred = True
            else:
                pen = _collect(session, pen)
            pen = _feed(session, pen)
            trace_panel(session, "livestock", pen.key, _same_pen, "after", species=pen.key[0],
                        empty_bowls=len(pen.bowls), ready=len(pen.ready), feed_stock=pen.stock,
                        interrupted=session.facility_panel_incomplete)
            if not session.facility_panel_incomplete:
                _record_pen_review(session, pen, monotonic())
                capture_panel(session, "livestock", pen, livestock_values)
                patrol.completed.append(pen.key)
                patrol.pending_products += len(pen.ready)
                session.livestock_output_pending = max(previous_pending, patrol.pending_products)
                pending[pen.key[0]] = pending.get(pen.key[0], 0) + len(pen.bowls)
        if patrol.closed():
            break
        if session.facility_panel_incomplete or facility_should_yield(session):
            session.livestock_patrol = patrol
            session.log(f"果园到期，畜养已核对{len(patrol.completed)}栏，返场后继续余下栏位。")
            session.tap((825, 136))
            return session.expect(lambda current: current.screen == "map", "关闭畜养后未回到屯田地图。")
        if direction == 1:
            arrow = (945, 254) if find(session.last_frame, "pen_next", (930, 237, 958, 270), .94) else None
        else:
            # 与工坊同款的左箭头，在9个实拍圈栏均可单独核实。
            arrow = find(session.last_frame, "workshop_arrow_left", (3, 241, 34, 270), .94)
        if arrow is None:
            session.livestock_patrol = patrol
            session.tap((825, 136))
            return session.expect(lambda current: current.screen == "map", "畜养切换箭头待核，关闭后未回到地图。")
        session.tap(arrow)
        pen = _await_pen(session, lambda current: not _same_pen(current.key, pen.key),
                         "切换后未识别到不同畜养栏。")
        target = patrol.index(pen.key, _same_pen)
        patrol.step(panel_index, target, direction)
        panel_index = target
        if patrol.closed():
            break
    if not patrol.closed():
        raise RuntimeError("未能确认畜养巡回闭环。")
    finish_cycle(session, "livestock")
    session.livestock_output_pending = patrol.pending_products
    session.livestock_output_read_error = False
    if patrol.pending_products:
        session.log(f"畜养本圈保留{patrol.pending_products}格仍可见的待收取产物。")
    session.log(f"畜养巡回完成，核对{len(patrol.completed)}个栏位。")
    pending_log = "、".join(f"{_BARN_NAMES[name]}{number}碗" for name, number in pending.items() if number)
    session.log(f"畜养待补喂 {pending_log}。" if pending_log else "已核对的畜栏中未识别到待喂空碗。")
    session.tap((825, 136))
    return session.expect(lambda current: current.screen == "map", "关闭畜养后未回到屯田地图。")

