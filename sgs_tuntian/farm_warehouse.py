"""按仓库画面核对小麦出售和退出，保护特殊物品。"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from pathlib import Path
from time import monotonic, time

import cv2
import numpy as np

from farm_camera import seek
from farm_v2_supply import protection_for, remember_stock


PROACTIVE_THRESHOLD = 80
TARGET_WHEAT_STOCK = 50
_SIGN_SCALES = (0.64, 0.71, 0.79, 0.87, 0.94, 1.0, 1.07, 1.15, 1.24, 1.35, 1.47, 1.58)
_BADGE_SCALES = (0.76, 0.85, 0.93, 1.0, 1.06, 1.115, 1.17, 1.27, 1.39)
_ASSETS = Path(__file__).resolve().parent / "assets"
_CLEAR_RETRY_SECONDS = 90
_RECEIPT_RETRY_SECONDS = 120
_UNCONFIRMED_SALE = object()
_UNREAD_CARGO_RESERVE_PER_SLOT = 12
_HARVEST_CAPACITY_AGE = 120
_HARVEST_CAPACITY_RECHECK = 18
_MIN_PLANNED_HARVEST = 14
_CAPACITY_EVIDENCE_INTERVAL = 120
_CAPACITY_EVIDENCE_LIMIT = 3
_WHEAT_LOOKAHEAD_SECONDS = 75
_WHEAT_EVIDENCE_AGE = 180
_MAX_WHEAT_CLEARANCE = 86
_FIELD_LOOKAHEAD_SECONDS = 30
_MAX_FIELD_LOOKAHEAD_UNITS = 45


def _accessible(point):
    if point is None:
        return False
    x, y = point
    return 30 < x < 930 and 96 < y < 447 and not (
        (x < 310 and y < 132) or (x < 340 and 145 <= y <= 199)
    )


def warehouse_map_controls(vision, frame):
    """辨认带丰字的仓库入口，避开同形状的果园建筑和明暗变化。"""
    result = {}
    find = vision._find
    for name in ("warehouse_sign_home", "warehouse_facade"):
        point = find(frame, name, (32, 86, 944, 470), 0.88, scales=_SIGN_SCALES)
        if _accessible(point):
            result["warehouse"] = tuple(map(int, point))
            break
    badge = find(frame, "full_icon", (24, 79, 940, 441), 0.87, scales=_BADGE_SCALES)
    if badge:
        result["warehouse_full"] = tuple(map(int, badge))
        candidate = (int(badge[0]), int(badge[1]) + 53)
        if "warehouse" not in result and _accessible(candidate):
            result["warehouse"] = candidate
    return result


@lru_cache(maxsize=1)
def _reference():
    path = _ASSETS / "field_atlas" / "02_strip.png"
    if not path.is_file():
        return None
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def _warehouse_direction(session, view):
    if len(view.ready) + len(view.empty) + len(view.growing) >= 2:
        return 800, 190
    from orchard_vision import orchard_growing, orchard_ripe

    if orchard_growing(session.last_frame) or orchard_ripe(session.last_frame):
        return 800, -190
    return -980, 220


def _seek_warehouse(session, view):
    from farm_field_layout import FieldAtlas

    def visible(current):
        return current.screen == "map" and "warehouse" in current.controls

    atlas = getattr(session, "_harvest_atlas", None)
    if not isinstance(atlas, FieldAtlas):
        atlas = FieldAtlas(session)
    if getattr(session, "pass_entitlement_seen", False) and atlas.locate(session.last_frame) is None:
        from farm_entry import return_to_farm_entrance

        try:
            view = return_to_farm_entrance(session, view)
            if visible(view):
                return view
        except RuntimeError:
            view = session.inspect()
            if view.screen != "map":
                raise
    try:
        positioned = atlas.goto((607, 448), view, anchor=(539, 290), tolerance=31, max_steps=6,
                                accept=visible, work_here=visible)
        if visible(positioned):
            return positioned
    except RuntimeError as error:
        session.log(f"按农田图集前往粮仓未核实入口。{error}")
    view = session.expect(lambda current: current.screen == "map", "找粮仓前未确认回到普通地图。")
    if visible(view):
        return view
    return seek(session, view, visible, purpose="仓库",
                preferred=_warehouse_direction(session, view), reference=_reference())


def _open(session, view):
    if view.screen == "full":
        session.tap_control(view, "full_dismiss", "没有识别到仓满提示关闭按钮。")
        view = session.expect(
            lambda each: each.screen in ("map", "warehouse_selected", "warehouse", "warehouse_upgrade"),
            "仓满提示关闭后没有回到地图或仓库。",
        )
    if view.screen == "warehouse_upgrade":
        session.tap_control(view, "close", "没有识别到仓库升级页的关闭按钮。")
        view = session.expect(
            lambda each: each.screen in ("map", "warehouse_selected", "warehouse"),
            "关闭升级页后没有回到地图或仓库。",
        )
    if view.screen == "map":
        if "warehouse" not in view.controls:
            view = _seek_warehouse(session, view)
        session.tap_control(view, "warehouse", "没有识别到地图上的仓库入口。")
        view = session.expect(
            lambda each: each.screen in ("warehouse_selected", "warehouse"),
            "点建筑后没有确认仓库入口。",
        )
    if view.screen == "warehouse_selected":
        session.tap_control(view, "warehouse_open", "没有识别到进入仓库按钮。")
        view = session.expect(lambda each: each.screen == "warehouse", "没有识别到仓库物品列表。")
    if view.screen != "warehouse":
        raise RuntimeError("当前页面无法确认是仓库。")
    from farm_capacity import observe_warehouse

    observe_warehouse(session, session.last_frame, view)
    _observe_capacity(session, view)
    return view


def _observe_capacity(session, view):
    from farm_crop_sale import _find, _template, remaining_capacity, sale_success_visible

    frame = getattr(session, "last_frame", None)
    if view.screen not in ("warehouse", "sale") or getattr(frame, "shape", None) != (540, 960, 3):
        return
    now = monotonic()
    if (free := remaining_capacity(frame)) is not None:
        session.warehouse_capacity_read = free, now
        return
    seen, last = getattr(session, "warehouse_capacity_evidence", (0, float("-inf")))
    save = getattr(session, "save_snapshot", None)
    if (view.screen != "warehouse" or save is None or seen >= _CAPACITY_EVIDENCE_LIMIT
            or now - last < _CAPACITY_EVIDENCE_INTERVAL):
        return
    _, title = _find(frame, _template("warehouse_title"), (440, 42, 593, 111))
    _, tab = _find(frame, _template("inventory_all_tab"), (69, 133, 200, 175))
    if title < .93 or tab < .95 or sale_success_visible(frame):
        return
    session.warehouse_capacity_evidence = seen + 1, now
    if path := save("warehouse_capacity_unread"):
        session.log(f"仓库全部页仓容未读清，已留现场截图 {path}")


def _close(session, view):
    _observe_capacity(session, view)
    session.tap_control(view, "close", "没有识别到仓库关闭按钮。")
    return session.expect(lambda each: each.screen == "map", "关闭仓库后没有回到屯田地图。")


def has_full_notice(view):
    return view.screen == "full" or view.screen == "map" and "warehouse_full" in view.controls


def warehouse_needs_clear(session, view):
    history = getattr(session, "service_history", None)
    return (getattr(session, "warehouse_needs_clear", False) or view.screen == "full"
            or has_full_notice(view) and monotonic() >= getattr(session, "warehouse_badge_refresh_at", 0.0)
            or history is not None and _UNCONFIRMED_SALE in history)


def clear_full_warehouse(session, view):
    """仓满是经营分支。报价或库存暂未核清时，保留会话并限频复查。"""
    from farm_crop_sale import remaining_capacity, WarehouseSaleDeferred, WarehouseSaleUnconfirmed

    session.warehouse_needs_clear = True
    if monotonic() < getattr(session, "warehouse_clear_retry_at", 0.0):
        return view
    session.warehouse_capacity_full_at = monotonic()
    history = getattr(session, "service_history", None)
    if history is None:
        history = getattr(session, "_warehouse_sale_state", None)
        if history is None:
            history = session._warehouse_sale_state = {}
    try:
        if _UNCONFIRMED_SALE in history:
            warehouse = _open(session, view)
            free = remaining_capacity(session.last_frame)
            view = _close(session, warehouse)
            if free is None or free < 8:
                raise WarehouseSaleUnconfirmed("前笔出售仍未核清，继续等待可用仓容。")
            history.pop(_UNCONFIRMED_SALE)
            session.log(f"已复核目前仓库有{free}格可用，恢复入库作业。")
        else:
            view = session.sell_wheat(view, confirmed_full=True)
    except RuntimeError as error:
        if type(error) not in (RuntimeError, WarehouseSaleDeferred, WarehouseSaleUnconfirmed):
            raise
        uncertain = isinstance(error, WarehouseSaleUnconfirmed)
        if uncertain:
            history[_UNCONFIRMED_SALE] = True
        paused = session.inspect()
        if paused.screen in ("warehouse", "sale"):
            paused = _close(session, paused)
        if paused.screen != "map":
            raise RuntimeError("腾仓暂停后未确认返回地图。") from error
        delay = _RECEIPT_RETRY_SECONDS if uncertain else _CLEAR_RETRY_SECONDS
        session.warehouse_clear_retry_at = monotonic() + delay
        session.log(f"腾仓本次暂缓，保留当前会话，{delay}秒后复查。{error}")
        return paused
    session.warehouse_needs_clear = False
    session.warehouse_clear_retry_at = 0.0
    session.warehouse_badge_refresh_at = monotonic() + 5
    session.warehouse_freed_for_services = True
    return view


def prepare_harvest_capacity(session, view, planned_units):
    """对已有满仓风险的整批收割，在仓库入镜时核对余量。"""
    from farm_crop_sale import remaining_capacity, WarehouseSaleDeferred, WarehouseSaleUnconfirmed

    if (type(planned_units) is not int or planned_units < _MIN_PLANNED_HARVEST or view.screen != "map"
            or "warehouse" not in view.controls or warehouse_needs_clear(session, view)):
        return view, False
    now = monotonic()
    if now - getattr(session, "warehouse_capacity_preflight_at", float("-inf")) < _HARVEST_CAPACITY_RECHECK:
        return view, False
    wanted = planned_units + 6
    recent_full = now - getattr(session, "warehouse_capacity_full_at", float("-inf")) < _HARVEST_CAPACITY_AGE
    reading = getattr(session, "warehouse_capacity_read", None)
    recent_read = reading is not None and now - reading[1] < _HARVEST_CAPACITY_AGE
    if not (recent_full or recent_read and reading[0] < wanted):
        return view, False
    if recent_read and reading[0] >= wanted and now - reading[1] < _HARVEST_CAPACITY_RECHECK:
        return view, False
    session.warehouse_capacity_preflight_at = now
    try:
        panel = _open(session, view)
    except RuntimeError as error:
        current = session.inspect()
        if type(error) is not RuntimeError or current.screen != "map":
            raise
        session.log(f"收割前仓位快查待复核。{error}")
        return current, True
    free = remaining_capacity(session.last_frame)
    if free is None or free >= wanted:
        return _close(session, panel), True
    session.wait(.14)
    panel = session.inspect()
    if panel.screen == "map":
        return panel, True
    if panel.screen != "warehouse":
        raise RuntimeError("收割前复核仓位时未确认原仓库页面。")
    if remaining_capacity(session.last_frame) != free:
        return _close(session, panel), True
    session.log(f"收割前核实仓库余{free}格，本手势计划入库{planned_units}份，尝试为整批预留{wanted}格。")
    try:
        return sell_wheat(session, panel, reserve_space=wanted), True
    except (WarehouseSaleDeferred, WarehouseSaleUnconfirmed) as error:
        if isinstance(error, WarehouseSaleUnconfirmed):
            history = getattr(session, "service_history", None)
            if history is None:
                history = getattr(session, "_warehouse_sale_state", None)
                if history is None:
                    history = session._warehouse_sale_state = {}
            history[_UNCONFIRMED_SALE] = True
            session.warehouse_needs_clear = True
            session.warehouse_clear_retry_at = monotonic() + _RECEIPT_RETRY_SECONDS
        current = session.inspect()
        if current.screen in ("warehouse", "sale"):
            current = _close(session, current)
        if current.screen != "map":
            raise RuntimeError("收割前仓位核对后未回到屯田地图。") from error
        session.log(f"本次收割前未能安全腾出更多仓位。{error}")
        return current, True


def check_wheat(session, view):
    """轮次之间核对库存，超过阈值时把小麦留到目标数量。"""
    if view.screen == "map" and "warehouse" not in view.controls:
        view = _seek_warehouse(session, view)
    return sell_wheat(session, view, threshold=PROACTIVE_THRESHOLD)


def read_visible_crop_stock(session, view):
    """给工坊补齐可见的原料现货，仓库须已经在当前画面，整次只读。"""
    from farm_crop_sale import _CROPS, stocks

    if view.screen != "map" or "warehouse" not in view.controls:
        return view
    try:
        panel = _open(session, view)
    except RuntimeError as error:
        current = session.inspect()
        if type(error) is not RuntimeError or current.screen != "map":
            raise
        session.log(f"工坊前原料快查待复核。{error}")
        return current
    observed = {_CROPS[key]: stock.count for key, stock in stocks(session.last_frame).items()
                if stock.count is not None}
    if observed:
        session.workshop_raw_stock_verified = set(observed)
        remember_stock(session, observed)
        session.log("工坊前读取仓库原料库存 " + "、".join(f"{name}{count}" for name, count in observed.items()) + "。")
    return _close(session, panel)


def _same_wheat_preview(view, stock):
    return (view.screen == "sale" and {"wheat_row", "sale_confirm"} <= view.controls.keys()
            and view.wheat_count == stock)


def _half_quantities(stock):
    return {count for count in (stock // 2, (stock + 1) // 2) if count > 0}


def _closer_half(stock, target):
    return any(abs(stock - amount - target) < abs(stock - target)
               for amount in _half_quantities(stock))


def _default_wheat_offer(session, view, stock):
    from farm_crop_sale import verified_wheat_quote

    if view.screen != "sale":
        session.tap_control(view, "wheat_row", "仓库列表没有确认小麦图标。")
    previous = None
    defaults = _half_quantities(stock)

    def ready(current):
        nonlocal previous
        if not _same_wheat_preview(current, stock):
            previous = None
            return False
        amount = verified_wheat_quote(session.last_frame, stock, expected_amounts=defaults)
        stable = amount in defaults and amount == previous
        previous = amount
        return stable

    from farm_crop_sale import WarehouseSaleDeferred

    try:
        current = session.expect(ready, f"未同时核对库存{stock}的小麦默认半量与收益，未出售。", timeout=4)
    except RuntimeError as error:
        if type(error) is not RuntimeError or session.inspect().screen not in ("warehouse", "sale"):
            raise
        raise WarehouseSaleDeferred(str(error)) from error
    return current, previous


def sell_excess_wheat(session, view, *, target_stock=TARGET_WHEAT_STOCK):
    """用默认半量出售，把仓库中的小麦留在目标附近。"""
    return sell_wheat(session, view, threshold=target_stock + 1, target_stock=target_stock)


def _full_sale_reserve(session):
    """驿站刚核实仍缺料时，按实拍最大样本给每个未明货箱另留余量。"""
    if not getattr(session, "station_checked_current_shortage", False):
        return None
    if getattr(session, "station_panel_status", None) not in ("shortage", "load"):
        return None
    cargo = getattr(session, "station_demand", None)
    total, read = getattr(cargo, "total_slots", None), getattr(cargo, "recognized_slots", None)
    if type(total) is not int or type(read) is not int or not 0 <= read < total:
        return None
    return (total - read) * _UNREAD_CARGO_RESERVE_PER_SLOT


def _imminent_crop(history, now, *, ready_at=None, horizon=_WHEAT_LOOKAHEAD_SECONDS):
    if history.state == "ripe" and history.read_at is not None and 0 <= now - history.read_at <= _WHEAT_EVIDENCE_AGE:
        pending_harvest = (history.action == "harvest" and history.action_at is not None
                           and history.action_at >= history.read_at
                           and history.outcome not in ("not_swept", "swept_failed"))
        return None if pending_harvest else now
    ready_at = history.ready_at if ready_at is None else ready_at
    if (history.state == "growing" and history.action == "sow" and history.outcome in ("confirmed", "late_verified")
            and ready_at is not None and history.planted_at is not None and history.planted_at <= min(now, ready_at)
            and now - _WHEAT_EVIDENCE_AGE <= ready_at <= now + horizon):
        return max(now, ready_at)
    return None


def planned_harvest_units(session, field, observed):
    """将当前视野和本片账本中已核实的普通地到期数量按格号合并。"""
    from farm_crop_sale import _CROPS
    from farm_recipe_catalog import load_catalog

    visible_units = sum(observed.values())
    ledger = getattr(session, "world_ledger", None)
    if ledger is None:
        return visible_units
    units = dict(observed)
    now = time()
    secondary = getattr(session, "secondary_plots", {})
    catalog = load_catalog()
    for key, geometry in ledger.geometry.items():
        if geometry.field != field or geometry.kind != "ordinary" or geometry.world in units:
            continue
        history = ledger.history[key]
        recipe = catalog.get(_CROPS.get(history.crop))
        if recipe is None:
            continue
        growth = secondary.get(geometry.world)
        if growth is not None and growth.crop != history.crop:
            growth = None
        due = getattr(growth, "due_wall", None)
        if _imminent_crop(history, now, ready_at=due, horizon=_FIELD_LOOKAHEAD_SECONDS) is None:
            continue
        per_plot = getattr(growth, "yield_count", None) or recipe.output
        if type(per_plot) is int and per_plot > 0:
            units[geometry.world] = per_plot
    return max(visible_units, min(_MAX_FIELD_LOOKAHEAD_UNITS, sum(units.values())))


def _wheat_clearance_lookahead(session, attempt):
    """只用已登记的普通小麦格，为满仓手势和下一片到期田预留。"""
    ledger = getattr(session, "world_ledger", None)
    if ledger is None:
        return None
    planned = {ledger.by_world.get(site) for site in attempt.planned}
    if not planned or any(key not in ledger.geometry or ledger.geometry[key].kind != "ordinary" for key in planned):
        return None
    active_fields = {ledger.geometry[key].field for key in planned}
    if len(active_fields) != 1:
        return None
    now = time()
    active = next(iter(active_fields))
    failed = {ledger.by_world.get(site) for site in attempt.known_failed}
    touched = {ledger.by_world.get(site) for site in attempt.touched}
    done = {ledger.by_world.get(site) for site in (*attempt.confirmed, *attempt.effect_seen)}
    remain = sum(ledger.history[key].state != "empty" and (
        key in failed or key not in touched and ledger.history[key].state == "ripe" and ledger.history[key].crop == "wheat"
        and _imminent_crop(ledger.history[key], now) is not None
    ) for key in planned - done)
    upcoming = {}
    for key, geometry in ledger.geometry.items():
        if geometry.field == active or geometry.kind != "ordinary":
            continue
        history = ledger.history[key]
        ready = _imminent_crop(history, now) if history.crop == "wheat" else None
        if ready is not None:
            upcoming.setdefault(geometry.field, []).append(ready)
    next_field = min(upcoming, key=lambda field: (min(upcoming[field]), -len(upcoming[field]), field), default=None)
    if next_field is None:
        return None
    return remain, len(upcoming[next_field])


def _full_harvest_attempt(session):
    attempt = getattr(session, "last_plot_operation", None)
    if (attempt is not None and attempt.action == "harvest" and "仓满" in attempt.reason
            and 0 <= monotonic() - attempt.started <= 120):
        return attempt
    return None


def _clearance_target(session):
    """用本次被仓满打断的农田手势估计还需要的仓位。"""
    attempt = _full_harvest_attempt(session)
    if attempt is None:
        return 12
    from farm_crop_sale import _CROPS
    from farm_recipe_catalog import load_catalog

    item = load_catalog().get(_CROPS.get(attempt.crop))
    expected = len(attempt.planned) * max(1, item.output if item else 1)
    current = min(60, max(12, expected + 6))
    if attempt.crop == "wheat" and (lookahead := _wheat_clearance_lookahead(session, attempt)) is not None:
        remain, next_batch = lookahead
        target = min(_MAX_WHEAT_CLEARANCE, remain + next_batch + 6)
        if target > current:
            session.log(f"满仓腾位计划，本片已证余{remain}格，下一片预计到期{next_batch}格，预留目标{target}格。")
            return target
    return current


def _repeat_wheat_floor(session, stock, minimum):
    if getattr(session, "station_manifest_verified", None) is not True:
        return None
    board = getattr(session, "bulletin_material_plan", None)
    if board is None:
        return None
    unknown = getattr(board, "reservation_unknown_quantity", None)
    if unknown is None and board.reservations_complete:
        unknown = 0
    if type(unknown) is not int or unknown < 0:
        return None
    fresh = protection_for(session, stock={"小麦": stock})
    if not fresh.station_known:
        return None
    floor = fresh.protected.get("小麦", 0) + board.requested.get("小麦", 0) + unknown
    return max(minimum, floor)


def _read_repeat_wheat(session, view, stock, clearance, expected_free):
    from farm_crop_sale import remaining_capacity

    latest, previous = view, None

    def checked(current):
        nonlocal latest, previous
        latest = current
        free = remaining_capacity(session.last_frame) if current.screen == "warehouse" else None
        known = (free is not None and current.wheat_count == stock and 0 < free < clearance
                 and (expected_free is None or free == expected_free))
        stable = known and previous == free
        previous = free if known else None
        return stable

    try:
        session.expect(checked, "复核第二笔小麦报价前，仓位或库存未稳定。", timeout=1.8, delay=.18)
    except RuntimeError as error:
        if type(error) is not RuntimeError or latest.screen not in ("warehouse", "sale", "map"):
            raise
        return latest, None
    return latest, previous


def sell_wheat(session, view, *, confirmed_full=False, threshold=None, target_stock=TARGET_WHEAT_STOCK,
               reserve_space=None):
    """清理确认仓满的库存，或检查可见仓库的小麦是否达到主动出售阈值。"""
    full = confirmed_full or view.screen == "full" or (
        view.screen == "map" and "warehouse_full" in view.controls
    )
    reserving = not full and reserve_space is not None
    if not full and not reserving and threshold is None:
        raise RuntimeError("没有确认仓满，也没有提供主动出售阈值。")
    if not full and view.screen == "map" and "warehouse" not in view.controls:
        # 主动检查在出现在视野中的仓库进行，避免打断小麦节奏。
        return view

    if view.screen != "sale":
        view = _open(session, view)
    from farm_crop_sale import (remaining_capacity, sell_ordinary_crop, stocks, wheat_exhausted,
                                WarehouseSaleDeferred, WarehouseSaleUnconfirmed, _CROPS)
    from farm_telemetry import checkpoint, record_action

    clearance = _clearance_target(session) if full else reserve_space if reserving else 0
    free = remaining_capacity(session.last_frame) if full or reserving else None
    if reserving and free is None:
        return _close(session, view)
    if free is not None and free >= clearance:
        session.log(f"仓库已复核有{free}格可用，恢复收货。")
        return _close(session, view)

    wheat_only = getattr(session, "wheat_only", False)
    before = view.wheat_count
    available = {_CROPS[item.key]: item.count for item in stocks(session.last_frame).values()
                 if item.count is not None}
    if before is not None:
        available["小麦"] = before
    remember_stock(session, available)
    observed = protection_for(session)
    unread_reserve = _full_sale_reserve(session) if full and not observed.station_known else None
    if not observed.station_known and unread_reserve is None:
        view = _close(session, view)
        if free is not None and free >= 12:
            session.log(f"已核实仓库余{free}格，先用现有空间收取。")
            return view
        if full:
            from farm_services import request_station_manifest_recheck

            request_station_manifest_recheck(session)
            raise WarehouseSaleDeferred("仓满且驿站货单待核，先复查驿站再判断哪些物资可卖。")
        return view
    bulletin = getattr(session, "bulletin_material_plan", None)
    protected = Counter(observed.protected) + Counter(bulletin.requested if bulletin else {})
    if (full or reserving) and (not wheat_only or getattr(session, "pass_entitlement_seen", False)):
        if reserving:
            protected["小麦"] = max(protected.get("小麦", 0), target_stock)
        try:
            return _close(session, sell_ordinary_crop(session, view, protected=protected,
                                                       unread_reserve=unread_reserve, preflight=reserving))
        except WarehouseSaleDeferred as error:
            if free is None or free < 8:
                raise
            session.log(f"已核实仓库有{free}格可用，先继续收获。{error}")
            return _close(session, session.inspect())
    minimum = protected.get("小麦", 0)
    if unread_reserve is not None:
        minimum = max(minimum, observed.targets.get("小麦", 0)) + unread_reserve
    minimum += getattr(bulletin, "reservation_unknown_quantity", None) or 0
    rolling = getattr(getattr(session, "v2_supply_plan", None), "safety", {})
    target_stock = max(target_stock, observed.targets.get("小麦", 0), rolling.get("小麦", 0), minimum)
    if not full and not reserving and (before is None or before < threshold):
        displayed = "读取不确定" if before is None else str(before)
        session.log(f"主动核对小麦库存{displayed}，本次未出售。")
        return _close(session, view)

    if reserving:
        minimum = target_stock
        if before is None or before // 2 < minimum:
            return _close(session, view)

    if full and free is not None and free >= 12:
        return _close(session, view)

    if full and (before is None or before <= minimum):
        raise WarehouseSaleDeferred("纯麦模式仓已满，当前没有可核实的超额小麦。")

    required = full
    first_clearance = None
    while required or reserving or _closer_half(before, target_stock):
        try:
            view, amount = _default_wheat_offer(session, view, before)
        except WarehouseSaleDeferred:
            if first_clearance is None:
                raise
            current = session.inspect()
            return current if current.screen == "map" else _close(session, current)
        wanted = before - amount
        if wanted < minimum:
            if first_clearance is not None:
                return _close(session, view)
            if required:
                _close(session, view)
                raise WarehouseSaleDeferred("仓满但默认半量会侵占小麦预留，已暂停出售。")
            return _close(session, view)
        if not (required or reserving) and abs(wanted - target_stock) >= abs(before - target_stock):
            return _close(session, view)
        previous_space = remaining_capacity(session.last_frame)
        source = session.last_frame.copy()
        marker = checkpoint(session)
        session.tap_control(view, "sale_confirm", "没有确认小麦出售按钮。")

        def sold(current):
            if current.screen not in ("warehouse", "sale"):
                return False
            if current.wheat_count is not None:
                return current.wheat_count == wanted
            if wanted == 0 and wheat_exhausted(session.last_frame):
                return True
            return (previous_space is not None
                    and remaining_capacity(session.last_frame) == previous_space + amount)

        try:
            after = session.expect(sold, "未核对到小麦库存或仓容准确变化，已停止，避免重复出售。")
        except RuntimeError as error:
            getattr(session, "supply_stock", {}).pop("小麦", None)
            record_action(session, "sale", item="小麦", before=source, after=session.last_frame,
                          stock_before=before, confidence="pending", reason="stock_not_confirmed", since=marker)
            raise WarehouseSaleUnconfirmed(str(error)) from error
        record_action(session, "sale", item="小麦", quantity=amount, before=source, after=session.last_frame,
                      stock_before=before, stock_after=after.wheat_count, since=marker, unit="份",
                      extra={"quoted_coins": amount * 2},
                      evidence={"capacity_confirmed": after.wheat_count is None})
        remember_stock(session, {"小麦": wanted})
        label = ("仓满二次清理" if first_clearance is not None else "仓满清理" if required
                 else "预留收割仓位" if reserving else "主动清理")
        confirmed_by = "，已用仓容变化核实" if after.wheat_count is None and wanted else ""
        session.log(f"{label}已用默认半量出售小麦{amount}，换取{amount * 2}屯田币，库存{wanted}{confirmed_by}。")
        capacity = remaining_capacity(session.last_frame) if required or reserving else None
        if reserving:
            return _close(session, after)
        if required:
            expected_free = previous_space + amount if previous_space is not None else None
            possible_shortfall = capacity if capacity is not None else expected_free
            if (first_clearance is None and after.wheat_count == wanted and _full_harvest_attempt(session)
                    and possible_shortfall is not None and 0 < possible_shortfall < clearance
                    and (floor := _repeat_wheat_floor(session, wanted, minimum)) is not None
                    and any(wanted - half >= floor for half in _half_quantities(wanted))):
                after, confirmed_free = _read_repeat_wheat(session, after, wanted, clearance, expected_free)
                if confirmed_free is not None:
                    session.log(f"满仓收割目标{clearance}格，已核仓余{confirmed_free}格和小麦{wanted}份，复核第二笔默认半量，至少保留{floor}份。")
                    view, before, minimum, first_clearance = after, wanted, floor, confirmed_free
                    continue
            return after if after.screen == "map" else _close(session, after)
        if after.wheat_count is None or not _closer_half(wanted, target_stock):
            return _close(session, after)
        view = _open(session, _close(session, after)) if after.screen == "sale" else after
        before = wanted
        required = False
    return _close(session, view)

