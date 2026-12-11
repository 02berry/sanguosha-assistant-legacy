"""巡查工坊，有队列空位时先排产，再收取成品。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

from farm_camera import seek_landmark


Point = tuple[int, int]
_PLATES = (277, 359, 440, 522, 604, 686)
_MAP_SCALES = (0.79, 0.87, 0.94, 1.0, 1.06, 1.13, 1.23, 1.35, 1.47)
_ASSETS = Path(__file__).resolve().parent / "assets" / "vision"
_MAX_WORKSHOPS = 26
_WORKSHOP_SAMPLE_SECONDS = 90.


@lru_cache(maxsize=45)
def _template(name, scale):
    path = _ASSETS / f"workshop_{name}.png"
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if scale != 1.0:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    return image


def _matches(frame, name, bounds, threshold, *, scales=(1.0,), multiple=False):
    x0, y0, x1, y1 = bounds
    area = frame[y0:y1, x0:x1]
    candidates = []
    for scale in scales:
        needle = _template(name, scale)
        height, width = needle.shape[:2]
        if area.shape[0] < height or area.shape[1] < width:
            continue
        response = cv2.matchTemplate(area, needle, cv2.TM_CCOEFF_NORMED)
        if multiple:
            dilated = cv2.dilate(response, np.ones((9, 9), np.uint8))
            ys, xs = np.nonzero((response >= threshold) & (response == dilated))
        else:
            _, value, _, (x, y) = cv2.minMaxLoc(response)
            if value < threshold:
                continue
            xs, ys = [x], [y]
        candidates.extend(
            (float(response[y, x]), (int(x0 + x + width // 2), int(y0 + y + height // 2)))
            for x, y in zip(xs, ys)
        )
    results = []
    for value, point in sorted(candidates, reverse=True):
        if all(abs(point[0] - old[0]) > 22 or abs(point[1] - old[1]) > 22 for _, old in results):
            results.append((value, point))
    return results


def _entrance(frame):
    bounds = (26, 64, 937, 459)
    for building, threshold in (("map_cutter_live", .87), ("map_cutter", .87), ("map_cutter_producing", .90),
                                ("map_cutter_base", .93), ("map_mill", .87), ("map_bean", .87), ("map_brew", .87)):
        matches = _matches(frame, building, bounds, threshold, scales=_MAP_SCALES, multiple=True)
        for _, (x, y) in matches:
            if x >= 337 or y >= 208:
                return x, y
    # 从果园返回的实拍视角中，酒缸比常用尺度小，仍能独立确认酒坊入口。
    for _, (x, y) in _matches(frame, "map_brew", bounds, .90, scales=(.76,), multiple=True):
        if x >= 337 or y >= 208:
            return x, y
    return None


def _selected_button(frame):
    matches = _matches(frame, "entry", (12, 64, 890, 444), 0.94, multiple=True)
    for _, (x, y) in matches:
        clip = (x + 42, max(0, y - 31), x + 116, min(540, y + 31))
        if _matches(frame, "flip", clip, 0.89):
            return x, y
    return None


@dataclass(frozen=True)
class WorkshopView:
    close: Point
    previous: Point | None
    identity: tuple[np.ndarray, ...]
    products: tuple[Point, ...]
    boxes: tuple[Point, ...]
    recipes: tuple[Point, ...]
    running: bool = False
    following: Point | None = None
    progress_near_end: bool = False


def _glyphs(frame, bounds):
    x0, y0, x1, y1 = bounds
    crop = frame[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return gray > 197


def _same_building(left, right):
    for a, b in zip(left, right):
        overlap = np.count_nonzero(a | b)
        if overlap and np.count_nonzero(a ^ b) / overlap > 0.21:
            return False
    return True


def workshop_shortage(frame):
    """只识别由工坊原料不足弹出的购买窗，返回右上的关闭点。"""
    if frame is None:
        return None
    title = _matches(frame, "shortage_title", (295, 91, 433, 132), 0.94)
    text = _matches(frame, "shortage_text", (348, 148, 610, 196), 0.94)
    return (721, 114) if title and text else None


def inspect_workshop(frame):
    strip = np.median(frame[181:193, 367:406], axis=(0, 1))
    if float(np.linalg.norm(strip - [156, 138, 156])) > 28:
        return None
    close = _matches(frame, "close", (709, 134, 905, 199), 0.91)
    previous = _matches(frame, "arrow_left", (4, 246, 31, 273), 0.90)
    next_button = _matches(frame, "arrow_right", (926, 246, 960, 273), 0.90)
    if not close or not (previous or next_button):
        return None

    identity = (
        _glyphs(frame, (25, 249, 109, 268)),
        _glyphs(frame, (386, 184, 574, 212)),
        _glyphs(frame, (850, 249, 938, 268)),
    )
    if np.count_nonzero(identity[1]) < 50:
        return None

    products = []
    for x in _PLATES:
        item_area = cv2.cvtColor(frame[92:126, x - 21:x + 22], cv2.COLOR_BGR2GRAY)
        if np.count_nonzero(item_area > 116) >= 360:
            products.append((x, 123))

    matched_boxes = _matches(frame, "empty_box", (229, 245, 826, 329), 0.92, multiple=True)
    boxes = tuple(sorted(point for _, point in matched_boxes))

    row = frame[398, 182:779].astype(np.int16)
    cream = (row[:, 2] > 220) & (row[:, 1] > 200) & (row[:, 0] > 140)
    bright_x = np.flatnonzero(cream) + 182
    recipes = ()
    if len(bright_x) > 60 and abs((int(bright_x[0]) + int(bright_x[-1])) / 2 - 479.5) < 12:
        width = int(bright_x[-1]) - int(bright_x[0]) + 1
        count = round((width - 12) / 91.8)
        if 1 <= count <= 6 and abs(width - (count * 91.8 + 12)) < 12:
            recipes = tuple(
                (round(479.5 + (index - (count - 1) / 2) * 91.8), 435)
                for index in range(count)
            )
    previous_point = previous[0][1] if previous else None
    running_match = (_matches(frame, "running_capacity", (126, 202, 346, 251), .94)
                     or _matches(frame, "running", (126, 209, 346, 245), .92))
    near_end = False
    if running_match:
        # 钟面右侧是青色进度。只用它提前抽查，不把像素比例换算成精确秒数。
        x = running_match[0][1][0]
        b, g, r = np.moveaxis(frame[333:342, x-37:x+53].astype(np.int16), 2, 0)
        cyan = (b > r + 35) & (g > r + 35) & (g > 120)
        near_end = np.count_nonzero(cyan[:, :5]) >= 18 and np.count_nonzero(cyan[:, 70:74]) >= 12
    following = next_button[0][1] if next_button else None
    return WorkshopView(close[0][1], previous_point, identity, tuple(products), boxes, recipes,
                        bool(running_match), following, near_end)


def _wait_result(session, evaluate, error, *, timeout=3.5):
    result = None

    def check(view):
        nonlocal result
        result = evaluate(view, session.last_frame)
        return result is not None

    session.expect(check, error, timeout=timeout)
    return result


def _opened(view, frame):
    if view.screen == "full":
        return "full", view
    panel = inspect_workshop(frame)
    return ("panel", panel) if panel is not None else None


def _close(session, panel):
    session.tap(panel.close)
    return session.expect(lambda each: each.screen == "map", "关闭工坊后没有回到屯田地图。")


def _leave_on_full(session, full):
    session.warehouse_needs_clear = True
    session.tap_control(full, "full_dismiss", "没有识别到工坊的仓满提示关闭按钮。")
    scene, data = _wait_result(
        session,
        lambda view, frame: ("map", view) if view.screen == "map" else _opened(view, frame)
        if view.screen != "full" else None,
        "关闭仓满提示后无法确认地图或工坊。",
    )
    session.workshop_output_after_full = len(data.products) if scene == "panel" else 0
    session.log("工坊取货时仓库已满，暂停工坊巡查。")
    return data if scene == "map" else _close(session, data)


def _collect(session, panel):
    from farm_services import facility_should_yield
    from farm_telemetry import record_action

    collected = 0
    unavailable = set()
    for attempt in range(len(_PLATES) + 2):
        available = tuple(point for point in panel.products if point not in unavailable)
        if not available:
            break
        if facility_should_yield(session):
            session.facility_panel_incomplete = True
            break
        old = panel
        panel_before = session.last_frame
        path = available if attempt % 2 == 0 else available[::-1]
        start, *others = path
        batch = bool(others) and attempt < 2
        targets = set(available) if batch else {start}

        def same_panel(view, frame):
            seen = _opened(view, frame)
            if seen and (seen[0] == "full" or _same_building(old.identity, seen[1].identity)):
                return seen
            return None

        def feedback(view, frame):
            seen = same_panel(view, frame)
            if seen and (seen[0] == "full" or targets.difference(seen[1].products)):
                return seen
            return None

        if batch:
            session.drag(start, others)
        else:
            session.tap(start)
        try:
            state, current = _wait_result(session, feedback, "工坊取货后未确认对应取餐盘清空。", timeout=1.55)
        except RuntimeError:
            state, current = _wait_result(session, same_panel, "收取工坊产物后无法核对原工坊页面。", timeout=1.6)
        if state == "full":
            return _leave_on_full(session, current), None
        panel = current
        removed = targets.difference(panel.products)
        if removed:
            collected += len(removed)
            record_action(session, "workshop_collect", quantity=len(removed), before=panel_before,
                          after=session.last_frame, unit="confirmed_output_slots",
                          extra={"item_identity": "not_read"}, confidence="visual")
        elif not batch:
            unavailable.add(start)
    if collected:
        session.log(f"工坊横扫收取{collected}盘产物。")
    if panel.products:
        session.log(f"本坊仍有{len(panel.products)}盘未核实收取，记录待复查并继续下一座。")
    return None, panel


def _observe_recipe_inputs(session, panel, point, requirements):
    from farm_workshop_materials import read_ingredients, visible_recipe_detail

    def same_panel(frame):
        candidate = inspect_workshop(frame)
        return candidate if candidate is not None and _same_building(panel.identity, candidate.identity) else None

    initial = same_panel(session.last_frame)
    if initial is None or point not in initial.recipes or any(
            visible_recipe_detail(session.last_frame, card) for card in panel.recipes):
        raise RuntimeError("读取工坊原料前未确认无浮层的原工坊页面。")

    session.tap(point)
    previous_counts = {}

    def verified(_, frame):
        nonlocal previous_counts
        counts = read_ingredients(frame, point, requirements) if same_panel(frame) is not None else {}
        stable = {item: count for item, count in counts.items() if previous_counts.get(item) == count}
        previous_counts = counts
        return stable or None

    try:
        counts = _wait_result(session, verified, "配方详情没有读到稳定的原料库存。", timeout=1.6)
    except RuntimeError:
        counts = {}

    def closed(_, frame):
        candidate = same_panel(frame)
        if candidate is not None and candidate.recipes == panel.recipes and not any(
                visible_recipe_detail(frame, card) for card in panel.recipes):
            return candidate
        return None

    current = session.last_frame
    if same_panel(current) is not None and any(visible_recipe_detail(current, card) for card in panel.recipes):
        # 工坊标题正下方为留白，避开显示详情时出现的放大镜、加号及生产格。
        session.tap((480, 227))
    clean = _wait_result(session, closed, "读原料后未确认配方详情关闭，暂停工坊操作。", timeout=1.65)
    return clean, counts


def _enqueue(session, panel, reservations, inventory=None, *, unavailable=None):
    from farm_facility_patrol import remember_review
    from farm_recipe_stock import read_recipe_stocks
    from farm_services import facility_should_yield
    from farm_telemetry import record_action
    from farm_v22_demand import observe_idle_workshop
    from farm_workshop_supply import SupplyPlan

    queued = 0
    announced = set()
    probed = set()
    if unavailable is None:
        unavailable = set()
    material = getattr(session, "bulletin_material_plan", None)
    plan = SupplyPlan(session.last_frame, panel.recipes, reservations, material=material, inventory=inventory,
                      station=getattr(session, "station_demand", None), session=session)
    if not panel.running and any(plan.pending):
        observe_idle_workshop(session, panel.identity)
    while len(panel.products) < len(_PLATES) and panel.boxes and panel.recipes and queued < 6:
        session.wait(0)
        if facility_should_yield(session):
            session.facility_panel_incomplete = True
            break
        stocks = read_recipe_stocks(session.last_frame, panel.recipes)
        recipe_index = plan.choose(stocks, unavailable)
        probe = next((index for index in plan.stock_probes if plan.points[index] not in probed), None)
        if probe is not None:
            name = plan.names[probe]
            point = plan.points[probe]
            probed.add(point)
            panel, counts = _observe_recipe_inputs(session, panel, point, plan.recipes[name].inputs)
            if counts:
                plan.inventory.update(counts)
                verified = getattr(session, "workshop_raw_stock_verified", ()) or ()
                session.workshop_raw_stock_verified = set(verified) | counts.keys()
                values = "、".join(f"{item}{count}" for item, count in counts.items())
                session.log(f"工坊配方已核实{name}原料库存。{values}。")
            continue
        if recipe_index is None:
            if not panel.running and not any(plan.pending) and plan.restart_recipe is not None:
                observe_idle_workshop(session, panel.identity, plan.restart_recipe)
            if plan.blocked:
                session.log(f"工坊本轮待补货。{'、'.join(plan.blocked)}。")
            elif any(stock is None for stock in stocks):
                session.log("有配方的库存未读清，本次只安排已核实的短缺项。")
            elif not panel.running:
                session.log("工坊空闲，本轮没有原料和库存均可核实的可排配方。")
            break
        if newly_skipped := tuple(reason for reason in plan.skipped_lower_stock if reason not in announced):
            announced.update(newly_skipped)
            session.log(f"工坊按现货顺延。{'、'.join(newly_skipped)}。")
        recipe = panel.recipes[recipe_index]
        name = plan.names[recipe_index] or f"第{recipe_index + 1}种配方"
        before = panel
        panel_before = session.last_frame

        def feedback(view, frame, *, allow_pending=False):
            shortage = workshop_shortage(frame)
            if shortage is not None:
                return "shortage", shortage
            seen = _opened(view, frame)
            if seen is None or seen[0] == "full":
                return seen
            candidate = seen[1]
            if _same_building(before.identity, candidate.identity):
                if len(candidate.boxes) < len(before.boxes):
                    return seen
                if allow_pending:
                    return "pending", candidate
            return None

        session.drag(recipe, [before.boxes[0]])
        try:
            state, result = _wait_result(session, feedback, "工坊队列没有确认新增生产。", timeout=2.0)
        except RuntimeError:
            state, result = _wait_result(
                session, lambda view, frame: feedback(view, frame, allow_pending=True),
                "拖配方后无法确认原工坊或已知提示，已暂停工坊巡查。", timeout=1.4,
            )
        if state == "pending":
            panel = result
            unavailable.add(recipe)
            # 自然出餐可能在入队的同时腾出一个空位。保留可能消耗，避免下一笔突破库存保护。
            plan.hold_inputs(recipe_index)
            session.inventory_recheck = True
            session.log(f"{name}入队未获回执，本轮跳过并检查下一配方。")
            continue
        if state == "full":
            return _leave_on_full(session, result), None
        if state == "shortage":
            session.tap(result)
            panel = _wait_result(
                session,
                lambda _, frame: candidate if (
                    (candidate := inspect_workshop(frame)) is not None
                    and _same_building(before.identity, candidate.identity)
                ) else None,
                "关闭购买提示后没有确认回到原工坊。",
            )
            unavailable.add(recipe)
            session.inventory_recheck = True
            session.log(f"{name}原料不足，已关闭购买提示并跳过此配方。")
            continue
        panel = result
        plan.add(recipe_index)
        observe_idle_workshop(session, panel.identity)
        item = plan.names[recipe_index] or ("面粉" if plan.flour[recipe_index] else None)
        name = item or f"第{recipe_index + 1}种配方"
        product = plan.recipes.get(item)
        if product and product.seconds and panel.running and not before.running:
            due = monotonic() + product.seconds
            remember_review(session, "workshop", panel.identity, _same_building, due, "observed_start")
            session.workshop_next_output = min(getattr(session, "workshop_next_output", float("inf")), due)
        record_action(session, "workshop_enqueue", item=item, quantity=1, before=panel_before,
                      after=session.last_frame, stock_before=stocks[recipe_index], unit="batches",
                      extra={"expected_output": product.output if product else None,
                             "inputs_per_batch": dict(product.inputs or {}) if product else None},
                      confidence="visual")
        session.log(f"{name}现货{stocks[recipe_index]}，本坊在制和排队共{plan.pending[recipe_index]}盘。")
        queued += 1
    plan.reserve()
    if queued:
        session.log(f"工坊确认加入{queued}项生产。")
    return None, panel


def _process_panel(session, panel, reservations, inventory):
    if panel.running:
        from farm_v22_demand import observe_idle_workshop

        observe_idle_workshop(session, panel.identity)
    can_enqueue = bool(panel.boxes and panel.recipes and len(panel.products) < len(_PLATES))
    if getattr(session, "workshop_enqueue_only", False):
        if can_enqueue:
            return _enqueue(session, panel, reservations, inventory)
        return None, panel

    reserve_at = len(reservations)
    unavailable = set()
    if can_enqueue:
        back_on_map, panel = _enqueue(session, panel, reservations, inventory, unavailable=unavailable)
        if back_on_map is not None or getattr(session, "facility_panel_incomplete", False):
            return back_on_map, panel
    elif panel.boxes and len(panel.products) == len(_PLATES):
        session.log("工坊取餐盘已满，先批量取餐，再按新面板核对排队空格。")

    before = panel
    back_on_map, panel = _collect(session, panel)
    if back_on_map is not None or getattr(session, "facility_panel_incomplete", False):
        return back_on_map, panel
    removed = set(before.products) - set(panel.products)
    if removed and panel.recipes:
        from farm_livestock import imminent_feed_targets
        from farm_recipe_stock import read_recipe_stocks
        from farm_v2_supply import remember_stock
        from farm_workshop_supply import _icon, _recipe_name

        now = monotonic()
        hungry = imminent_feed_targets(session, now=now, horizon_seconds=0)
        for point, stock in zip(panel.recipes, read_recipe_stocks(session.last_frame, panel.recipes)):
            if stock is not None and (name := _recipe_name(_icon(session.last_frame, point))) is not None:
                inventory[name] = stock
                if hungry.get(name, 0) and stock > 0:
                    session.livestock_next_output = min(now, getattr(session, "livestock_next_output", float("inf")))
        remember_stock(session, inventory)
    new_boxes = set(panel.boxes) - set(before.boxes)
    if can_enqueue and not (new_boxes and removed):
        return None, panel
    # 入队第二次时重读同坊队列，替换之前的该坊估计，保留前面其它工坊的记录。
    del reservations[reserve_at:]
    return _enqueue(session, panel, reservations, inventory, unavailable=unavailable)


def run_workshop(session, view):
    """从地图进入工坊巡查一轮，完成后返回识别到的地图页面。"""
    from farm_facility_patrol import FacilityPatrol, publish_reviews, remember_review, review_for, trace_panel

    session.workshop_output_read_error = True
    publish_reviews(session, "workshop", monotonic(), opening=True)
    session.workshop_output_after_full = 0
    view = seek_landmark(
        session, view, lambda each: _entrance(session.last_frame) is not None,
        purpose="工坊", world=(825, 680), preferred=(980, -220), allow_reset=False,
    )
    entrance = _entrance(session.last_frame)
    if entrance is None:
        raise RuntimeError("没有确认工坊所在的地图位置。")
    session.tap(entrance)
    state, data = _wait_result(
        session,
        lambda current, frame: _opened(current, frame) or (
            ("selected", point) if (point := _selected_button(frame)) is not None else None
        ),
        "点建筑后没有识别到工坊入口。",
    )
    if state == "selected":
        session.tap(data)
        state, data = _wait_result(session, _opened, "点工坊入口后没有打开工坊面板。")
    if state == "full":
        return _leave_on_full(session, data)
    panel = data
    from farm_capacity import capture_panel, finish_cycle, workshop_values
    from farm_services import facility_should_yield

    patrol = FacilityPatrol.resume(session, "workshop")
    panel_index = patrol.index(panel.identity, _same_building)
    direction = patrol.direction(session, panel_index, _same_building)
    visited = {panel_index}
    reservations = patrol.reservations
    material = getattr(session, "bulletin_material_plan", None)
    inventory = dict(material.available) if material else {}
    inventory.update(getattr(session, "supply_stock", {}))
    session.workshop_supply_stock = inventory
    if not patrol.completed:
        session.workshop_supply_queue = {}
    previous_pending = getattr(session, "workshop_output_pending", 0)
    for _ in range(_MAX_WORKSHOPS):
        session.facility_panel_incomplete = False
        if not patrol.has(panel.identity, _same_building) and not facility_should_yield(session):
            trace_panel(session, "workshop", panel.identity, _same_building, "before",
                        running_indicator=panel.running, empty_slots=len(panel.boxes), plates=len(panel.products))
            before_reservations = len(reservations)
            back_on_map, panel = _process_panel(session, panel, reservations, inventory)
            if back_on_map is not None:
                session.workshop_output_pending = max(previous_pending, patrol.pending_products + session.workshop_output_after_full)
                return back_on_map
            trace_panel(session, "workshop", panel.identity, _same_building, "after",
                        running_indicator=panel.running, empty_slots=len(panel.boxes), plates=len(panel.products),
                        interrupted=session.facility_panel_incomplete)
            if session.facility_panel_incomplete:
                # 本座下次会从实机重新读队列，不能再把这批生产计入前坊预留。
                del reservations[before_reservations:]
            else:
                now = monotonic()
                prior = review_for(session, "workshop", panel.identity, _same_building)
                if not (panel.running and prior and prior.basis == "observed_start" and prior.when > now):
                    # 已在制但开工时刻未知，或尚未续上生产，用有界抽查代替猜剩余工时。
                    basis = "running_probe" if panel.running else "idle_probe"
                    seconds = _WORKSHOP_SAMPLE_SECONDS
                    if panel.progress_near_end:
                        basis, seconds = "progress_probe", seconds / 2
                    remember_review(session, "workshop", panel.identity, _same_building, now + seconds, basis)
                capture_panel(session, "workshop", panel, workshop_values)
                patrol.completed.append(panel.identity)
                patrol.pending_products += len(panel.products)
                session.workshop_output_pending = max(previous_pending, patrol.pending_products)
            publish_reviews(session, "workshop", monotonic())
        queue = {}
        from farm_recipe_catalog import load_catalog

        recipes = load_catalog()
        for entry in reservations:
            if entry.name in recipes and recipes[entry.name].seconds:
                duration = recipes[entry.name].seconds
                output = recipes[entry.name].output
                for index in range(entry.units // output):
                    queue.setdefault(entry.name, []).append((duration * (index + 1), output))
        session.workshop_supply_queue = queue
        if patrol.closed():
            break
        if session.facility_panel_incomplete or facility_should_yield(session):
            session.workshop_patrol = patrol
            session.log(f"果园到期，工坊已核对{len(patrol.completed)}座，返场后继续余下工坊。")
            return _close(session, panel)
        arrow = panel.previous if direction == 1 else panel.following
        if arrow is None:
            session.workshop_patrol = patrol
            session.log("当前工坊的切换箭头待识别，保留已核面板。")
            return _close(session, panel)
        old = panel

        def switched(current, frame):
            seen = _opened(current, frame)
            if seen and (seen[0] == "full" or not _same_building(old.identity, seen[1].identity)):
                return seen
            return None

        session.tap(arrow)
        state, data = _wait_result(session, switched, "点击切换箭头后，没有确认已切换工坊。")
        if state == "full":
            return _leave_on_full(session, data)
        panel = data
        target = patrol.index(panel.identity, _same_building)
        patrol.step(panel_index, target, direction)
        panel_index = target
        if patrol.closed():
            break
        if target in visited:
            session.log("工坊出现重复界面，结束巡查。")
            return _close(session, panel)
        visited.add(target)
    if patrol.closed():
        finish_cycle(session, "workshop")
        session.workshop_output_pending = patrol.pending_products
        session.workshop_output_read_error = False
        if patrol.pending_products:
            session.log(f"工坊本圈保留{patrol.pending_products}盘仍可见的待收取产物。")
        session.log(f"工坊已核实闭环，共处理{len(patrol.completed)}座。")
    else:
        session.log(f"工坊巡查达到{_MAX_WORKSHOPS}座上限。")
    return _close(session, panel)

