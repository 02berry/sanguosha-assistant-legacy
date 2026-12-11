"""按新号当前设施、实价和库存完成札记生产任务。"""

from dataclasses import dataclass
from math import hypot
from time import monotonic

import cv2
import numpy as np

from farm_beginner_guide import _match
from farm_growth_build import _ingot_balance, _inspect_until, _number
from farm_livestock import _feed_count, pen_open_control
from farm_native_raster import find_sprite, find_sprites
from farm_recipe_catalog import load_catalog
from farm_workshop import _matches, _selected_button, workshop_shortage
from farm_yield_meter import read_tuntian_coins


@dataclass(frozen=True)
class FacilityResult:
    status: str
    confirmed: int = 0
    cost: int | None = None
    reason: str = ""
    next_check: float | None = None
    missing: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class SlotQuote:
    currency: str
    amount: int
    point: tuple[int, int]
    slots_before: int
    close: tuple[int, int] | None = None


@dataclass(frozen=True)
class _Cutter:
    close: tuple[int, int]
    feed_recipe: tuple[int, int] | None
    empty_boxes: tuple[tuple[int, int], ...]
    output: tuple[tuple[int, int], ...]
    running: bool


@dataclass(frozen=True)
class _Chicken:
    close: tuple[int, int]
    slots: int | None
    plus: tuple[int, int] | None
    ready: tuple[tuple[int, int], ...]
    bowls: tuple[tuple[int, int], ...]
    feed: tuple[int, int] | None
    feed_count: int | None


_TARGETS = {"chicken_feed": "cutter", "eggs": "chicken", "chicken_slots": "chicken"}
_SPRITE_SCALES = (.45, .50, .54, .58, .62, .66, .70, .74, .80, .86, .92)
_MAP_SCALES = (.75, .85, .94, 1., 1.1, 1.2, 1.3)
_SHIFT_SETTLE = 2.8


def _find(session, name, box, score=.93, **kwargs):
    return session.vision._find(session.last_frame, name, box, score, **kwargs)


def _cutter_panel(session):
    frame = session.last_frame
    title = find_sprite(frame, "workshop_title_cutter", (406, 175, 550, 221), (.70, .725, .75, .775, .80), .90)
    if not title or not (exit_button := _matches(frame, "close", (709, 134, 905, 199), .93)):
        return None
    recipe = find_sprite(frame, "inventory_item_20002", (318, 398, 646, 480), _SPRITE_SCALES, .93, opacity=160)
    boxes = _matches(frame, "empty_box", (215, 244, 826, 333), .94, multiple=True)
    outputs = find_sprites(frame, "inventory_item_20002", (235, 85, 715, 149), _SPRITE_SCALES, .93,
                           opacity=170, spacing=32)
    running = (_matches(frame, "running", (211, 199, 339, 251), .90)
               or _matches(frame, "running_capacity", (211, 199, 339, 251), .91)
               or _match(frame, "mill_producing", (211, 199, 339, 251), .93))
    return _Cutter(exit_button[0][1], recipe[1] if recipe else None, tuple(sorted(point for _, point in boxes)),
                   tuple(sorted(point for _, point in outputs)), bool(running))


def _hen_centers(frame):
    blue, green, red = np.moveaxis(frame[205:265].astype(np.int16), 2, 0)
    crest = np.uint8((red > 175) & (red - green > 85) & (green - blue > 28))
    _, _, stats, centers = cv2.connectedComponentsWithStats(crest)
    centers_x = sorted(round(x) for (left, _, width, height, count), (x, _) in zip(stats[1:], centers[1:])
                       if 145 <= left <= 804 and 10 <= width <= 17 and 20 <= height <= 32 and 175 <= count <= 340)
    if not centers_x or any(not 101 <= right - left <= 114 for left, right in zip(centers_x, centers_x[1:])):
        return ()
    return tuple(centers_x)


def _hen_targets(points, hen_centers):
    return tuple(sorted(point for point in points if any(abs(point[0] - x) <= 18 for x in hen_centers)))


def _chicken_panel(session):
    frame = session.last_frame
    exit_button = _find(session, "pen_close", (795, 104, 860, 165), .94)
    if exit_button is None:
        return None
    title = (_find(session, "pen_chicken", (428, 87, 530, 135), .92)
             or find_sprite(frame, "animal_title_chicken", (418, 82, 543, 142), (.70, .725, .75, .775, .80), .92))
    if not title:
        return None
    centers = _hen_centers(frame)
    candidates = _find(session, "capacity_pen_plus", (478, 202, 816, 346), .93, multiple=True)
    plus = next((point for point in candidates if centers and 98 <= point[0] - centers[-1] <= 117), None)
    eggs = _find(session, "pen_egg", (155, 287, 804, 359), .87, multiple=True)
    bowls = _find(session, "pen_chicken_bowl", (153, 282, 805, 341), .88, multiple=True)
    food = _find(session, "pen_feed_chicken", (441, 432, 517, 498), .93)
    stock = _feed_count(session.vision, frame, "chicken") if food else None
    return _Chicken(exit_button, len(centers) or None, plus, _hen_targets(eggs, centers),
                    _hen_targets(bowls, centers), food, stock)


def _map_entry(session, target):
    if target == "cutter":
        for name in ("map_cutter_base", "map_cutter_live", "map_cutter", "map_cutter_producing"):
            hits = _matches(session.last_frame, name, (45, 104, 916, 423), .91, scales=_MAP_SCALES)
            if hits:
                return hits[0][1]
    else:
        roof = _match(session.last_frame, "growth_chicken_roof", (45, 111, 933, 442), .92)
        if roof is not None:
            x, y = roof[0] - 17, roof[1] + 83
            if 45 <= x <= 914 and 145 <= y <= 423:
                return x, y
    return None


def _selected_control(session, target):
    frame = session.last_frame
    button = _selected_button(frame) if target == "cutter" else pen_open_control(session.vision, frame)
    if button is None:
        return None
    x, y = button
    label = "growth_selected_cutter" if target == "cutter" else "growth_selected_chicken"
    bounds = max(0, x-18), max(0, y-64), min(960, x+96), y-28
    found = _match(frame, label, bounds, .89)
    if found is None and target == "cutter":
        found = _match(frame, "growth_selected_cutter_alt", bounds, .93)
    if found and 17 <= found[0] - x <= 52 and 36 <= y - found[1] <= 56:
        return button
    return None


def inspect_growth_facility(session):
    """供札记调度恢复已打开的低号设施；没有独立标题时保持未知。"""
    if _capacity_quote(session) is not None:
        return "chicken_slot_quote"
    if _cutter_panel(session) is not None:
        return "cutter"
    if _chicken_panel(session) is not None:
        return "chicken"
    return None


def _open(session, view, facility, map_probe):
    inspect = _cutter_panel if facility == "cutter" else _chicken_panel
    if inspect(session):
        return _inspect_until(session, lambda _: inspect(session), timeout=1.9)

    def selected(_):
        panel = inspect(session)
        if panel is not None:
            return "panel", panel
        control = _selected_control(session, facility)
        return ("open", control) if control is not None else None

    opener = _selected_control(session, facility)
    if opener is not None:
        view, confirmed = _inspect_until(session, selected, timeout=2.)
        if confirmed != ("open", opener):
            return view, confirmed[1] if confirmed and confirmed[0] == "panel" else None
    else:
        is_map = view.screen == "map" or (map_probe is not None and map_probe(session, view))
        if not is_map or not (point := _map_entry(session, facility)):
            return view, None
        session.tap(point)
        view, state = _inspect_until(session, selected)
        if state is None:
            return view, None
        if state[0] == "panel":
            return view, state[1]
        opener = state[1]
    session.tap(opener)
    return _inspect_until(session, lambda _: inspect(session))


def _close(session, view, panel, map_probe):
    if panel is None or view.screen in ("full", "idle_disconnect", "level_up"):
        return view
    session.tap(panel.close)
    view, _ = _inspect_until(session, lambda each: each.screen in ("full", "map", "level_up")
                            or (map_probe is not None and map_probe(session, each)), timeout=2.5)
    return view


def _missing_materials(held, required, reserved):
    if any(held.get(name) is None for name in required):
        return None
    return tuple((name, needed) for name, amount in required.items()
                 if (needed := amount + max(0, reserved.get(name, 0)) - held[name]) > 0)


def _cutter_stock(session, panel, ingredients):
    from farm_workshop_materials import read_ingredients, visible_recipe_detail

    recipe = panel.feed_recipe
    if recipe is None or visible_recipe_detail(session.last_frame, recipe):
        return None, None
    session.tap(recipe)

    def read(_):
        if _cutter_panel(session) is None or not visible_recipe_detail(session.last_frame, recipe):
            return None
        held = read_ingredients(session.last_frame, recipe, ingredients)
        return tuple(sorted(held.items())) if len(held) == len(ingredients) else None

    _, stock = _inspect_until(session, read, timeout=2.5)
    if _cutter_panel(session) is not None and visible_recipe_detail(session.last_frame, recipe):
        session.tap((480, 224))
    _, clean = _inspect_until(session, lambda _: _cutter_panel(session)
                              if not visible_recipe_detail(session.last_frame, recipe) else None, timeout=2.2)
    return clean, dict(stock) if stock is not None else None


def _collect_cutter(session, view, panel, remaining, map_probe):
    targets = panel.output[:remaining]
    session.tap(targets[0])
    view, after = _inspect_until(session, lambda _: now if (now := _cutter_panel(session)) is not None
                                and not _near_points((targets[0],), now.output) else None, timeout=_SHIFT_SETTLE)
    if after is None:
        return view, FacilityResult("receipt_pending", reason="未核实取餐盘上的鸡草料减少。")
    return _close(session, view, after, map_probe), FacilityResult("collected", 1)


def _run_cutter(session, view, panel, remaining, reserved, map_probe):
    recipe = load_catalog()["鸡草料"]
    if panel.output:
        return _collect_cutter(session, view, panel, remaining, map_probe)
    if panel.running:
        return _close(session, view, panel, map_probe), FacilityResult("wait", next_check=monotonic() + 45)
    if not panel.empty_boxes or panel.feed_recipe is None:
        return _close(session, view, panel, map_probe), FacilityResult("blocked", reason="还没核实鸡草料配方和空队列。")
    clean, held = _cutter_stock(session, panel, recipe.inputs)
    if clean is None:
        return session.inspect(), FacilityResult("blocked", reason="未核实配方页已收起。")
    missing = _missing_materials(held or {}, recipe.inputs, reserved)
    if missing is None or missing:
        reason = "鸡草料所需原料读数未核实。" if missing is None else "鸡草料原料不足。"
        return _close(session, view, clean, map_probe), FacilityResult("materials_needed", reason=reason,
                                                                        missing=missing or ())
    if not clean.empty_boxes or clean.feed_recipe is None:
        return _close(session, view, clean, map_probe), FacilityResult("blocked", reason="配方收起后空位已改变。")
    session.drag(clean.feed_recipe, (clean.empty_boxes[0],))

    def receipt(_):
        shortage = workshop_shortage(session.last_frame)
        if shortage:
            return "shortage", shortage
        now = _cutter_panel(session)
        if now is not None and now.running and len(now.empty_boxes) < len(clean.empty_boxes):
            return "queued", now
        return None

    view, outcome = _inspect_until(session, receipt, timeout=_SHIFT_SETTLE)
    if outcome is None:
        return view, FacilityResult("receipt_pending", reason="鸡草料排队收据待查。")
    if outcome[0] == "shortage":
        session.tap(outcome[1])
        view, after = _inspect_until(session, lambda _: _cutter_panel(session))
        return _close(session, view, after, map_probe), FacilityResult("materials_needed", reason="游戏提示原料不足。")
    return _close(session, view, outcome[1], map_probe), FacilityResult("queued", next_check=monotonic() + recipe.seconds)


def _near_points(first, second):
    return tuple(point for point in first if any(hypot(point[0] - other[0], point[1] - other[1]) <= 17 for other in second))


def _run_eggs(session, view, panel, remaining, reserved, map_probe):
    if panel.ready:
        start, *extra = panel.ready[:remaining]
        if extra and getattr(session.emulator, "fast_touch", False):
            session.drag(start, extra)
        else:
            session.tap(start)
            extra = []
        touched = (start, *extra)
        view, after = _inspect_until(session, lambda _: now if (now := _chicken_panel(session)) is not None
                                    and now.slots == panel.slots and len(_near_points(touched, now.ready)) < len(touched)
                                    else None, timeout=_SHIFT_SETTLE)
        if after is None:
            return view, FacilityResult("receipt_pending", reason="未复核鸡蛋数量变化。")
        count = len(touched) - len(_near_points(touched, after.ready))
        return _close(session, view, after, map_probe), FacilityResult("collected", count)
    if not panel.bowls:
        return _close(session, view, panel, map_probe), FacilityResult("wait", next_check=monotonic() + 35)
    if panel.feed is None or panel.feed_count is None:
        return _close(session, view, panel, map_probe), FacilityResult("blocked", reason="鸡草料库存未核实。")
    available = max(0, panel.feed_count - max(0, reserved.get("鸡草料", 0)))
    if available == 0:
        return _close(session, view, panel, map_probe), FacilityResult("materials_needed", reason="鸡草料不足。",
                                                                        missing=(("鸡草料", 1),))
    limit = remaining if getattr(session.emulator, "fast_touch", False) else 1
    wanted = panel.bowls[:min(limit, available)]
    session.drag(panel.feed, wanted)

    def fed(_):
        after = _chicken_panel(session)
        if after is not None and after.slots == panel.slots:
            difference = len(wanted) - len(_near_points(wanted, after.bowls))
            if difference > 0 and after.feed_count == panel.feed_count - difference:
                return after, difference
        return None

    view, outcome = _inspect_until(session, fed, timeout=_SHIFT_SETTLE)
    if outcome is None:
        return view, FacilityResult("receipt_pending", reason="喂食后库存扣除与空碗变化未同时核实。")
    seconds = load_catalog()["鸡蛋"].seconds
    return _close(session, view, outcome[0], map_probe), FacilityResult("fed", next_check=monotonic() + seconds)


def _quote_block(quote, balance, ingots, reserve, maximum):
    if quote is None:
        return "未核实鸡舍扩栏报价。"
    if quote.currency != "coins" or type(quote.amount) is not int or quote.amount < 0:
        return "扩栏未核实为屯田币报价。"
    if balance is None or ingots is None:
        return "扩栏前两种余额读数未核实。"
    if quote.amount > balance:
        return "当前屯田币不足。"
    if balance - quote.amount < reserve:
        return "扩栏会占用后续任务预留，先积累屯田币。"
    if maximum is not None and quote.amount > maximum:
        return "扩栏报价超过本任务的屯田币限额。"
    return ""


def _capacity_quote(session):
    panel = _chicken_panel(session)
    if panel is None or panel.slots is None or panel.plus is None:
        return None
    x, y = panel.plus
    frame = session.last_frame
    coin = _match(frame, "growth_slot_coin", (x-66, y+29, x+31, y+73), .94)
    if coin is None or not (9 <= x - coin[0] <= 43 and 43 <= coin[1] - y <= 61):
        return None
    amount = _number(frame, (coin[0]+14, coin[1]-12, x+48, coin[1]+12), (145, 160, 175, 190, 205))
    if amount is None:
        return None
    return SlotQuote("coins", amount, panel.plus, panel.slots)


def _run_slot(session, view, panel, reserve, maximum, map_probe):
    quote = _capacity_quote(session)
    pending = getattr(session, "_growth_slot_receipt", None)
    if pending is not None:
        before, cost, ingots, count = pending
        coins = read_tuntian_coins(session.last_frame)
        gold = _ingot_balance(session, session.last_frame)
        if panel is not None and panel.slots == count + 1 and coins == before - cost and gold == ingots:
            session._growth_slot_receipt = None
            return _close(session, view, panel, map_probe), FacilityResult("expanded", 1, cost)
        return view, FacilityResult("receipt_pending", cost=cost, reason="上一笔扩栏支出和栏位变化尚待核对。")
    if quote is None:
        return _close(session, view, panel, map_probe), FacilityResult("blocked", reason=_quote_block(None, None, None, reserve, maximum))
    before, ingots = read_tuntian_coins(session.last_frame), _ingot_balance(session, session.last_frame)
    if issue := _quote_block(quote, before, ingots, reserve, maximum):
        if quote.close:
            session.tap(quote.close)
            view = session.inspect()
        return _close(session, view, _chicken_panel(session), map_probe), FacilityResult("blocked", reason=issue)
    view, stable = _inspect_until(session, lambda _: (
        check, read_tuntian_coins(session.last_frame), _ingot_balance(session, session.last_frame)
    ) if (check := _capacity_quote(session)) is not None else None, timeout=2.1)
    if stable != (quote, before, ingots):
        return view, FacilityResult("blocked", reason="扩栏报价或余额出现变化。")
    session._growth_slot_receipt = before, quote.amount, ingots, quote.slots_before
    session.tap(quote.point)
    view, after = _inspect_until(session, lambda _: now if (now := _chicken_panel(session)) is not None
                                and now.slots == quote.slots_before + 1
                                and read_tuntian_coins(session.last_frame) == before - quote.amount
                                and _ingot_balance(session, session.last_frame) == ingots else None, timeout=4.)
    if after is None:
        return view, FacilityResult("receipt_pending", cost=quote.amount, reason="扩栏后栏位和钱数尚待核对。")
    session._growth_slot_receipt = None
    return _close(session, view, after, map_probe), FacilityResult("expanded", 1, quote.amount)


def run_growth_facility(session, view, *, target, remaining=1, reserve_coins=200, max_cost=None,
                        reserve_items=None, map_probe=None):
    """执行本次证据充足的一个任务动作，供札记依据反馈安排下一步。"""
    if target not in _TARGETS or type(remaining) is not int or remaining < 1:
        return view, FacilityResult("blocked", reason="设施任务目标或数量未核实。")
    if (type(reserve_coins) is not int or reserve_coins < 0
            or max_cost is not None and (type(max_cost) is not int or max_cost < 0)):
        return view, FacilityResult("blocked", reason="扩栏屯田币预留或限额无效。")
    reserve = reserve_items or {}
    view, panel = _open(session, view, _TARGETS[target], map_probe)
    if panel is None:
        return view, FacilityResult("blocked", reason="未核实札记指向的设施入口或标题。")
    from farm_beginner_guide import inspect_beginner

    guide = inspect_beginner(session.last_frame, view, vision=session.vision)
    if guide.kind in ("tutorial", "guide_unverified"):
        return view, FacilityResult("defer_guide", reason="当前仍在专属引导阶段。")
    if target == "chicken_slots":
        return _run_slot(session, view, panel, reserve_coins, max_cost, map_probe)
    if target == "chicken_feed":
        return _run_cutter(session, view, panel, remaining, reserve, map_probe)
    return _run_eggs(session, view, panel, remaining, reserve, map_probe)
