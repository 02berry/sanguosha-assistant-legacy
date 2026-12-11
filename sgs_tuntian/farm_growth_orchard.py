"""仅操作低等级账号当前画面核实过的果园格。"""
from dataclasses import dataclass
from math import hypot
from time import monotonic

from farm_beginner_progress import unlock_requirement
from farm_native_raster import find_sprite, find_sprites
from farm_orchard_grid import _safe, orchard_other_growth, orchard_tool_camera, plots, pose, read, spiral_route
from farm_orchard_sowing import inspect_orchard_tray
from orchard_vision import orchard_growing


_LOCK = "growth_build_orchard_lock_shape"
_MIN_SIX = "growth_build_orchard_first_lock"
_STATES = {"成熟": "ripe", "再生": "growing", "空地": "soil_pending"}
_LOCK_ROI = (24, 99, 959, 445)
_LOCK_SCALES = (.88, 1., 1.12)
_NATIVE_SIGN_SCALES = (.55, .60, .65, .70, .75, .80, .85, .90, .95)
_QUOTE_ROI = (255, 85, 709, 431)
_QUOTE_REQUIRED = ("title", "question", "confirm", "cancel")


@dataclass(frozen=True)
class OrchardGrowthSpot:
    site: tuple[int, int] | None
    point: tuple[int, int]
    state: str
    min_level: int | None = None
    plot_id: int | None = None


@dataclass(frozen=True)
class OrchardGrowthView:
    camera: tuple[float, float, float] | None
    spots: tuple[OrchardGrowthSpot, ...] = ()


@dataclass(frozen=True)
class GrowthOrchardResult:
    status: str
    harvested: int = 0
    sown: int = 0
    unlocked: int = 0
    next_check: float | None = None
    reason: str = ""


@dataclass(frozen=True)
class _OrchardOffer:
    confirm: tuple[int, int]
    cancel: tuple[int, int] | None
    coins: int


def _visible_map(session, view, map_probe):
    return view.screen == "map" or (view.screen == "unknown" and map_probe is not None and map_probe(session, view))


def _marks(frame, vision):
    if _LOCK not in vision.templates or _MIN_SIX not in vision.templates:
        return ()
    six = vision._find(frame, _MIN_SIX, _LOCK_ROI, .92, scales=_LOCK_SCALES)
    locks = vision._find(frame, _LOCK, _LOCK_ROI, .93, multiple=True, scales=_LOCK_SCALES)
    result = []
    for point in locks:
        if not any(hypot(point[0]-old[0], point[1]-old[1]) <= 12 for old, _ in result):
            first = six is not None and abs(point[0]-six[0]) <= 12 and abs(point[1]-six[1]) <= 20
            result.append((point, 6 if first else None))
    return tuple(result)


def _nearest_site(cells, camera, point, *, sign=False):
    if camera is None or not cells:
        return None
    x, y = point
    scale = camera[2]
    if sign:
        y += 66 * scale
    key = min(cells, key=lambda k: hypot(cells[k][0]-x, cells[k][1]-y))
    return key if hypot(cells[key][0]-x, cells[key][1]-y) <= (26 if sign else 15) * scale else None


def _open_soil_sprite(frame, point, scale):
    x, y = point
    width, height = round(104*scale), round(64*scale)
    if not (0 <= x - width and x + width <= 960 and 30 <= y - height and y + height <= 448):
        return False
    bounds = (x - width, y - height, x + width, y + height)
    ratios = tuple(round(scale * factor, 3) for factor in (.41, .43, .45))
    found = find_sprite(frame, "soil_orchard", bounds, ratios, .63)
    return found is not None and hypot(found[1][0]-x, found[1][1]-y) <= 6 * scale


def _open_signs(frame, camera, locks):
    if camera is None and not locks:
        return ()
    # 透明木牌保留绿色叶子与否等形状，带锁木牌上的文字可随当前等级变化。
    centers = [(point[0], point[1]+20) for point, _ in locks]
    if camera is not None:
        centers.extend((x, round(y-45*camera[2])) for x, y in plots(camera).values() if _safe(x, y))
    if not centers:
        return ()
    xs, ys = zip(*centers)
    bounds = (max(12, min(xs)-95), max(92, min(ys)-105), min(951, max(xs)+95), min(435, max(ys)+93))
    matches = find_sprites(frame, "orchard_sign_open", bounds, _NATIVE_SIGN_SCALES, .82,
                           opacity=219, saturation=12, spacing=48)
    accepted = []
    for _, (x, y) in matches:
        if any(hypot(x-px, y-py) <= 45 for px, py in centers[:len(locks)]):
            continue
        box = (x-57, y-68, min(960, x+57), min(540, y+68))
        locked = find_sprite(frame, "orchard_sign_locked", box, _NATIVE_SIGN_SCALES, .72, opacity=219, saturation=12)
        if locked is None or hypot(x-locked[1][0], y-locked[1][1]) > 22:
            accepted.append((x, y))
    return tuple(accepted)


def inspect_growth_orchard(session):
    """已有作物直接证明开放；没有开垦回执的土色只记为候选。"""
    frame = session.last_frame
    if frame is None or frame.shape != (540, 960, 3):
        return OrchardGrowthView(None)
    locks = _marks(frame, session.vision)
    camera = pose(frame)
    cells, states = read(frame, camera) if camera is not None else ({}, {})
    known = getattr(session, "growth_orchard_open_sites", set())
    newly_seen = set()
    spots = {}
    for key, state in states.items():
        x, y = point = cells[key]
        if _safe(x, y):
            state_label = _STATES[state]
            if state == "空地" and (key in known or _open_soil_sprite(frame, point, camera[2])):
                state_label = "empty"
            spots[key] = OrchardGrowthSpot(key, point, state_label)
            if state in ("成熟", "再生"):
                newly_seen.add(key)
    unplaced = []
    for point, level in locks:
        key = _nearest_site(cells, camera, point, sign=True)
        item = OrchardGrowthSpot(key, point, "locked", level, 1 if level == 6 else None)
        if key is None:
            unplaced.append(item)
        else:
            spots[key] = item
            newly_seen.discard(key)
    for point in _open_signs(frame, camera, locks):
        # 原图中心包含木桩，字牌锁形模板的中心更高，两个检测落点不可直接互换。
        key = _nearest_site(cells, camera, (point[0], point[1]-18), sign=True)
        item = OrchardGrowthSpot(key, point, "unlockable")
        if key is None:
            unplaced.append(item)
        elif key not in spots or spots[key].state == "soil_pending":
            spots[key] = item
    if newly_seen:
        session.growth_orchard_open_sites = known | newly_seen
    return OrchardGrowthView(camera, (*spots.values(), *unplaced))


def _match_offer(session, name, bounds=_QUOTE_ROI):
    template = f"growth_orchard_unlock_{name}"
    if template not in session.vision.templates:
        return None
    return session.vision._find(session.last_frame, template, bounds, .93)


def _read_unlock_offer(session):
    """True free label or exact ordinary-coin quote on an orchard-specific modal."""
    title = _match_offer(session, "title")
    if title is None or _match_offer(session, "question") is None:
        return None
    confirm = _match_offer(session, "confirm")
    cancel = _match_offer(session, "cancel")
    if confirm is None or cancel is None or not (confirm[0] > cancel[0] and abs(confirm[1]-cancel[1]) < 15):
        return None
    free = _match_offer(session, "free")
    coin = _match_offer(session, "coin")
    if free is not None:
        return _OrchardOffer(confirm, cancel, 0) if coin is None else None
    if coin is None:
        return None
    from farm_growth_build import _number
    from farm_native_ocr import available

    x, y = coin
    amount = _number(session.last_frame, (x+10, y-15, x+105, y+16), (145, 160, 175, 189, 199)) if available() else None
    return _OrchardOffer(confirm, cancel, amount) if amount is not None and amount > 0 else None


def orchard_growth_scene(session, view):
    """供成长入口识别只属于果园的遮挡态。"""
    if view.screen not in ("unknown", "map") or session.last_frame is None:
        return False
    return bool(_match_offer(session, "title") and _match_offer(session, "question"))


def _balances(session):
    from farm_growth_build import _ingot_balance
    from farm_native_ocr import available
    from farm_orchard_shop import read_ingots
    from farm_yield_meter import read_tuntian_coins

    frame = session.last_frame
    premium = read_ingots(frame)
    if premium is None and available():
        premium = _ingot_balance(session, frame)
    return read_tuntian_coins(frame), premium


def _unlock(session, view, snapshot, spot, level, progress, map_probe, reserve_coins):
    if spot.site is None or snapshot.camera is None:
        return view, GrowthOrchardResult("orchard_unlock_geometry_pending", next_check=monotonic()+90)
    assets = session.vision.templates
    prefix = "growth_orchard_unlock_"
    if any(prefix+name not in assets for name in _QUOTE_REQUIRED) or (
            prefix+"free" not in assets and prefix+"coin" not in assets):
        return view, GrowthOrchardResult("orchard_unlock_quote_pending", next_check=monotonic()+90)
    key = spot.site
    entity = spot.plot_id or f"{key[0]},{key[1]}"
    prior = progress.latest_unlock("orchard_plot", entity) if progress is not None else None
    if (key in getattr(session, "growth_orchard_unlock_submitted", ())
            or prior is not None and prior["state"] in ("submitted", "unlocked")):
        return view, GrowthOrchardResult("orchard_unlock_receipt_pending", next_check=monotonic()+90)
    before = session.last_frame
    balance, premium = _balances(session)
    session.tap(spot.point)
    first_offer = None

    def stable(current):
        nonlocal first_offer
        if current.screen not in ("unknown", "map"):
            first_offer = None
            return False
        offer = _read_unlock_offer(session)
        match, first_offer = offer == first_offer, offer
        return offer is not None and match

    try:
        view = session.expect(stable, "果园开垦报价尚未连续核实。", timeout=3.8)
    except RuntimeError:
        return session.inspect(), GrowthOrchardResult("orchard_unlock_quote_pending", next_check=monotonic()+90)
    offer = first_offer
    requirement = unlock_requirement("orchard_plot", spot.plot_id) if spot.plot_id is not None else None
    requirements_match = (requirement is not None and requirement["min_level"] <= level
                          and requirement["cost"] == [[40001, offer.coins]])
    if offer.coins and (not requirements_match or progress is None or balance is None or premium is None
                        or balance-offer.coins < reserve_coins):
        session.tap(offer.cancel)
        return session.inspect(), GrowthOrchardResult("orchard_unlock_price_unverified_or_reserved",
                                                       next_check=monotonic()+300)
    costs = {"tuntian": offer.coins, "ingot": 0, "tuntian_before": balance, "ingot_before": premium}
    if progress is not None:
        evidence = session.save_snapshot("growth_orchard_unlock_quote")
        progress.observe_unlock("orchard_plot", entity, "submitted", costs=costs,
                                evidence=str(evidence) if evidence else None)
    submitted = set(getattr(session, "growth_orchard_unlock_submitted", ()))
    session.growth_orchard_unlock_submitted = submitted | {key}
    session.tap(offer.confirm)
    try:
        view = session.expect(lambda current: _visible_map(session, current, map_probe)
                              and not orchard_growth_scene(session, current),
                              "果园开垦确认后尚未读取地图。", timeout=4.3)
    except RuntimeError:
        return session.inspect(), GrowthOrchardResult("orchard_unlock_receipt_pending", next_check=monotonic()+90)
    camera = _registered_camera(before, session.last_frame, snapshot.camera, key)
    if camera is None:
        return view, GrowthOrchardResult("orchard_unlock_receipt_pending", next_check=monotonic()+90)
    cells, states = read(session.last_frame, camera)
    after_balance, after_premium = _balances(session)
    if (states.get(key) != "空地" or not _open_soil_sprite(session.last_frame, cells[key], camera[2])
            or (balance is not None and after_balance != balance-offer.coins)
            or (premium is not None and after_premium != premium)):
        return view, GrowthOrchardResult("orchard_unlock_receipt_pending", next_check=monotonic()+90)
    session.growth_orchard_open_sites = set(getattr(session, "growth_orchard_open_sites", ())) | {key}
    if progress is not None:
        evidence = session.save_snapshot("growth_orchard_unlock")
        progress.observe_unlock("orchard_plot", entity, "unlocked", costs=costs,
                                evidence=str(evidence) if evidence else None)
    session.log(f"低等级果园核实开垦1格，消耗屯田币{offer.coins}。")
    return view, GrowthOrchardResult("orchard_unlock_confirmed", unlocked=1)


def _registered_camera(before, after, camera, site):
    direct = pose(after)
    relative = orchard_tool_camera(before, after, camera)
    if direct is not None and relative is not None:
        a, b = plots(direct)[site], plots(relative)[site]
        if hypot(a[0]-b[0], a[1]-b[1]) > 12 or abs(direct[2] - relative[2]) > .13:
            return None
    return direct or relative


def _selected(before, after, original_camera, site):
    from farm_harvest import _Crop, _highlighted_crop

    camera = _registered_camera(before, after, original_camera, site)
    if camera is None:
        return None
    point = plots(camera)[site]
    if not _safe(*point, tool=True) or hypot(point[0]-480, point[1]-269) > 15:
        return None
    center = (480, 269)
    verified = _highlighted_crop(after, (_Crop(center, center, True),), expected=center)
    if verified is None:
        return None
    dx, dy = center[0]-point[0], center[1]-point[1]
    return (camera[0]+dx, camera[1]+dy, camera[2]), center


def _sickle_tool(session, view):
    if view.screen == "sickle":
        return view.controls.get("sickle_tool")
    if view.screen != "unknown":
        return None
    frame = session.last_frame
    vision = session.vision
    return (vision._find(frame, "sickle_tool", (430, 405, 531, 507), .92)
            or vision._find(frame, "sickle_tool_large", (425, 396, 537, 490), .93))


def _close_tool(session, view, map_probe, *, tray=False):
    from farm_camera import field_tool_exit_point

    if not (inspect_orchard_tray(session.last_frame) is not None if tray else _sickle_tool(session, view)):
        return view
    blank = field_tool_exit_point(session.last_frame)
    if blank is None:
        return view
    session.tap(blank)
    return session.expect(lambda current: _visible_map(session, current, map_probe),
                          "退出低等级果园农具后未核实地图。", timeout=2.6)


def _settled_map(session, view, map_probe, *, tray=False):
    def closed(current):
        return current.screen == "full" or (_visible_map(session, current, map_probe)
                                             and _sickle_tool(session, current) is None
                                             and inspect_orchard_tray(session.last_frame) is None)

    try:
        return session.expect(closed, "果园操作后尚未核实稳定地图。", timeout=3.0)
    except RuntimeError:
        return _close_tool(session, session.inspect(), map_probe, tray=tray)


def _harvest(session, view, snapshot, spot, map_probe):
    before = session.last_frame
    session.tap(spot.point)
    try:
        view = session.expect(lambda current: current.screen == "full" or _sickle_tool(session, current),
                              "成熟果园格未核实镰刀。", timeout=2.6)
    except RuntimeError:
        return session.inspect(), GrowthOrchardResult("orchard_harvest_tool_pending")
    if view.screen == "full":
        return view, GrowthOrchardResult("orchard_warehouse_full")
    tool = session.last_frame
    picked = _selected(before, tool, snapshot.camera, spot.site)
    origin = _sickle_tool(session, view)
    if picked is None or origin is None:
        return _close_tool(session, view, map_probe), GrowthOrchardResult("orchard_yellow_anchor_pending")
    camera, selected = picked
    screen, states = read(tool, camera, tool=True)
    visible_open = {item.site for item in snapshot.spots if item.state in ("ripe", "growing") and item.site is not None}
    ripe = {item.site for item in snapshot.spots if item.state == "ripe" and states.get(item.site) == "成熟"}
    ripe.add(spot.site)
    reachable = {key for key in visible_open if key in screen and 128 <= screen[key][0] <= 835
                 and 119 <= screen[key][1] <= 399
                 and (key in ripe or states.get(key) == "再生")}
    screen[spot.site] = selected
    fast = getattr(session.emulator, "fast_touch", False)
    route = spiral_route(spot.site, reachable, targets=ripe) if fast else (spot.site,)
    if not route:
        return _close_tool(session, view, map_probe), GrowthOrchardResult("orchard_no_safe_path")
    path = tuple(screen[key] for key in route)
    landed = session.drag_plots(origin, path, continuous=fast)
    targeted = set(landed)
    attempted = {key for key in route if key in ripe and screen[key] in targeted}
    view = _settled_map(session, view, map_probe)
    if view.screen == "full":
        return view, GrowthOrchardResult("orchard_warehouse_full")
    session.wait(.33)
    view = session.inspect()
    current = _registered_camera(tool, session.last_frame, camera, spot.site) if _visible_map(session, view, map_probe) else None
    if current is None:
        return view, GrowthOrchardResult("orchard_harvest_receipt_pending")
    _, after = read(session.last_frame, current)
    empty = {key for key in attempted if after.get(key) == "空地"}
    accepted = {key for key in attempted if after.get(key) == "再生"} | empty
    session.growth_orchard_open_sites = set(getattr(session, "growth_orchard_open_sites", ())) | empty
    if accepted:
        session.log(f"低等级果园核实收获{len(accepted)}格，其中{len(empty)}格已变为空地。")
    return view, GrowthOrchardResult("orchard_harvest_confirmed" if accepted else "orchard_harvest_receipt_pending",
                                     harvested=len(accepted))


def _seed_choice(tray):
    if tray.stock is None:
        return None
    if tray.stock > 0:
        return "moon", tray.seed
    for name in ("peach", "dragon"):
        option = tray.alternatives.get(name)
        if option is not None and option[1] is not None and option[1] > 0:
            return name, option[0]
    return None


def _sow_route(session, tool, snapshot, camera, selected, start, stock):
    projected = plots(camera)
    projected[start] = selected
    new = {spot.site for spot in snapshot.spots if spot.site is not None and spot.state == "empty"}
    if stock <= 1 or len(new) <= 1 or not session.emulator.fast_touch:
        return (start,), {start}, projected
    confirmed = {spot.site for spot in snapshot.spots if spot.site is not None
                 and spot.state in ("empty", "growing", "ripe")}
    _, states = read(tool, camera, tool=True)
    available = {key for key in new if states.get(key) == "空地"} | {start}
    safe = {key for key in confirmed if 128 <= projected[key][0] <= 835 and 119 <= projected[key][1] <= 399
            and (key in available or states.get(key) in ("再生", "成熟"))}
    route = spiral_route(start, safe, targets=available, limit=stock)
    return route, available, projected


def _sow(session, view, snapshot, spot, map_probe):
    before = session.last_frame
    session.tap(spot.point)
    try:
        view = session.expect(lambda _: inspect_orchard_tray(session.last_frame) is not None,
                              "真空果园格未核实果树种子栏。", timeout=2.6)
    except RuntimeError:
        return session.inspect(), GrowthOrchardResult("orchard_seed_tray_pending")
    tool = session.last_frame
    tray = inspect_orchard_tray(tool)
    picked = _selected(before, tool, snapshot.camera, spot.site)
    seed = _seed_choice(tray) if tray is not None else None
    if picked is None or seed is None:
        return (_close_tool(session, view, map_probe, tray=True),
                GrowthOrchardResult("orchard_unverified_seed_or_anchor", next_check=monotonic()+300))
    camera, selected = picked
    crop, origin = seed
    stock = tray.stock if crop == "moon" else tray.alternatives[crop][1]
    route, available, projected = _sow_route(session, tool, snapshot, camera, selected, spot.site, stock)
    session.growth_orchard_open_sites = set(getattr(session, "growth_orchard_open_sites", ())) | {spot.site}
    landed = session.drag_plots(origin, tuple(projected[key] for key in route), continuous=len(route) > 1)
    attempted = {key for key in route if key in available and projected[key] in landed}
    view = _settled_map(session, view, map_probe, tray=True)
    if not _visible_map(session, view, map_probe):
        return view, GrowthOrchardResult("orchard_sow_receipt_pending")
    session.wait(.33)
    view = session.inspect()
    frame = session.last_frame
    current = _registered_camera(tool, frame, camera, spot.site) if _visible_map(session, view, map_probe) else None
    if current is None:
        return view, GrowthOrchardResult("orchard_sow_receipt_pending")
    if crop == "moon":
        cells, markers = plots(current), orchard_growing(frame)
        scale = current[2]
        count = sum(any(hypot(cells[key][0]-px, cells[key][1]-18*scale-py) < 31*scale
                        for px, py in markers) for key in attempted)
    else:
        marks = orchard_other_growth(frame, current)
        count = sum(marks.get(key) == crop for key in attempted)
    if count:
        session.log(f"低等级果园核实{count}格有新苗。")
    return view, GrowthOrchardResult("orchard_sow_confirmed" if count else "orchard_sow_receipt_pending", sown=count)


def run_growth_orchard(session, view, *, level, progress=None, map_probe=None, reserve_coins=200):
    """看得见已开放的果园才经营。锁牌和报价未核实的格保持原状。"""
    if not _visible_map(session, view, map_probe):
        return view, GrowthOrchardResult("orchard_not_map")
    if level is None or level < unlock_requirement("orchard_plot", 1)["min_level"]:
        return view, GrowthOrchardResult("orchard_locked_for_level", reason="首格锁牌和留档要求均为6级。")
    snapshot = inspect_growth_orchard(session)
    if not snapshot.spots:
        return view, GrowthOrchardResult("orchard_not_visible")
    for state, operation in (("ripe", _harvest), ("empty", _sow)):
        targets = [spot for spot in snapshot.spots if spot.state == state and spot.site is not None]
        if snapshot.camera is not None and targets:
            selected = min(targets, key=lambda spot: hypot(spot.point[0]-480, spot.point[1]-269))
            session.wait(0)
            return operation(session, view, snapshot, selected, map_probe)
    available = [spot for spot in snapshot.spots if spot.state == "unlockable" and spot.site is not None]
    if available:
        selected = min(available, key=lambda spot: hypot(spot.point[0]-480, spot.point[1]-269))
        return _unlock(session, view, snapshot, selected, level, progress, map_probe, reserve_coins)
    if any(spot.state == "locked" and spot.min_level is not None and level >= spot.min_level for spot in snapshot.spots):
        return view, GrowthOrchardResult("orchard_unlock_quote_pending", reason="需要当前格的真实开垦界面。")
    return view, GrowthOrchardResult("orchard_wait", next_check=monotonic()+60)
