"""按各片农田的作物周期巡田、集中播收并复查。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from math import hypot
from time import monotonic, time

from farm_atlas import CameraPoseUnavailable
from farm_calendar_claim import claim_ready_calendar
from farm_camera import dismiss_field_tool
from farm_field_trace import TileRetry, save_evidence, start_trace, trace
from farm_field_layout import FieldAtlas, four_field_regions, spacing
from farm_planting import open_seed, sow
from farm_plot_path import choose_start
from farm_recovery_actions import INTERRUPTION_SCREENS
from farm_round_scan import scan_patch
from farm_warehouse import clear_full_warehouse, warehouse_needs_clear


_CENTER = (480, 269)
_WHEAT_SECONDS = 122
_UNKNOWN_GROWTH_RECHECK = 42
_UNREGISTERED_INDUSTRY_RECHECK = 90
_FACILITY_RECHECK = 22
_FACILITY_MAX_DEFER = 40
_FACILITY_WINDOW = 16
_NAVIGATION_RECHECK = 24
_CAMERA_REENTRY_INTERVAL = 4 * 60
_ROTATION_RECHECK = 5 * 60
_PATCH_SLICE_SECONDS = 42
_WHEAT_PATCH_SLICE_SECONDS = 55
_WHEAT_SOW_TAIL_SECONDS = 18
_MAX_PATCH_ACTIONS = 26
_MAX_FILL_PASSES = 5
_CROP_NAMES = {"wheat": "小麦", "rice": "水稻", "soy": "大豆",
               "cane": "甘蔗", "corn": "玉米", "pumpkin": "南瓜"}


@dataclass
class PassSowing:
    assigned: dict[str, str] = field(default_factory=dict)
    done: set[str] = field(default_factory=set)
    complete_stock: bool = False

    @property
    def pending(self):
        return self.assigned.keys() - self.done

    def update(self, session, stocks, regions):
        known = {crop: stocks.get(crop) for crop in _CROP_NAMES}
        self.complete_stock = all(count is not None for count in known.values())
        missing = sorted((count, crop) for crop, count in known.items()
                         if count is not None and count < 20 and crop not in self.assigned.values())
        unassigned = (region for region in regions if region.name not in self.assigned)
        for (count, crop), region in zip(missing, unassigned):
            self.assigned[region.name] = crop
            session.log(f"{_CROP_NAMES[crop]}库存{count}，先补种整片{region.name}。")


@dataclass
class PatchResult:
    harvested: int = 0
    sown: int = 0
    first_sow: float | None = None
    last_sow: float | None = None
    together: bool = False
    demand_only: bool = False
    secondary_sown: int = 0
    secondary_counts: Counter = field(default_factory=Counter)
    secondary_due: float = float("inf")
    wheat_due: float = float("inf")
    wheat_seconds: int = _WHEAT_SECONDS
    unhandled: bool = False
    existing_growth: bool = False
    pending_empty: int = 0
    unread_cells: int = 0
    interrupted_for_station: bool = False
    interrupted_for_orchard: bool = False
    interrupted_for_production: bool = False
    capacity_interrupted: bool = False
    harvest_again: bool = False
    seed_crop_blocked: bool = False
    supply_idle: bool = False
    elapsed: float = 0.0
    mature_remaining: int = 0
    recognized_remaining: int = 0
    unread_sites: frozenset = frozenset()
    checked_sites: frozenset = frozenset()
    empty_sites: frozenset = frozenset()
    retryable_empty: frozenset = frozenset()
    ripe_sites: frozenset = frozenset()
    unknown_visible: frozenset = frozenset()
    pose_lost: bool = False
    next_recheck: float | None = None
    pass_seed_deferred: bool = False
    pass_seed_complete: bool = False

    def revisit(self):
        now = monotonic()
        if self.interrupted_for_station or self.interrupted_for_orchard or self.interrupted_for_production:
            return now
        if self.unhandled and (self.pending_empty or self.unread_cells or self.mature_remaining):
            planned = [stamp for stamp in (self.wheat_due, self.secondary_due) if stamp > now]
            return min(self.next_recheck or now + 35, *planned) if planned else self.next_recheck or now + 35
        if self.first_sow is not None or self.wheat_due < float("inf"):
            # 优先用已确认播种的到期时刻，仍以实况镰刀为作业依据。
            known = self.wheat_due if self.first_sow is None else min(self.wheat_due, self.first_sow + self.wheat_seconds)
            secondary = self.secondary_due if self.secondary_due > now else float("inf")
            return min(max(now + 4, known), secondary)
        if (self.demand_only or self.secondary_sown) and not self.unhandled:
            if now < self.secondary_due < float("inf"):
                return self.secondary_due
            return now + (_UNKNOWN_GROWTH_RECHECK if self.existing_growth else _ROTATION_RECHECK)
        times = [now + self.wheat_seconds]
        if self.first_sow is not None:
            times.append(self.first_sow + self.wheat_seconds)
        if self.existing_growth and self.first_sow is None:
            times.append(now + _UNKNOWN_GROWTH_RECHECK)
        if self.unhandled:
            times.append(now + 24)
        if self.secondary_due > now:
            times.append(self.secondary_due)
        return min(times)


@dataclass
class FieldSweep:
    harvest: set[str]
    sow: dict[str, frozenset] = field(default_factory=dict)
    checked_again: set[str] = field(default_factory=set)
    sow_checked_again: set[str] = field(default_factory=set)
    phase: str = "harvest"
    sow_after_each_field: bool = False
    deferred_sow: dict[str, frozenset] = field(default_factory=dict)
    pass_sowing: PassSowing | None = None

    def advance(self, due, now):
        """按经营模式决定收完本片即补种，或整轮收完再补种。"""
        for name in tuple(self.deferred_sow):
            if due.get(name, float("inf")) <= now:
                self.sow[name] = self.deferred_sow.pop(name)
        if self.sow_after_each_field and self.sow:
            self.phase = "sow"
            return self.sow.keys()
        if self.harvest:
            self.phase = "harvest"
            return self.harvest
        if self.sow:
            self.phase = "sow"
            return self.sow.keys()
        self.phase = "harvest"
        self.harvest = {name for name, when in due.items() if when <= now}
        if not self.deferred_sow:
            self.pass_sowing = None
        self.checked_again.clear()
        self.sow_checked_again.clear()
        return self.harvest

    def finish(self, name, result):
        if self.phase == "sow":
            if result.pass_seed_deferred:
                return
            if result.harvest_again:
                if self.sow_after_each_field and result.empty_sites:
                    self.deferred_sow[name] = result.empty_sites
                self.sow.pop(name, None)
                self.harvest.add(name)
                self.phase = "harvest"
                return
            if (result.retryable_empty and (result.sown or result.secondary_sown)
                    and not result.seed_crop_blocked and not result.pose_lost and name not in self.sow_checked_again):
                self.sow_checked_again.add(name)
                self.sow[name] = result.empty_sites
                return
            if self.sow_after_each_field and result.empty_sites:
                self.deferred_sow[name] = result.empty_sites
            self.sow.pop(name, None)
            return
        if self.sow_after_each_field and result.empty_sites and not result.capacity_interrupted:
            self.sow[name] = result.empty_sites
        if ((result.capacity_interrupted or result.mature_remaining and result.harvested)
                and name not in self.checked_again):
            self.checked_again.add(name)
            return
        if not result.mature_remaining and not result.capacity_interrupted and (result.empty_sites or result.harvested):
            self.sow[name] = result.empty_sites
        self.harvest.discard(name)

    def defer_camera(self, name):
        """定位失败时保留之前拍到的空地，让其它田先工作。"""
        if self.phase == "sow" and name in self.sow:
            self.deferred_sow[name] = self.sow.pop(name)
        self.harvest.discard(name)


@dataclass
class Rotation:
    deficits: dict = field(default_factory=dict)
    task_deficits: dict = field(default_factory=dict)
    crop_priority: tuple = ()
    stocks: dict = field(default_factory=dict)
    seed_stocks: dict = field(default_factory=dict)
    next_read: float = 0.0
    spare: str = "wheat"
    crop_review: dict[str, float] = field(default_factory=dict)

    def update(self, session, view=None):
        from farm_crop_rotation import read_seed_stocks, secondary_supported

        stocks = read_seed_stocks(session.last_frame)
        if view is not None and (not stocks or any(value is None for value in stocks.values())):
            session.wait(0.12)
            current = session.inspect()
            if current.screen != "seed" or current.controls.get("selected_empty") != view.controls.get("selected_empty"):
                view = current
            else:
                nearby = read_seed_stocks(session.last_frame)
                for crop, count in nearby.items():
                    if count is not None and stocks.get(crop) is None:
                        stocks[crop] = count
                    elif count is not None and count != stocks[crop]:
                        stocks[crop] = None
                view = current
        if (view is not None and view.screen == "seed" and getattr(session, "pass_entitlement_seen", False)
                and stocks and any(count is None for count in stocks.values())):
            from farm_pass import unread_seed_stocks

            stocks.update(unread_seed_stocks(session.last_frame, stocks))
        self.seed_stocks = stocks
        warehouse_stock = getattr(session, "supply_stock", {})
        if stocks or warehouse_stock:
            from farm_v2_supply import build_supply_plan, inventory_policy, remember_stock
            from farm_v22_crop_choice import choose_spare_crop
            from farm_v22_demand import live_production_usage

            now = monotonic()
            material = getattr(session, "bulletin_material_plan", None)
            station = getattr(session, "station_demand", None)
            key_for = {name: key for key, name in _CROP_NAMES.items()}
            panel_stock = {**(material.available if material else {}),
                           **getattr(session, "workshop_supply_stock", {}),
                           **warehouse_stock,
                           **{_CROP_NAMES[key]: count for key, count in stocks.items() if count is not None}}
            self.stocks = {key_for[name]: count for name, count in panel_stock.items()
                           if name in key_for and count is not None}
            planted = {}
            for entry in getattr(session, "secondary_plots", {}).values():
                if entry.ready_at is not None:
                    name = _CROP_NAMES[entry.crop]
                    planted.setdefault(name, []).append((max(0, entry.ready_at - now), max(1, entry.yield_count or 1)))
            wall = time()
            for item in getattr(getattr(session, "world_ledger", None), "history", {}).values():
                if item.state == "growing" and item.crop == "wheat" and item.ready_at is not None:
                    planted.setdefault("小麦", []).append((max(0, item.ready_at - wall), 1))
            remember_stock(session, panel_stock)
            observed_raw = {_CROP_NAMES[key] for key, count in stocks.items() if key in _CROP_NAMES and count is not None}
            session.workshop_raw_stock_verified = getattr(session, "workshop_raw_stock_verified", set()) | observed_raw
            plan = build_supply_plan(panel_stock, planted=planted,
                                     queued=getattr(session, "workshop_supply_queue", {}),
                                     station=station, policy=inventory_policy(),
                                     usage=live_production_usage(session),
                                     special=material.requested if material else {})
            session.v2_supply_plan = plan
            session.inventory_protection = plan.protection
            session.sale_reserve = dict(plan.reserve)
            self.crop_priority = tuple(key_for[name] for name in plan.priorities if name in key_for)
            self.deficits = {key_for[name]: amount for name, amount in plan.plant.items()
                             if name in key_for and (name == "小麦" or secondary_supported(key_for[name]))}
            self.task_deficits = {
                key_for[name]: sum(plan.phased_plant[phase].get(name, 0) for phase in ("station", "special"))
                for name in plan.priorities if name in key_for
            }
            for name, key in key_for.items():
                if panel_stock.get(name) is None and key in self.deficits:
                    committed = self.task_deficits.get(key, 0)
                    if committed:
                        self.deficits[key] = min(self.deficits[key], committed)
                    else:
                        del self.deficits[key]
            spare_options = [name for key, name in _CROP_NAMES.items() if key == "wheat" or secondary_supported(key)]
            chosen = choose_spare_crop(spare_options, verified_xp=getattr(session, "v22_crop_xp_per_plot", None))
            if chosen is not None:
                self.spare = key_for[chosen]
            visible = "、".join(
                f"{_CROP_NAMES[name]} {count}" for name, count in stocks.items()
                if name in _CROP_NAMES and count is not None
            )
            if visible:
                session.log(f"已在种子栏复核作物库存。{visible}。")
        complete = len(stocks) == len(_CROP_NAMES) and all(value is not None for value in stocks.values())
        self.next_read = monotonic() + (_ROTATION_RECHECK if complete else 60)
        return view


def _distance(first, second):
    return hypot(first[0] - second[0], first[1] - second[1])


def _to_map(session, view):
    from farm_services import station_needs_attention, station_priority_map

    if view.screen == "building_upgrade":
        session.tap_control(view, "close", "未找到建筑面板的关闭按钮。")
        view = session.expect(lambda screen: screen.screen == "map", "关闭建筑面板后没有看见农田。")
    if view.screen in INTERRUPTION_SCREENS or view.screen in ("book_notice", "farm_reward", "book_question"):
        view = session.expect(
            lambda current: current.screen in ("map", "seed", "sickle", "full"),
            "处理弹窗后没有确认农田画面。",
        )
    if view.screen in ("seed", "sickle"):
        view = dismiss_field_tool(session, view)
    full_sow = getattr(session, "full_warehouse_seed_pass", False) is True
    if view.screen == "full" and full_sow:
        # 保留刚被游戏拒绝的播种回执，交还主循环处理弹窗。
        return view
    if view.screen == "full":
        view = station_priority_map(session, view)
    if view.screen == "map":
        from farm_crop_rotation import dismiss_crop_detail

        view = dismiss_crop_detail(session, view)
    if view.screen == "map" and not full_sow and warehouse_needs_clear(session, view):
        session.warehouse_needs_clear = True
        if station_needs_attention(session, view):
            return view
        view = clear_full_warehouse(session, view)
    if view.screen != "map":
        raise RuntimeError("未确认回到屯田地图，已暂停本次区域作业。")
    return view


def _location(atlas, frame):
    if atlas.locate(frame) is None:
        return None
    return atlas.to_world((_CENTER,))[0]


def _scan(session, atlas, view, region):
    return scan_patch(atlas, session.last_frame, view, region.plots, getattr(session, "secondary_plots", {}),
                      spacing=spacing(), large_plots=region.large_plots)


def _actionable(session, view, scan, retry, *, phase=None):
    now = monotonic()
    if phase != "sow":
        ripe = set(scan.ready_sites) | _visible_secondary_ready(session, view, scan).keys()
        if any(retry.ready("ripe", site, now) for site in ripe):
            return True
    return phase != "harvest" and any(retry.ready("bare", site, now) for site in scan.empty)


def _camera_retry_key(field, phase, start, goal, gesture, *, recovery):
    """同阶段、同一小段地图及相近方向共用一次移镜冷却。"""
    delta = tuple(end - begin for begin, end in zip(*gesture))
    # 世界图上相隔约两行的站位已看到不同外缘，不沿用同一失败记录。
    origin = tuple(round(value / 32) for value in start) if start is not None else None
    destination = tuple(round(value / 32) for value in goal)
    movement = tuple(round(value / 64) for value in delta)
    return field, phase, recovery, origin, destination, movement


def _navigate(session, atlas, view, region, target, wanted, reason, *, accept, max_steps=4, phase=None):
    goals = set(wanted)
    routes = session.field_navigation_failures
    landed = session.field_navigation_moves
    initial = _scan(session, atlas, view, region)
    known_visible = set(initial.sites) if not initial.ground_conflict else set()

    def center(pose):
        return (tuple(round(value, 1) for value in atlas.to_world((_CENTER,), pose)[0])
                if pose is not None else None)

    def route_key(pose, goal, gesture, recovery):
        return _camera_retry_key(region.key, phase, center(pose), goal, gesture, recovery=recovery)

    def allowed(pose, goal, gesture, recovery):
        count, until = routes.get(route_key(pose, goal, gesture, recovery), (0, 0.))
        return count < 2 or monotonic() >= until

    def report(before, after, gesture, recovery, elapsed_ms, error):
        nonlocal known_visible
        first, last = center(before), center(after)
        visible = known_visible
        scanned = _scan(session, atlas, session.vision.inspect(session.last_frame), region) if last else None
        conflict = scanned is not None and scanned.ground_conflict
        actual = set(scanned.sites) if scanned is not None and not conflict else set()
        expected = set()
        if first and after is not None:
            dx, dy = (b - a for a, b in zip(*gesture))
            forecast = first[0] - dx * before[0, 0], first[1] - dy * before[0, 0]
            expected = atlas.workstation_visibility(region, center=forecast)
        new_sites = (actual - visible) & goals
        known_visible = actual
        approach = first is not None and last is not None and _distance(first, target) - _distance(last, target) >= 12
        key = route_key(before, target, gesture, recovery)
        count, until = routes.get(key, (0, 0.))
        progressed = not conflict and bool(new_sites or approach or (first is None and last is not None))
        routes[key] = (0, 0.) if progressed else ((count if monotonic() < until else 0) + 1, monotonic() + 90)
        move_id = len(landed) + 1
        landed.append(move_id)
        trace(session, "camera_move", field=region.key, patch=session.field_patch_id, move_id=move_id, phase=phase,
              reason="定位丢失后的恢复" if recovery else reason, target=target, wanted=sorted(goals),
              before=first, after=last, gesture=gesture, elapsed_ms=elapsed_ms, error=error,
              location_source=atlas._last_match if last else None,
              expected_new=sorted((expected - visible) & goals), actual_new=sorted(new_sites),
              progress=progressed,
              outcome=("ground_conflict" if conflict else "coverage" if new_sites
                       else "approach_only" if progressed else "no_progress"))
        if not progressed and session.last_frame is not None:
            save_evidence(session, f"move_{move_id:04}_{region.key}_no_progress", session.last_frame)

    return atlas.goto(target, view, tolerance=25, max_steps=max_steps, accept=accept,
                      on_move=report, allow_route=allowed)


def _position(session, atlas, view, region, *, needs=(), retry, phase=None):
    regular = getattr(session, "four_field_layout", False) and len(region.plots) == 40

    def center_in_working_view(scan):
        point = scan.sites.get(region.world)
        return (not scan.ground_conflict and point is not None
                and 160 <= point[0] <= 799 and 150 <= point[1] <= 365)

    def accept(current):
        scan = _scan(session, atlas, current, region)
        # 当前有可操作的格就先作业。已确认仅有生长中的视野以后再按到期时间检查。
        if _actionable(session, current, scan, retry, phase=phase):
            return True
        if regular:
            return center_in_working_view(scan)
        if needs:
            return bool(scan.sites.keys() & needs)
        return len(scan.sites) >= min(12, len(region.plots))

    scan = _scan(session, atlas, view, region)
    if _actionable(session, view, scan, retry, phase=phase):
        trace(session, "work_here", field=region.key, patch=session.field_patch_id,
              visible=len(scan.sites), ripe=len(scan.ready_sites), empty=len(scan.empty),
              location_source=atlas._last_match)
        return view
    if getattr(session, "field_camera_retry_at", 0.) > monotonic() and atlas.locate(session.last_frame) is None:
        raise CameraPoseUnavailable("当前镜头缺有效地标，已暂缓重复移镜。")
    if regular and not center_in_working_view(scan):
        return _navigate(session, atlas, view, region, region.world, region.plots,
                         "当前无可操作格，尝试定位至这片田",
                         accept=accept, max_steps=6, phase=phase)
    if ((needs and scan.sites.keys() & needs) or (not needs and len(scan.sites) >= min(12, len(region.plots)))):
        return view
    goals = needs or region.plots
    target = atlas.best_workstation(region, goals, harvest=True)
    if target is None and scan.sites:
        return view
    target = target or region.viewpoints[0]
    return _navigate(session, atlas, view, region, target, goals, "田区正常调度", accept=accept, max_steps=6, phase=phase)


def _crop_period(crop):
    from farm_recipe_catalog import load_catalog

    recipe = load_catalog().get(_CROP_NAMES[crop])
    return recipe.seconds if recipe is not None else None


def _field_crop_evidence(ledger, region, scan, secondary, empty):
    seen = {}
    for site in set(region.plots) - empty:
        if site in secondary:
            seen[site] = secondary[site].crop
            continue
        evidence = scan.growing_sites.get(site)
        if evidence is None and site in scan.ready_sites:
            evidence = "wheat"
        prior = ledger.history[ledger.by_world[site]]
        if prior.state in ("growing", "ripe") and prior.crop is not None:
            evidence = prior.crop
        if evidence is not None:
            seen[site] = evidence
    return seen


def _industry_crop(rotation, now):
    return next((crop for crop in rotation.crop_priority
                 if rotation.deficits.get(crop, 0) > 0 and rotation.crop_review.get(crop, 0.0) <= now), None)


def _secondary_bed(session, view, target, scan, rotation, result, *, bare, prepared, preferred=None,
                   max_cells=None, measure_cycle=False, limit_to_deficit=True, sweep_empty=False):
    from crop_vision import batch_crop_supported
    from farm_crop_rotation import _register, _save, rotation_plots, sow_secondary_batch
    from farm_planting import _sow_world

    now = monotonic()
    crop = preferred or _industry_crop(rotation, now)
    if crop is None:
        return view, False
    from farm_crop_rotation import measured_yields

    base_yield = measured_yields().get(crop, {}).get("units_per_small_plot", 1)
    planned_cells = len(bare)
    if limit_to_deficit:
        planned_cells = min(planned_cells, rotation.deficits.get(crop, planned_cells))
    if max_cells is not None:
        planned_cells = min(planned_cells, max_cells)
    if planned_cells <= 0:
        return view, False
    missing = planned_cells * base_yield
    usable = set(bare)
    plots = {key: point for key, point in scan.empty.items()
             if point in usable and key in scan.sites}
    world = next((key for key, point in plots.items() if point == target), None)
    if world is None:
        return view, False
    ledger = rotation_plots(session)
    previous = dict(ledger)
    try:
        sites = getattr(session, "active_field_sites", ())
        if session.emulator.fast_touch and sites and batch_crop_supported(crop):
            targets = sorted(plots, key=lambda site: (_distance(site, world), site))[:planned_cells]
            next_view, _ = _sow_world(session, view, target, (), prepared, sites, targets,
                                      crop=crop, allow_tool_empty=sweep_empty)
            operation = session.last_plot_operation
            for site in operation.confirmed:
                _register(session, crop, site, persist=False)
            if operation.confirmed:
                _save(session)
        else:
            next_view, _ = sow_secondary_batch(
                session, view, target, crop, world=world, plots=plots,
                missing=missing, prepared=prepared,
            )
        if measure_cycle and next_view.screen == "map":
            from farm_crop_rotation import _read_planted_detail, dismiss_crop_detail
            from farm_wheat_debuff import observed_crop_cycle, record_crop_cycle

            atlas = getattr(session, "_harvest_atlas", None)
            if (world in ledger and ledger[world] is not previous.get(world) and ledger[world].crop == crop
                    and world not in session.field_large_plots
                    and atlas is not None and atlas.locate(session.last_frame) is not None):
                (position,) = atlas.to_screen((world,))
                x, y = map(round, position)
                if 77 <= x <= 876 and 108 <= y <= 387:
                    next_view, detail, _ = _read_planted_detail(session, next_view, crop, (x, y))
                    if detail is not None:
                        record_crop_cycle(session, crop, detail.seconds, now)
                        current = _register(session, crop, world, detail, persist=False)
                        if current.ready_at is not None and observed_crop_cycle(session, crop) is not None:
                            # 同一手势确认的普通田同批播下。给查过倒计时的起手格之外留足手势时差。
                            for site, growth in tuple(ledger.items()):
                                if (site != world and site not in session.field_large_plots and growth.crop == crop
                                        and growth is not previous.get(site)):
                                    ready = current.ready_at + max(0, monotonic() - now)
                                    ledger[site] = replace(growth, ready_at=ready,
                                                           due_wall=time() + ready - monotonic())
                        _save(session)
                    next_view = dismiss_crop_detail(session, next_view)
    finally:
        # 幼苗先于详情登记。即使详情关不上，已经核实的新苗也必须抵扣本次缺口。
        confirmed = [growth for site, growth in ledger.items()
                     if growth.crop == crop and growth is not previous.get(site)]
        if confirmed:
            rotation.crop_review.pop(crop, None)
            expected = len(confirmed)
            for demands in (rotation.deficits, rotation.task_deficits):
                remaining = demands.get(crop, 0) - expected
                if remaining > 0:
                    demands[crop] = remaining
                else:
                    demands.pop(crop, None)
        result.secondary_sown += len(confirmed)
        if confirmed:
            result.secondary_counts[crop] += len(confirmed)
            if getattr(session, "four_field_layout", False):
                from farm_world_ledger import for_session

                for_session(session).set_field_crop(session.active_field_key, crop, started=True)
        cached = getattr(session, "cached_crop_ready", {})
        session.cached_crop_ready = cached
        from farm_wheat_debuff import crop_growth_seconds

        period = crop_growth_seconds(session, crop) or _crop_period(crop)
        for growth in confirmed:
            ready = growth.ready_at or (monotonic() + period + 2 if period else None)
            if ready is not None:
                cached[growth.world] = ready
                result.secondary_due = min(result.secondary_due, ready)
    if not confirmed and next_view.screen != "full":
        if getattr(getattr(session, "last_plot_operation", None), "seed_crop_blocked", False):
            result.seed_crop_blocked = True
            return _to_map(session, next_view), True
        if not getattr(session, "four_field_layout", False):
            rotation.crop_review[crop] = monotonic() + 45
        trace(session, "tile_failure", field=getattr(session, "active_field_key", None),
              patch=session.field_patch_id, action="bare", site=world, crop=crop,
              cause="receipt_unconfirmed", error="本笔尚未核对新苗，记录起手格以便复查")
        session.log(f"{_CROP_NAMES[crop]}本笔的新苗待复查，换同一区其它已核实的起点。")
    return _to_map(session, next_view), True


def _visible_secondary_ready(session, view, scan):
    from farm_crop_rotation import inspect_secondary_ready

    known = getattr(session, "secondary_plots", {})
    return {site: known[site].crop for site in scan.sites.keys() & known.keys()
            if inspect_secondary_ready(session, view, site, scan.sites[site])}


def _secondary_harvest(session, view, scan, result, rotation, attempted, ready_sites, field_sites):
    secondary = getattr(session, "secondary_plots", {})
    visible = [
        (world, crop, scan.sites[world])
        for world, crop in secondary.items()
        if world in scan.sites and world not in attempted
    ]
    if not visible:
        return view, False
    from farm_crop_rotation import harvest_secondary_batch

    if getattr(session, "four_field_layout", False):
        visible.sort(key=lambda item: (_distance(item[0], session.active_field_center), item[0]))
    now = monotonic()
    neighbours = {site: point for site, _, point in visible}
    cached = getattr(session, "cached_crop_ready", {})
    for world, crop, point in visible:
        ready = crop.ready_at or cached.get(world)
        if ready is not None and ready > now and world not in ready_sites:
            result.secondary_due = min(result.secondary_due, ready)
            continue
        if world not in ready_sites:
            result.secondary_due = min(result.secondary_due, now + _UNKNOWN_GROWTH_RECHECK)
            continue
        attempted.add(world)
        if getattr(session, "four_field_layout", False):
            trace(session, "field_start", field=session.active_field_key, patch=session.field_patch_id,
                  action="ripe", preferred_center=session.active_field_center, chosen=world,
                  screen=point, planned=len(ready_sites))
        new_view, harvested = harvest_secondary_batch(session, view, world, point, neighbours=neighbours,
                                                       field_sites=field_sites)
        if harvested:
            attempted.update(harvested)
            for site in harvested:
                cached.pop(site, None)
            result.harvested += len(harvested)
            rotation.next_read = 0
        else:
            result.secondary_due = min(result.secondary_due, now + _UNKNOWN_GROWTH_RECHECK)
        return _to_map(session, new_view), True
    return view, False


def _reveal_fields(session, atlas, view, region, points, visited, retry, reason, *, phase=None):
    target = atlas.best_workstation(region, points, avoid=visited, harvest=True)
    if target is None:
        return view, False
    visited.add(target)

    def revealed(current):
        if atlas.transform is None:
            return False
        scan = _scan(session, atlas, current, region)
        return _actionable(session, current, scan, retry) or len(scan.sites.keys() & points) >= min(2, len(points))

    try:
        return _navigate(session, atlas, view, region, target, points, reason,
                         accept=revealed, max_steps=3, phase=phase), True
    except RuntimeError:
        current = session.inspect()
        if current.screen != "map":
            raise
        return current, False


def _work_patch(session, atlas, view, region, rotation, retry, *, already_checked=(),
                expected_empty=(), facility_deadline=None, wheat_only=False, phase=None, sweep=None):
    from farm_crop_rotation import discover_ripe_secondary, harvest_mixed_world, secondary_supported

    from farm_services import (due_production_visit, orchard_needs_attention, station_manifest_recheck_due,
                               station_needs_attention)
    from farm_wheat_debuff import (choose_wheat_replacement, cycle_probe_due, refresh_wheat_debuff,
                                   wheat_growth_seconds)
    from farm_warehouse import planned_harvest_units, prepare_harvest_capacity
    from farm_world_ledger import for_session
    from farm_pass import seed_switch, set_seed_switch

    wheat_patch = wheat_only
    industry = not wheat_only
    harvest_only = phase == "harvest"
    sow_only = phase == "sow"
    full_sow = (sow_only and not wheat_only and getattr(session, "mature_continuous", False) is True
                and getattr(session, "full_warehouse_seed_pass", False) is True)
    four_field = getattr(session, "four_field_layout", False)
    world_ledger = for_session(session)
    sampler = getattr(session, "v23_sampler", None)
    session.active_field_sites = region.plots
    session.active_field_key = region.key
    session.active_field_center = region.world
    session.pass_reserved_seed = None
    result = PatchResult(together=wheat_patch, demand_only=industry)
    view = _to_map(session, view)
    plot_spacing = spacing()
    tried = {"ripe": set(), "bare": set()}
    harvested_since_sow = 0
    on_count = getattr(session.emulator, "on_crop_counts", None)
    continuous = facility_deadline is not None
    started = monotonic()
    deadline = min(started + _PATCH_SLICE_SECONDS, max(started + 8, facility_deadline)) if continuous else started + 48
    if full_sow:
        deadline = facility_deadline
    if wheat_patch:
        deadline = started + _WHEAT_PATCH_SLICE_SECONDS
    finishing, planting = False, sow_only
    surveyed, known_bare = set(already_checked), set(expected_empty)
    survey_moves, seed_moves = 0, 0
    visited_workstations = set()
    last_map_frame, last_map_pose = None, None
    capacity_checked = False
    previous_attempt = getattr(session, "last_plot_operation", None)
    plan = sweep.pass_sowing if sweep is not None and sow_only else None
    reserved_crop = plan.assigned.get(region.name) if plan is not None else None
    for _ in range(1 if full_sow else _MAX_PATCH_ACTIONS):
        session.wait(0)
        now = monotonic()
        field_first = getattr(session, "pass_field_priority", False)
        if not field_first and orchard_needs_attention(session, view, now):
            result.interrupted_for_orchard = True
            break
        if station_needs_attention(session, view, now) or station_manifest_recheck_due(session, view):
            result.interrupted_for_station = True
            break
        if not field_first and due_production_visit(session, view, now):
            result.interrupted_for_production = True
            break
        if view.screen == "full" or (not full_sow and warehouse_needs_clear(session, view)):
            result.unhandled = True
            break
        if (continuous and not field_first and getattr(session, "warehouse_freed_for_services", False)
                and not getattr(session, "pass_harvest_needs_retry", False)):
            break
        if not harvest_only and not full_sow:
            view, checked_effect = refresh_wheat_debuff(session, view)
            if checked_effect:
                view = _to_map(session, view)
                continue
        result.wheat_seconds = wheat_growth_seconds(session) + 2
        if now >= deadline:
            if phase is not None:
                result.unhandled = True
                break
            if wheat_patch and harvested_since_sow and now < deadline + _WHEAT_SOW_TAIL_SECONDS:
                # 密集片区收割占满常规时段时，在同一视角留一段连续补播。
                if not planting:
                    session.log(f"本片已收{result.harvested}块，先在原视角补播，再复查剩余成熟格。")
                planting = True
            elif wheat_patch or result.sown or (continuous and (finishing or not harvested_since_sow)):
                result.unhandled = True
                break
            else:
                # 综合模式已收未播时保留最后一笔，随后给设施让出时间。
                finishing = continuous
        secondary = getattr(session, "secondary_plots", {})
        scan = scan_patch(atlas, session.last_frame, view, region.plots, secondary,
                          spacing=plot_spacing, large_plots=region.large_plots)
        if atlas.transform is None and last_map_frame is not None and atlas.track(
            last_map_frame, last_map_pose, session.last_frame,
        ):
            scan = scan_patch(atlas, session.last_frame, view, region.plots, secondary,
                              spacing=plot_spacing, large_plots=region.large_plots)
        if scan.ground_conflict:
            trace(session, "field_ground_conflict", field=region.key, patch=session.field_patch_id,
                  phase=phase, visible=len(scan.sites), center=_location(atlas, session.last_frame))
            save_evidence(session, f"patch_{session.field_patch_id:03d}_{region.key}_ground_conflict", session.last_frame)
            result.pose_lost = result.unhandled = True
            break
        if not scan.sites and atlas.transform is None:
            world_ledger.observe_field(region, atlas, scan)
            result.pose_lost = True
            result.unhandled = True
            break
        if atlas.transform is not None and getattr(atlas, "_last_match", None) != "同一田区的上一帧":
            last_map_frame, last_map_pose = session.last_frame, atlas.transform
        if industry or wheat_only:
            if discover_ripe_secondary(session, view, scan.sites, scan.empty):
                secondary = session.secondary_plots
                scan = scan_patch(atlas, session.last_frame, view, region.plots, secondary,
                                  spacing=plot_spacing, large_plots=region.large_plots)
        other_ready = _visible_secondary_ready(session, view, scan)
        session.field_ready_secondary = set(other_ready)
        world_ledger.observe_field(region, atlas, scan, secondary_ready=other_ready, frame=session.last_frame)
        if sampler is not None:
            sampler.scan_frame(session.last_frame, view, region, atlas, scan, secondary_ready=other_ready)
        result.existing_growth |= bool(scan.growing)
        surveyed.update(set(scan.empty) | scan.ready_sites.keys() | scan.growing_sites.keys()
                        | (scan.sites.keys() & secondary.keys()))
        known_bare.difference_update(scan.ready_sites.keys() | scan.growing_sites.keys() | secondary.keys())
        known_bare.update(scan.empty)

        def available(candidates, kind):
            return {site: point for site, point in candidates.items()
                    if site not in tried[kind] and retry.ready(kind, site, now)}

        ripe_sites = available(scan.ready_sites, "ripe")
        bare_sites = available(scan.empty, "bare")
        if full_sow:
            # 留给设施的短窗口只处理一笔相邻空格，每格已经由本帧重新定位。
            closest = sorted(bare_sites, key=lambda site: (_distance(site, region.world), site))[:3]
            bare_sites = {site: bare_sites[site] for site in closest}
        ripe, bare = list(ripe_sites.values()), list(bare_sites.values())
        blocked_ripe = (set(scan.ready_sites) | set(other_ready)) - set(ripe_sites) - {
            site for site in other_ready if site not in tried["ripe"] and retry.ready("ripe", site, now)
        }
        other_ready = {site: crop for site, crop in other_ready.items() if site not in blocked_ripe}
        pass_active = getattr(session, "pass_entitlement_seen", False)
        if sow_only and (ripe_sites or other_ready) and (
                pass_active or not (getattr(session, "mature_continuous", False) is True and bare)):
            # 有清晰空地时先补当前这一笔。没有可补空地再切回成熟作物。
            result.harvest_again = True
            break
        if wheat_patch and planting and not bare:
            planting = False
        fill_wheat_gaps = wheat_patch and harvested_since_sow > 0 and bool(bare)
        if sow_only or (not harvest_only and bare and (planting or fill_wheat_gaps or (industry and (
            finishing or (bare and (harvested_since_sow >= 12 or (harvested_since_sow and len(bare) >= 8)))
        )))):
            ripe = []
        other_first = (not ripe or len(other_ready) >= max(3, len(ripe))) and bool(other_ready)
        harvest_now = other_first and not (finishing or planting or fill_wheat_gaps or full_sow)
        if continuous and not capacity_checked and not sow_only and (ripe or harvest_now):
            observed = {site: 1 for site in ripe_sites} if ripe else {}
            if harvest_now:
                observed.update({site: secondary[site].yield_count or 1 for site in other_ready if site in secondary})
            planned_units = planned_harvest_units(session, region.key, observed)
            view, capacity_checked = prepare_harvest_capacity(session, view, planned_units)
            if capacity_checked:
                # 仓库可能重置镜头，从新画面寻找中心格，不使用开仓前的屏幕坐标。
                continue
        if harvest_now:
            previous = result.harvested
            attempted = tried["ripe"] | blocked_ripe
            try:
                view, processed = _secondary_harvest(
                    session, view, scan, result, rotation, attempted, other_ready, region.plots,
                )
            except RuntimeError as error:
                view, processed = _to_map(session, session.inspect()), True
                session.log(f"轮作收获地块仍待复核。{error}")
            new_sites = attempted - tried["ripe"] - blocked_ripe
            tried["ripe"].update(new_sites)
            if processed:
                harvested = result.harvested - previous
                attempt = getattr(session, "last_plot_operation", None)
                if (not harvested and not getattr(attempt, "popup_interruption", None)
                        and "仓满" not in getattr(attempt, "reason", "")):
                    retry.failed("ripe", new_sites, "receipt_unconfirmed")
                harvested_since_sow += harvested
                if on_count and harvested:
                    on_count(harvested, 0)
                if getattr(session, "pass_harvest_needs_retry", False):
                    view = _to_map(session, view)
                    break
                if not pass_active and getattr(session, "pass_entitlement_seen", False):
                    break
                continue
        if not ripe and not (planting or finishing or fill_wheat_gaps or full_sow):
            protected = {site for site, entry in secondary.items()
                         if entry.ready_at is not None and entry.ready_at > now}
            previous = getattr(session, "last_plot_operation", None)
            mature_candidates = {site: point for site, point in scan.sites.items()
                                 if site not in scan.empty and site not in protected}
            try:
                view, collected = harvest_mixed_world(session, view, mature_candidates,
                                                      field_sites=region.plots, exclude=tried["ripe"] | blocked_ripe)
            except RuntimeError as error:
                view, collected = _to_map(session, session.inspect()), ()
                session.log(f"混合成熟地块复核失败。{error}")
            action = getattr(session, "last_plot_operation", None)
            if action is not None and action is not previous:
                start_site = action.path[0] if action.path else None
                retry.record("ripe", start_site, action, previous)
                tried["ripe"].update(action.touched or ((start_site,) if start_site else action.planned))
                if collected:
                    result.harvested += len(collected)
                    harvested_since_sow += len(collected)
                    rotation.next_read = 0.0
                    if on_count:
                        on_count(len(collected), 0)
                else:
                    result.unhandled = True
                view = _to_map(session, view)
                if getattr(session, "pass_harvest_needs_retry", False) or (
                        not pass_active and getattr(session, "pass_entitlement_seen", False)):
                    break
                continue
        if not planting and not ripe and (not bare or harvest_only) and survey_moves < 2 and now < deadline - 6:
            unseen = set(region.plots) - surveyed
            if unseen and atlas.transform is not None:
                survey_moves += 1
                view, reached = _reveal_fields(session, atlas, view, region, unseen, visited_workstations,
                                               retry, "查田区未归类格", phase=phase)
                if not reached and wheat_patch and known_bare:
                    planting = True
                continue
        if not harvest_only and not ripe and not bare and seed_moves < 2 and now < deadline - 4:
            offscreen = {site for site in known_bare - scan.sites.keys()
                         if site not in tried["bare"] and retry.ready("bare", site, now)}
            if offscreen and atlas.transform is not None:
                seed_moves += 1
                view, _ = _reveal_fields(session, atlas, view, region, offscreen, visited_workstations,
                                         retry, "补播已确认但离屏的空格", phase=phase)
                continue
        if not sow_only and not ripe and (not bare or harvest_only) and survey_moves < 2 and now < deadline - 6:
            historical_due = set()
            wall_now = time()
            for site in set(region.plots) - scan.sites.keys() - tried["ripe"]:
                history = world_ledger.history[world_ledger.by_world[site]]
                if ((history.state == "ripe" or history.ready_at and history.ready_at <= wall_now)
                        and retry.ready("ripe", site, now)):
                    historical_due.add(site)
            if historical_due and atlas.transform is not None:
                survey_moves += 1
                view, _ = _reveal_fields(session, atlas, view, region, historical_due, visited_workstations,
                                         retry, "复查离屏或预计到期的田位", phase=phase)
                continue
        if not ripe and (not bare or harvest_only):
            result.unhandled |= bool((scan.ready_sites and not sow_only) or (scan.empty and not harvest_only))
            break
        if fill_wheat_gaps and not planting:
            session.log(f"{region.name}先补播当前视角已核实的{len(bare)}块空田，再继续核对成熟格。")
        elif wheat_patch and not ripe and not planting:
            planting = True
            if result.harvested:
                session.log(f"{region.name}确认收割{result.harvested}块，开始按相邻斜行连续补种。")
        kind = "ripe" if ripe else "bare"
        targets = ripe_sites if ripe else bare_sites
        if four_field:
            world_target = min(targets, key=lambda site: (_distance(site, region.world), site))
            target = targets[world_target]
            trace(session, "field_start", field=region.key, patch=session.field_patch_id, action=kind,
                  preferred_center=region.world, chosen=world_target, screen=target, planned=len(targets))
        else:
            target = choose_start(ripe or bare, (180, 130), serpentine=True)
            world_target = next(site for site, point in targets.items() if point == target)
        previous = getattr(session, "last_plot_operation", None)
        error_reason = None
        trial_confirmed = ()
        tried[kind].add(world_target)
        try:
            if ripe:
                view, harvested = session.harvest_batch(view, target=target, serpentine=True, neighbours=ripe,
                                                        field_sites=region.plots, target_sites=targets)
                result.harvested += harvested
                if harvested and industry:
                    rotation.next_read = min(rotation.next_read, monotonic() + 30)
                if on_count and harvested:
                    on_count(harvested, 0)
                harvested_since_sow += harvested
                view = _to_map(session, view)
                if getattr(session, "pass_harvest_needs_retry", False) or (
                        not pass_active and getattr(session, "pass_entitlement_seen", False)):
                    break
                if not harvested:
                    result.unhandled = True
                    error_reason = "receipt_unconfirmed"
                continue
            prepared = None
            session.pass_seed_bulk = False
            session.pass_reserved_seed = None
            if getattr(session, "pass_harvest_needs_retry", False):
                result.harvest_again = True
                break
            if full_sow and monotonic() >= deadline:
                break
            plan_needs_stock = pass_active and sow_only and industry and (plan is None or not plan.complete_stock)
            if industry and (monotonic() >= rotation.next_read or plan_needs_stock):
                prepared = open_seed(session, view, target)
                view = prepared[0]
                if view.screen == "full":
                    view = _to_map(session, view)
                    continue
                refreshed = rotation.update(session, view)
                if refreshed.screen != "seed" or refreshed.controls.get("selected_empty") != prepared[1]:
                    view = _to_map(session, refreshed)
                    continue
                view = refreshed
                prepared = view, prepared[1], prepared[2]
            if pass_active and sow_only:
                if industry:
                    if plan is None:
                        plan = sweep.pass_sowing = PassSowing()
                    if plan_needs_stock:
                        options = [item for item in session.field_regions if item.name in sweep.sow]
                        options.sort(key=lambda item: (
                            not set(item.plots) <= set(sweep.sow[item.name]),
                            item.key in session.primary_field_keys,
                        ))
                        plan.update(session, rotation.seed_stocks, options)
                    reserved_crop = plan.assigned.get(region.name)
                    if not reserved_crop and (plan.pending or not plan.complete_stock):
                        result.pass_seed_deferred = True
                        view = _to_map(session, view)
                        break
                session.pass_seed_bulk = not reserved_crop and not getattr(session, "_pass_sow_uncertain", False)
                session.pass_reserved_seed = reserved_crop
            if pass_active and not session.pass_seed_bulk:
                if prepared is None:
                    prepared = open_seed(session, view, target)
                    view = prepared[0]
                if view.screen != "seed":
                    view = _to_map(session, view)
                    continue
                if seed_switch(session.last_frame) is not None:
                    view = set_seed_switch(session, view, False)
                    prepared = view, prepared[1], prepared[2]
            now = monotonic()
            demand_crop = _industry_crop(rotation, now) if industry else None
            spare = rotation.spare if industry and rotation.crop_review.get(rotation.spare, 0.0) <= now else "wheat"
            crop = demand_crop or spare
            max_cells = None
            measure_cycle = False
            sweep_empty = False
            if four_field:
                from farm_four_field_policy import FourFieldCrop, NO_VERIFIED_SUPPLY_DEFICIT, assign_field_crop
                from farm_planting import checked_seed_field
                from farm_v2_economics import SEED_COSTS
                from farm_yield_meter import read_tuntian_coins

                empty = set(known_bare)
                if not set(region.plots) <= empty:
                    occupied = _field_crop_evidence(world_ledger, region, scan, secondary, empty)
                    if not occupied:
                        if prepared is None:
                            prepared = open_seed(session, view, target)
                            view = prepared[0]
                        if view.screen != "seed":
                            view = _to_map(session, view)
                            continue
                        empty.update(checked_seed_field(session, prepared, region, world_target))
                occupied = _field_crop_evidence(world_ledger, region, scan, secondary, empty)
                if reserved_crop:
                    conflict = any(planted != reserved_crop for planted in occupied.values())
                    verified = len(set(region.plots) - empty - occupied.keys()) <= 1 and not scan.ground_conflict
                    choice = FourFieldCrop(reserved_crop, "库存低于20，整片田补种") if verified and not conflict else None
                    reason = "保留补料田，等待原作物收空并核实全部田格"
                elif session.pass_seed_bulk:
                    from farm_four_field_policy import choose_economic_crop

                    eligible = ("wheat",) if wheat_only else tuple(
                        name for name in _CROP_NAMES if name == "wheat" or secondary_supported(name))
                    choice = choose_economic_crop(session, rotation, eligible, now=now)
                    reason = "未核实适合统一播种的经济作物"
                else:
                    choice, reason = assign_field_crop(
                        session, rotation, world_ledger, region, occupied=occupied,
                        fully_empty=set(region.plots) <= empty,
                        eligible=("wheat",) if wheat_only else
                        (name for name in _CROP_NAMES if name == "wheat" or secondary_supported(name)),
                        wheat_only=wheat_only, now=now,
                    )
                if choice is None:
                    view = _to_map(session, view)
                    if reason == NO_VERIFIED_SUPPLY_DEFICIT:
                        result.supply_idle = True
                        session.log(f"{region.name}暂留补料田，下一次库存更新后复查。")
                        break
                    result.unhandled = True
                    result.pass_seed_deferred = bool(reserved_crop)
                    error_reason = reason
                    session.log(f"{region.name}暂缓播种。{reason}。")
                    break
                crop = choice.crop
                demand_crop = crop if rotation.deficits.get(crop, 0) > 0 else None
                cost = SEED_COSTS[_CROP_NAMES[crop]]
                if cost:
                    coins = read_tuntian_coins(session.last_frame)
                    if coins is None or coins < cost:
                        if coins is None:
                            save_evidence(session, f"seed_wallet_wait_{session.field_patch_id:03d}_{region.key}",
                                          session.last_frame)
                        view = _to_map(session, view)
                        result.unhandled = True
                        session.log(f"{region.name}播种{_CROP_NAMES[crop]}所需屯田币余额待核。")
                        error_reason = "seed_budget_unverified"
                        break
                    budget = coins // cost
                    # 黄金田按四格普通田预留播种费，避免拖到半路耗尽余额。
                    max_cells = budget - 3 * len(region.large_plots)
                    if session.pass_seed_bulk:
                        need = sum(len(item.plots) + 3 * len(item.large_plots) for item in session.field_regions
                                   if plan is None or item.name not in plan.assigned)
                        if budget < need:
                            session.pass_seed_bulk = False
                            if prepared is not None:
                                view = set_seed_switch(session, view, False)
                                prepared = view, prepared[1], prepared[2]
                    if max_cells <= 0:
                        view = _to_map(session, view)
                        result.unhandled = True
                        error_reason = "seed_budget_unverified"
                        break
                sweep_empty = max_cells is None or max_cells >= len(region.plots)
                if crop != "wheat":
                    measure_cycle = cycle_probe_due(session, crop, now=now)
                session.log(f"{region.name}安排{_CROP_NAMES[crop]}。{choice.reason}。")
                trace(session, "crop_choice", field=region.key, patch=session.field_patch_id,
                      crop=crop, reason=choice.reason, limit=max_cells, candidates=len(bare_sites))
            elif demand_crop is None and crop == "wheat":
                replacement = choose_wheat_replacement(
                    session, (key for key in _CROP_NAMES if secondary_supported(key)),
                )
                if replacement is not None:
                    from farm_yield_meter import read_tuntian_coins

                    coins = read_tuntian_coins(session.last_frame)
                    if (coins is None or coins < replacement.cost or
                            rotation.crop_review.get(replacement.crop, 0.0) > now):
                        # 只暂停本轮补种，仍先收已经成熟的作物和处理设施。
                        result.unhandled = True
                        if getattr(session, "wheat_debuff_budget_note", 0) <= now:
                            session.wheat_debuff_budget_note = now + _UNKNOWN_GROWTH_RECHECK
                            session.log(f"小麦减益期间，{replacement.name}播种余额或上次结果待核，保留空格复查。")
                        view = _to_map(session, view)
                        break
                    crop = replacement.crop
                    max_cells = coins // replacement.cost
                    measure_cycle = cycle_probe_due(session, crop, now=now)
                    if measure_cycle:
                        attempts = getattr(session, "economic_cycle_probe_at", None)
                        if attempts is None:
                            attempts = session.economic_cycle_probe_at = {}
                        if attempts.get(crop, 0) > now:
                            result.unhandled = True
                            view = _to_map(session, view)
                            break
                        attempts[crop] = now + 45
                        max_cells = 1
                        session.log(f"{replacement.name}当前成熟时间待核，只在一格已确认空地试播。")
                    if getattr(session, "wheat_debuff_switch_note", None) != replacement:
                        session.wheat_debuff_switch_note = replacement
                        session.log(
                            f"按普通田直接出售收益，{replacement.name}约{replacement.net_hour:.2f}、"
                            f"减益小麦约{replacement.wheat_net_hour:.2f}屯田币/格/小时。"
                            f"空地临时补种{replacement.name}，已种作物照常成熟和收割。"
                        )
            if full_sow:
                if monotonic() >= deadline:
                    view = _to_map(session, view)
                    break
                sweep_empty = measure_cycle = False
            if crop != "wheat":
                before_count = result.secondary_sown
                before_sites = set(secondary)
                view, planted = _secondary_bed(
                    session, view, target, scan, rotation, result, bare=bare, prepared=prepared,
                    preferred=crop, max_cells=max_cells, measure_cycle=measure_cycle,
                    limit_to_deficit=not four_field, sweep_empty=sweep_empty,
                )
                trial_confirmed = set(getattr(session, "secondary_plots", {})) - before_sites
                if result.seed_crop_blocked:
                    result.unhandled = True
                    error_reason = "field_crop_conflict"
                    break
                if planted:
                    if result.secondary_sown > before_count:
                        harvested_since_sow = 0
                    else:
                        error_reason = "receipt_unconfirmed"
                    continue
                view = _to_map(session, view)
                error_reason = "strategy_or_crop_unavailable"
                continue
            active_sites = bare_sites
            if industry and demand_crop == "wheat":
                ordered = sorted(bare_sites, key=lambda site: (_distance(bare_sites[site], target), site))
                active_sites = ordered[:max_cells if four_field else rotation.deficits["wheat"]]
            view, seeded = sow(session, view, target, bare, prepared=prepared, serpentine=True,
                               restrict=True, continuous=True, field_sites=region.plots, target_sites=active_sites,
                               allow_tool_empty=sweep_empty)
            if getattr(getattr(session, "last_plot_operation", None), "seed_crop_blocked", False):
                result.seed_crop_blocked = result.unhandled = True
                error_reason = "field_crop_conflict"
                break
            if industry and seeded and demand_crop == "wheat":
                rotation.deficits["wheat"] = max(0, rotation.deficits["wheat"] - seeded)
            if seeded:
                if four_field:
                    world_ledger.set_field_crop(region.key, crop, started=True)
                harvested_since_sow = 0
                if on_count:
                    on_count(0, seeded)
            result.sown += seeded
            if seeded:
                result.last_sow = monotonic()
                if result.first_sow is None:
                    result.first_sow = result.last_sow
            view = _to_map(session, view)
            if not seeded:
                result.unhandled = True
                error_reason = "receipt_unconfirmed"
        except RuntimeError as error:
            view = _to_map(session, session.inspect())
            result.unhandled = True
            error_reason = str(error)
            session.log(f"同片一处操作未确认，换用仍清晰的地块。{error}")
        finally:
            action = getattr(session, "last_plot_operation", None)
            if not result.supply_idle or action is not previous:
                retry.record(kind, world_target, action, previous, error=error_reason, confirmed=trial_confirmed)
            if action is not None and action is not previous:
                visited = (set(action.confirmed) if getattr(action, "popup_interruption", None)
                           else set(action.touched) & set(action.planned))
                tried[kind].update(visited)
                surveyed.update(action.confirmed)
                if kind == "bare":
                    known_bare.difference_update(action.confirmed)
                    known_bare.update(action.known_failed)
            surveyed.update(trial_confirmed)
            known_bare.difference_update(trial_confirmed)
            if error_reason and action is previous:
                trace(session, "tile_failure", field=region.key, patch=session.field_patch_id,
                      action=kind, site=world_target, cause=retry.causes.get((kind, world_target)), error=error_reason)
    else:
        result.unhandled = True
    if view.screen == "map":
        secondary = getattr(session, "secondary_plots", {})
        final_scan = scan_patch(atlas, session.last_frame, view, region.plots, secondary,
                                spacing=plot_spacing, large_plots=region.large_plots)
        if atlas.transform is None and last_map_frame is not None and atlas.track(
            last_map_frame, last_map_pose, session.last_frame,
        ):
            final_scan = scan_patch(atlas, session.last_frame, view, region.plots, secondary,
                                    spacing=plot_spacing, large_plots=region.large_plots)
        other_ready = _visible_secondary_ready(session, view, final_scan)
        world_ledger.observe_field(region, atlas, final_scan, secondary_ready=other_ready, frame=session.last_frame)
        if sampler is not None:
            sampler.scan_frame(session.last_frame, view, region, atlas, final_scan, secondary_ready=other_ready)
        result.ripe_sites = frozenset(final_scan.ready_sites.keys() | other_ready.keys())
        result.mature_remaining = len(result.ripe_sites)
        if sow_only and any(retry.ready("ripe", site, monotonic()) for site in result.ripe_sites):
            result.harvest_again = True
        result.recognized_remaining = len(final_scan.sites)
        result.unknown_visible = frozenset(final_scan.sites.keys() - final_scan.empty.keys() - final_scan.ready_sites.keys()
                                           - final_scan.growing_sites.keys() - other_ready.keys())
        surveyed.update(final_scan.empty.keys() | final_scan.ready_sites.keys() | final_scan.growing_sites.keys()
                        | (final_scan.sites.keys() & secondary.keys()))
        known_bare.difference_update(final_scan.ready_sites.keys() | final_scan.growing_sites.keys() | secondary.keys())
        known_bare.update(final_scan.empty)
    result.pending_empty = len(known_bare)
    if reserved_crop:
        occupied = _field_crop_evidence(world_ledger, region, final_scan, secondary, known_bare) if view.screen == "map" else {}
        result.pass_seed_complete = not known_bare and all(occupied.get(site) == reserved_crop for site in region.plots)
        result.pass_seed_deferred |= not result.pass_seed_complete and not result.harvest_again
    result.empty_sites = frozenset(known_bare)
    now = monotonic()
    result.retryable_empty = frozenset(site for site in known_bare if retry.ready("bare", site, now))
    attempt = getattr(session, "last_plot_operation", None)
    result.capacity_interrupted = bool(attempt is not None and attempt is not previous_attempt
                                       and attempt.action == "harvest" and "仓满" in attempt.reason)
    result.checked_sites = frozenset(surveyed)
    result.unread_sites = frozenset(set(region.plots) - surveyed)
    result.unread_cells = len(result.unread_sites)
    wall_now = time()
    tracked = getattr(session, "secondary_plots", {})
    for site in set(region.plots) - known_bare - result.ripe_sites:
        if site in tracked and tracked[site].ready_at is not None:
            ready = tracked[site].ready_at
            result.secondary_due = min(result.secondary_due, ready if ready > now else now + _UNKNOWN_GROWTH_RECHECK)
        else:
            history = world_ledger.history[world_ledger.by_world[site]]
            if history.state == "growing" and history.crop == "wheat" and history.ready_at is not None:
                left = history.ready_at - wall_now
                result.wheat_due = min(result.wheat_due, now + (left if left > 0 else _UNKNOWN_GROWTH_RECHECK))
            elif site in result.unknown_visible:
                result.secondary_due = min(result.secondary_due, now + _UNREGISTERED_INDUSTRY_RECHECK)
    result.unhandled |= bool((result.pending_empty and not result.supply_idle) or result.unread_cells
                             or result.mature_remaining)
    if result.unhandled:
        if result.seed_crop_blocked:
            result.next_recheck = now + 75
        elif sow_only and known_bare and not result.retryable_empty:
            result.next_recheck = min(retry.until["bare", site] for site in known_bare)
        elif sow_only and known_bare and getattr(session, "mature_continuous", False) is True:
            result.next_recheck = now + (6 if result.sown or result.secondary_sown else 12)
        else:
            result.next_recheck = now + (22 if result.harvested or result.sown or result.secondary_sown else 65)
    result.elapsed = monotonic() - started
    return view, result


def _report(session, region, result, phase=None):
    crops = "、".join(f"{_CROP_NAMES[key]} {count} 块" for key, count in result.secondary_counts.items())
    suffix = f"，播种{crops}" if crops else ""
    if result.pending_empty:
        if result.supply_idle:
            suffix += f"，保留 {result.pending_empty} 块空地供后续补料"
        elif phase == "harvest":
            suffix += f"，已核空地 {result.pending_empty} 块，留待补播"
        else:
            suffix += f"，仍有 {result.pending_empty} 块待复核空地"
    if result.unread_cells:
        suffix += f"，{result.unread_cells} 块还需换视角"
    if result.unhandled and (phase != "harvest" or result.unread_cells or result.mature_remaining):
        suffix += "，还有未确认动作，保留等待复查"
    harvested, sown = getattr(session, "round_totals", (0, 0))
    session.round_totals = harvested + result.harvested, sown + result.sown
    revisit = datetime.now() + timedelta(seconds=max(0, result.revisit() - monotonic()))
    session.log(
        f"{region.name}确认收割 {result.harvested} 块、播种小麦 {result.sown} 块{suffix}。"
        f"本次连接累计收 {session.round_totals[0]}、播麦 {session.round_totals[1]}，"
        f"预计 {revisit:%H:%M:%S} 起复查本片。"
        f" 本次耗时{result.elapsed:.1f}秒，末帧可操作{result.recognized_remaining}格，"
        f"仍见成熟{result.mature_remaining}格。"
    )
    trace(session, "field_summary", field=region.key, patch=session.field_patch_id,
          phase=phase,
          moves=session.field_navigation_moves[session.field_move_start:], elapsed_ms=round(result.elapsed * 1000),
          registered=len(region.plots), classified=sorted(result.checked_sites), unread=sorted(result.unread_sites),
          harvested=result.harvested, sown_wheat=result.sown, sown_secondary=result.secondary_sown,
          visible_at_end=result.recognized_remaining, mature_remaining=result.mature_remaining,
          pending_empty=result.pending_empty, pose_lost=result.pose_lost,
          remaining_empty=sorted(result.empty_sites), remaining_ripe=sorted(result.ripe_sites),
          unresolved_at_screen=sorted(result.unknown_visible),
          interrupted_for_station=result.interrupted_for_station,
          interrupted_for_orchard=result.interrupted_for_orchard,
          interrupted_for_production=result.interrupted_for_production)
    if session.last_frame is not None and getattr(session, "v22_field_evidence_dir", None):
        from farm_world_ledger import for_session

        ledger = for_session(session)
        field = ledger.geometry[ledger.by_world[region.plots[0]]].field
        image = ledger.overlay(session.last_frame, field)
        if result.unhandled or result.sown or result.secondary_sown or result.harvested:
            save_evidence(session, f"patch_{session.field_patch_id:03}_{region.key}", image)


def _seed_during_full_warehouse(session, atlas, view, layout, rotation, retry, sweep, deadline):
    """给已定位的空田补一笔；满仓弹窗、待收设施和未确认地块均交回调度。"""
    from farm_services import (due_production_visit, orchard_needs_attention, station_manifest_recheck_due,
                               station_needs_attention)

    now = monotonic()
    if (getattr(session, "mature_continuous", False) is not True or view.screen != "map"
            or now >= deadline or now < getattr(session, "full_warehouse_seed_retry", 0.0)
            or station_needs_attention(session, view) or station_manifest_recheck_due(session, view)
            or due_production_visit(session, view) or orchard_needs_attention(session, view)):
        return view
    cursor = getattr(session, "full_warehouse_seed_cursor", 0)
    order = layout[cursor:] + layout[:cursor]
    if atlas.locate(session.last_frame) is None:
        session.full_warehouse_seed_retry = now + 8
        return view
    region = None
    for candidate in order:
        scan = _scan(session, atlas, view, candidate)
        if not scan.ground_conflict and any(retry.ready("bare", site, now) for site in scan.empty):
            region = candidate
            break
    if region is None:
        # 优先回到有空格记录的田；开局没有记录时轮巡四田。单次只平移，不用旧坐标补播。
        pending = {**sweep.deferred_sow, **sweep.sow}
        revisit = getattr(session, "full_warehouse_survey_due", {})
        candidates = [area for area in order if revisit.get(area.key, 0.0) <= now]
        region = next((area for area in candidates if pending.get(area.name)), None)
        if region is None and candidates:
            region = candidates[0]
        if region is not None and now + 2 < deadline:
            target = min(pending[region.name]) if pending.get(region.name) else region.world
            steps = getattr(session, "full_warehouse_survey_steps", 0)
            if getattr(session, "full_warehouse_survey_key", None) != region.key:
                steps = 0
            session.full_warehouse_survey_key = region.key
            try:
                view = atlas.goto(target, view, max_steps=1,
                                  allow_route=lambda pose, point, gesture, recovery: pose is not None and not recovery)
                reached = True
            except RuntimeError:
                view = session.inspect()
                reached = False
            session.full_warehouse_survey_steps = steps + 1
            if reached or steps >= 2:
                session.full_warehouse_seed_cursor = (layout.index(region) + 1) % len(layout)
                session.full_warehouse_survey_steps = 0
                revisit[region.key] = monotonic() + 24
                session.full_warehouse_survey_due = revisit
        session.full_warehouse_seed_retry = monotonic() + 4
        return view

    session.full_warehouse_seed_cursor = (layout.index(region) + 1) % len(layout)
    session.field_patch_id += 1
    session.active_field = region.key
    session.field_move_start = len(session.field_navigation_moves)
    session.full_warehouse_seed_pass = True
    try:
        view, result = _work_patch(session, atlas, view, region, rotation, retry,
                                   facility_deadline=deadline, phase="sow")
    finally:
        session.full_warehouse_seed_pass = False
    refused = view.screen == "full"
    session.full_warehouse_seed_retry = monotonic() + (60 if refused else 4)
    occupied = result.checked_sites - result.empty_sites
    for listing in (sweep.sow, sweep.deferred_sow):
        if region.name in listing:
            remaining = listing[region.name] - occupied
            if remaining:
                listing[region.name] = remaining
            else:
                listing.pop(region.name)
    _report(session, region, result, "sow")
    if refused:
        session.log("播种时出现仓满弹窗，已停止本笔补播，等待腾仓或一分钟后重新核对。")
        return _to_map(session, view)
    return view


def run_rounds(session, view, *, continuous, wheat_only=False):
    """到站抢占安全边界，其他时间按成熟时间巡田。"""
    from farm_crop_rotation import rotation_plots
    from farm_services import (due_production_visit, orchard_needs_attention, run_opening_route, schedule_services,
                               station_manifest_recheck_due, station_needs_attention)
    from farm_wheat_debuff import refresh_wheat_debuff
    from farm_pass import harvest_visible

    start_trace(session)
    session.field_navigation_failures = {}
    session.field_navigation_moves = []
    session.field_patch_id = 0
    retry = TileRetry()
    session.wheat_only = wheat_only
    session.four_field_layout = True
    layout = four_field_regions()
    session.field_regions = layout
    session.primary_field_keys = {item.key for item in layout[:2]}
    atlas = FieldAtlas(session)
    session._harvest_atlas = atlas
    _location(atlas, session.last_frame)
    session.log("按当前摆放登记四片田，前两片主产，另两片补供应缺口。")
    field_sites = {site for region in layout for site in region.plots}
    session.field_large_plots = {site for region in layout for site in region.large_plots}
    ledger = rotation_plots(session)
    session.secondary_plots = {site: entry for site, entry in ledger.items() if site in field_sites}
    last_run = {}
    enable_facilities = continuous
    phased = continuous and not wheat_only
    session.mature_continuous = phased
    pass_active = getattr(session, "pass_entitlement_seen", False)
    if pass_active:
        session.log("已开通周卡/月卡，先处理腾仓和农田，再巡检设施。")
    elif phased:
        view = run_opening_route(session, view, last_run)
    else:
        if station_needs_attention(session, view) or station_manifest_recheck_due(session, view):
            view = schedule_services(session, view, last_run, prefer="station")
        if view.screen == "map":
            view, _ = refresh_wheat_debuff(session, view)
        if view.screen == "map" and getattr(session, "station_manifest_verified", None) is not True:
            view = schedule_services(session, view, last_run, prefer="station")
        if enable_facilities:
            from orchard_vision import orchard_fruit

            if len(orchard_fruit(session.last_frame)) >= 2:
                view = schedule_services(session, view, last_run, prefer="orchard")
    view = _to_map(session, view)
    route = layout
    _location(atlas, session.last_frame)
    due = {region.name: 0.0 for region in route}
    sweep = FieldSweep(set(due), sow_after_each_field=not pass_active) if phased or pass_active else None
    if sweep is not None:
        session.log("周卡/月卡先巡查四田并收获，随后分田补种再一键播种。" if pass_active
                    else "开始巡查四田，每片收割后先补播已确认的空格。")
    rotation = Rotation()
    industry = next((item for item in route if item.key == "industry"), None)
    supply_areas = route if not wheat_only else ()
    facility_interval = 8 if phased else _FACILITY_RECHECK
    next_facility = monotonic() + facility_interval if enable_facilities else float("inf")

    material = getattr(session, "bulletin_material_plan", None)
    cursor = route.index(industry) if supply_areas and industry and material and material.missing else 0
    passes = Counter()
    unresolved = {}
    surveyed = {region.key: set() for region in route}
    quick_harvest_at = 0.0
    field_priority_until = monotonic() + 45
    while due:
        session.wait(0)
        if not pass_active and getattr(session, "pass_entitlement_seen", False):
            pass_active = True
            if sweep is None:
                sweep = FieldSweep(set(due))
            else:
                sweep.sow_after_each_field = False
        retry_pass_harvest = getattr(session, "pass_harvest_needs_retry", False)
        if pass_active and warehouse_needs_clear(session, view):
            # 批收剩余作物优先使用刚腾出的仓位，其它设施仍按原来的到期规则复查。
            if view.screen == "full":
                from farm_services import station_priority_map

                view = station_priority_map(session, view)
            if view.screen == "map":
                view = clear_full_warehouse(session, view)
        if pass_active and view.screen == "map" and not warehouse_needs_clear(session, view) and (
                retry_pass_harvest or not sweep.sow or sweep.harvest) and monotonic() >= quick_harvest_at:
            view, used = harvest_visible(session, view)
            quick_harvest_at = monotonic() + (1.2 if used else 5)
            if used:
                field_priority_until = monotonic() + 45
                if view.screen == "full":
                    continue
            if view.screen != "map":
                view = _to_map(session, view)
        field_first = pass_active and (retry_pass_harvest or monotonic() < field_priority_until and
                                       (bool(sweep.harvest) or bool(sweep.sow) and sweep.phase == "harvest"
                                        or any(due[name] <= monotonic() for name in sweep.sow)))
        session.pass_field_priority = field_first
        if getattr(session, "production_demand_changed", False) is True:
            session.production_demand_changed = False
            rotation.next_read = 0.0
            for area in route:
                if area.key not in session.primary_field_keys and area.name in due:
                    due[area.name] = min(due[area.name], monotonic())
        if not field_first and orchard_needs_attention(session, view):
            view = schedule_services(session, view, last_run, prefer="orchard")
            if pass_active:
                field_priority_until = monotonic() + 45
            continue
        if getattr(session, "station_stock_changed", False):
            session.station_stock_changed = False
            rotation.next_read = 0.0
            rotation.stocks.clear()
            stamp = monotonic()
            for name in due:
                due[name] = min(due[name], stamp)
        if station_needs_attention(session, view) or station_manifest_recheck_due(session, view):
            view = schedule_services(session, view, last_run, prefer="station")
            rotation.next_read = 0.0
            next_facility = monotonic() + facility_interval
            continue
        urgent = None if field_first else due_production_visit(session, view)
        if urgent:
            view = schedule_services(session, view, last_run, prefer=urgent)
            if pass_active:
                field_priority_until = monotonic() + 45
            continue
        if view.screen == "map" and warehouse_needs_clear(session, view):
            view = _to_map(session, view)
            if getattr(session, "warehouse_needs_clear", False):
                if not continuous:
                    return view
                # 留出驿站与可消耗库存的设施，暂停会立刻撞上仓满的田间收取。
                if monotonic() >= next_facility:
                    view = schedule_services(session, view, last_run)
                    next_facility = monotonic() + facility_interval
                if (sweep is not None and not pass_active and view.screen == "map"
                        and warehouse_needs_clear(session, view)):
                    view = _seed_during_full_warehouse(session, atlas, view, route, rotation, retry,
                                                       sweep, next_facility)
                session.wait(4)
                view = session.inspect()
                continue
        if enable_facilities and not field_first and getattr(session, "warehouse_freed_for_services", False):
            session.warehouse_freed_for_services = False
            last_service_run = dict(last_run)
            resumable = ("orchard",) if wheat_only else ("orchard", "livestock", "workshop")
            for task in resumable:
                view = schedule_services(session, view, last_run, prefer=task)
                if last_run != last_service_run or warehouse_needs_clear(session, view):
                    next_facility = monotonic() + facility_interval
                    break
            if warehouse_needs_clear(session, view):
                continue
        if not wheat_only and not field_first:
            view = claim_ready_calendar(session, view)
        now = monotonic()
        at_sweep_boundary = sweep is not None and not sweep.harvest and not sweep.sow
        order = route[cursor:] + route[:cursor]
        local_region = None
        visible_mature = at_sweep_boundary and bool(getattr(view, "ready", ()))
        if (wheat_only and sweep is None or visible_mature) and view.screen == "map" and atlas.locate(session.last_frame) is not None:
            for candidate in order:
                if candidate.name in due and _actionable(
                        session, view, _scan(session, atlas, view, candidate), retry,
                        phase="harvest" if visible_mature else None):
                    due[candidate.name] = min(due[candidate.name], now)
                    local_region = candidate
                    break
        if sweep is None:
            ready_regions = sorted((item for item in order if item.name in due and due[item.name] <= now),
                                   key=lambda item: due[item.name])
        else:
            former_phase = sweep.phase
            if retry_pass_harvest and not sweep.harvest:
                unchecked = set(due) - getattr(session, "pass_harvest_checked", set())
                sweep.harvest.update(unchecked)
            stages = sweep.advance(due, now)
            if at_sweep_boundary and sweep.phase == "harvest":
                for area in route:
                    if area.name in stages:
                        surveyed[area.key].clear()
            if sweep.phase == "sow" and former_phase == "harvest":
                session.log(f"开始补播{len(stages)}片已核实空地的田。")
                rotation.next_read = 0.0
                if pass_active:
                    for name in stages:
                        due[name] = now
                view, _ = refresh_wheat_debuff(session, view)
                view = _to_map(session, view)
                if station_needs_attention(session, view) or warehouse_needs_clear(session, view):
                    continue
            ready_regions = [item for item in route if item.name in stages]
            if pass_active and sweep.phase == "sow":
                pending = sweep.pass_sowing.pending if sweep.pass_sowing is not None else set()
                ready_regions = [item for item in ready_regions if (not pending or item.name in pending)
                                 and due[item.name] <= now]
            elif retry_pass_harvest:
                ready_regions = [area for area in ready_regions if due[area.name] <= now]
        region = local_region or (ready_regions[0] if ready_regions else None)
        wait_for = (set(stages) & pending or pending) if (pass_active and sweep is not None and sweep.phase == "sow") else ()
        field_due = min((due[name] for name in wait_for), default=min(due.values()))
        facility_deadline = next_facility + (12 if phased else _FACILITY_MAX_DEFER) if enable_facilities else None
        # 至少留出一个短等熟窗口再开设施。连片到期时也要留一次设施机会。
        if enable_facilities and not field_first and now >= next_facility and (
            now >= facility_deadline or (sweep is None or region is None or at_sweep_boundary)
            and (at_sweep_boundary or field_due - now >= _FACILITY_WINDOW)
        ):
            previous_plan = getattr(session, "bulletin_material_plan", None)
            previous_station = getattr(session, "station_demand", None)
            view = schedule_services(session, view, last_run)
            current_plan = getattr(session, "bulletin_material_plan", None)
            if supply_areas and (current_plan != previous_plan or
                                 getattr(session, "station_demand", None) != previous_station):
                rotation.next_read = 0.0
                if current_plan is not None and current_plan.missing and (
                    previous_plan is None or current_plan.missing != previous_plan.missing
                    or current_plan.requested != previous_plan.requested
                ):
                    for area in supply_areas:
                        if area.name in due:
                            due[area.name] = min(due[area.name], monotonic())
            next_facility = monotonic() + facility_interval
            continue
        if region is None:
            if not continuous and sweep is not None and not sweep.harvest and not sweep.sow and not sweep.deferred_sow:
                return view
            facility_due = next_facility if now < next_facility else facility_deadline
            orchard_due = (getattr(session, "orchard_next_check", None) or float("inf")) if phased else float("inf")
            session.wait(max(.12, min(8.0, field_due - now, facility_due - now,
                                    orchard_due - now if orchard_due > now else 8.0)))
            # 无点击等待时也读取新画面，成熟标志与到站通知才能进入调度。
            view = _to_map(session, session.inspect())
            continue

        if (local_region is None and len(ready_regions) > 1 and view.screen == "map"
                and atlas.locate(session.last_frame) is not None):
            for candidate in ready_regions:
                recent = _scan(session, atlas, view, candidate)
                if _actionable(session, view, recent, retry, phase=sweep.phase if sweep is not None else None):
                    region = candidate
                    break

        cursor = (route.index(region) + 1) % len(route)
        session.field_patch_id += 1
        session.active_field = region.key
        session.field_move_start = len(session.field_navigation_moves)
        try:
            missing = unresolved.get(region.key, frozenset())
            if sweep is not None and sweep.phase == "sow":
                missing = sweep.sow.get(region.name) or missing
            view = _position(session, atlas, view, region, needs=missing, retry=retry,
                             phase=sweep.phase if sweep is not None else None)
        except RuntimeError as error:
            view = session.inspect()
            if view.screen != "map":
                raise
            if isinstance(error, CameraPoseUnavailable):
                now = monotonic()
                if getattr(session, "field_camera_retry_at", 0.0) <= now:
                    session.field_camera_retry_at = now + _NAVIGATION_RECHECK
                if (continuous and now >= getattr(session, "field_camera_reentry_at", 0.0)
                        and atlas.locate(session.last_frame) is None):
                    from farm_entry import return_to_farm_entrance

                    session.field_camera_reentry_at = now + _CAMERA_REENTRY_INTERVAL
                    try:
                        view = return_to_farm_entrance(session, view)
                    except RuntimeError as reset_error:
                        view = session.inspect()
                        if view.screen != "map":
                            raise
                        session.log(f"田区入口镜头复位暂未完成。{reset_error}")
                    else:
                        pose = _location(atlas, session.last_frame)
                        trace(session, "field_camera_reset", field=region.key, phase=sweep.phase if sweep else None,
                              recovered=pose is not None, reason=str(error))
                        if pose is not None:
                            session.field_camera_retry_at = 0.0
                            session.log("已复核屯田入口视角，继续本轮田区作业。")
                            continue
            trace(session, "field_navigation_failed", field=region.key, patch=session.field_patch_id,
                  phase=sweep.phase if sweep is not None else None,
                  moves=session.field_navigation_moves[session.field_move_start:], reason=str(error),
                  remaining=sorted(missing))
            if continuous:
                due[region.name] = monotonic() + _NAVIGATION_RECHECK
                if sweep is not None:
                    sweep.defer_camera(region.name)
                session.log(f"{region.name}视角暂未定位，先巡其它到期农田与设施。{error}")
            else:
                if sweep is not None:
                    sweep.sow.pop(region.name, None)
                    sweep.harvest.discard(region.name)
                    if sweep.pass_sowing is not None and region.name in sweep.pass_sowing.pending:
                        session.log(f"{region.name}的整田补种未核验，保留余下空田供下次处理。")
                        return view
                del due[region.name]
                session.log(f"{region.name}本次画外部分待复查，继续其它设施。{error}")
            continue
        view, result = _work_patch(
            session, atlas, view, region, rotation, retry, already_checked=surveyed[region.key],
            expected_empty=(sweep.sow.get(region.name, ()) if sweep is not None and sweep.phase == "sow" else ()),
            facility_deadline=(monotonic() + _PATCH_SLICE_SECONDS if sweep is not None else facility_deadline),
            wheat_only=wheat_only, phase=sweep.phase if sweep is not None else None, sweep=sweep,
        )
        passes[region.key] += 1
        surveyed[region.key].update(result.checked_sites)
        result.checked_sites = frozenset(surveyed[region.key])
        result.unread_sites = frozenset(set(region.plots) - surveyed[region.key])
        result.unread_cells = len(result.unread_sites)
        interrupted = result.interrupted_for_station or result.interrupted_for_orchard or result.interrupted_for_production
        if not interrupted:
            unresolved[region.key] = result.unread_sites
        _report(session, region, result, sweep.phase if sweep is not None else None)
        if interrupted:
            due[region.name] = monotonic()
            continue
        if continuous or sweep is not None:
            due[region.name] = result.revisit()
            if sweep is not None and not warehouse_needs_clear(session, view):
                pending_harvest = getattr(session, "pass_harvest_needs_retry", False)
                if pending_harvest and sweep.phase == "harvest":
                    cover = not result.unread_cells or (
                        result.recognized_remaining >= len(region.plots) and result.unread_cells == 1)
                    if cover and not (result.pose_lost or result.mature_remaining or result.capacity_interrupted):
                        session.pass_harvest_checked.add(region.name)
                        if set(due) <= session.pass_harvest_checked:
                            session.pass_harvest_needs_retry = False
                            session.log("仓满后的余田已复查，四田未再发现成熟作物，进入补播。")
                    else:
                        if result.capacity_interrupted:
                            due[region.name] = monotonic()
                        continue
                if sweep.phase == "sow" and sweep.pass_sowing is not None:
                    if result.pass_seed_complete:
                        sweep.pass_sowing.done.add(region.name)
                    if result.pass_seed_deferred and not result.seed_crop_blocked:
                        # 让本片的回执或下一次成熟先到，再来补齐，保留其它空田。
                        recheck = 2 if result.sown or result.secondary_sown else 15
                        due[region.name] = min(due[region.name], monotonic() + recheck)
                sweep.finish(region.name, result)
                if result.harvest_again:
                    surveyed[region.key].clear()
                    session.log(f"{region.name}补播间发现新成熟作物，先收这批再继续补播。")
                if not continuous and not sweep.harvest and not sweep.sow and not sweep.deferred_sow:
                    return view
        elif ((result.pending_empty or result.unread_cells) and passes[region.key] < _MAX_FILL_PASSES
              and (passes[region.key] < 2 or result.harvested or result.sown or result.secondary_sown)):
            due[region.name] = monotonic()
        else:
            del due[region.name]
    return view
