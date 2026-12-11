"""屯田各项服务的单次入口和麦田轮次之间的调度。"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import blake2b
from pathlib import Path
from time import monotonic, time

import numpy as np

from farm_camera import dismiss_field_tool, seek_landmark
from farm_daily_shop import claim_daily_shop_rewards, due_daily_shop
from farm_station import (
    restore_station_schedule, run_station, station_account, station_arrival, station_badge_value,
    station_state, watch_station_eta,
)
from farm_warehouse import PROACTIVE_THRESHOLD, check_wheat, clear_full_warehouse, has_full_notice, warehouse_needs_clear


_NAMES = {
    "wheat_farm": "全田纯麦循环", "farm_all": "综合轮作与设施", "fill_farm": "四片田播种与设施巡查",
    "workshop": "工坊", "livestock": "畜养", "orchard": "果园", "station": "驿站",
    "inventory": "仓库小麦", "bulletin": "布告栏", "daily_shop": "商城每日免费品",
}
_INTERVALS = {"orchard": 5 * 60, "workshop": 12 * 60, "livestock": 15 * 60,
              "inventory": 10 * 60, "bulletin": 10 * 60}
_STATION_PROBE_KEY = object()
_OPENING_ROUTE = ("station", "daily_shop", "orchard", "workshop")
_OPENING_STATE = object()
_STATION_MANIFEST_RECHECK_INTERVAL = 5 * 60
_FULL_PEN_RECHECK = 120
_WAREHOUSE_PANELS = ("warehouse_selected", "warehouse", "warehouse_upgrade", "building_upgrade")


def _sheep_direction(session, view):
    if view.ready or view.empty or view.growing:
        return 800, -190
    from orchard_vision import orchard_growing, orchard_ripe

    if orchard_growing(session.last_frame) or orchard_ripe(session.last_frame):
        return 800, -190
    return -980, 220


def _at_facilities(session, view, visible, world, *, recover=False, probe=None):
    """优先找新田旁连在一起的铡刀坊、仓库和羊圈。"""
    if visible(view) or view.screen != "map":
        return view
    from farm_field_layout import FieldAtlas

    atlas = getattr(session, "_harvest_atlas", None)
    if not isinstance(atlas, FieldAtlas):
        atlas = FieldAtlas(session)
    if probe is not None:
        view = probe(view, atlas)
        if view.screen != "map" or visible(view):
            return view
    try:
        return atlas.goto(world, view, tolerance=45, max_steps=5, accept=visible, work_here=visible)
    except RuntimeError:
        view = session.inspect()
        if probe is not None and view.screen == "map" and not visible(view):
            view = probe(view, atlas)
        if (not recover or view.screen != "map" or visible(view) or atlas.locate(session.last_frame) is not None
                or monotonic() < getattr(session, "field_camera_reentry_at", 0.0)):
            return view
    from farm_entry import return_to_farm_entrance

    session.field_camera_reentry_at = monotonic() + 4 * 60
    try:
        view = return_to_farm_entrance(session, view)
        return view if visible(view) else atlas.goto(world, view, tolerance=45, max_steps=5,
                                                      accept=visible, work_here=visible)
    except RuntimeError:
        return session.inspect()


def _workshop_probe(session, visible):
    from farm_field_trace import trace
    from farm_livestock import find_sheep_entrance

    tried = False

    def probe(view, atlas):
        nonlocal tried
        frame = session.last_frame
        if tried or view.screen != "map" or not atlas.four_fields or atlas.locate(frame) is not None:
            return view
        sheep = find_sheep_entrance(session)
        # 四田布局里，左沿只露羊圈时，同组铡刀坊还在屏幕左侧。
        if sheep is None or not (35 <= sheep[0] < 120 and 250 <= sheep[1] <= 350):
            return view
        gesture = atlas._gesture(frame, (205, 0))
        if gesture is None or gesture[1][0] - gesture[0][0] < 175:
            return view
        tried = True
        started = monotonic()
        error = None
        session.log(f"工坊定位缺少地标，已核实左沿羊圈{sheep}，在草地向右拖一次。")
        try:
            view = atlas._drag_map(gesture)
        except RuntimeError as exc:
            error = str(exc)
            view = session.inspect()
        located = view.screen == "map" and visible(view)
        after = atlas.locate(session.last_frame) if view.screen == "map" else None
        trace(session, "workshop_camera_probe", reason="左沿羊圈已核实，工坊未入镜",
              sheep=sheep, gesture=gesture, before=None,
              after=[round(float(v), 1) for v in after @ (480, 270, 1)] if after is not None else None,
              location_source=atlas._last_match if after is not None else None, entrance_found=located,
              elapsed_ms=round((monotonic() - started) * 1000), error=error)
        session.log("右拖后已核实工坊入口。" if located else "右拖后暂未核实工坊入口，继续原有定位流程。")
        return view

    return probe


def _facility(session, view, task, *, scheduled=False):
    if task == "daily_shop":
        return claim_daily_shop_rewards(session, view)
    if task == "bulletin":
        from farm_bulletin import run_bulletin

        atlas = getattr(session, "_harvest_atlas", None)
        prior = session.last_frame
        pose = atlas.locate(prior) if atlas is not None else None
        result = run_bulletin(session, view)
        session.journey_restocked = False
        if (pose is not None and result.screen == "map" and atlas.locate(session.last_frame) is None
                and atlas.remember_stationary_return(prior, pose, session.last_frame)):
            session.log("退出布告栏后，已根据同一画面的地景复核田区视角。")
        session.moon_last_bulletin = monotonic()
        if getattr(session, "moon_need_bulletin", False):
            session.moon_need_bulletin = False
            session.orchard_seed_retry_at = 0.0
            session.orchard_next_check = monotonic()
        return result
    if task == "workshop":
        from farm_warehouse import read_visible_crop_stock
        from farm_workshop import _entrance, run_workshop

        def workshop_visible(_):
            return _entrance(session.last_frame) is not None

        probe = _workshop_probe(session, workshop_visible) if scheduled else None
        view = _at_facilities(session, view, workshop_visible, (463, 389), recover=scheduled, probe=probe)
        if len(getattr(session, "supply_stock", {})) < 6:
            view = read_visible_crop_stock(session, view)
            view = _at_facilities(session, view, workshop_visible, (463, 389), recover=scheduled, probe=probe)
        if scheduled and getattr(session, "four_field_layout", False) and not workshop_visible(view):
            raise RuntimeError("当前图集未确认工坊入口，保留为下一次设施复查。")
        return run_workshop(session, view)
    if task == "livestock":
        from farm_livestock import find_sheep_entrance, run_livestock

        view = _at_facilities(session, view, lambda _: find_sheep_entrance(session) is not None, (704, 394))
        if find_sheep_entrance(session) is None:
            direction = _sheep_direction(session, view)
            view = seek_landmark(
                session, view, lambda _: find_sheep_entrance(session) is not None,
                purpose="羊圈", world=(698, 589), preferred=direction, allow_reset=True,
            )
        return run_livestock(session, view)
    if task == "orchard":
        from farm_orchard import run_orchard

        return run_orchard(session, view, scheduled=scheduled)
    if task == "inventory":
        view = _at_facilities(session, view, lambda current: "warehouse" in current.controls, (582, 363))
        return check_wheat(session, view)
    return run_station(session, view, check_chests=True)


def _close_service_notice(session, view, task):
    session.tap_control(view, "full_dismiss", "没有识别到仓满提示关闭按钮。")
    close = None

    def visible_exit(current):
        nonlocal close
        if current.screen == "map":
            return True
        if task == "orchard" and current.screen in ("seed", "sickle"):
            return True
        if task == "station" and current.screen in _WAREHOUSE_PANELS:
            return True
        if task == "livestock":
            from farm_livestock import inspect_pen

            if inspect_pen(session.vision, session.last_frame) is not None:
                close = (825, 136)
        elif task == "workshop":
            from farm_workshop import inspect_workshop

            panel = inspect_workshop(session.last_frame)
            if panel is not None:
                close = panel.close
        elif task == "station" and station_state(session.last_frame) is not None:
            close = (883, 75)
        return close is not None

    view = session.expect(visible_exit, f"关闭仓满提示后没有确认{_NAMES[task]}界面或地图。")
    if view.screen == "map":
        return view
    if task == "orchard" and view.screen in ("seed", "sickle"):
        return dismiss_field_tool(session, view)
    if task == "station":
        if view.screen in _WAREHOUSE_PANELS:
            return _close_warehouse_panels(session, view)
        from farm_station import _publish_station

        _publish_station(session, station_state(session.last_frame))
    session.tap(close)
    return session.expect(lambda current: current.screen == "map", "退出设施后未确认屯田地图。")


def _close_warehouse_panels(session, view):
    if view.screen in ("warehouse_upgrade", "building_upgrade"):
        session.tap_control(view, "close", "没有识别到仓库升级页的关闭按钮。")
        view = session.expect(
            lambda current: current.screen in ("map", "warehouse_selected", "warehouse"),
            "关闭仓库升级页后未确认地图或仓库界面。",
        )
    if view.screen == "warehouse_selected":
        session.tap_control(view, "warehouse_open", "没有核实到仓库入口。")
        view = session.expect(lambda current: current.screen == "warehouse", "未确认进入仓库。")
    if view.screen == "warehouse":
        session.tap_control(view, "close", "没有核实到仓库退出按钮。")
        view = session.expect(lambda current: current.screen == "map", "退出仓库后未确认屯田地图。")
    return view


def station_priority_map(session, view):
    """关闭已核实的仓满提示，回到地图核对驿站角标。"""
    if view.screen != "full":
        return view
    session.warehouse_needs_clear = True
    session.tap_control(view, "full_dismiss", "没有识别到仓满提示关闭按钮。")
    view = session.expect(
        lambda current: current.screen in ("map", "sickle", "seed", *_WAREHOUSE_PANELS),
        "关闭仓满提示后未确认地图或仓库界面。",
    )
    if view.screen in ("sickle", "seed"):
        return dismiss_field_tool(session, view)
    return _close_warehouse_panels(session, view)


def _service_station(session, view, *, scheduled):
    session.station_visit_had_receive = False
    session.station_visit_completed_panel = False
    view = station_priority_map(session, view)
    if view.screen != "map":
        raise RuntimeError("未确认屯田地图，无法进入驿站。")
    for attempt in range(2):
        try:
            view = _facility(session, view, "station", scheduled=scheduled)
        except RuntimeError:
            current = session.inspect()
            if current.screen != "full":
                raise
            view = current
        if view.screen != "full":
            return view
        # 地图上已经有仓满角标时仍先收站货。只有站内本次操作弹出仓满才转去腾仓。
        session.warehouse_needs_clear = True
        view = _close_service_notice(session, view, "station")
        if not station_arrival(session.last_frame):
            return view
        if attempt:
            raise RuntimeError("驿站再次提示仓满，剩余到站车辆待复查。")
        from farm_v2_supply import protection_for

        if not protection_for(session).station_known:
            raise RuntimeError("驿站收货时提示仓满，货单还未完整核对，保留预留库存。")
        session.log("驿站收货时提示仓满，已核实货单，腾仓后复查余车。")
        view = clear_full_warehouse(session, view)
        if getattr(session, "warehouse_needs_clear", False):
            raise RuntimeError("腾仓仍待复核，到站车辆留待下次收取。")
    return view


def _process(session, view, task, *, scheduled=False):
    if task == "station":
        return _service_station(session, view, scheduled=scheduled)
    if task == "daily_shop":
        if view.screen != "map":
            raise RuntimeError("未确认屯田地图，暂不打开每日免费商城。")
        session.wait(0)
        return _facility(session, view, task, scheduled=scheduled)
    if task == "orchard" and warehouse_needs_clear(session, view):
        from farm_orchard import sow_one_during_full

        view = station_priority_map(session, view)
        if view.screen == "map":
            view = sow_one_during_full(session, view)
        if view.screen == "full":
            session.warehouse_needs_clear = True
            view = _close_service_notice(session, view, task)
        return view
    if task == "livestock":
        view = station_priority_map(session, view)
        if view.screen == "map" and warehouse_needs_clear(session, view):
            session.livestock_feed_only = True
            try:
                return _facility(session, view, task, scheduled=scheduled)
            finally:
                session.livestock_feed_only = False
    if scheduled and task == "bulletin" and view.screen == "map" and warehouse_needs_clear(session, view):
        # 布告交付可腾出库存，等仓库复查期间仍按原有预留和消费规则处理。
        return _facility(session, view, task, scheduled=scheduled)
    if scheduled and task == "workshop" and view.screen == "map" and warehouse_needs_clear(session, view):
        # 排产先消耗现货。真正腾出足够空间前，取餐留在工坊。
        session.workshop_enqueue_only = True
        try:
            return _facility(session, view, task, scheduled=scheduled)
        finally:
            session.workshop_enqueue_only = False
    if task in ("wheat_farm", "farm_all", "fill_farm"):
        view = station_priority_map(session, view)
    elif not scheduled and has_full_notice(view):
        view = session.sell_wheat(view)
        if task == "inventory":
            return view
    if view.screen != "map":
        raise RuntimeError(f"未确认屯田地图，无法进入{_NAMES[task]}。")
    session.wait(0)

    if task in ("wheat_farm", "farm_all", "fill_farm"):
        from farm_rounds import run_rounds

        view = run_rounds(session, view, continuous=task != "fill_farm", wheat_only=task == "wheat_farm")
        if task == "fill_farm":
            session.log("各片麦田已巡查，开始处理其他设施。")
            for service in ("station", "bulletin", "orchard", "workshop", "livestock"):
                session.log(f"开始处理{_NAMES[service]}。")
                try:
                    view = _process(session, view, service)
                except RuntimeError as error:
                    from farm_recovery import restore_session

                    session.log(f"{_NAMES[service]}先留待复查。{error}")
                    restore_session(session.emulator, session.stop, session.log, allow_entry=False)
                    view = session.expect(lambda each: each.screen == "map", "尚未回到屯田地图。")
                    continue
                session.log(f"{_NAMES[service]}本次处理结束，已返回屯田地图。")
            view = _check_visible_wheat(session, view)
        return view

    for attempt in range(2):
        full_before = view.screen == "map" and warehouse_needs_clear(session, view)
        session.warehouse_needs_clear = False
        try:
            view = _facility(session, view, task, scheduled=scheduled)
        except RuntimeError:
            if session.last_frame is None or session.vision.inspect(session.last_frame).screen != "full":
                raise
            view = session.expect(lambda current: current.screen == "full", "仓满提示已经不在当前画面。")
        if view.screen == "full":
            view = _close_service_notice(session, view, task)
            session.warehouse_needs_clear = True
        interrupted = session.warehouse_needs_clear
        if view.screen != "map":
            raise RuntimeError(f"{_NAMES[task]}处理后未确认回到屯田地图。")
        if interrupted or full_before or has_full_notice(view):
            if scheduled:
                view = clear_full_warehouse(session, view)
                if getattr(session, "warehouse_needs_clear", False):
                    return view
            else:
                view = session.sell_wheat(view, confirmed_full=interrupted)
                session.warehouse_needs_clear = False
            if interrupted and not attempt:
                session.log(f"仓满处理完成，重新进入{_NAMES[task]}。")
                continue
        return view
    return view


def _check_visible_wheat(session, view):
    if view.screen == "map" and "warehouse" in view.controls:
        view = session.sell_wheat(view, threshold=PROACTIVE_THRESHOLD)
        session.wheat_last_check = monotonic()
    return view


def run_service(emulator, stop, log, task, *, service_history=None,
                telemetry_db=None, field_trace=None, field_evidence_dir=None, feedback=None):
    """运行一次指定服务。成功返回 True，收到停止信号时返回 False。"""
    from farm_field_layout import four_field_regions
    from farm_logic import FarmSession, _Stopped

    if task not in _NAMES or task == "inventory":
        raise RuntimeError(f"不支持的屯田服务：{task}")
    session = FarmSession(emulator, stop, log)
    session.four_field_layout = True
    session.field_regions = four_field_regions()
    if telemetry_db is not None:
        from farm_telemetry import Telemetry

        session.telemetry = Telemetry(telemetry_db)
    session.v22_field_trace = field_trace
    session.v22_field_evidence_dir = field_evidence_dir
    session.v23_sampler = feedback
    session.service_history = service_history
    session.wheat_only = task == "wheat_farm"
    try:
        if task == "farm_all" and getattr(emulator, "account_profile", None) is None:
            from farm_growth import growth_scene, observe_account, run_growth

            view = session.inspect()
            if telemetry_db is not None:
                session.growth_database = Path(telemetry_db).with_name("account_progress.sqlite3")
            # 未解锁的地块、果园和设施不能使用已有账号的固定四田图集。
            if getattr(emulator, "growth_ready", False) or growth_scene(session.last_frame, view, session.vision):
                log("综合经营已识别当前账号的成长阶段，从现有农田、引导与等级任务开始。")
                if run_growth(session, view) is None:
                    return True
                session.four_field_layout = True
                session.field_regions = four_field_regions()
            session.observe_growth = observe_account
        view = session.expect(
            lambda current: current.screen in ("map", "full", "seed", "sickle"),
            "请先进入屯田地图，再运行该服务。",
        )
        log(f"开始处理{_NAMES[task]}。")
        if view.screen in ("seed", "sickle"):
            view = dismiss_field_tool(session, view)
        if task in ("wheat_farm", "farm_all", "fill_farm"):
            from farm_pass import sync_passes

            if view.screen == "full":
                view = station_priority_map(session, view)
            view = sync_passes(session, view)
        _process(session, view, task)
        log(f"{_NAMES[task]}本次处理结束，已返回屯田地图。")
        return True
    except _Stopped:
        log("已按要求停止。")
        return False
    except RuntimeError:
        path = session.save_snapshot(f"{task}_stopped")
        if path:
            log(f"停止时的截图 {path}")
        raise



@dataclass
class _ServiceClock:
    started: float
    last_success: dict = field(default_factory=dict)
    retry_after: dict = field(default_factory=dict)
    pending_outputs: dict = field(default_factory=dict)
    next_outputs: dict = field(default_factory=dict)
    panel_reviews: dict = field(default_factory=dict)
    pen_feed_schedule: dict = field(default_factory=dict)
    separate_production_wakes: dict = field(default_factory=dict)
    orchard_check: float = 0.0
    orchard_ready_by: dict = field(default_factory=dict)
    orchard_plot_checks: dict = field(default_factory=dict)
    orchard_service_deadline: float = float("inf")
    orchard_seed_retry: float = 0.0
    moon_last_bulletin: float = -float("inf")
    moon_need_bulletin: bool = False
    bulletin_check: float = 0.0
    bulletin_material: object | None = None
    station_waiting: bool = False
    station_demand: object | None = None
    station_manifest_verified: bool | None = None
    station_manifest_blocked: bool = False
    station_manifest_retry_at: float = 0.0
    station_generic_badge_eta: tuple[float, int, str] | None = None
    station_generic_checked_etas: dict[int, tuple[str, float]] = field(default_factory=dict)


def _account_key(session):
    """只在雷电设备和地图上的个人信息都可读时跨连接复用。"""
    emulator = session.emulator
    instance = getattr(emulator, "_instance", None)
    path = getattr(emulator, "_adb", None)
    package = getattr(emulator, "_package", None)
    serial = getattr(instance, "serial", None)
    vm_pid = getattr(instance, "vm_pid", None)
    frame = session.last_frame
    if not (path and package and serial and vm_pid) or frame is None or frame.shape != (540, 960, 3):
        return None

    from farm_daily_chests import map_account

    profile = getattr(emulator, "account_profile", None)
    account = (profile.account if getattr(profile, "registered", False) is True
               else map_account(frame, package))
    if isinstance(account, str) and account:
        return str(path), serial, vm_pid, package, account

    avatar = frame[24:73, 29:79]
    name = frame[23:39, 97:219].astype(np.int16)
    dark = name.min(axis=2)
    ink = (dark >= 188) & (name.max(axis=2) - dark <= 50)
    if not 35 <= np.count_nonzero(ink) <= 470 or float(avatar.std()) < 11:
        return None
    fingerprint = blake2b(digest_size=16)
    fingerprint.update(avatar.tobytes())
    fingerprint.update(np.packbits(ink).tobytes())
    return str(path), serial, vm_pid, package, fingerprint.digest()


def _restore_orchard_checks(session, clock):
    """重连后合并本次与同账号的观测，被遮挡的画面不能清除上次的镰刀。"""
    local_timers = getattr(session, "orchard_ready_by", {})
    local_checks = getattr(session, "orchard_plot_checks", {})
    stored = clock.orchard_plot_checks
    for cell, check in local_checks.items():
        old = stored.get(cell)
        if old and check.state == "待核" and old.state != "待核":
            continue
        if old and old.state == check.state and check.state in ("待核", "成熟", "空地"):
            check = check._replace(since=min(old.since, check.since), deadline=min(old.deadline, check.deadline),
                                   revisit=min(old.revisit, check.revisit))
        stored[cell] = check
        if check.state != "待核" and cell not in local_timers:
            clock.orchard_ready_by.pop(cell, None)
    clock.orchard_ready_by.update(local_timers)
    session.orchard_ready_by = clock.orchard_ready_by
    session.orchard_plot_checks = stored
    session.orchard_service_deadline = min(getattr(session, "orchard_service_deadline", float("inf")),
                                           clock.orchard_service_deadline)
    planned = (getattr(session, "orchard_next_check", 0.0), clock.orchard_check)
    session.orchard_next_check = min((when for when in planned if when > 0), default=0.0)


def _service_clock(session, last_run, now):
    clock = getattr(session, "_facility_clock", None)
    history = getattr(session, "service_history", None)
    if clock is not None and (history is None or getattr(session, "_facility_account_bound", False)):
        return clock

    identity = _account_key(session) if history is not None else None
    if identity is None:
        # 默认镜头的昵称可能被浅色地景盖住，先用本连接自己的计时。
        if clock is None:
            clock = _ServiceClock(now, last_run)
    else:
        prior_clock = clock
        clock = history.setdefault(identity, _ServiceClock(now))
        if prior_clock is not None:
            clock.station_manifest_retry_at = max(clock.station_manifest_retry_at,
                                                  prior_clock.station_manifest_retry_at)
            hard_retry = prior_clock.retry_after.get("station", 0.0)
            if hard_retry > clock.retry_after.get("station", 0.0):
                clock.retry_after["station"] = hard_retry
            if clock.station_generic_badge_eta is None:
                clock.station_generic_badge_eta = prior_clock.station_generic_badge_eta
                clock.station_generic_checked_etas.update(prior_clock.station_generic_checked_etas)
        session._facility_account_bound = True
        last_run.update(clock.last_success)
        _restore_orchard_checks(session, clock)
        session.orchard_seed_retry_at = getattr(session, "orchard_seed_retry_at", clock.orchard_seed_retry)
        session.moon_last_bulletin = getattr(session, "moon_last_bulletin", clock.moon_last_bulletin)
        session.moon_need_bulletin = getattr(session, "moon_need_bulletin", clock.moon_need_bulletin)
        session.bulletin_next_check = max(getattr(session, "bulletin_next_check", 0.0) or 0.0, clock.bulletin_check or 0.0)
        if getattr(session, "bulletin_material_plan", None) is None:
            session.bulletin_material_plan = clock.bulletin_material
        session.station_waiting = clock.station_waiting or getattr(session, "station_waiting", False)
        if getattr(session, "station_demand", None) is None:
            session.station_demand = clock.station_demand
        if getattr(session, "station_manifest_verified", None) is None:
            session.station_manifest_verified = clock.station_manifest_verified
        session.station_manifest_blocked = (clock.station_manifest_blocked
                                            or getattr(session, "station_manifest_blocked", False))
        if session.station_manifest_blocked:
            session.station_manifest_recheck = True
        for task, due in clock.next_outputs.items():
            name = f"{task}_next_output"
            setattr(session, name, min(getattr(session, name, float("inf")), due))
    from farm_facility_patrol import bind_production_timers

    bind_production_timers(session, clock, now)
    session._facility_clock = clock
    return clock


def _remember_conditions(session, clock):
    clock.orchard_check = getattr(session, "orchard_next_check", clock.orchard_check)
    clock.orchard_ready_by = getattr(session, "orchard_ready_by", clock.orchard_ready_by)
    clock.orchard_plot_checks = getattr(session, "orchard_plot_checks", clock.orchard_plot_checks)
    clock.orchard_service_deadline = getattr(session, "orchard_service_deadline", clock.orchard_service_deadline)
    clock.orchard_seed_retry = getattr(session, "orchard_seed_retry_at", clock.orchard_seed_retry)
    clock.moon_last_bulletin = getattr(session, "moon_last_bulletin", clock.moon_last_bulletin)
    clock.moon_need_bulletin = getattr(session, "moon_need_bulletin", False)
    clock.bulletin_check = getattr(session, "bulletin_next_check", clock.bulletin_check) or 0.0
    clock.bulletin_material = getattr(session, "bulletin_material_plan", clock.bulletin_material)
    clock.station_waiting = getattr(session, "station_waiting", clock.station_waiting)
    clock.station_demand = getattr(session, "station_demand", clock.station_demand)
    clock.station_manifest_verified = getattr(session, "station_manifest_verified", clock.station_manifest_verified)
    clock.station_manifest_blocked = getattr(session, "station_manifest_blocked", False)
    for task in ("workshop", "livestock"):
        stamp = getattr(session, f"{task}_next_output", float("inf"))
        clock.next_outputs[task] = stamp
        clock.separate_production_wakes[task] = (
            getattr(session, f"_{task}_independent_wake", float("inf")),
            getattr(session, f"_{task}_published_review", float("inf")),
        )


def request_station_manifest_recheck(session):
    """仅由确实受货单保护拦住的操作调用。"""
    session.station_manifest_blocked = True
    session.station_manifest_recheck = True
    clock = getattr(session, "_facility_clock", None)
    if clock is not None:
        clock.station_manifest_blocked = True


def _station_manifest_due(session, clock, now):
    demand = getattr(session, "station_demand", None)
    return (getattr(session, "station_manifest_blocked", False)
            and getattr(session, "station_manifest_recheck", False)
            and getattr(session, "station_manifest_verified", None) is False
            and getattr(session, "station_waiting", False)
            and bool(getattr(demand, "vehicles", ()))
            and (clock is None or now >= max(clock.station_manifest_retry_at,
                                             clock.retry_after.get("station", 0.0))))


def station_manifest_recheck_due(session, view):
    return view.screen == "map" and _station_manifest_due(
        session, getattr(session, "_facility_clock", None), monotonic(),
    )


def _station_restocked(session, clock, now):
    if (not getattr(session, "station_waiting", False) or not getattr(session, "station_manifest_verified", False)
            or clock is None or now < max(clock.station_manifest_retry_at, clock.retry_after.get("station", 0.0))):
        return False
    stock = getattr(session, "supply_stock", {})
    demand = getattr(session, "station_demand", None)
    # 货品按车核对。一辆库存已齐即可重试，余车的原料继续保留。
    return any(vehicle.requested and all((stock.get(item) or 0) >= count for item, count in vehicle.requested.items())
               for vehicle in getattr(demand, "vehicles", ()))


def _station_badge_due(session, clock, now):
    if not station_arrival(session.last_frame):
        if clock is not None:
            clock.station_generic_badge_eta = None
            clock.station_generic_checked_etas.clear()
        return False
    if clock is None:
        return True
    if now < clock.retry_after.get("station", 0.0):
        return False
    eta = clock.station_generic_badge_eta
    return eta is None or station_badge_value(session.last_frame) is not None or time() >= eta[0]


def _settle_station_badge(session, clock, view, *, generic_visit):
    if view.screen != "map" or not station_arrival(session.last_frame):
        clock.station_generic_badge_eta = None
        clock.station_generic_checked_etas.clear()
        return
    status = getattr(session, "station_panel_status", None)
    remaining = status in ("receive", None)
    if (generic_visit and not remaining and getattr(session, "station_visit_completed_panel", False)
            and not getattr(session, "station_visit_had_receive", False)
            and station_badge_value(session.last_frame) is None):
        wall = time()
        checked = clock.station_generic_checked_etas
        if (eta := clock.station_generic_badge_eta) is not None and wall >= eta[0]:
            checked[eta[1]] = (eta[2], eta[0])
        future = []
        for row, (place, at) in getattr(session, "station_etas", {}).items():
            previous = checked.get(row)
            if at > wall and not (previous and place == previous[0] and abs(at - previous[1]) <= 90):
                future.append((at, row, place))
        clock.station_generic_badge_eta = min(future, default=None)
        if clock.station_generic_badge_eta is not None:
            return
    clock.station_generic_badge_eta = None
    clock.retry_after["station"] = monotonic() + (12 if remaining else 90)


def _due_services(session, clock, now, view=None, *, prefer=None, first_station=False):
    last = clock.last_success
    if prefer in (None, "orchard") and orchard_needs_attention(session, view, now):
        return "orchard"
    if (prefer in (None, "station") and getattr(session, "station_resume_after_orchard", False) is True
            and now >= clock.retry_after.get("station", 0.0)):
        return "station"
    if prefer in (None, "station") and _station_badge_due(session, clock, now):
        return "station"
    if prefer in (None, "station") and (_station_manifest_due(session, clock, now)
                                        or _station_restocked(session, clock, now)):
        return "station"
    if prefer == "station":
        if now < clock.retry_after.get("station", 0.0):
            return None
        if first_station:
            return "station"
        history = getattr(session, "service_history", None)
        probed = getattr(session, "_station_probe_attempted", False) or bool(
            history is not None and history.get(_STATION_PROBE_KEY)
        )
        if not probed and clock.station_generic_badge_eta is None and getattr(session, "station_manifest_verified", None) is not True:
            return "station"
        return None
    if prefer in (None, "daily_shop") and now >= clock.retry_after.get("daily_shop", 0.0):
        if due_daily_shop(session):
            return "daily_shop"
    due = {
        name: last[name] + interval if name in last else clock.started
        for name, interval in _INTERVALS.items()
    }
    if view is not None and not warehouse_needs_clear(session, view):
        for name in ("workshop", "livestock"):
            due[name] = min(due[name], getattr(session, f"{name}_next_output", float("inf")))
            if getattr(session, f"{name}_patrol", None) is not None:
                due[name] = min(due[name], last.get(name, clock.started) + 3)
        for name, pending in clock.pending_outputs.items():
            if pending:
                due[name] = min(due[name], last.get(name, clock.started - 25) + 25)
        if getattr(session, "livestock_collection_deferred", False):
            due["livestock"] = min(due["livestock"], now)
    orchard = getattr(session, "orchard_next_check", 0.0)
    due["orchard"] = orchard or due["orchard"]
    if (getattr(session, "mature_continuous", False) is not True
            and view is not None and now >= last.get("orchard", -float("inf")) + 45):
        from orchard_vision import orchard_fruit

        if len(orchard_fruit(session.last_frame)) >= 2:
            due["orchard"] = min(due["orchard"], now - 65)
    due["bulletin"] = getattr(session, "bulletin_next_check", 0.0) or due["bulletin"]
    if getattr(session, "inventory_recheck", False):
        due["inventory"] = min(due["inventory"], last.get("inventory", clock.started - 45) + 45)
    if getattr(session, "wheat_only", False):
        # 纯麦的常规调度只看果园和仓库。现货驿站使用前面的到站或初检入口。
        due = {name: due[name] for name in ("orchard", "inventory")}
    if view is not None and warehouse_needs_clear(session, view):
        due = {name: when for name, when in due.items() if name in ("bulletin", "workshop", "livestock")}
        if "livestock" in due:
            # 仓满时只投喂。尚未入库的蛋、奶、毛不触发每25秒的重复巡栏。
            due["livestock"] = last["livestock"] + _FULL_PEN_RECHECK if "livestock" in last else clock.started
        if "workshop" in due:
            # 满仓时优先让工坊用掉原料，给采收留空间。
            due["workshop"] = min(due["workshop"], last.get("workshop", clock.started - 150) + 150)
        if (view.screen == "map" and prefer in (None, "orchard")
                and getattr(session, "mature_continuous", False) is True
                and not getattr(session, "wheat_only", False) and now >= clock.retry_after.get("orchard", 0.)):
            from farm_orchard import full_orchard_sow_due

            if full_orchard_sow_due(session, now):
                due["orchard"] = now
    due = {name: max(when, clock.retry_after.get(name, 0.0)) for name, when in due.items()}
    choices = {name: when for name, when in due.items() if when <= now}
    if ("inventory" in choices and view is not None and "warehouse" not in view.controls
            and not has_full_notice(view) and now - choices["inventory"] < 5 * 60):
        # 密集麦田中看不到仓库，先等一趟回场经过入口；真正仓满仍立即处理。
        del choices["inventory"]
    if not choices:
        return None
    if prefer is not None:
        return prefer if prefer in choices else None

    # 到站走上方立即分支。其余设施按到期时间与短缺加权轮转。
    priority = {"bulletin": 12}
    if view is not None and warehouse_needs_clear(session, view) and "workshop" in choices:
        return "workshop"
    if getattr(session, "moon_need_bulletin", False):
        priority["bulletin"] = 90
    elif "bulletin" in last and due["bulletin"] - last["bulletin"] <= 45:
        priority["bulletin"] = 46
    if "inventory" not in last:
        priority["inventory"] = 15
    for name, pending in clock.pending_outputs.items():
        if pending and name in choices:
            priority[name] = 55
    if "orchard" in choices and view is not None and not warehouse_needs_clear(session, view):
        from orchard_vision import orchard_ripe

        if any(when <= now for when in clock.orchard_ready_by.values()) or orchard_ripe(session.last_frame):
            priority["orchard"] = 60
    return min(choices, key=lambda name: choices[name] - priority.get(name, 0))


def station_needs_attention(session, view, now=None):
    if view.screen != "map" or getattr(session, "orchard_priority_pass", False) is True:
        return False
    watch_station_eta(session)
    clock = getattr(session, "_facility_clock", None)
    now = monotonic() if now is None else now
    return ((getattr(session, "station_resume_after_orchard", False) is True
             and (clock is None or now >= clock.retry_after.get("station", 0.0)))
            or _station_badge_due(session, clock, now) or _station_restocked(session, clock, now))


def orchard_needs_attention(session, view, now=None):
    """只在成熟号经营且仓容允许时，于果园预计启程时间抢占下一个动作。"""
    if getattr(session, "mature_continuous", False) is not True or view is None or view.screen != "map":
        return False
    now = monotonic() if now is None else now
    when = getattr(session, "orchard_next_check", 0.0)
    clock = getattr(session, "_facility_clock", None)
    if clock is not None and now < clock.retry_after.get("orchard", 0.0):
        return False
    if warehouse_needs_clear(session, view):
        return False
    if when and now >= when:
        return True
    # 生长倒计时只用来安排出发。一个同时确认宝盒与镰刀的目标也足以提早回园。
    frame = getattr(session, "last_frame", None)
    if (not isinstance(frame, np.ndarray) or frame.shape != (540, 960, 3)
            or now < getattr(session, "orchard_marker_probe_at", 0.0)
            or clock is not None and now < clock.last_success.get("orchard", -float("inf")) + 6):
        return False
    session.orchard_marker_probe_at = now + 4
    from orchard_vision import orchard_fruit

    if not orchard_fruit(frame):
        return False
    session.orchard_next_check = now
    return True


def facility_should_yield(session):
    """面板内只在手势和确认动作之间调用，留出退面板的时间。"""
    if getattr(session, "mature_continuous", False) is not True or not getattr(session, "allow_orchard_yield", False):
        return False
    due = getattr(session, "orchard_next_check", 0.0)
    clock = getattr(session, "_facility_clock", None)
    if due and clock is not None:
        due = max(due, clock.retry_after.get("orchard", 0.0))
    return bool(due and monotonic() >= due)


def due_production_visit(session, view, now=None):
    """可交西游、已知产出或中断的设施巡回可在下一笔田间动作前续接。"""
    if getattr(session, "mature_continuous", False) is not True or view.screen != "map":
        return None
    now = monotonic() if now is None else now
    clock = getattr(session, "_facility_clock", None)
    if clock is None:
        return None
    if (now >= clock.retry_after.get("bulletin", 0.0)
            and (getattr(session, "journey_restocked", False) is True or
                 (getattr(session, "bulletin_pending_slots", ())
                  and getattr(session, "bulletin_continuation_reason", None) in ("timeslice", "orchard")))
            and now >= (getattr(session, "bulletin_next_check", 0.0) or 0.0)):
        return "bulletin"
    if now < getattr(session, "last_priority_production_visit", -float("inf")) + 5:
        return None
    options = []
    for task in ("livestock", "workshop"):
        when = getattr(session, f"{task}_next_output", float("inf"))
        if getattr(session, f"{task}_patrol", None) is not None:
            when = min(when, clock.last_success.get(task, clock.started) + 3)
        when = max(when, clock.retry_after.get(task, 0.0))
        if when <= now:
            options.append((when, task))
    if options and not warehouse_needs_clear(session, view):
        return min(options)[1]
    return None


def schedule_services(session, view, last_run, *, prefer=None, first_station=False):
    """在麦田的间隔中处理一个已到时的设施。"""
    if view.screen == "full" and prefer in ("station", "livestock"):
        view = station_priority_map(session, view)
    if view.screen != "map":
        return view
    session.wait(0)
    now = monotonic()
    clock = _service_clock(session, last_run, now)
    if not getattr(session, "_station_memory_loaded", False):
        account = station_account(session)
        if account is not None:
            restore_station_schedule(session, account)
            session._station_memory_loaded = True
    watch_station_eta(session)
    observed_inventory = getattr(session, "wheat_last_check", None)
    if observed_inventory is not None:
        clock.last_success.setdefault("inventory", observed_inventory)
    task = _due_services(session, clock, now, view, prefer=prefer, first_station=first_station)
    if task is None:
        return view

    generic_station_visit = False
    if task == "station":
        generic_station_visit = (not first_station and station_arrival(session.last_frame)
                                 and station_badge_value(session.last_frame) is None)
        if not station_arrival(session.last_frame) and _station_manifest_due(session, clock, now):
            session.log("已知有车辆待装，未核货单阻塞物资使用，本轮限次复查。")
            session.station_manifest_blocked = False
            clock.station_manifest_blocked = False
        elif not station_arrival(session.last_frame) and _station_restocked(session, clock, now):
            session.log("已核对待发车辆的货品现货，返回驿站快速装载。")
        clock.station_manifest_retry_at = now + _STATION_MANIFEST_RECHECK_INTERVAL
        session._station_probe_attempted = True
        history = getattr(session, "service_history", None)
        if history is not None:
            history[_STATION_PROBE_KEY] = True
    name = _NAMES[task]
    session.log(f"已结束当前安全操作，处理{name}。")
    full_at_start = warehouse_needs_clear(session, view)
    session.allow_orchard_yield = task in ("workshop", "livestock", "bulletin", "station") and not full_at_start
    session.orchard_priority_pass = task == "orchard" and orchard_needs_attention(session, view, now)
    try:
        view = _process(session, view, task, scheduled=True)
    except (RuntimeError, OSError) as error:
        delay = 18 if task == "station" else 120
        if task == "orchard" and getattr(session, "mature_continuous", False) is True:
            delay = 8
            session.orchard_next_check = monotonic() + delay
        clock.retry_after[task] = monotonic() + delay
        if task == "station" and not getattr(session, "station_manifest_verified", False):
            session.station_manifest_recheck = True
        _remember_conditions(session, clock)
        snapshot = session.save_snapshot(f"{task}_scheduled_retry")
        if snapshot:
            session.log(f"{name}暂停时的截图 {snapshot}")
        try:
            session.emulator.touch_up()
            paused = session.inspect()
            if task in ("inventory", "station") and paused.screen in ("sale", "warehouse"):
                session.tap_control(paused, "close", "未确认仓库退出按钮。")
            if task == "station" and station_state(session.last_frame) is not None:
                session.tap((883, 75))
            view = session.expect(
                lambda current: current.screen == "map",
                f"{name}操作后尚未确认回到地图。",
                timeout=2.8,
            )
        except (RuntimeError, OSError) as map_error:
            raise error from map_error
        session.log(f"{name}本次处理未完成，约{delay}秒后复查。已确认回到屯田地图。{error}")
        return view
    finally:
        session.allow_orchard_yield = False
        session.orchard_priority_pass = False

    clock.last_success[task] = last_run[task] = monotonic()
    clock.retry_after.pop(task, None)
    if task in ("workshop", "livestock"):
        session.last_priority_production_visit = monotonic()
        pending = getattr(session, f"{task}_output_pending", 0)
        incomplete = getattr(session, f"{task}_output_read_error", False)
        clock.pending_outputs[task] = pending or incomplete
    if full_at_start and task in ("station", "workshop", "bulletin") and warehouse_needs_clear(session, view):
        # 装车、排产和交单都可能释放仓容，下一步用实际仓容复核一次。
        session.warehouse_clear_retry_at = 0.0
    if task == "inventory":
        session.inventory_recheck = False
    if task == "station":
        _settle_station_badge(session, clock, view, generic_visit=generic_station_visit)
    if task == "station" and getattr(session, "station_manifest_verified", False):
        session.station_manifest_blocked = False
    _remember_conditions(session, clock)
    return view


def run_opening_route(session, view, last_run):
    """每次启动按固定顺序核对设施，掉线重连从未走完的步骤接着做。"""
    from farm_daily_chests import first_farm_start

    history = getattr(session, "service_history", None)
    if history is None:
        history = session.service_history = {}
    if _OPENING_STATE not in history:
        first = first_farm_start(session.log)
        history[_OPENING_STATE] = first, 0
        prefix = "今日首次启动" if first else "今日再次启动"
        session.log(f"{prefix}，巡检驿站、免费商城、果园与工坊，到期果园优先，农田随收随补。")
    first, step = history[_OPENING_STATE]
    session.farm_daily_first_start = first
    if getattr(session, "mature_continuous", False) is True and not getattr(session, "orchard_next_check", None):
        # 启动时还没有25格履历，先给首次进园留出明确时间。
        session.orchard_next_check = monotonic() + 10
    for index in range(step, len(_OPENING_ROUTE)):
        name = _OPENING_ROUTE[index]
        if view.screen != "map":
            break
        if name != "orchard" and orchard_needs_attention(session, view):
            view = schedule_services(session, view, last_run, prefer="orchard")
            if view.screen != "map":
                break
        if name != "station" and station_needs_attention(session, view):
            view = schedule_services(session, view, last_run, prefer="station")
        if view.screen != "map":
            break
        if (name == "station" and not first and not station_needs_attention(session, view)
                and not warehouse_needs_clear(session, view)):
            history[_OPENING_STATE] = first, index + 1
            continue
        session.orchard_opening_pass = name == "orchard"
        try:
            view = schedule_services(session, view, last_run, prefer=name, first_station=first and index == 0)
            if name == "orchard" and getattr(session, "orchard_yielded_to_station", False):
                if station_needs_attention(session, view):
                    view = schedule_services(session, view, last_run, prefer="station")
                session.orchard_next_check = monotonic()
                view = schedule_services(session, view, last_run, prefer=name)
        finally:
            session.orchard_opening_pass = False
        history[_OPENING_STATE] = first, index + 1
    return view

