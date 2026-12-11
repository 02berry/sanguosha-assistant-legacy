"""综合经营入口的等级与引导调度，使用当前账号的画面、报价和进度。"""
from __future__ import annotations

from datetime import datetime
from functools import lru_cache
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import cv2
import numpy as np

from farm_beginner_progress import BeginnerProgress, default_database, read_beginner_level
from farm_daily_chests import map_account


@lru_cache(maxsize=1)
def _registered_portrait():
    path = Path(__file__).with_name("assets") / "field_layout" / "four_east_north_rice.png"
    reference = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    return reference


def _registered_layout(frame):
    reference = _registered_portrait()
    if reference is None:
        return False
    account = map_account(frame)
    return account is not None and account == map_account(reference)


def _guided_site(frame, vision):
    from farm_growth_build import guided_build_target
    return guided_build_target(SimpleNamespace(last_frame=frame, vision=vision))


def _guide(frame, view, vision):
    from farm_beginner_guide import inspect_beginner

    return inspect_beginner(frame, view, vision=vision)


def growth_scene(frame, view, vision):
    """判断画面能否直接交给升级流程，避开通用恢复逻辑关闭新手建造面板。"""
    if frame is None:
        return False
    from farm_growth_tasks import inspect_growth_notes
    from farm_growth_orchard import orchard_growth_scene
    from farm_beginner_field import _seed_privilege, _short_seed_controls
    context = SimpleNamespace(last_frame=frame, vision=vision)
    if orchard_growth_scene(context, view):
        return True
    if view.screen in ("unknown", "seed", "sickle") and not _registered_layout(frame):
        if (view.screen in ("seed", "sickle") or _seed_privilege(context, frame)
                or _short_seed_controls(context, frame) and vision._selected_plot(frame)):
            return True
    if view.screen == "unknown" and inspect_growth_notes(frame) is not None:
        return True
    if view.screen in ("map", "unknown"):
        level = read_beginner_level(frame, vision)
        if level is not None and not _registered_layout(frame):
            return True
        if view.screen == "map" and level is not None:
            return False
    guide = _guide(frame, view, vision)
    return (guide.kind in ("tutorial", "guide_unverified", "level_up") or guide.action == "build_mill"
            or view.screen in ("unknown", "build_catalog") and _guided_site(frame, vision) is not None)


def map_probe(session, view):
    if view.screen == "map":
        return True
    if view.screen != "unknown":
        return False
    frame = session.last_frame
    level = read_beginner_level(frame, session.vision)
    if level is None:
        return False
    # 开工具、购买预览和任务弹窗有时仍保留左上HUD，禁止当作正常田地。
    return (session.vision._find(frame, "map_back", (881, 0, 956, 66), .89) is not None
            and _guide(frame, view, session.vision).kind in ("none", "task", "reward"))


def normalize_growth_map(session, view):
    """新号没有编辑按钮，以建造锤、地图返回键及可读等级一起核实普通地图。"""
    if view.screen != "unknown":
        return view
    from farm_growth_build import _find
    if not any(_find(session, name, (855, 438, 949, 524), .91)
               for name in ("map_hammer", "map_hammer_plain", "map_hammer_level4")):
        return view
    if not map_probe(session, view):
        return view
    from farm_beginner_field import _starter_empty
    from farm_vision import FarmView
    from farm_warehouse import warehouse_map_controls

    frame = session.last_frame
    ready, empty, growing = session.vision._plots(frame, "map")
    return FarmView("map", ready, _starter_empty(frame, empty), growing, warehouse_map_controls(session.vision, frame))


def observe_account(session, view):
    """两次读到同一账号与等级再绑定。模态页面不切换账号。"""
    if view.screen not in ("map", "unknown"):
        return getattr(session, "growth_progress", None)
    level = read_beginner_level(session.last_frame, session.vision)
    if level is None:
        return getattr(session, "growth_progress", None)
    account = map_account(session.last_frame, getattr(session.emulator, "_package", ""))
    if not account:
        return getattr(session, "growth_progress", None)
    prior = getattr(session, "_growth_candidate", None)
    session._growth_candidate = (account, level)
    if prior != (account, level):
        return getattr(session, "growth_progress", None)
    progress = getattr(session, "growth_progress", None)
    if progress is None:
        progress = session.growth_progress = BeginnerProgress(getattr(session, "growth_database", None), account)
        session._growth_portrait = session.last_frame[28:69, 32:77].copy()
        session.telemetry_account = account
    elif progress.account != account:
        avatar = session.last_frame[28:69, 32:77]
        if cv2.norm(avatar, session._growth_portrait, cv2.NORM_L1) / avatar.size > 20:
            raise RuntimeError("当前屯田账号已切换，重新核对等级、设施和资金。")
    if account == progress.account and level != getattr(session, "_growth_level", None):
        event = progress.observe_level(level, evidence=_evidence(session, f"level_{level}"))
        session._growth_level = level
        if event:
            old = event.get("previous_level")
            session.log(f"屯田等级已核实为{level}级。" if old is None else f"屯田晋升已核实，{old}级升至{level}级。")
    return progress


def _evidence(session, name):
    root = getattr(session, "v22_field_evidence_dir", None)
    folder = (Path(root) if root else default_database().parent / "growth_evidence") / "progress"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{datetime.now():%Y%m%d_%H%M%S_%f}_{name}.png"
    cv2.imencode(".png", session.last_frame)[1].tofile(str(path))
    return str(path)


def run_growth(session, initial):
    """连续处理强制引导、建设与地图任务，各动作完成后重新识别顶层画面。"""
    from farm_beginner_guide import advance_beginner
    from farm_beginner_field import recover_beginner_field_tool
    from farm_growth_build import guided_build_target, inspect_growth_build, run_growth_build
    from farm_growth_orchard import orchard_growth_scene, run_growth_orchard
    from farm_growth_tasks import inspect_growth_notes, resume_growth_facility, run_growth_task
    from farm_recovery_actions import INTERRUPTION_SCREENS, ReconnectStarted
    from farm_station import station_arrival, run_station
    from farm_wheat_debuff import refresh_wheat_debuff

    session.four_field_layout = False
    session.field_regions = ()
    session.normalize_growth_map = normalize_growth_map
    view = initial
    preceding = None
    need_layout_check = True
    last_result = None
    retry_after = 0.
    next_idle_scan = 0.
    orchard_due = 0.
    station_due = 0.
    tool_due = 0.
    while not session.stop.is_set():
        progress = observe_account(session, view)
        guide = _guide(session.last_frame, view, session.vision)
        if need_layout_check and view.screen == "map":
            current_level = read_beginner_level(session.last_frame, session.vision)
            if current_level is not None:
                if _registered_layout(session.last_frame):
                    session.normalize_growth_map = None
                    return view
                if progress is not None:
                    need_layout_check = False
        key = (view.screen, guide.kind, guide.stage, guide.text)
        if key != preceding:
            # 只在步骤改变时留图。动画、跑马灯与持续读秒不产生重复截图。
            evidence = _evidence(session, guide.stage or view.screen)
            session.log(f"升级流程进入{(guide.text or view.screen).rstrip('。')}。画面 {evidence}")
            preceding, retry_after, last_result, next_idle_scan = key, 0., None, 0.
        now = monotonic()
        status = ""
        if view.screen in INTERRUPTION_SCREENS - {"build_catalog", "level_up"}:
            if session.recovery_actions.confirm_interruption(view.screen, view.controls.get("interrupt_action"),
                    session.emulator, session.stop, session.log, allow_reconnect=session.emulator.auto_entry):
                if view.screen == "idle_disconnect":
                    raise ReconnectStarted()
        elif view.screen in ("farm_reward", "book_question", "book_notice"):
            view = session.expect(lambda current: current.screen not in ("farm_reward", "book_question", "book_notice", "unknown")
                                  or map_probe(session, current), "等待领取后的屯田画面。")
        elif guide.kind in ("tutorial", "reward", "level_up") and guide.action in ("tap", "drag") and now >= retry_after:
            step = advance_beginner(session, view)
            status = step.blocked_reason
            retry_after = now + (.65 if step.acted else 1.1)
        elif getattr(session, "growth_facility_pending", None) and guide.kind in ("none", "task"):
            if now >= retry_after:
                resumed = resume_growth_facility(session, view, map_probe=map_probe, progress=progress)
                if resumed is not None:
                    view, status = resumed
                retry_after = monotonic() + 4
        elif orchard_growth_scene(session, view) and now >= orchard_due:
            view, orchard = run_growth_orchard(session, view, level=getattr(session, "_growth_level", None),
                                              progress=progress, map_probe=map_probe)
            orchard_due = orchard.next_check or monotonic() + 3
            status = orchard.reason or orchard.status
        elif guide.action == "build_mill" or guide.kind in ("none", "task", "guide_unverified"):
            if now >= retry_after:
                pending = getattr(session, "growth_build_pending", None)
                target = pending.target if pending else "mill" if guide.action == "build_mill" else guided_build_target(session)
                if target:
                    view, result = run_growth_build(session, view, target=target, map_probe=map_probe,
                                                    max_cost={"field": 0, "mill": 200, "cottage": 200, "cutter": 400}[target])
                    if progress and result.confirmed:
                        identity = {"field": 1001, "mill": 2004, "cutter": 2001, "cottage": 3001}[target]
                        count = inspect_growth_build(session).field_count if target == "field" else None
                        receipt_key = f"{identity}/{count[0]}" if count else identity
                        progress.observe_unlock("building", receipt_key, "placed",
                                                costs=[[40001, result.cost]] if result.cost is not None else None,
                                                evidence=_evidence(session, f"{target}_built"))
                    status = result.reason or result.status
                    retry_after = monotonic() + max(.8, min(55, result.remaining_seconds or (1 if result.confirmed else 4)))
                else:
                    retry_after = now + 2
            level = getattr(session, "_growth_level", None)
            if not status and guide.kind in ("none", "task") and not getattr(session, "growth_build_pending", None):
                if now >= tool_due and view.screen in ("unknown", "seed", "sickle", "seed_privilege"):
                    recovered = recover_beginner_field_tool(session, view, map_probe=map_probe)
                    if recovered is not None:
                        view, status = recovered
                    tool_due = monotonic() + (3 if recovered else 2)
                if level and level >= 5 and view.screen == "map" and now >= station_due and station_arrival(session.last_frame):
                    view = run_station(session, view, check_chests=True)
                    station_due = monotonic() + 90
                    status = "已复查到站车辆。"
                if not status and view.screen == "map":
                    view, inspected = refresh_wheat_debuff(session, view)
                    if inspected:
                        status = "已复查当前作物事件。"
                if not status and level and level >= 6 and now >= orchard_due and map_probe(session, view):
                    view, orchard = run_growth_orchard(session, view, level=level, progress=progress, map_probe=map_probe)
                    orchard_due = orchard.next_check or monotonic() + (2 if orchard.harvested or orchard.sown else 35)
                    if orchard.status not in ("orchard_not_visible", "orchard_wait", "orchard_not_map"):
                        status = orchard.reason or orchard.status
                if not status and now >= next_idle_scan and (map_probe(session, view) or inspect_growth_notes(session.last_frame)):
                    view, status = run_growth_task(session, view, guide, progress, level, map_probe=map_probe)
                    next_idle_scan = monotonic() + (8 if status in ("idle", "no_matching_task", "note_no_available_task") else 3)
        if status and status != last_result:
            session.log(str(status))
            last_result = status
        session.wait(.65 if guide.action else 1.0)
        view = session.inspect()
