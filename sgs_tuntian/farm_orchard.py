"""按果园格子连扫成熟宝盒，核对再生与需要补种的位置。"""
from math import hypot
from statistics import median
from time import monotonic, time
from typing import NamedTuple

from farm_atlas import Atlas
from farm_camera import dismiss_field_tool, viewport_transform
from farm_field_layout import FieldAtlas
from farm_harvest import _Crop, _highlighted_crop
from farm_orchard_grid import (
    FIELD_WORLD_CENTER, ORCHARD_CENTER, SQUARE_SPIRAL, WORLD_CENTER, _FIELD_WORLD_ZOOM,
    orchard_tool_camera, plots, pose, read, soil_probe_point, spiral_route,
)
from orchard_vision import orchard_fruit, orchard_landmark, selected_orchard


_KEYS = set(SQUARE_SPIRAL)
_VERTICAL_CORNERS = {(0, 0), (4, 4)}
_SPIRAL_INDEX = {site: index for index, site in enumerate(SQUARE_SPIRAL)}
_ORCHARD_ITEMS = {"moon": "月光宝盒", "peach": "桃子", "dragon": "火龙果"}
_SEED_ITEMS = {"moon": "月牙儿", "peach": "桃树种子", "dragon": "火龙树种子"}
_FIRST_SECONDS = {"moon": 60 * 60, "peach": 60 * 60, "dragon": 120 * 60}
_MOON_REGROW_SECONDS = 40 * 60
_ORCHARD_RECHECK = 5 * 60
_SCHEDULED_ORCHARD_SECONDS = 22
_FOUR_FIELD_APPROACH_SECONDS = 42
_OPENING_ORCHARD_SECONDS = 48
_ORCHARD_WORK_RETRY = 45
_ORCHARD_PROBE_RETRY = 90
_SOIL_PROBE_COOLDOWN = 2 * 60
_SOIL_PROBE_RIPE_AGE = 30 * 60
_MIN_ORCHARD_PAN_SECONDS = 3.0
_MIN_ORCHARD_REENTRY_SECONDS = 15.
_ORCHARD_REENTRY_COOLDOWN = 4 * 60
_ORCHARD_VIEWPOINTS = (("upper", (725, 73)), ("middle", FIELD_WORLD_CENTER), ("lower", (740, 130)))
_ORCHARD_WIDE_CENTER = (548, 258)
_MATURE_WINDOW = 60.
_MATURE_RECHECK = 30.
_MATURE_RETRY = 8.


class _PlotCheck(NamedTuple):
    state: str
    since: float
    deadline: float
    revisit: float


def _schedule_mature_orchard(session, seen, started, now):
    """单调时钟。到期是发起行动的依据，只有新画面或有效播种回执才能消掉逾期。"""
    prior = getattr(session, "orchard_plot_checks", {})
    ready_by = getattr(session, "orchard_ready_by", {})
    seed_retry = getattr(session, "orchard_seed_retry_at", 0.)
    checks = {}
    for key in SQUARE_SPIRAL:
        old = prior.get(key)
        state = seen.get(key)
        freshly_read = state is not None
        ready = ready_by.get(key)
        if state is None and old and old.state in ("成熟", "空地"):
            # 藏到画面外只影响本次回查，不能把上次实拍的镰刀或裸地清除。
            state = old.state
        if state in ("成熟", "空地"):
            since = old.since if old and old.state in (state, "待核") else started
            if state == "成熟" and old and old.state in ("再生", "已计时"):
                since = min(since, old.since)
            deadline = since + _MATURE_WINDOW
            revisit = min(started + _MATURE_RETRY, deadline - 15)
            if state == "空地" and seed_retry > now:
                # 已确认种子用尽，保留空格与逾期时长；拿到种子后上层会立即预约果园。
                revisit = seed_retry
            elif not freshly_read:
                revisit = max(now + 12, revisit)
            elif old and old.state == state and old.deadline <= now:
                revisit = max(now + _MATURE_RETRY, revisit)
            checks[key] = _PlotCheck(state, since, deadline, revisit)
        elif ready is not None:
            # 生长时间已核实，可提前移镜。如果这次已到场且植株仍在生长，等实测到期。
            revisit = ready if state == "再生" and started >= ready - 12 else ready - 12
            if not freshly_read and ready <= now and old and old.state == "已计时":
                revisit = max(now + 12, revisit)
            checks[key] = _PlotCheck("已计时", ready, ready + _MATURE_WINDOW, revisit)
        elif state == "再生":
            checks[key] = _PlotCheck(state, started, started + _MATURE_WINDOW, started + _MATURE_RECHECK)
        else:
            since = min(started, old.since) if old else started
            deadline = since + _MATURE_WINDOW
            # 持续遮挡时保留最初的截止时间，同时让另一项真实操作有时间完成。
            revisit = max(now + 15, min(started + 24, deadline - 15))
            checks[key] = _PlotCheck("待核", since, deadline, revisit)
    session.orchard_plot_checks = checks
    actionable = [entry for entry in checks.values() if entry.state != "空地" or seed_retry <= now]
    session.orchard_service_deadline = min((entry.deadline for entry in actionable), default=seed_retry)
    # 耗时从进园前开始算；急件超期仍保留原截止。两次失败之间让出一个短操作间隙。
    session.orchard_next_check = max(now + 2., min(entry.revisit for entry in checks.values()))
    if getattr(session, "v22_field_trace", None):
        from farm_field_trace import trace

        predicted = tuple((key, entry.since) for key, entry in checks.items() if entry.state == "已计时")
        if predicted != getattr(session, "_orchard_traced_timers", ()):
            trace(session, "orchard_plot_evidence", source="growth_timer", read_monotonic=now,
                  predicted_ready_monotonic=[[key, at] for key, at in predicted])
            session._orchard_traced_timers = predicted


def _wide_zoom(camera):
    return camera is not None and .97 <= camera[2] <= 1.08


def _same_viewpoint(first, second):
    return (abs(first[2] - second[2]) <= .04
            and hypot(first[0] - second[0], first[1] - second[1]) < 24)


def _atlas(session):
    atlas = getattr(session, "_service_atlas", None)
    if atlas is None:
        atlas = Atlas(session)
        session._service_atlas = atlas
    return atlas


def _field_atlas(session):
    atlas = getattr(session, "_harvest_atlas", None)
    if isinstance(atlas, FieldAtlas):
        return atlas
    atlas = getattr(session, "_orchard_field_atlas", None)
    if atlas is None:
        atlas = session._orchard_field_atlas = FieldAtlas(session)
    return atlas


def _camera(session, frame=None, *, legacy=True):
    if frame is None:
        frame = session.last_frame
    atlas = _field_atlas(session)
    camera = pose(frame, atlas)
    if camera is not None or atlas.transform is not None or not legacy:
        return camera
    return pose(frame, _atlas(session))


def _anchor(camera, band, target=None):
    zoom = camera[2] if camera is not None else 1.30
    if target is not None:
        row, col = target
        return (round(480 - (col - row) * 83 * zoom),
                round(269 - (row + col - 4) * 41.5 * zoom))
    x = 548 if zoom <= 1.1 else 484
    height = 4 * 41.5 * zoom
    y = {
        "middle": 265,
        "upper": max(265, round(98 + height)),
        "lower": min(265, round(427 - height)),
    }[band]
    return x, y


def _view_anchor(camera, band, target=None, *, pending=None, planting=False, recenter=False):
    if target is not None and recenter:
        return _anchor(camera, band, target)
    zoom = camera[2]
    scale = _FIELD_WORLD_ZOOM / zoom
    active = pending if pending is not None else _KEYS
    if planting:
        from farm_orchard_sowing import _visible
    else:
        def _visible(point):
            return _safe_sweep(point, tool=False)

    options = []
    for label, (world_x, world_y) in _ORCHARD_VIEWPOINTS:
        aim = (round(480 + (FIELD_WORLD_CENTER[0] - world_x) / scale),
               round(270 + (FIELD_WORLD_CENTER[1] - world_y) / scale))
        framed = plots((*aim, zoom))
        if target is not None and not _visible(framed[target]):
            continue
        if target is None and band != "middle" and label != band:
            continue
        visible = sum(_visible(framed[key]) for key in active)
        options.append((visible, -hypot(aim[0] - camera[0], aim[1] - camera[1]), aim))
    return max(options)[2] if options else _anchor(camera, band, target)


def orchard_view(session, view, band="middle", *, target=None, deadline=float("inf"), pending=None,
                 planting=False, recenter=False, survey=False, wide=False):
    if view.screen != "map":
        return view
    atlas = _field_atlas(session)
    camera = _camera(session, legacy=False)
    four_fields = getattr(atlas, "four_fields", False)
    if (survey or wide) and not _wide_zoom(camera):
        return view

    def can_pan(*_):
        from farm_services import station_needs_attention

        return (view.screen == "map" and monotonic() + _MIN_ORCHARD_PAN_SECONDS < deadline
                and (deadline == float("inf") or not station_needs_attention(session, view)))

    def verified_route(current_pose, _point, _gesture, recovery):
        return current_pose is not None and not recovery and can_pan()

    if camera is None and four_fields and atlas.transform is None:
        now = monotonic()
        if (not can_pan() or now + _MIN_ORCHARD_REENTRY_SECONDS >= deadline
                or now < getattr(session, "field_camera_reentry_at", 0.0)
                or not getattr(session.emulator, "auto_entry", True)):
            return view
        # 前一帧可能正在退出工具。先取新地图，再判断是否需要共用的入口复位。
        view = session.inspect()
        if not can_pan():
            return view
        camera = _camera(session, legacy=False)
        if camera is None and atlas.transform is None:
            from farm_entry import return_to_farm_entrance

            now = monotonic()
            if now + _MIN_ORCHARD_REENTRY_SECONDS >= deadline:
                return view
            session.wait(0)
            session.field_camera_reentry_at = now + _ORCHARD_REENTRY_COOLDOWN
            try:
                view = return_to_farm_entrance(session, view)
            except RuntimeError as error:
                view = session.inspect()
                if view.screen != "map":
                    raise
                session.log(f"果园入口镜头复位暂未完成。{error}")
                return view
            if view.screen == "map":
                session.orchard_reentry_completed_at = monotonic()
            if not can_pan():
                return view
            camera = _camera(session, legacy=False)
            if camera is None and atlas.transform is None:
                return view

    if camera is None:
        if not can_pan():
            return view
        zoom = _FIELD_WORLD_ZOOM / atlas.transform[0, 0] if atlas.transform is not None else 1.17
        initial = (480, 270, zoom)
        wanted = pending if pending is not None else _KEYS

        def orchard_visible(current, *, legacy=False):
            if current.screen != "map":
                return False
            found = _camera(session, legacy=legacy)
            if found is None:
                return False
            if planting:
                from farm_orchard_sowing import _visible
            else:
                def _visible(point):
                    return _safe_sweep(point, tool=False)
            projection, states = read(session.last_frame, found)
            checked = {site for site in wanted if site in states and _visible(projection[site])}
            if target is not None and recenter:
                x, y = projection[target]
                return target in checked and hypot(x - 480, y - 269) <= 32
            if planting and target is None and any(states[site] == "空地" for site in checked):
                return True
            return ((target is None or target in states and _visible(projection[target]))
                    and len(checked) >= min(8, len(wanted)))

        remaining = deadline - monotonic()
        limit = 9 if four_fields else 5
        max_steps = limit if remaining == float("inf") else min(limit, max(1, int(remaining / _MIN_ORCHARD_PAN_SECONDS)))
        anchor = _view_anchor(initial, band, target, pending=pending, planting=planting, recenter=recenter)
        try:
            if atlas.transform is not None:
                view = atlas.goto(FIELD_WORLD_CENTER, view, anchor=anchor, max_steps=max_steps,
                                  accept=orchard_visible, work_here=orchard_visible, allow_route=verified_route)
            elif not four_fields:
                old = _atlas(session)
                previous = old.locate(session.last_frame)
                if previous is not None:
                    # 旧图集只从已核对的当前位置导航，期满和定位失效时都不继续试拖。
                    def visible_with_old(current):
                        return orchard_visible(current, legacy=True)

                    view = old.goto(WORLD_CENTER, view, anchor=anchor, max_steps=min(2, max_steps),
                                    accept=visible_with_old, work_here=visible_with_old, allow_route=verified_route)
        except RuntimeError:
            view = session.inspect()
            if view.screen != "map":
                raise
        camera = _camera(session)
    for _ in range(1 if survey or wide else 2):
        if camera is None or not can_pan():
            break
        x, y, zoom = camera
        ax, ay = (_ORCHARD_WIDE_CENTER if wide else _view_anchor(
            camera, band, target, pending=pending, planting=planting, recenter=recenter))
        dx, dy = ax - x, ay - y
        if hypot(dx, dy) < 18:
            break
        if target is not None and not planting and not recenter:
            here = plots(camera)
            moved = plots((ax, ay, zoom))
            active = pending if pending is not None else {target}
            if (_safe_sweep(here[target], tool=False) and not any(
                _safe_sweep(moved[key], tool=False) and not _safe_sweep(here[key], tool=False) for key in active
            )):
                break
        gesture = atlas._gesture(session.last_frame, (round(dx * .93), round(dy * .93)))
        if gesture is None:
            break
        view = atlas._drag_map(gesture)
        camera = _camera(session)
    return view


def _safe_sweep(point, *, tool=True):
    x, y = point
    if tool:
        # 开镰刀后地图任务提示消失，左上头像与快捷键仍在。
        return 53 < x < 914 and 105 < y < 397 and (x >= 312 or y >= 134)
    return 53 < x < 914 and 105 < y < 443 and (x >= 345 or y >= 205)


def _safe_edge(first, last):
    return all(_safe_sweep((first[0] + (last[0] - first[0]) * fraction,
                            first[1] + (last[1] - first[1]) * fraction))
               for fraction in (.25, .50, .75))


def _pitch(fruits):
    default = 83 * median(scale for _, _, scale in fruits) / 1.24 if fruits else 83
    positions = [point for _, point, _ in fruits]
    steps = []
    for index, first in enumerate(positions):
        for second in positions[index + 1:]:
            x, y = abs(first[0] - second[0]), abs(first[1] - second[1])
            if .82 * default < x < 1.18 * default and abs(2 * y - x) < 10:
                steps.append(x)
    return median(steps) if steps else default


def _same_selection(before, after, before_fruit, tool_fruit, picked, selected, pitch):
    first = [point for _, point, _ in before_fruit]
    second = [point for _, point, _ in tool_fruit]
    ratio = pitch / _pitch(before_fruit)
    if len(first) >= 4 and len(second) >= 3 and .70 <= ratio <= 1.32:
        # 未看全果园时，点选会自动缩放。用相同的一组果实验证这次平移和缩放。
        # 同时试画面上其他锚点，排除相邻一格也能解释排列的情况。
        def agreement(anchor):
            return sum(any(hypot(selected[0] + (x - anchor[0]) * ratio - px,
                                 selected[1] + (y - anchor[1]) * ratio - py) <= 12
                           for px, py in second) for x, y in first)

        actual = min(first, key=lambda point: hypot(picked[0] - point[0], picked[1] - point[1]))
        actual_gap = hypot(actual[0] - picked[0], actual[1] - picked[1])
        if actual_gap <= 22 and agreement(actual) >= max(3, 2 + max(
            (agreement(other) for other in first if other != actual), default=0,
        )):
            return True
    matrix = viewport_transform(before, after)
    return matrix is not None and hypot(*(matrix @ (*picked, 1) - selected)) <= 19


def _tool_targets(session, before, before_key, picked, before_fruit):
    frame = session.last_frame
    selected = selected_orchard(frame)
    camera = _camera(session, frame)
    if camera is None and before_key is not None:
        prior = _camera(session, before)
        if prior is not None and hypot(*(a - b for a, b in zip(plots(prior)[before_key], picked))) <= 13:
            camera = orchard_tool_camera(before, frame, prior)
    if selected is None and camera is not None and before_key is not None:
        selected = plots(camera)[before_key]
    if selected is None or _highlighted_crop(frame, (_Crop(selected, selected, True),), expected=selected) is None:
        return None
    fruits = orchard_fruit(frame)
    pitch = 83 * camera[2] if camera else _pitch(fruits)
    if camera is not None:
        cells, states = read(frame, camera, tool=True)
        key = min(cells, key=lambda site: hypot(cells[site][0] - selected[0], cells[site][1] - selected[1]))
        x, y = cells[key]
        if hypot(x - selected[0], y - selected[1]) > 16 or (before_key is not None and before_key != key):
            return None
        if before_key is None and not _same_selection(before, frame, before_fruit, fruits, picked, selected, pitch):
            return None
        projected = {site: (px + selected[0] - x, py + selected[1] - y)
                     for site, (px, py) in cells.items()}
        return key, projected, {site for site, state in states.items() if state == "成熟"} | {key}, True
    if not _same_selection(before, frame, before_fruit, fruits, picked, selected, pitch):
        return None
    anchor = (0, 0)
    safe = {anchor: selected}
    for _, point, _ in fruits:
        dx, dy = (point[0] - selected[0]) / pitch, (point[1] - selected[1]) / pitch
        row, col = round(dy - dx / 2), round(dy + dx / 2)
        if max(abs(row), abs(col)) <= 4 and hypot(dx - col + row, dy - (row + col) / 2) <= .16:
            safe[row, col] = point if (row, col) != anchor else selected
    if any(max(site[axis] for site in safe) - min(site[axis] for site in safe) > 4 for axis in (0, 1)):
        return None
    return anchor, safe, set(safe), False


def _harvest_spiral(session, first, cells, ripe, *, broad=True):
    """普通格沿整圈扫，独立核对靠近界面上下缘的两个尖角。"""
    stone = (orchard_landmark(session.last_frame)
             if broad and first == ORCHARD_CENTER and not getattr(session, "orchard_corner_shift", False) else None)
    points = {site for site, point in cells.items() if _safe_sweep(point)}
    corners = {site for site in _VERTICAL_CORNERS - points
               if site in cells and site in ripe and stone is not None
               and 468 <= cells[site][0] <= 492 and 97 <= cells[site][1] <= 440}
    points.update(corners)
    route = spiral_route(first, points, targets=None if broad else ripe,
                         can_cross=lambda a, b: a in corners or b in corners or _safe_edge(cells[a], cells[b]))
    checks = {cells[site]: site for site in corners if site in route}
    if not checks:
        return route, None, {}
    lower = (4, 4)
    before_lower = cells[route[route.index(lower) - 1]] if cells.get(lower) in checks else None
    observations = {}

    def checkpoint(point):
        site = checks.get(point)
        if site is None and point != before_lower:
            return True
        # 触及下角前先确认工具栏已退开，抵达两角后再核实镜头没有移动。
        session.wait(.16)
        held = session.emulator.frame()
        current = orchard_landmark(held)
        movement = hypot(current[0] - stone[0], current[1] - stone[1]) if current is not None else None
        stable = movement is not None and movement <= 4 and abs(current[2] - stone[2]) <= .08
        if site is None:
            panel = session.vision._find(held, "sickle_tool", (430, 405, 531, 507), .92)
            if panel is None and stable:
                return True
            session.orchard_corner_shift = True
            session.log("果园下角起扫前未确认工具栏退开和镜头稳定，松开后重新定位。")
            return False
        label = "上" if site == (0, 0) else "下"
        observations[label] = (point, movement)
        from farm_field_trace import save_evidence, trace

        trace(session, "orchard_corner_hold", corner=label, touch=point, landmark_before=stone,
              landmark_held=current, movement_px=movement)
        save_evidence(session, f"orchard_corner_{label}_held", held)
        if not stable:
            session.orchard_corner_shift = True
            session.log(f"果园{label}角按住时镜头位置未能复核，已释放手势并重新定位。")
            return False
        session.log(f"果园{label}角按住，触点{point}，固定石碑移动{movement:.1f}像素。")
        return True

    return route, checkpoint, observations


def _work_visible(session, view, key, point, fruits, *, across, late_until=None):
    def timeout(seconds):
        return seconds if late_until is None else max(.15, min(seconds, late_until - monotonic()))

    if late_until is not None and monotonic() + 2.5 >= late_until:
        return view, set(), 0, False
    before = session.last_frame
    session.tap(point)
    try:
        view = session.expect(lambda current: current.screen in ("sickle", "full"),
                              "点成熟宝盒后未出现收割工具。", timeout=timeout(1.9), delay=.10)
    except RuntimeError:
        view = session.inspect()
        if view.screen == "map":
            camera = _camera(session)
            changed = key is not None and camera is not None and read(session.last_frame, camera)[1].get(key) in ("再生", "空地")
            return view, {key} if changed else set(), int(changed), False
        if view.screen not in ("sickle", "full"):
            raise
    if view.screen == "full":
        return view, set(), 0, False
    layout = _tool_targets(session, before, key, point, fruits)
    origin = view.controls.get("sickle_tool")
    if layout is None or origin is None:
        session.log("果园选中格未在前后画面中核实，换一枚成熟宝盒。")
        return dismiss_field_tool(session, view), set(), 0, False
    first, cells, ripe, absolute = layout
    limited = not getattr(session.emulator, "fast_touch", False)
    if late_until is not None and monotonic() + 1.0 >= late_until:
        return dismiss_field_tool(session, view), set(), 0, False
    if absolute and not limited and late_until is None:
        route, checkpoint, corners = _harvest_spiral(session, first, cells, ripe, broad=across)
    else:
        # 快速触摸不可用、或只核实了所点果实的位置时，只收眼前这一格。
        route = (first,) if _safe_sweep(cells[first]) else ()
        checkpoint, corners = None, {}
    if not route:
        return dismiss_field_tool(session, view), set(), 0, False
    landed = session.drag_plots(origin, tuple(cells[site] for site in route), continuous=not limited,
                                checkpoint=checkpoint)
    if corners:
        from farm_field_trace import save_evidence

        save_evidence(session, "orchard_corner_tool_before", before)
    reached = {site for site, point in zip(route, landed) if point == cells[site] and site in ripe}
    try:
        view = session.expect(lambda current: current.screen in ("map", "full"),
                              "拖收果园后未确认收割反馈。", timeout=timeout(2.3), delay=.15)
    except RuntimeError:
        view = session.inspect()
        if view.screen == "sickle":
            view = dismiss_field_tool(session, view)
        elif view.screen not in ("map", "full"):
            raise
    if view.screen == "map" and (late_until is None or monotonic() + .65 < late_until):
        # 收获动画会短暂遮住宝盒和裸土，等一拍后才读取再生或末次收获后的空格。
        session.wait(.35)
        view = session.expect(lambda current: current.screen in ("map", "full"),
                              "果园收割后未取得稳定地图。", timeout=timeout(1.6), delay=.10)
    if corners:
        from farm_field_trace import trace

        camera = _camera(session)
        states = read(session.last_frame, camera)[1] if view.screen == "map" and camera is not None else {}
        trace(session, "orchard_corner_receipt", observations=corners,
              before={label: site in ripe for label, site in (("上", (0, 0)), ("下", (4, 4)))},
              after={label: states.get(site) for label, site in (("上", (0, 0)), ("下", (4, 4)))})
        save_evidence(session, "orchard_corner_after", session.last_frame)
    return view, reached if absolute else set(), len(reached), True


def _trace_orchard_frame(session, camera, states):
    """只记录实际读取的这张图。两次观测之间的状态需留白。"""
    if not getattr(session, "v22_field_trace", None):
        return
    frame = session.last_frame
    if frame is None or (not frame.flags.writeable and frame is getattr(session, "_orchard_traced_frame", None)):
        return
    session._orchard_traced_frame = frame
    grouped = {state: [] for state in ("成熟", "空地", "再生", "未读")}
    for key in SQUARE_SPIRAL:
        grouped[states.get(key, "未读")].append(key)
    now = monotonic()
    prior, stamp = getattr(session, "_orchard_traced_states", (None, 0.))
    signature = (camera is not None, tuple(states.get(key) for key in SQUARE_SPIRAL))
    if signature == prior and now - stamp < 15:
        return
    from farm_field_trace import trace

    trace(session, "orchard_plot_evidence", source="frame", read_monotonic=now,
          camera=list(camera) if camera is not None else None, plots=grouped)
    session._orchard_traced_states = signature, now


def _observe(session, known, attempted, verified):
    from farm_orchard_grid import orchard_other_growth
    from farm_world_ledger import for_session

    ledger = for_session(session)
    camera = _camera(session)
    if camera is None:
        _trace_orchard_frame(session, None, {})
        ledger.observe_orchard(None, {}, {})
        return None, {}, {}
    frame = session.last_frame
    cached = getattr(session, "_orchard_frame_read", None)
    if not frame.flags.writeable and cached is not None and cached[0] is frame and cached[1] == camera:
        _, _, detected, cells, states = cached
    else:
        detected = orchard_other_growth(frame, camera)
        cells, states = read(frame, camera, other_growth=detected)
        # 同一张不可变画面在规划、收获复核、播种入口会重复查格。只保留一帧、一个视角。
        if not frame.flags.writeable:
            session._orchard_frame_read = (frame, camera, detected, cells, states)
        elif cached is not None:
            session._orchard_frame_read = None
    crops = detected.copy()
    _trace_orchard_frame(session, camera, states)
    for key, state in states.items():
        if key not in crops and state in ("再生", "成熟"):
            prior = ledger.history[ledger.by_orchard[key]]
            if prior.crop:
                crops[key] = prior.crop
    ledger.observe_orchard(camera, cells, states, crops=crops)
    known.update(states)
    verified.update(key for key in attempted if states.get(key) in ("再生", "空地"))
    return camera, cells, states


def _collect_visible(session, view, known, attempted, verified, *, deadline=float("inf"), prefer_center=False,
                     late=False):
    from collections import Counter

    from farm_services import station_needs_attention
    from farm_telemetry import checkpoint, record_action
    from farm_warehouse import warehouse_needs_clear
    from farm_world_ledger import for_session

    ledger = for_session(session)
    camera, cells, states = _observe(session, known, attempted, verified)
    rejected = set()
    across = True
    for _ in range(1 if late else len(_KEYS)):
        session.wait(0)
        if (monotonic() >= deadline or warehouse_needs_clear(session, view)
                or deadline != float("inf") and station_needs_attention(session, view)):
            break
        fruits = orchard_fruit(session.last_frame)
        if camera is None:
            options = {None: tuple(point for _, point, _ in fruits)}
        else:
            options = {site: (cells[site],) for site, state in states.items() if state == "成熟"}
        ready = [(site, point) for site, points in options.items() for point in points
                 if (site if site is not None else point) not in rejected and _safe_sweep(point, tool=False)]
        if not ready:
            return view
        if (prefer_center and not attempted and ORCHARD_CENTER not in rejected
                and states.get(ORCHARD_CENTER) in (None, "成熟")
                and all(site != ORCHARD_CENTER for site, _ in ready)):
            # 初次只看见周边时先露出中心，避免从可见外围提前开收。
            return view
        key, point = min(ready, key=lambda choice: (_SPIRAL_INDEX.get(choice[0], len(_KEYS)),
                                                    hypot(choice[1][0] - 480, choice[1][1] - 269)))
        previous = set(verified)
        previous_count = len(fruits)
        start_frame = session.last_frame
        evidence_start = checkpoint(session)
        candidates = {cell: ledger.history[ledger.by_orchard[cell]].crop for cell, state in states.items()
                      if state == "成熟"}
        options = {"late_until": deadline} if late else {}
        view, done, reached, dragged = _work_visible(session, view, key, point, fruits, across=across, **options)
        attempted.update(done)
        if view.screen == "full":
            return view
        camera, cells, states = _observe(session, known, attempted, verified)
        received = (verified - previous) & done
        checked = len(received)
        visible_reduced = camera is None and len(orchard_fruit(session.last_frame)) < previous_count
        if dragged or checked:
            from farm_field_trace import trace

            by_product = Counter(_ORCHARD_ITEMS.get(candidates.get(cell), "待识别") for cell in received)
            item = next(iter(by_product)) if len(by_product) == 1 and "待识别" not in by_product else None
            remaining_growth = sorted(cell for cell in received if states.get(cell) == "再生")
            spent = sorted(cell for cell in received if states.get(cell) == "空地")
            record_action(session, "orchard_harvest", item=item, quantity=checked or None, land_type="orchard",
                          before=start_frame, after=session.last_frame, since=evidence_start, unit="plots",
                          extra={"touched": reached, "touched_plots": sorted(done), "products": dict(by_product),
                                 "regrowing_plots": remaining_growth, "empty_after_final_yield": spent},
                          confidence="verified" if checked and item is not None else "pending")
            trace(session, "orchard_harvest_pass", selected=key, touched=reached, touched_plots=sorted(done),
                  confirmed=sorted(received), pending=sorted(done - received))
            session.log(f"果园从黄框一笔扫过{reached}个成熟格，确认{len(remaining_growth)}格再生、"
                        f"{len(spent)}格末次收获后变空。")
        if checked or visible_reduced:
            rejected.clear()
            across = reached < 3 or checked * 2 >= reached or visible_reduced
        else:
            rejected.add(key if key is not None else point)
            across = False
            if len(rejected) >= 3:
                return view
    return view


def _soil_probe_candidate(session, camera, cells, known, refused, cooldown, clock, now, *,
                          current=None, swept=(), run_wall=None, within_tap_bounds=True, edge_origin=None):
    from farm_orchard_sowing import _visible as sowable

    ledger = getattr(session, "world_ledger", None)
    orchard_keys = getattr(ledger, "by_orchard", {})
    wall = time()
    current = current or {}
    for key in SQUARE_SPIRAL:
        if (key in current or key in refused or key not in orchard_keys or sowable(cells[key]) != within_tap_bounds
                or max(cooldown.get(key, 0), clock.get(key, 0)) > now):
            continue
        record = ledger.history[orchard_keys[key]]
        if (record.state != "ripe" or record.read_at is None or record.read_at > wall
                or (record.ready_at is not None and record.ready_at > wall)):
            continue
        if wall - record.read_at >= _SOIL_PROBE_RIPE_AGE:
            shifted = (edge_origin is not None and edge_origin[0] == key
                       and hypot(cells[key][0] - edge_origin[1][0], cells[key][1] - edge_origin[1][1]) >= 20)
            older_sow = getattr(record, "action_at", None)
            pending = getattr(session, "orchard_seed_debit_pending", None)
            new_sow = (getattr(record, "action", None) == "sow" and older_sow is not None
                       and older_sow >= record.read_at)
            planted_at = getattr(record, "planted_at", None)
            new_sow = new_sow or (planted_at is not None and planted_at >= record.read_at)
            new_sow = new_sow or (pending is not None and pending.site == key and pending.planted_at >= record.read_at
                                  and wall < pending.planted_at + _FIRST_SECONDS[pending.crop])
            # 陈旧记录只允许先移镜；原画面与新画面都露土、同一格重新进入安全区才准开栏核实。
            if new_sow or (within_tap_bounds and not shifted):
                continue
        # 本趟确实触达过且此刻未知的老熟状态可以探查。仍看得到镰刀的格已在上面排除。
        if key in known and not (known[key] == "成熟" and key in swept and run_wall is not None
                                 and record.read_at >= run_wall):
            continue
        point = soil_probe_point(session.last_frame, cells[key], camera[2])
        if point is not None:
            return key, point
    return None


def _record_seed_debit(session, known, clock, debit_sites):
    receipt = getattr(session, "orchard_seed_debit_receipt", None)
    if receipt is None:
        return 0
    session.orchard_seed_debit_receipt = None
    key = receipt.site
    if known.get(key) in ("成熟", "空地"):
        session.log(f"果园第{key}格的当前画面和种子扣减不一致，保留现场复核。")
        return 0
    period = _FIRST_SECONDS[receipt.crop]
    ready = receipt.planted_monotonic + period
    session.world_ledger.record_operation("sow", {key}, {key}, {key}, crop=receipt.crop,
                                          ready_at=receipt.planted_at + period, field="orchard")
    if getattr(session, "v22_field_trace", None):
        from farm_field_trace import trace

        trace(session, "orchard_plot_evidence", source="seed_debit", site=key, crop=receipt.crop,
              planted_monotonic=receipt.planted_monotonic, read_monotonic=monotonic())
    clock[key] = debit_sites[key] = ready
    new_confirmation = key not in known
    known[key] = "再生"
    return int(new_confirmation)


def _visible_bare_plot(session, cells, states):
    from farm_orchard_sowing import _visible

    last = getattr(session, "orchard_full_last_site", None)
    start = (_SPIRAL_INDEX.get(last, -1) + 1) % len(SQUARE_SPIRAL)
    return next((key for key in SQUARE_SPIRAL[start:] + SQUARE_SPIRAL[:start]
                 if states.get(key) == "空地" and _visible(cells[key])), None)


def full_orchard_sow_due(session, now):
    """仓满地图只在当前镜头查裸地，近期已尝试、缺种或看不见时让给腾仓设施。"""
    if now < max(getattr(session, "orchard_full_sow_after", 0.), getattr(session, "orchard_seed_retry_at", 0.)):
        return False
    frame = getattr(session, "last_frame", None)
    if frame is None or getattr(frame, "shape", ()) != (540, 960, 3):
        return False
    cached = getattr(session, "_orchard_full_probe", None)
    if cached is not None and cached[0] is frame and not frame.flags.writeable:
        return cached[1]
    if now < getattr(session, "orchard_full_probe_after", 0.):
        return False
    session.orchard_full_probe_after = now + 12
    _, cells, states = _observe(session, {}, set(), set())
    available = _visible_bare_plot(session, cells, states) is not None
    session._orchard_full_probe = frame, available
    return available


def sow_one_during_full(session, view):
    from farm_orchard_sowing import OrchardSowAnchorError, run_orchard_sowing
    from farm_services import station_needs_attention
    from farm_telemetry import checkpoint, record_action

    started = monotonic()
    if started < max(getattr(session, "orchard_full_sow_after", 0.), getattr(session, "orchard_seed_retry_at", 0.)):
        return view
    session.orchard_full_sow_after = started + 30
    session._orchard_full_probe = None
    session.orchard_yielded_to_station = False
    view = session.inspect()
    if view.screen != "map":
        return view
    if station_needs_attention(session, view):
        session.orchard_yielded_to_station = True
        session.orchard_full_sow_after = started + _MATURE_RETRY
        return view
    known = {}
    camera, cells, states = _observe(session, known, set(), set())
    key = _visible_bare_plot(session, cells, states)
    if key is None:
        return view
    session.orchard_full_last_site = key
    before = session.last_frame
    stamp = checkpoint(session)
    try:
        view, count = run_orchard_sowing(session, view, [cells[key]], camera=camera, single_site=True)
    except OrchardSowAnchorError:
        return session.inspect()
    if view.screen != "map":
        return view
    _, _, after = _observe(session, known, set(), set())
    clock = getattr(session, "orchard_ready_by", None)
    if clock is None:
        clock = session.orchard_ready_by = {}
    debit_sites = getattr(session, "orchard_seed_debit_sites", None)
    if debit_sites is None:
        debit_sites = session.orchard_seed_debit_sites = {}
    # 扣种回执与本次收种后的实拍核对，不能用开栏前的旧裸地覆盖新回执。
    after = dict(after)
    _record_seed_debit(session, after, clock, debit_sites)
    known.update(after)
    sow = getattr(session, "orchard_last_sow", None)
    if sow:
        crop, stock, _, _ = sow
        if after.get(key) in ("空地", "成熟"):
            count = 0
        if count:
            period = _FIRST_SECONDS[crop]
            known[key] = "再生"
            clock[key] = monotonic() + period
            session.world_ledger.record_operation("sow", {key}, {key}, {key}, crop=crop,
                                                  ready_at=time() + period, field="orchard")
        record_action(session, "orchard_sow", item=_ORCHARD_ITEMS[crop], quantity=count or None,
                      land_type="orchard", before=before, after=session.last_frame, since=stamp,
                      unit="plots", extra={"seed": _SEED_ITEMS[crop], "seed_stock_before": stock,
                                          "site": key}, confidence="verified" if count else "pending")
    if getattr(session, "mature_continuous", False) is True:
        _schedule_mature_orchard(session, known, started, monotonic())
    return view


def run_orchard(session, view, *, scheduled=False):
    if not scheduled or not getattr(session, "mature_continuous", False):
        return _run_orchard(session, view, scheduled=scheduled)
    started = monotonic()
    if not getattr(session, "orchard_plot_checks", None):
        session.orchard_plot_checks = dict.fromkeys(
            SQUARE_SPIRAL, _PlotCheck("待核", started, started + _MATURE_WINDOW, started)
        )
        session.orchard_service_deadline = started + _MATURE_WINDOW
    seen = {}
    try:
        return _run_orchard(session, view, scheduled=True, seen=seen, started=started)
    finally:
        # 仓满、返回驿站、停止或重连也可能发生在半趟。下一趟只继承已读信息和截止时间。
        _schedule_mature_orchard(session, seen, started, monotonic())


def _run_orchard(session, view, *, scheduled, seen=None, started=None):
    # 已确认的播种/再生存入各格时钟。未知旧植株继续按短间隔观察。
    from farm_orchard_sowing import OrchardSowAnchorError, _visible as sowable, run_orchard_sowing
    from farm_services import station_needs_attention, warehouse_needs_clear
    from farm_warehouse import has_full_notice

    mature = seen is not None
    started, run_wall = (monotonic() if started is None else started), time()
    approach = (scheduled and getattr(session, "four_field_layout", False)
                and _camera(session, legacy=False) is None)
    opening = getattr(session, "orchard_opening_pass", False)
    seconds = _FOUR_FIELD_APPROACH_SECONDS if approach else _SCHEDULED_ORCHARD_SECONDS
    if opening:
        seconds = max(seconds, _OPENING_ORCHARD_SECONDS)
    if mature:
        seconds = min(seconds, 28)
    deadline = started + seconds if scheduled else float("inf")
    can_check_seeds = started >= getattr(session, "orchard_seed_retry_at", 0.0)
    # 留少量时间给当趟补种。确认缺种的轮次仍可把全部时间用于查熟果。
    harvest_deadline = deadline - 8 if scheduled and can_check_seeds else deadline
    clock = getattr(session, "orchard_ready_by", None)
    if clock is None:
        clock = session.orchard_ready_by = {}
    soil_probe_after = getattr(session, "orchard_soil_probe_after", None)
    if soil_probe_after is None:
        soil_probe_after = session.orchard_soil_probe_after = {}
    session.orchard_next_check = 0.0
    session.orchard_yielded_to_station = False
    prior_debits = getattr(session, "orchard_seed_debit_sites", {})
    debit_sites = session.orchard_seed_debit_sites = {key: when for key, when in prior_debits.items() if when > started}
    known = {} if seen is None else seen
    known.update(dict.fromkeys(debit_sites, "再生"))
    attempted, verified = set(), set()
    previous_unread = _KEYS & getattr(session, "orchard_unread_sites", set())
    due_sites = {key for key, check in getattr(session, "orchard_plot_checks", {}).items()
                 if mature and check.revisit <= started and check.state in ("成熟", "空地", "已计时")}
    unread_rounds = getattr(session, "orchard_unread_rounds", 0)
    band = "middle" if not unread_rounds else ("lower" if unread_rounds % 2 else "upper")

    def remember_coverage():
        if known:
            # 只延续待复核编号。采收、补播及本次汇总仍以本趟实拍结果为准。
            session.orchard_unread_sites = (previous_unread or _KEYS) - known.keys()

    def hand_over():
        # 本趟中途出现角标/仓满回执即交还调度；腾仓之后的旧角标沿用刷新宽限。
        if (has_full_notice(view) or getattr(session, "warehouse_needs_clear", False)) and warehouse_needs_clear(session, view):
            remember_coverage()
            return True
        if not scheduled or not station_needs_attention(session, view):
            return False
        remember_coverage()
        session.orchard_yielded_to_station = True
        session.orchard_next_check = monotonic() + 8
        session.log("驿站到站，果园在本次安全动作结束后让出操作。")
        return True

    if hand_over():
        return view
    if view.screen == "map":
        view = _collect_visible(session, view, known, attempted, verified, deadline=harvest_deadline,
                                prefer_center=not mature)
        if view.screen == "full":
            return view
    inspected = set()
    kept_reentry_time = False
    wide_hardware = (scheduled and getattr(session, "four_field_layout", False)
                     and getattr(getattr(session, "emulator", None), "fast_touch", False))
    wide_considered = complementary_view_used = False
    visited_views = []
    for _ in range(4):
        if hand_over():
            return view
        if monotonic() >= harvest_deadline:
            break
        unfinished = _KEYS - {key for key, state in known.items() if state != "成熟"}
        if not unfinished:
            break
        camera, cells, states = _observe(session, known, attempted, verified)
        unfinished -= {key for key, state in states.items() if state != "成熟"}
        center_pending = not attempted and ORCHARD_CENTER in unfinished and ORCHARD_CENTER not in inspected
        if mature and any(state in ("成熟", "空地") for state in states.values()):
            center_pending = False
        if (scheduled and can_check_seeds and not center_pending
                and not any(known.get(key) == "成熟" for key in unfinished)):
            if (mature or not opening) and any(state == "空地" and sowable(cells[key]) for key, state in states.items()):
                break
            # 已核中心且没有熟果待收时，优先拉回露土的边格，再做其余待查视角。
            now = monotonic()
            if (camera is not None and now + _MIN_ORCHARD_PAN_SECONDS + 4.5 < deadline
                    and _soil_probe_candidate(session, camera, cells, known, set(), soil_probe_after, clock, now,
                                              current=states, swept=attempted, run_wall=run_wall,
                                              within_tap_bounds=False)):
                break
        candidates = unfinished - inspected
        if not candidates:
            break
        approach_pending = unfinished
        survey = wide_pass = False
        if wide_hardware and _wide_zoom(camera) and not any(
            _same_viewpoint(camera, past) for past in visited_views
        ):
            visited_views.append(camera)
        if camera is None and (unseen := previous_unread & unfinished) and None not in inspected:
            # 检查上一趟看不到的半园时先把那半边带入视野，真正收割仍以当前实拍选起点。
            approach_pending = unseen
            target = None
            from farm_field_trace import trace

            trace(session, "orchard_revisit_view", pending=tuple(sorted(unseen)))
        elif center_pending:
            target = ORCHARD_CENTER
        elif camera is None or not known:
            if None in inspected:
                break
            target = None
        else:
            # 一次居中拉出最多尚未核对的相邻格，再消化当前视角的全部可收果实。
            zoom = camera[2]

            def reach(site):
                projected = plots((*_anchor(camera, "middle", site), zoom))
                in_view = {key for key in unfinished if _safe_sweep(projected[key], tool=False)}
                return (sum(known.get(key) == "成熟" for key in in_view), len(in_view & due_sites),
                        len(in_view & previous_unread), len(in_view),
                        known.get(site) == "成熟", -hypot(cells[site][0] - 480, cells[site][1] - 269))

            passive = (wide_hardware and _wide_zoom(camera)
                       and not any(state in ("成熟", "空地") for state in known.values()))
            if passive:
                survey = True
                wide_aim = (*_ORCHARD_WIDE_CENTER, zoom)
                if not wide_considered and not any(_same_viewpoint(wide_aim, past) for past in visited_views):
                    wide_pass = True
                    target = None
                else:
                    # 宽视角之后最多补一处当前安全范围外的格子，且目的镜头必须不同。
                    if complementary_view_used:
                        break
                    candidates = {
                        site for site in candidates
                        if (mature or not _safe_sweep(cells[site], tool=False)) and not any(
                            _same_viewpoint((*_anchor(camera, "middle", site), zoom), past)
                            for past in visited_views
                        )
                    }
                    if not candidates:
                        wide_considered = True
                        break
                    complementary_view_used = True
                    target = max(candidates, key=reach)
                wide_considered = True
            else:
                target = max(candidates, key=reach)
        inspected.add(target)
        view_options = {"survey": True, "wide": wide_pass} if survey else {}
        view = orchard_view(session, view, band, target=target, deadline=harvest_deadline,
                            pending=approach_pending, recenter=target is not None, **view_options)
        if view.screen != "map":
            return view
        reentered = getattr(session, "orchard_reentry_completed_at", 0.0)
        if scheduled and not kept_reentry_time and reentered >= started:
            # 活动场翻页可能耗尽巡查时间。只在成功回图后补一次作业时间，仍随时让出驿站。
            extra = min(4.0 if mature else 12.0, max(0.0, reentered + 10.0 - harvest_deadline))
            harvest_deadline += extra
            deadline += extra
            kept_reentry_time = True
        view = _collect_visible(session, view, known, attempted, verified, deadline=harvest_deadline,
                                prefer_center=not mature and not attempted and ORCHARD_CENTER not in inspected)
        if view.screen == "full":
            return view

    if hand_over():
        return view
    if scheduled and not known and monotonic() + _MIN_ORCHARD_PAN_SECONDS < deadline:
        # 尚未确认果园格时，剩余补种预算也可用来定位，避免原地空等。
        alternate = "upper" if band == "lower" else "lower"
        view = orchard_view(session, view, alternate, deadline=deadline, planting=True)
        if view.screen != "map":
            return view
        _observe(session, known, attempted, verified)
    initial_bare = sum(state == "空地" for state in known.values())
    for key, state in known.items():
        if state != "再生":
            clock.pop(key, None)
        elif key in verified:
            history = getattr(session, "world_ledger", None)
            tile = history.history[history.by_orchard[key]] if history else None
            if tile and tile.crop == "moon":
                clock[key] = started + _MOON_REGROW_SECONDS
            else:
                clock.pop(key, None)
    seeded = debit_seeded = 0
    # 播种会拉动镜头。对边缘和画外的已知空地重新居中，再用新画面确认落点。
    repositioned, refused, corner_views = set(), set(), set()
    soil_probes_left = 3
    edge_origin = None
    for _ in range(len(_KEYS) + 5):
        if hand_over():
            return view
        now = monotonic()
        if now >= deadline or now < getattr(session, "orchard_seed_retry_at", 0.0):
            break
        camera, cells, states = _observe(session, known, attempted, verified)
        bare = {key for key, state in states.items() if state == "空地" and sowable(cells[key])} - refused
        soil_probe = None
        probe_key = None
        if not bare and camera is not None and soil_probes_left and deadline - now >= 4.5:
            candidate = _soil_probe_candidate(session, camera, cells, known, refused, soil_probe_after, clock, now,
                                              current=states, swept=attempted, run_wall=run_wall, edge_origin=edge_origin)
            if candidate is not None:
                soil_probes_left -= 1
                key, original = candidate
                view = session.inspect()
                if view.screen != "map" or hand_over():
                    return view
                camera, cells, states = _observe(session, known, attempted, verified)
                candidate = (_soil_probe_candidate(session, camera, cells, known, refused,
                                                    soil_probe_after, clock, monotonic(), current=states,
                                                    swept=attempted, run_wall=run_wall, edge_origin=edge_origin)
                             if camera is not None else None)
                if candidate is None or candidate[0] != key or hypot(
                        candidate[1][0] - original[0], candidate[1][1] - original[1]) > 6:
                    refused.add(key)
                    continue
                bare, probe_key, soil_probe = {key}, key, candidate[1]
                soil_probe_after[key] = monotonic() + _SOIL_PROBE_COOLDOWN
                session.log(f"果园第{key}格曾见过镰刀，两帧上方为裸土，尝试仅通过播种栏核实。")
        if (not bare and camera is not None and edge_origin is None and soil_probes_left
                and now + _MIN_ORCHARD_PAN_SECONDS + 4.5 < deadline):
            edge = _soil_probe_candidate(session, camera, cells, known, refused | repositioned, soil_probe_after,
                                         clock, now, current=states, swept=attempted, run_wall=run_wall,
                                         within_tap_bounds=False)
            if edge is not None:
                key, _ = edge
                edge_origin = key, cells[key]
                repositioned.add(key)
                session.log(f"果园第{key}格屏幕边缘露土，先居中重验。")
                view = orchard_view(session, view, target=key, deadline=deadline - 4.5, pending={key},
                                    planting=True, recenter=True)
                if view.screen != "map":
                    return view
                continue
        if not bare:
            remaining = {key for key, state in known.items() if state == "空地"} - repositioned - refused
            unread = _KEYS - known.keys()
            settled_wide_sow = (initial_bare and wide_hardware and _wide_zoom(camera)
                                and len(unread) > len(_VERTICAL_CORNERS))
            if (wide_considered or settled_wide_sow) and not remaining and not any(
                state in ("成熟", "空地") for state in known.values()
            ):
                # 当趟空地已补齐或已广角扫过。下趟用不同镜头查余格，避免播种阶段逐格反复移镜。
                break
            if not remaining and camera is not None and len(unread) <= len(_VERTICAL_CORNERS):
                tips = (unread & _VERTICAL_CORNERS & (inspected | repositioned)) - corner_views
                if tips and now + _MIN_ORCHARD_PAN_SECONDS < deadline:
                    from farm_field_trace import save_evidence, trace

                    target = min(tips)
                    corner_views.add(target)
                    repositioned.add(target)
                    side = "upper" if target == (0, 0) else "lower"
                    # 已居中仍不可核时换用另一固定地标视角，未知状态不作为播种依据。
                    view = orchard_view(session, view, side, deadline=deadline, pending={target}, planting=True)
                    if view.screen != "map":
                        return view
                    corner_camera, corner_cells, corner_states = _observe(session, known, attempted, verified)
                    state = corner_states.get(target)
                    trace(session, "orchard_corner_recheck", corner=target, viewpoint=side,
                          camera=corner_camera, screen_point=corner_cells.get(target), state=state)
                    suffix = "verified" if state is not None else "unread"
                    save_evidence(session, f"orchard_{side}_recheck_{suffix}", session.last_frame)
                    if state == "空地" and not sowable(corner_cells[target]):
                        repositioned.discard(target)
                    continue
            if not remaining and camera is not None:
                # 一个视角可能照不到相反两侧；待查格各居中一次，由本轮时限约束。
                remaining = unread - repositioned - refused
            if not remaining:
                break
            target = min(remaining, key=lambda key: (key not in previous_unread,
                                                     hypot(cells[key][0] - 480, cells[key][1] - 269)
                                                     if key in cells else 0, key))
            repositioned.add(target)
            view = orchard_view(session, view, target=target, deadline=deadline, pending=remaining,
                                planting=True, recenter=True)
            if view.screen != "map":
                return view
            continue

        from farm_telemetry import checkpoint, record_action

        before = session.last_frame
        evidence_start = checkpoint(session)
        try:
            options = {"soil_probe": soil_probe} if soil_probe is not None else {}
            view, count = run_orchard_sowing(session, view, [cells[key] for key in sorted(bare)],
                                              camera=camera, **options)
        except OrchardSowAnchorError as error:
            key = min(bare, key=lambda site: hypot(cells[site][0]-error.point[0], cells[site][1]-error.point[1]))
            refused.add(key)
            session.log(f"果园第{key}格暂未找到播种入口，优先处理其它可操作格。")
            view = session.inspect()
            if probe_key is not None:
                if view.screen != "map":
                    return view
                continue
            view = _collect_visible(session, view, known, attempted, verified, deadline=min(deadline, monotonic()+7))
            if view.screen == "full":
                return view
            continue
        debit_seeded += _record_seed_debit(session, known, clock, debit_sites)
        sow = getattr(session, "orchard_last_sow", None)
        if sow:
            species, seed_stock, passed, _ = sow
            initial_bare += int(probe_key is not None)
            if probe_key is not None and known.get(probe_key) == "成熟":
                # 游戏种子栏和本格黄框已证实收后为空。拖播后的状态仍以新苗或扣种确认。
                known.pop(probe_key)
                verified.add(probe_key)
            record_action(session, "orchard_sow", item=_ORCHARD_ITEMS[species], quantity=count or None,
                          land_type="orchard", before=before, after=session.last_frame, since=evidence_start,
                          unit="plots", extra={"seed": _SEED_ITEMS[species], "seed_stock_before": seed_stock,
                                 "touched": len(passed)}, confidence="verified" if count else "pending")
        if view.screen == "full":
            return view
        seeded += count
        if count:
            _, after_cells, after = _observe(session, known, attempted, verified)
            sow = getattr(session, "orchard_last_sow", None)
            if sow and after_cells:
                crop, _, passed, confirmed = sow
                period = _FIRST_SECONDS[crop]

                def to_site(point):
                    site = min(after_cells, key=lambda key: hypot(
                        after_cells[key][0] - point[0], after_cells[key][1] - point[1]))
                    return site if hypot(after_cells[site][0] - point[0], after_cells[site][1] - point[1]) <= 20 else None

                touched = {key for point in passed if (key := to_site(point)) is not None}
                seen = {key for point in confirmed if (key := to_site(point)) is not None
                        and after.get(key) == "再生"}
                for key in seen:
                    clock[key] = monotonic() + period
                session.world_ledger.record_operation("sow", touched, touched, seen, crop=crop,
                                                      ready_at=time() + period, field="orchard")
            repositioned.clear()
        else:
            if monotonic() < getattr(session, "orchard_seed_retry_at", 0.0):
                break
            _, _, states = _observe(session, known, attempted, verified)
            if not any(states.get(key) == "再生" for key in bare):
                if not sow:
                    if probe_key is not None:
                        refused.add(probe_key)
                        continue
                    break
                first = min(bare, key=_SPIRAL_INDEX.__getitem__)
                refused.add(first)
                session.log(f"果园第{first}格补种未见新苗，本轮先从另一块已核对的空地起手。")

    camera, cells, states = _observe(session, known, attempted, verified)
    now = monotonic()
    late_until = min(now + 8, deadline + 6)
    if (scheduled and view.screen == "map" and camera is not None and late_until - now >= 4
            and any(state == "成熟" and _safe_sweep(cells[key], tool=False) for key, state in states.items())
            and not warehouse_needs_clear(session, view)):
        if hand_over():
            return view
        view = _collect_visible(session, view, known, attempted, verified, deadline=late_until, late=True)
        if view.screen != "map":
            return view
        camera, _, _ = _observe(session, known, attempted, verified)
        now = monotonic()
    for key in tuple(debit_sites):
        if known.get(key) != "再生":
            debit_sites.pop(key)
    remember_coverage()
    if not known:
        session.orchard_unread_rounds = unread_rounds + 1
        revisit = min(_ORCHARD_PROBE_RETRY * 2, _ORCHARD_WORK_RETRY * 2 ** min(unread_rounds, 2))
        session.orchard_next_check = min((when for when in clock.values() if when > now), default=now + revisit)
        session.orchard_next_check = min(session.orchard_next_check, now + revisit)
        status = "没有可用的果园视角" if camera is None else "当前投影没有可核对的田格状态"
        if mature:
            session.log(f"果园0/25格状态可核对，{status}，保留逐格截止时间并重新取景。")
        else:
            session.log(f"果园0/25格状态可核对，{status}，空地和成熟数待查，约{revisit}秒内复查。")
        if now >= getattr(session, "orchard_unread_sample_after", 0.0):
            snapshot = session.save_snapshot("orchard_no_visible_plots")
            if snapshot:
                session.log(f"果园待核现场 {snapshot}")
            session.orchard_unread_sample_after = now + 10 * 60
        return view

    session.orchard_unread_rounds = 0
    growing = sum(state == "再生" for state in known.values())
    left = sum(state == "成熟" for state in known.values())
    empty_left = sum(state == "空地" for state in known.values())
    session.log(
        f"果园累计核对{len(known)}/25格，{len(verified)}格收后状态已变，"
        f"{growing}格再生，{initial_bare}格需补种，补种核实{seeded + debit_seeded}格，"
        f"{left}格仍有镰刀，{empty_left}格仍确认空地。"
    )
    for key, state in known.items():
        if state != "再生" or clock.get(key, 0.0) <= now:
            clock.pop(key, None)
    if mature:
        return view
    if growing == len(_KEYS) and all(key in clock for key in _KEYS):
        session.orchard_next_check = min(clock.values())
        wait = round(session.orchard_next_check - now)
        session.log(f"果园以已确认播种与再生时间排程，约{wait // 60}分{wait % 60}秒后查看最早一批。")
    else:
        earliest = min(clock.values(), default=float("inf"))
        seed_retry = getattr(session, "orchard_seed_retry_at", 0.0)
        if not left and len(known) == len(_KEYS) and seed_retry > now:
            # 已确认没有成熟果盒时，空格等库存复查，已知到期时间仍可提前触发采收。
            session.orchard_next_check = min(earliest, seed_retry)
        else:
            deferred_sow = any(state == "空地" for state in known.values()) and seed_retry <= now
            if scheduled and (left or deferred_sow):
                revisit = _ORCHARD_WORK_RETRY
            elif scheduled and len(known) < len(_KEYS):
                revisit = _ORCHARD_PROBE_RETRY
            else:
                revisit = _ORCHARD_RECHECK
            session.orchard_next_check = min(earliest, now + revisit)
        if len(known) < len(_KEYS):
            session.log(f"果园还有{len(_KEYS) - len(known)}格状态待核，保留短间隔复查。")
    return view

