"""从新号当前地图认地，安全完成一笔播种或收割。"""
from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np

from crop_vision import batch_crop_supported, changed_to_crop, seed_controls
from farm_camera import dismiss_field_tool, viewport_transform
from farm_harvest import _closest, _confirmed_empty, _crop, _highlighted_crop, _path, _tool_crops
from farm_planting import seed_projection
from farm_plot_motion import _stationary_view
from farm_plot_path import choose_start, route_from
from farm_vision import FarmView


@dataclass(frozen=True)
class BeginnerFieldResult:
    action: str | None = None
    planned: int = 0
    touched: int = 0
    confirmed: int = 0
    reason: str = ""


_CENTER = (480, 269)
_PAGES = {"map", "seed", "seed_privilege", "sickle", "full"}


def _safe(point, *, tool=False):
    x, y = point
    if tool:
        return 76 < x < 878 and 107 < y < 388 and (x >= 321 or y >= 141)
    return (58 < x < 908 and 91 < y < 422
            and (x >= 325 or y >= 141) and (x >= 353 or not 139 <= y <= 204))


def _project(matrix, point):
    return point if matrix is None else tuple(map(round, matrix @ (*point, 1)))


def _starter_empty(frame, accepted):
    """补看侧角被麦穗挡住、但仍有真实上下角和斜边的空田。"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    soil = cv2.inRange(hsv, (15, 129, 168), (23, 177, 216))
    contours, _ = cv2.findContours(soil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    checked = list(accepted)
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if not (52 <= width <= 150 and .56 * width <= height <= .67 * width
                and .42 <= cv2.contourArea(contour) / (width * height) <= .63):
            continue
        polygon = cv2.approxPolyDP(contour, .018 * cv2.arcLength(contour, True), True).reshape(-1, 2)
        top = min(polygon, key=lambda point: point[1])
        bottom = max(polygon, key=lambda point: point[1])
        center = (round((int(top[0]) + int(bottom[0])) / 2), y + height // 2)
        if not _safe(center) or abs(int(top[0]) - int(bottom[0])) > .20 * width:
            continue
        side = (min(polygon, key=lambda point: point[0]), max(polygon, key=lambda point: point[0]))
        if not any(.81 * height < abs(int(pt[0]) - center[0]) < 1.18 * height
                   and abs(int(pt[1]) - center[1]) < .12 * height for pt in side):
            continue
        if _closest(center, checked, 14) is None and _confirmed_empty(frame, (), center) is not None:
            checked.append(center)
    return tuple(checked)


def _guide_sickle(session, frame):
    # 引导手会遮住镰刀的柄，先独立核对无遮挡的刀刃和按钮顶部。
    top, left = 403, 438
    template = session.vision._sized("sickle_tool", 1.)
    height, width = template.shape[:2]
    area = frame[top:465, left:524]
    scores = cv2.matchTemplate(area, template[:height // 2], cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    point = (left + x + width // 2, top + y + height // 2)
    return point if score >= .86 and hypot(point[0] - 480, point[1] - 455) <= 6 else None


def _seed_match(session, frame, name, bounds, score=.92):
    key = f"growth_seed_{name}"
    return session.vision._find(frame, key, bounds, score) if key in session.vision.templates else None


def _seed_privilege(session, frame):
    return (_seed_match(session, frame, "privilege_title", (413, 102, 546, 147)) is not None
            and _seed_match(session, frame, "privilege_sprout", (376, 144, 465, 237)) is not None)


def _short_seed_controls(session, frame):
    wheat = _seed_match(session, frame, "short_wheat", (309, 407, 463, 493), .89)
    rice = _seed_match(session, frame, "short_rice", (390, 407, 544, 493), .89)
    if wheat is None or rice is None or not 85 <= rice[0] - wheat[0] <= 98 or abs(wheat[1] - rice[1]) > 4:
        return None
    rim = frame[405:413, wheat[0]:rice[0]]
    if np.mean(np.all(rim >= (175, 213, 229), axis=2)) < .63:
        return None
    controls = {"wheat_seed": wheat, "rice_seed": rice}
    soy = _seed_match(session, frame, "short_soy", (479, 407, 635, 493), .91)
    if soy is not None and 83 <= soy[0] - rice[0] <= 98:
        controls["soy_seed"] = soy
    return controls


def _short_seed_tray(session):
    """按实际可见种子图标确定低等级短种子栏，保留六种齐全时的原识别。"""
    from farm_native_raster import find_sprite

    frame = session.last_frame
    selected = session.vision._selected_plot(frame)
    if selected is None:
        return None
    if controls := _short_seed_controls(session, frame):
        controls.update(selected_empty=selected, short_tray=(480, 408))
        ready, empty, growing = session.vision._plots(frame, "seed")
        return FarmView("seed", ready, tuple(dict.fromkeys((*empty, selected))), growing, controls)
    # 已开放作物从左到右排列，工具栏总是居中。先找基础小麦，再读取同一排。
    scales = (.60, .65, .70, .75)
    wheat = find_sprite(frame, "seed_wheat", (242, 413, 520, 491), scales, .84, opacity=210)
    if wheat is None:
        return None
    x, y = wheat[1]
    length = min(range(1, 6), key=lambda n: abs(x - (480 - (n-1)*45.5)))
    if abs(x - (480 - (length-1)*45.5)) > 7 or abs(y - 452) > 8:
        return None
    controls = {"wheat_seed": wheat[1], "selected_empty": selected, "short_tray": (480, 408)}
    for index, crop in enumerate(("rice", "soy", "cane", "corn")[:length-1], 1):
        cx = round(x + 91 * index)
        hit = find_sprite(frame, f"seed_{crop}", (cx-39, 413, cx+39, 491), scales, .83, opacity=210)
        if hit is None or abs(hit[1][0] - cx) > 7:
            return None
        controls[f"{crop}_seed"] = hit[1]
    ready, empty, growing = session.vision._plots(frame, "seed")
    return FarmView("seed", ready, tuple(dict.fromkeys((*empty, selected))), growing, controls)


def _normalize(session, view, map_probe, *, scoped_tool=False):
    frame = session.last_frame
    if frame is None or frame.shape[:2] != (540, 960):
        return view
    if view.screen in ("unknown", "seed"):
        if _seed_privilege(session, frame):
            return FarmView("seed_privilege")
        if (scoped_tool or view.screen == "seed") and (tray := _short_seed_tray(session)) is not None:
            return tray
    if view.screen != "unknown":
        return view
    map_present = map_probe is not None and map_probe(session, view)
    if not (scoped_tool or map_present):
        return view
    sickle = _guide_sickle(session, frame)
    if sickle is not None:
        ready, empty, growing = session.vision._plots(frame, "sickle")
        return FarmView("sickle", ready, empty, growing, {"sickle_tool": sickle})
    if not map_present:
        return view
    ready, empty, growing = session.vision._plots(frame, "map")
    return FarmView("map", ready, _starter_empty(frame, empty), growing, view.controls)


def _expect(session, check, message, map_probe, **options):
    def recognized(view):
        return check(_normalize(session, view, map_probe, scoped_tool=True))

    return _normalize(session, session.expect(recognized, message, **options), map_probe, scoped_tool=True)


def _seed_turf(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    for y in (385, 351, 415, 318, 275):
        for x in (812, 868, 915, 742, 700):
            patch = hsv[y - 12:y + 13, x - 12:x + 13]
            grass = cv2.inRange(patch, (33, 65, 94), (72, 235, 244))
            if np.count_nonzero(grass) >= .985 * grass.size and np.std(patch[:, :, 0]) <= 4:
                return x, y
    return None


def _leave_short_seed(session, view, map_probe):
    for _ in range(2):
        if view.screen != "seed_privilege" and "short_tray" not in view.controls:
            return view
        point = _seed_turf(session.last_frame)
        if point is None:
            return view
        previous = view.screen
        session.tap(point)
        try:
            view = _expect(session, lambda page: page.screen in ("seed", "map", "full")
                           and page.screen != previous, "退出新号播种工具后未识别到地图。",
                           map_probe, timeout=2.6)
        except RuntimeError:
            return _normalize(session, session.inspect(), map_probe, scoped_tool=True)
    return view


def _close(session, view, map_probe):
    if view.screen == "seed_privilege" or "short_tray" in view.controls:
        return _leave_short_seed(session, view, map_probe)
    if view.screen in ("seed", "sickle"):
        try:
            return dismiss_field_tool(session, view)
        except RuntimeError:
            return _normalize(session, session.inspect(), map_probe)
    return view


def recover_beginner_field_tool(session, view, *, map_probe=None):
    """冷启动在真正农具时退出至地图，便于安全重选已核对的田格。"""
    tool = _normalize(session, view, map_probe, scoped_tool=True)
    if tool.screen not in ("seed", "seed_privilege", "sickle"):
        return None
    session.wait(0)
    view = _close(session, tool, map_probe)
    status = "field_tool_closed" if view.screen == "map" else "field_tool_recovery_pending"
    return view, status


def _after_drag(session, view, before, route, landed, check, action, map_probe):
    touched = set(landed) & set(route)
    if not touched:
        return _close(session, view, map_probe), BeginnerFieldResult(action, len(set(route)), reason="未触及黄框")
    try:
        view = _expect(session, lambda page: page.screen in _PAGES, "农田手势后没有认到作业界面。",
                       map_probe, timeout=3.2, delay=.14)
    except RuntimeError:
        view = _normalize(session, session.inspect(), map_probe, scoped_tool=True)
    view = _close(session, view, map_probe)
    confirmed = set()
    for delay in (0, .28):
        if view.screen != "map":
            break
        if delay:
            session.wait(delay)
            view = _normalize(session, session.inspect(), map_probe)
            if view.screen != "map":
                break
        frame = session.last_frame
        still = _stationary_view(before, frame)
        matrix = None if still else viewport_transform(before, frame, scale_bounds=(.72, 1.40))
        if still or matrix is not None:
            confirmed.update(check(view, frame, matrix, touched - confirmed))
        if confirmed == touched:
            break
    session.plot_feedback(len(confirmed), len(touched))
    reason = ("已核对" if confirmed == touched else "部分落点待核实" if confirmed else "落点尚未证实")
    if view.screen == "full":
        reason = "仓满，保留落点待核实"
    session.log(f"新号农田{'收割' if action == 'harvest' else '播种'}，触及{len(touched)}格，"
                f"证实{len(confirmed)}格。{reason}。")
    return view, BeginnerFieldResult(action, len(set(route)), len(touched), len(confirmed), reason)


def _sow(session, view, crop, slots, start, map_probe):
    before = session.last_frame
    session.tap(start)
    try:
        tool = _expect(session, lambda page: page.screen == "full" or (
            page.screen == "seed" and "selected_empty" in page.controls),
            "空田未打开带黄框的普通种子栏。", map_probe, timeout=3.8)
    except RuntimeError:
        return _close(session, _normalize(session, session.inspect(), map_probe, scoped_tool=True), map_probe), BeginnerFieldResult(
            "sow", reason="未确认种子栏和黄框")
    if tool.screen == "full":
        return tool, BeginnerFieldResult("sow", reason="仓满")
    stage = session.last_frame
    selected = tool.controls["selected_empty"]
    origin = tool.controls.get(f"{crop}_seed") or seed_controls(stage).get(crop)
    if origin is None or not _safe(selected, tool=True):
        return _close(session, tool, map_probe), BeginnerFieldResult("sow", reason="种子或黄框不在安全范围")
    matrix = seed_projection(before, stage, start, selected, slots, tool.empty)
    if matrix is None:
        return _close(session, tool, map_probe), BeginnerFieldResult("sow", reason="开栏后无法确认同一田格")
    # 只绘制打开工具前后都在同一片田且仍裸露的格子。
    after_open = tuple(point for point in tool.empty if _safe(point, tool=True))
    candidates = {candidate for point in slots
                  if (candidate := _closest(_project(matrix, point), after_open, 12)) is not None}
    route = route_from(candidates, selected, continuous=True)
    planned = {point: _project(matrix, point) for point in view.growing}
    old_growth = tuple(tool.growing) + tuple(planned.values())

    def changed(current, frame, shift, points):
        growing = set(current.growing)
        old = tuple(_project(shift, point) for point in old_growth)
        growing = {point for point in growing if _closest(point, old, 13) is None}
        confirmed = set()
        for point in sorted(points):
            target = _project(shift, point)
            if not _safe(target):
                continue
            if crop == "wheat":
                seedling = _closest(target, growing, 16)
                if seedling is not None:
                    growing.remove(seedling)
                    confirmed.add(point)
            elif changed_to_crop(stage, frame, point, target, crop):
                confirmed.add(point)
        return confirmed

    landed = session.drag_plots(origin, route, continuous=True)
    return _after_drag(session, tool, stage, route, landed, changed, "sow", map_probe)


def _harvest(session, crops, chosen, map_probe):
    before = session.last_frame
    session.tap(chosen.ground)
    try:
        tool = _expect(session, lambda page: page.screen == "full" or (
            page.screen == "sickle" and "sickle_tool" in page.controls),
            "成熟田格未打开可拖动的镰刀。", map_probe, timeout=3.8)
    except RuntimeError:
        return _close(session, _normalize(session, session.inspect(), map_probe, scoped_tool=True), map_probe), BeginnerFieldResult(
            "harvest", reason="未确认镰刀工具")
    if tool.screen == "full":
        return tool, BeginnerFieldResult("harvest", reason="仓满")
    stage = session.last_frame
    matrix = viewport_transform(before, stage, scale_bounds=(.72, 1.40))
    current = tuple(crop for crop in _tool_crops(session, tool) if _safe(crop.ground, tool=True))
    if matrix is not None:
        expected = _project(matrix, chosen.ground)
        projected = tuple(_project(matrix, crop.ground) for crop in crops)
        current = tuple(crop for crop in current if _closest(crop.ground, projected, 17) is not None)
        start = _highlighted_crop(stage, current, expected)
    else:
        start = None
    if start is None or hypot(start.ground[0] - expected[0], start.ground[1] - expected[1]) > 17:
        return _close(session, tool, map_probe), BeginnerFieldResult("harvest", reason="开镰刀后无法确认原田黄框")
    path = _path(current, start, serpentine=True)
    by_tool_ground = {crop.ground: crop for crop in path}
    route = tuple(crop.ground for crop in path)

    def changed(final, frame, shift, points):
        confirmed, used = set(), set()
        previous = tuple(_project(shift, point) for point in tool.empty)
        for point in points:
            target = _project(shift, point)
            crop = by_tool_ground[point]
            if _closest(_project(shift, crop.marker), final.ready, 11) is not None:
                continue
            empty = _confirmed_empty(frame, final.empty, target, big=crop.big)
            if empty is not None and empty not in used and _closest(empty, previous, 16) is None:
                used.add(empty)
                confirmed.add(point)
        return confirmed

    landed = session.drag_plots(tool.controls["sickle_tool"], route, continuous=True)
    return _after_drag(session, tool, stage, route, landed, changed, "harvest", map_probe)


def run_beginner_field(session, view, *, crop="wheat", map_probe=None, action=None, target=None):
    """执行当前地图的一笔作业。调用方可根据回执与当前页面安排下一轮。"""
    view = _normalize(session, view, map_probe)
    frame = session.last_frame
    if view.screen != "map" or frame is None:
        return view, BeginnerFieldResult(reason="未在已识别的屯田地图")
    session.wait(0)
    if action != "sow":
        ripe = (_crop(session.vision, frame, mark) for mark in view.ready)
        crops = tuple(plant for plant in ripe if plant is not None and _safe(plant.ground))
        if target is not None and crops:
            best = min(crops, key=lambda plant: min(hypot(*(a - b for a, b in zip(target, point)))
                                                   for point in (plant.ground, plant.marker)))
            if _closest(target, (best.ground, best.marker), 22) is not None:
                return _harvest(session, crops, best, map_probe)
        elif crops:
            by_ground = {plant.ground: plant for plant in crops}
            return _harvest(session, crops, by_ground[choose_start(tuple(by_ground), serpentine=True)], map_probe)
        if action == "harvest":
            return view, BeginnerFieldResult(reason="未核对引导指定的成熟田格")
    slots = tuple(point for point in view.empty if _safe(point)
                  and _confirmed_empty(frame, (), point) is not None)
    if not slots:
        return view, BeginnerFieldResult(reason="当前画面没有安全可操作的空地或熟麦")
    if crop != "wheat" and not batch_crop_supported(crop):
        return view, BeginnerFieldResult(reason="该种子尚无可靠播种回执")
    start = _closest(target, slots, 22) if target is not None else choose_start(slots, serpentine=True)
    if start is None:
        return view, BeginnerFieldResult(reason="未核对引导指定的空田")
    return _sow(session, view, crop, slots, start, map_probe)
