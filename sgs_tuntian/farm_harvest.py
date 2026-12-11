"""以同一块成熟麦田为基准，规划和核对镰刀收割。"""

from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np

from farm_camera import viewport_transform
from farm_plot_path import _best, _neighbors, continuous_route


@dataclass(frozen=True)
class _Crop:
    marker: tuple[int, int]
    ground: tuple[int, int]
    big: bool


_CENTER = (480, 269)
_SCALES = (0.81, 0.90, 1.0, 1.1, 1.20, 1.30, 1.43)


def _visible(x, y):
    return (32 <= x <= 928 and 80 <= y <= 438 and
            not (x < 320 and y < 137) and not (x < 341 and 140 <= y <= 203))


def _body(vision, frame, marker, name, cutoff, base_offset):
    mx, my = marker
    x, y = max(mx - 54, 0), max(my - 11, 0)
    image = frame[y:min(my + 82, 540), x:min(mx + 55, 960)]
    best = None
    for scale in _SCALES:
        template = vision._sized(name, scale)
        h, w = template.shape[:2]
        if h > image.shape[0] or w > image.shape[1]:
            continue
        scores = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
        # 仅接受位于这个小镰刀下方的麦穗，避免邻地或建筑金黄色区域。
        left = max(0, mx - 11 - x - w // 2)
        right = min(scores.shape[1], mx + 12 - x - w // 2)
        top = max(0, my + 8 - y - h // 2)
        bottom = min(scores.shape[0], my + 51 - y - h // 2)
        if left >= right or top >= bottom:
            continue
        _, score, _, (px, py) = cv2.minMaxLoc(scores[top:bottom, left:right])
        if score < cutoff or (best is not None and best[0] >= score):
            continue
        best = score, (x + left + px + w // 2, y + top + py + h // 2 + round(base_offset * scale))
    return best[1] if best is not None else None


def _crop(vision, frame, marker):
    for name, score, offset, large in (("large_ripe", .80, 8, True),
                                       ("small_ripe", .75, 7, False),
                                       ("wheat_ripe", .72, 17, False)):
        point = _body(vision, frame, marker, name, score, offset)
        if point is not None:
            return _Crop(marker, point, large)
    return None


def _point_distance(a, b):
    return hypot(a[0] - b[0], a[1] - b[1])


def _closest(point, points, limit):
    near = min(points, key=lambda item: _point_distance(point, item), default=None)
    if near is None or _point_distance(point, near) > limit:
        return None
    return near


def _map_point(matrix, point):
    return tuple(np.asarray(matrix) @ (*point, 1))


def _registration(session, before, after):
    matrix = viewport_transform(before, after)
    if matrix is not None:
        return matrix
    # 密集麦田纹理重复时使用已登记的同一地图和独特边界地标。
    from farm_atlas import Atlas

    try:
        atlas = getattr(session, "_harvest_atlas", None)
        if atlas is None:
            atlas = session._harvest_atlas = Atlas(session)
        earlier = atlas.locate(before)
        later = atlas.locate(after) if earlier is not None else None
    except RuntimeError:
        return None
    if later is None:
        return None
    return cv2.invertAffineTransform(later) @ np.vstack((earlier, (0.0, 0.0, 1.0)))


def _edge_rays(widths):
    rays = []
    for width in widths:
        corners = np.float32(((0, -width / 2), (width, 0), (0, width / 2), (-width, 0)))
        sides = np.roll(corners, -1, axis=0) - corners
        for shift in (-8, -4, 0, 4, 8):
            rays.append(np.rint(
                corners[:, None, :] + np.linspace(.12, .88, 15)[None, :, None] * sides[:, None, :]
                + (0, shift)
            ).astype(np.intp))
    return np.stack(rays)


_SMALL_EDGES = _edge_rays(range(34, 67, 2))
_LARGE_EDGES = _edge_rays(range(59, 109, 3))


def _highlighted_crop(frame, crops, expected=None):
    """镰刀拖动从黄色菱形里的选中田块起步，麦穗自身的黄色不用于定位。"""
    blue, green, red = np.moveaxis(frame, 2, 0).astype(np.int16)
    yellow = ((green >= 197) & (red >= 227) & (green - blue >= 85)
              & (-12 <= red - green) & (red - green <= 56))
    yellow = cv2.dilate(yellow.astype(np.uint8), np.ones((3, 3), np.uint8))
    scored = []
    for crop in crops:
        x, y = crop.ground
        rays = _LARGE_EDGES if crop.big else _SMALL_EDGES
        px = rays[:, :, :, 0] + x
        py = rays[:, :, :, 1] + y
        in_frame = (px >= 0) & (px < 960) & (py >= 0) & (py < 540)
        seen = yellow[np.clip(py, 0, 539), np.clip(px, 0, 959)] * in_frame
        edges = seen.mean(axis=2)
        scores = (edges.mean(axis=1) + .7 * np.minimum(edges[:, 1], edges[:, 2])) / 1.7
        best = float(np.max(scores))
        # 靠建筑的一边可能被盖住。相邻两条边连续可见时，同一个已登记地块仍可复核。
        adjacent = np.maximum.reduce((
            np.minimum(edges[:, 0], edges[:, 1]), np.minimum(edges[:, 1], edges[:, 2]),
            np.minimum(edges[:, 2], edges[:, 3]), np.minimum(edges[:, 3], edges[:, 0]),
        ))
        supported = (adjacent >= .60) & (edges.mean(axis=1) >= .34)
        partial = float(np.max((.65 * adjacent + .35 * edges.mean(axis=1)) * supported))
        scored.append((best, partial, crop))
    scored.sort(key=lambda item: item[0], reverse=True)
    if scored and scored[0][0] >= .50 and (len(scored) == 1 or scored[0][0] - scored[1][0] >= .13):
        return scored[0][2]
    if expected is not None:
        close = [row for row in scored if _point_distance(row[2].ground, expected) <= 21]
        if len(close) == 1 and close[0][1] >= .56:
            return close[0][2]
    partial = sorted(scored, key=lambda item: item[1], reverse=True)
    if partial and partial[0][1] >= .69 and (len(partial) == 1 or partial[0][1] - partial[1][1] >= .12):
        return partial[0][2]
    return None


def _occluded_tool_highlight(frame, point, *, large=False):
    """茂密作物挡住菱形时，确认同一尺寸的上拐角仍有两段黄色，单独不能用于定位。"""
    x, y = point
    ray = (_LARGE_EDGES if large else _SMALL_EDGES)[:, (0, 3)]
    roi = frame[y - 65:y + 20, x - 115:x + 116]
    blue, green, red = np.moveaxis(roi, 2, 0).astype(np.int16)
    yellow = ((green >= 197) & (red >= 227) & (green - blue >= 85)
              & (-12 <= red - green) & (red - green <= 56))
    border = cv2.dilate(yellow.astype(np.uint8), np.ones((3, 3), np.uint8))
    support = border[ray[:, :, :, 1] + 65, ray[:, :, :, 0] + 115].mean(axis=2)
    return bool(np.any((support.max(axis=1) >= .70) & (support.min(axis=1) >= .39)))


def _path(crops, start, *, serpentine=False):
    if start.big:
        return (start,)
    by_ground = {crop.ground: crop for crop in crops if not crop.big}
    by_ground[start.ground] = start
    graph = _neighbors(sorted(by_ground))
    distances = [min(abs(edge[0][0] - point[0]) for edge in edges)
                 for point, edges in graph.items() if edges]
    if distances:
        spacing = float(np.median(distances))
        # 密集区缩小时两格距离可以落入通用图的上限。收割只走一格，跳过未确认的缺口。
        graph = {
            point: [edge for edge in edges if .76 * spacing <= abs(edge[0][0] - point[0]) <= 1.27 * spacing]
            for point, edges in graph.items()
        }
    plan = continuous_route if serpentine else _best
    return tuple(by_ground[point] for point in plan(graph, start.ground))


def _confirmed_empty(frame, empty, point, *, big=False, seed_tool=False):
    x, y = map(round, point)
    # 种子栏打开时，左侧任务书已经收起。该区域仍可用真实土色核验。
    in_seed_view = 52 <= x <= 909 and 111 <= y <= 407 and not (x < 320 and y < 137)
    if not (in_seed_view if seed_tool else _visible(x, y)):
        return None
    known = _closest((x, y), empty, 13 if big else 10)
    if known is not None:
        x, y = known
    # 枯色麦穗、工坊底座和草地不应算成已收割的裸土。
    pixels = cv2.cvtColor(frame[y - 7:y + 8, x - 12:x + 13], cv2.COLOR_BGR2HSV)
    bare = cv2.inRange(pixels, (15, 126, 161), (23, 185, 219))
    if np.count_nonzero(bare) < .88 * bare.size:
        return None
    return (x, y)


def _feedback(session, before, earlier, result, path):
    matrix = _registration(session, before, session.last_frame)
    if matrix is None:
        return 0, None
    previously_empty = tuple(_map_point(matrix, point) for point in earlier.empty)
    confirmed = []
    for crop in path:
        marker = _map_point(matrix, crop.marker)
        if _closest(marker, result.ready, 11) is not None:
            continue
        ground = _map_point(matrix, crop.ground)
        position = _confirmed_empty(session.last_frame, result.empty, ground, big=crop.big)
        if position is None or _closest(position, previously_empty, 16) is not None:
            continue
        if _closest(position, confirmed, 12) is None:
            confirmed.append(position)
    return len(confirmed), matrix


def _direct(session, view, crop):
    before = session.last_frame.copy()
    session.tap(crop.marker)
    count = 0

    def changed(next_view):
        nonlocal count
        if next_view.screen == "full":
            return True
        if next_view.screen != "map":
            return False
        count, _ = _feedback(session, before, view, next_view, (crop,))
        return count == 1

    result = session.expect(changed, "点按小镰刀后未确认该块麦田变空。", timeout=5.0)
    return result, count if result.screen == "map" else 0


def _tool_crops(session, mode):
    frame = session.last_frame
    crops = [_crop(session.vision, frame, marker) for marker in mode.ready]
    crops = [crop for crop in crops if crop is not None and 40 < crop.ground[0] < 921
             and 94 < crop.ground[1] < 390]
    selected = mode.controls.get("sickle_selected_large")
    marker = mode.controls.get("sickle_selected_marker")
    if selected and marker:
        crops = [crop for crop in crops if _point_distance(crop.ground, selected) > 15]
        crops.append(_Crop(marker, selected, True))
    return crops


def _sweep_tool(session, mode, anchor=None, *, serpentine=False, scope=None):
    from farm_camera import dismiss_field_tool

    verified = 0
    for attempt in range(3):
        for check in range(3):
            tool_frame = session.last_frame.copy()
            crops = _tool_crops(session, mode)
            candidates = crops
            scope_matrix = None
            if scope is not None:
                map_frame, allowed = scope
                scope_matrix = _registration(session, map_frame, tool_frame)
                projected = [_map_point(scope_matrix, marker) for marker in allowed] if scope_matrix is not None else []
                crops = [crop for crop in crops if _closest(crop.marker, projected, 14) is not None]
                # 未能回配时只允许刚从登记田位打开的黄框；不扩大到邻田。
                candidates = crops if scope_matrix is not None or anchor is None else candidates
            start = _highlighted_crop(tool_frame, candidates)
            if (start is None or scope_matrix is not None) and anchor is not None:
                map_frame, anchored_crop = anchor
                matrix = scope_matrix if scope is not None and map_frame is scope[0] else _registration(session, map_frame, tool_frame)
                if matrix is not None:
                    expected = _map_point(matrix, anchored_crop.ground)
                    if scope is not None:
                        candidates = [crop for crop in candidates if _point_distance(crop.ground, expected) <= 19]
                    start = _highlighted_crop(tool_frame, candidates, expected)
            if start is not None or check == 2:
                break
            session.wait(.19)
            mode = session.inspect()
            if mode.screen in ("map", "full"):
                return mode, verified
            if mode.screen != "sickle":
                mode = session.expect(
                    lambda each: each.screen in ("map", "sickle", "full"),
                    "镰刀工具重新核对时未确认已知画面。",
                )
                if mode.screen != "sickle":
                    return mode, verified
        if start is None:
            path = session.save_snapshot("sickle_highlight_unconfirmed")
            session.log("黄色边框仍未确认，关闭工具并继续处理其它麦田。"
                        + (f"采样 {path}" if path else ""))
            return dismiss_field_tool(session, mode), verified
        origin = mode.controls.get("sickle_tool")
        if origin is None:
            raise RuntimeError("镰刀面板内没有确认到可拖动的镰刀。")
        path = _path(crops, start, serpentine=serpentine) if session.emulator.fast_touch else (start,)
        landed = session.drag_plots(origin, (crop.ground for crop in path), continuous=True)
        # 补扫支行可能经已收地回头，一个格的收割证据仍只核对一次。
        path = tuple(dict.fromkeys(path[:len(landed)]))
        if not path:
            raise RuntimeError("镰刀拖动没有到达第一块黄框麦田。")
        anchor = None
        session.wait(.18)

        def settled(each):
            return each.screen in ("map", "sickle", "full")

        result = session.expect(settled, "收割后未确认地图、镰刀工具或仓满提示。", timeout=4.0)
        if result.screen == "full":
            return result, verified
        count, transform = _feedback(session, tool_frame, mode, result, path)
        if not count:
            # 动画未结束时只复查画面。仍在工具里才重新找黄框再次落下。
            session.wait(.30)
            result = session.expect(settled, "等待收割反馈后未确认当前页面。", timeout=2.4)
            if result.screen == "full":
                return result, verified
            count, transform = _feedback(session, tool_frame, mode, result, path)
        verified += count
        session.plot_feedback(count, len(path))
        if count:
            session.log(f"从黄框{start.ground}扫过{len(path)}块，已核对新空地{count}块。")
        if verified:
            if result.screen == "sickle":
                result = dismiss_field_tool(session, result)
            return result, verified
        if result.screen == "map":
            marker = _closest(_map_point(transform, start.marker), result.ready, 11) if transform is not None else None
            original = _crop(session.vision, session.last_frame, marker) if marker else None
            if original is None or attempt >= 2 or not _visible(*original.ground):
                raise RuntimeError("大镰刀已关闭，但未确认收割反馈或原先选中的成熟麦田。")
            # 工具关闭且原地仍成熟时，只重新打开这一块。下一次仍然从新黄框起扫。
            session.tap(original.ground)
            anchor = session.last_frame.copy(), original
            mode = session.expect(lambda each: each.screen in ("sickle", "full"),
                                  "未能重新打开原选中麦田的镰刀面板。", timeout=3.4)
            if mode.screen == "full":
                return mode, verified
            continue
        mode = result
    if verified:
        return dismiss_field_tool(session, mode), verified
    raise RuntimeError("镰刀工具仍显示，重找黄框补扫后未确认新裸土。")


def harvest_batch(session, view, target=None, *, serpentine=False, neighbours=None, field_sites=(), target_sites=None,
                  fixed_route=None, species="wheat", known_actionable=None):
    if field_sites and view.screen == "map" and target is not None and session.emulator.fast_touch:
        return _harvest_world(session, view, target, neighbours, tuple(field_sites), target_sites,
                              species=species, fixed_route=fixed_route, known_actionable=known_actionable)
    if fixed_route is not None or species != "wheat":
        raise RuntimeError("固定收割或指定作物需要已配准农田、有效起点和连续触摸。")
    if view.screen == "sickle":
        if neighbours is not None:
            raise RuntimeError("分区收割需要从已经定位的屯田地图起手。")
        return _sweep_tool(session, view, serpentine=serpentine)
    if view.screen != "map" or not view.ready:
        raise RuntimeError("未在屯田地图识别到可收割的小麦。")
    if target is not None and target not in view.ready:
        raise RuntimeError("指定的小镰刀已离开当前成熟位置。")
    before = session.last_frame.copy()
    scope = (before, tuple(neighbours)) if neighbours is not None else None
    allowed = view.ready if scope is None else tuple(marker for marker in view.ready if marker in scope[1])
    if target is not None and target not in allowed:
        raise RuntimeError("指定的小镰刀未确认在当前耕地区域。")
    markers = ((target,) if target is not None else
               sorted(allowed, key=lambda point: _point_distance(_CENTER, (point[0], point[1] + 32)))[:12])
    candidates = [_crop(session.vision, before, mark) for mark in markers]
    candidates = [crop for crop in candidates if crop is not None and _visible(*crop.ground)]
    if not candidates:
        raise RuntimeError("小镰刀已识别，但没有核对到可操作的对应麦田。")
    chosen = min(candidates, key=lambda crop: _point_distance(_CENTER, crop.ground))
    session.tap(chosen.ground)
    direct_count = 0

    def opened(each):
        nonlocal direct_count
        if each.screen in ("sickle", "full"):
            return True
        if each.screen == "map" and _closest(chosen.marker, each.ready, 11) is None:
            direct_count, _ = _feedback(session, before, view, each, (chosen,))
            return direct_count > 0
        return False

    try:
        mode = session.expect(opened, "点麦田后没有确认大镰刀工具。", timeout=4.0)
    except RuntimeError:
        now = session.inspect()
        if now.screen == "full":
            return now, 0
        if now.screen == "sickle":
            return _sweep_tool(session, now, (before, chosen), serpentine=serpentine, scope=scope)
        matrix = _registration(session, before, session.last_frame) if now.screen == "map" else None
        marker = _closest(_map_point(matrix, chosen.marker), now.ready, 11) if matrix is not None else None
        exact = _crop(session.vision, session.last_frame, marker) if marker else None
        if exact is None:
            raise
        return _direct(session, now, exact)
    if mode.screen != "sickle":
        return mode, direct_count if mode.screen == "map" else 0
    return _sweep_tool(session, mode, (before, chosen), serpentine=serpentine, scope=scope)


def _harvest_particles(frame, point):
    x, y = point
    sample = frame[max(0, y - 60):y + 14, max(0, x - 37):x + 38]
    if not sample.size:
        return True
    hsv = cv2.cvtColor(sample, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (88, 61, 198), (116, 255, 255))
    return np.count_nonzero(blue) >= 82


def _cane_stem_profile(frame, point, scale):
    if not .72 <= scale <= 1.48:
        return None
    x, y = point
    side = round(35 * scale)
    top, bottom = y - round(29 * scale), y + round(4 * scale) + 1
    if not (0 <= x - side < x + side < frame.shape[1] and 0 <= top < bottom <= frame.shape[0]):
        return None
    strip = cv2.cvtColor(frame[top:bottom, x - side:x + side + 1], cv2.COLOR_BGR2HSV)
    rusty = cv2.inRange(strip, (3, 80, 66), (10, 255, 187))
    inside = round(17 * scale)
    sides = rusty[:, :side - inside], rusty[:, side + inside + 1:]
    fractions = tuple(cv2.countNonZero(each) / each.size for each in sides)
    return fractions, cv2.countNonZero(rusty) / rusty.size


def _removed_cane_stems(before, old_point, old_scale, current, point, scale):
    prior = _cane_stem_profile(before, old_point, old_scale)
    later = _cane_stem_profile(current, point, scale)
    if prior is None or later is None:
        return False
    # 同格至少露出两束成熟蔗杆，收后两侧及格心的棕红蔗杆同时消失。
    return min(prior[0]) >= .12 and max(later[0]) <= .025 and later[1] <= .018


def _harvest_receipts(session, view, frame, projection, initial, old_projection, touched, large_plots, species):
    from farm_crop_rotation import _ripe_species, _secondary_marker
    from farm_field_layout import spacing

    confirmed, still_ripe, body_change, clear_change = set(), set(), set(), set()
    scale = float(projection[0, 0])
    for site in touched:
        point = tuple(map(round, projection @ (*site, 1)))
        if not _visible(*point):
            continue
        large = site in large_plots
        marker = (point[0], point[1] - round(spacing() * (.83 if large else .59) * scale))
        if species == "wheat":
            remaining = _closest(marker, view.ready, max(9, min(16, round(11 * scale))))
        else:
            remaining = _secondary_marker(session, frame, point, large=large)
        if remaining is not None:
            still_ripe.add(site)
        elif _confirmed_empty(frame, view.empty, point, big=large) is not None:
            confirmed.add(site)
        else:
            if species == "wheat":
                continue
            old_point = tuple(map(round, old_projection @ (*site, 1)))
            kinds = ("cane", "pumpkin", "soy", "rice", "corn") if species == "mixed" else (species,)
            if (not large and getattr(session, "four_field_layout", False)
                    and _tool_marker_at(session, initial, old_point, species) is not None):
                # 玉米等高株邻田仍会遮住格心。同格下半部新露出的完整土面也可作回执。
                old_lower = old_point[0], old_point[1] + round(.18 * spacing() * old_projection[0, 0])
                lower = point[0], point[1] + round(.18 * spacing() * scale)
                if (_confirmed_empty(frame, (), lower) is not None
                        and _confirmed_empty(initial, (), old_lower, seed_tool=True) is None):
                    confirmed.add(site)
                    continue
            # 先有同格成熟外形与小镰刀，收后有定位但植株或地面被邻株盖住时，两帧复核成熟外形是否已消失。
            known = tuple(kind for kind in kinds if _ripe_species(initial, old_point, kind, large=large))
            removed = bool(known) and not any(_ripe_species(frame, point, kind, large=large) for kind in known)
            if (not removed and not known and "cane" in kinds and not large
                    and getattr(session, "four_field_layout", False) and _visible(*old_point)):
                # 土面被邻田青苗盖住时，初帧需有同格镰刀；仅补认成熟甘蔗的蔗杆消失。
                removed = (_removed_cane_stems(initial, old_point, spacing() * old_projection[0, 0] / 54,
                                                frame, point, spacing() * scale / 54)
                           and _tool_marker_at(session, initial, old_point, "mixed") is not None)
            if removed:
                body_change.add(site)
                if not _harvest_particles(frame, point):
                    clear_change.add(site)
    return confirmed, still_ripe, body_change, clear_change


def _tool_marker_at(session, frame, point, species, *, large=False, cane_scale=None):
    from farm_crop_rotation import _ripe_species, _secondary_marker

    marker = _secondary_marker(session, frame, point, large=large)
    max_offset = 70 if large else 43
    if marker is None or abs(marker[0] - point[0]) > 7 or not 18 <= point[1] - marker[1] <= max_offset:
        return None
    if species == "wheat":
        wheat = _crop(session.vision, frame, marker)
        if wheat is None or wheat.big != large or _point_distance(wheat.ground, point) > (18 if large else 12):
            return None
    elif species != "mixed" and not _ripe_species(frame, point, species, large=large):
        if species != "cane" or large or cane_scale is None:
            return None
        # 工具近景下相邻蔗叶遮住整株模板。小镰刀仍须落在登记格的正常高度，
        # 再以其垂直落点两旁的成熟蔗杆核对作物种类。
        stem_point = (marker[0], marker[1] + round(33 * cane_scale))
        if abs(stem_point[1] - point[1]) > 6:
            return None
        stem = _cane_stem_profile(frame, stem_point, cane_scale)
        if stem is None or min(stem[0]) < .12:
            return None
    return marker


def _four_field_harvest_grid(session, frame, sites, site, selected, previous_scale, species, *, large_plots=()):
    from farm_field_layout import spacing
    from farm_plot_motion import golden_ring_projection, safe_screen

    def ready_at(world, point, *, cane_scale=None):
        return _tool_marker_at(session, frame, point, species, large=world in large_plots,
                               cane_scale=cane_scale)

    if len(sites) == 13 and large_plots:
        def witness(world, point):
            return (ready_at(world, point) is not None or
                    _confirmed_empty(frame, (), point, big=world in large_plots, seed_tool=True) is not None)

        matrix = golden_ring_projection(sites, site, selected, previous_scale, spacing(), witness)
        if matrix is not None:
            cells = safe_screen(sites, matrix, centered_rows=True)
            return matrix, {site} | {world for world, point in cells.items() if ready_at(world, point) is not None}

    nominal = 54 / spacing()
    hypotheses = [nominal]
    if len(sites) == 13 and large_plots:
        hypotheses.append(41.5 / spacing())
    if all(abs(previous_scale / value - 1) > .025 for value in hypotheses):
        hypotheses.append(previous_scale)
    candidates = []
    for scale in hypotheses:
        projection = np.array(((scale, 0., selected[0] - site[0] * scale),
                               (0., scale, selected[1] - site[1] * scale)))
        cells = safe_screen(sites, projection, centered_rows=True)
        cane_scale = scale / nominal if species == "cane" and len(sites) == 40 else None
        ready = {}
        for world, point in cells.items():
            if (marker := ready_at(world, point, cane_scale=cane_scale)) is not None:
                ready[world] = marker
        support = set(ready) | {world for world, point in cells.items()
                                if _confirmed_empty(frame, (), point, big=world in large_plots,
                                                    seed_tool=True) is not None}
        if site not in ready or len(support) < 6:
            continue
        axes = np.asarray(list(support)) - site
        if np.min(np.ptp(axes @ np.array(((1., -1.), (2., 2.))), axis=0)) < 44:
            continue
        error = np.median([abs(marker[0] - cells[world][0]) for world, marker in ready.items()])
        candidates.append((len(support), -error, projection, set(ready)))
    if not candidates:
        return None, set()
    candidates.sort(key=lambda candidate: candidate[:2], reverse=True)
    count, error, matrix, ready = candidates[0]
    if len(candidates) > 1:
        other_count, other_error, other, _ = candidates[1]
        if other_count == count and abs(error - other_error) < 1 and abs(matrix[0, 0] - other[0, 0]) > .055:
            return None, set()
    return matrix, ready


def _cane_selection_fragment(frame, center):
    x, y = center
    section = frame[y - 32:y + 15, x - 47:x + 48]
    blue, green, red = np.moveaxis(section, 2, 0).astype(np.int16)
    yellow = ((green >= 197) & (red >= 227) & (green - blue >= 85)
              & (-12 <= red - green) & (red - green <= 56))
    cap = yellow[3:19, 35:60]
    _, _, parts, _ = cv2.connectedComponentsWithStats(cap.astype(np.uint8), 8)
    if not any(width >= 12 and 35 <= area <= 175 for _, _, width, _, area in parts[1:]):
        return False
    if min(yellow[18:38, :21].sum(), yellow[18:38, 75:].sum()) < 5:
        return False
    # 黄框被叶片切断。保留甘蔗杆和高叶两项独立的颜色证据。
    hsv = cv2.cvtColor(frame[y - 79:y + 14, x - 31:x + 32], cv2.COLOR_BGR2HSV)
    stems = cv2.inRange(hsv[40:, 13:50], (0, 85, 55), (22, 255, 220))
    leaves = cv2.inRange(hsv[:40], (29, 90, 75), (93, 255, 255))
    return cv2.countNonZero(stems) >= .15 * stems.size and cv2.countNonZero(leaves) >= .32 * leaves.size


def _registered_cane_tool(session, before, tool, before_pose, sites, origin):
    """仅在规则田核实遮挡黄框和两帧共同可见的同一世界格。"""
    from farm_field_layout import spacing

    if origin is None or len(sites) != 40 or not _cane_selection_fragment(tool, _CENTER):
        return None, None, set()
    if _tool_marker_at(session, tool, _CENTER, "mixed") is None:
        return None, None, set()

    scale = 54 / spacing()
    relative_scale = scale * before_pose[0, 0]
    if not .56 <= relative_scale <= 1.94:
        return None, None, set()
    reference = cv2.resize(cv2.cvtColor(before, cv2.COLOR_BGR2GRAY), None,
                           fx=relative_scale, fy=relative_scale)
    current = cv2.cvtColor(tool, cv2.COLOR_BGR2GRAY)
    patches = []
    for y in range(74, 416, 36):
        for x in range(28, 925, 44):
            if (x < 343 and y < 205) or (y > 300 and 350 < x < 615):
                continue
            patch = current[y - 12:y + 12, x - 15:x + 15]
            if patch.std() >= 11:
                patches.append((x, y, patch))

    scores = []
    for site in sites:
        dx, dy = map(round, _CENTER + scale * (before_pose[:, 2] - site))
        strong = []
        compared = 0
        for x, y, patch in patches:
            sx, sy = x - dx, y - dy
            if not (19 <= sx <= reference.shape[1] - 19 and 16 <= sy <= reference.shape[0] - 16):
                continue
            compared += 1
            area = reference[sy - 16:sy + 16, sx - 19:sx + 19]
            if cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED).max() >= .87:
                strong.append((x, y))
        scores.append((len(strong), compared, site, strong))
    best, second = sorted(scores, key=lambda witness: witness[0], reverse=True)[:2]
    count, compared, site, strong = best
    # 同一作物重复成行，必须让唯一候选显著领先且在两个方向均有画面支持。
    if (count < max(12, .72 * compared, second[0] + 6, 1.22 * second[0])
            or len({x for x, y in strong}) < 4 or len({y for x, y in strong}) < 3):
        return None, None, set()
    matrix, ready = _four_field_harvest_grid(
        session, tool, sites, site, _CENTER, 1 / before_pose[0, 0], "mixed")
    if matrix is None or abs(matrix[0, 0] - scale) > .025 or site not in ready:
        return None, None, set()
    return site, matrix, ready


def _sw_cane_tool(session, frame, sites, selected, chosen):
    """固定篱笆与本次黄框冲突时，独立重建选中格和可操作范围。"""
    from farm_field_layout import four_field_regions
    from farm_sw_anchor import fence_projection

    if set(sites) != set(four_field_regions()[2].plots):
        return False, None, None, set()
    fence = fence_projection(frame)
    if fence is None or _point_distance(tuple(fence @ (*chosen, 1.)), selected) <= 12:
        return False, None, None, set()
    site = min(sites, key=lambda world: _point_distance(tuple(fence @ (*world, 1.)), selected))
    if (_point_distance(tuple(fence @ (*site, 1.)), selected) > 8
            or _tool_marker_at(session, frame, selected, "mixed") is None):
        return True, None, None, set()
    matrix, ready = _four_field_harvest_grid(session, frame, sites, site, selected, fence[0, 0], "cane")
    if matrix is None or site not in ready or abs(matrix[0, 0] / fence[0, 0] - 1) > .055:
        return True, None, None, set()
    return True, site, matrix, ready


def _harvest_world(session, view, target, neighbours, sites, target_sites, *, species="wheat", fixed_route=None, known_actionable=None):
    """从已定位的世界格为普通作物执行一次工具手势。轮作的输入点为地面。"""
    from farm_camera import dismiss_field_tool
    from farm_field_layout import regions, spacing
    from farm_fixed_wheat_actions import checked_route, edge_callback, projected_cells, visible_prefix
    from farm_plot_motion import (
        _stationary_view, field_route, lattice_projection, mixed_field_route, observe_operation, pick_site, receipt_projection,
        reproject, safe_screen,
        sites_from_screen, stable_receipts, take_route,
    )

    atlas = getattr(session, "_harvest_atlas", None)
    initial = session.last_frame
    pose = atlas.locate(initial) if atlas is not None else None
    if pose is None:
        raise RuntimeError("当前镜头无法登记拟收的世界田格。")

    large_plots = set(getattr(session, 'field_large_plots', ())) or {
        world for region in regions() for world in region.large_plots
    }
    if species == "wheat":
        chosen = _crop(session.vision, initial, target) if target in view.ready else None
    else:
        from farm_crop_rotation import _ripe_species, _secondary_marker
        start_site = pick_site(atlas, pose, sites, target)
        large = start_site in large_plots
        sign = _secondary_marker(session, initial, target, large=large) if start_site else None
        chosen = (_Crop(sign, target, large) if sign is not None
                  and (species == "mixed" or _ripe_species(initial, target, species, large=large)) else None)
    if chosen is None:
        raise RuntimeError("拟收田格的成熟作物与镰刀不吻合。")
    planned = set(target_sites if target_sites is not None else fixed_route if fixed_route is not None else
                  sites_from_screen(atlas, pose, sites,
                                    ((mark[0], mark[1] + 31) for mark in neighbours or (target,))))
    chosen_site = pick_site(atlas, pose, sites, chosen.ground)
    if chosen_site is None or (target_sites is not None and chosen_site not in planned):
        raise RuntimeError("拟收田格不在本次农田作业范围。")
    planned.add(chosen_site)
    fixed = checked_route(fixed_route, planned, sites)
    if fixed is not None:
        planned = set(fixed)
        chosen_site = tuple(map(int, chosen_site))
    if fixed is not None and species != "wheat":
        raise ValueError("固定路径实验只允许收割小麦。")
    mature_other = set(getattr(session, "field_ready_secondary", ())) if species != "mixed" else set()
    transit = (set(sites) - mature_other) | planned
    four_fields = getattr(session, "four_field_layout", False)
    regular = four_fields and len(sites) == 40
    mixed = four_fields and len(sites) == 13 and sites[0] in large_plots
    old_projection = cv2.invertAffineTransform(pose)
    tool_zoom = (.50, 2.60) if fixed else (.56, 1.94)
    lattice_zoom = (.65, max(1.58, 2.5 / old_projection[0, 0])) if fixed else (.65, 1.58)

    with observe_operation(session, "harvest", species, before=initial) as attempt:
        attempt.planned = tuple(sorted(planned))
        if fixed:
            attempt.fixed_order = fixed
            with attempt.measure("before_confirmation"):
                cells = projected_cells(planned, old_projection)
                # 小镰刀及麦穗同帧核对后，只归给离落点最近的一格。
                known = {chosen_site}
                for marker in view.ready:
                    ready = _crop(session.vision, initial, marker)
                    if ready is None:
                        continue
                    site = min(cells, key=lambda key: _point_distance(ready.ground, cells[key]))
                    if _point_distance(ready.ground, cells[site]) <= 16:
                        known.add(site)
                if known_actionable is not None:
                    known &= set(known_actionable) | {chosen_site}
                attempt.baseline_eligible = tuple(sorted(known))
        with attempt.measure("tool_loading"):
            session.tap(chosen.ground)
            mode = session.expect(lambda each: each.screen in ("sickle", "full"),
                                  "点已定位的成熟作物后没有确认镰刀工具。", timeout=3.2, delay=.12)
        if mode.screen == "full":
            attempt.reason = "仓库容量已满"
            return mode, 0
        tool = session.last_frame
        save = getattr(session, "plot_evidence", None)
        if save is not None:
            save("02_tool", tool)
        origin = mode.controls.get("sickle_tool")
        nominal = (480, 269)
        mapped, map_source = reproject(session, atlas, initial, tool, old_projection, scale_bounds=tool_zoom)
        center = nominal
        candidates = [_Crop(chosen.marker, nominal, chosen.big)]
        if mapped is not None:
            predicted = tuple(map(round, mapped @ (*chosen_site, 1)))
            if _visible(*predicted) and _point_distance(nominal, predicted) <= 165:
                center = predicted
                if _point_distance(nominal, predicted) >= 4:
                    candidates.append(_Crop(chosen.marker, predicted, chosen.big))
        tool_crops = _tool_crops(session, mode)
        candidates.extend(item for item in tool_crops if _point_distance(item.ground, center) <= 23
                          and all(_point_distance(item.ground, known.ground) >= 5 for known in candidates))
        highlighted = _highlighted_crop(tool, candidates, center)
        projection = None
        source = ""
        if highlighted is None and species == "mixed":
            from farm_crop_rotation import _secondary_marker, _selected_secondary
            seen = _secondary_marker(session, tool, center, large=chosen.big, selected=True)
            if seen is not None and _selected_secondary(tool, center, large=chosen.big):
                highlighted = _Crop(chosen.marker, center, chosen.big)
            if highlighted is None and seen is not None and mapped is not None:
                # 左右边界会让选中格偏离中央。只在位置、镰刀及局部黄框共同吻合时下手。
                warm_before = pose @ (*chosen.marker, 1)
                projected_sickle = mapped @ (*warm_before, 1)
                if (116 <= center[0] < 844 and 80 <= center[1] < 421
                        and _point_distance(seen, projected_sickle) <= 10
                        and _occluded_tool_highlight(tool, center, large=chosen.big)):
                    highlighted = _Crop(seen, center, chosen.big)
        elif highlighted is None and species != "wheat":
            from farm_crop_rotation import _harvest_tool_target
            resolved, _, _ = _harvest_tool_target(session, initial, tool, chosen_site, chosen.ground, species)
            if resolved is not None:
                highlighted = _Crop(chosen.marker, resolved, chosen.big)
        if highlighted is None and regular and not chosen.big and species in ("mixed", "cane"):
            with attempt.measure("camera_calibration"):
                aligned_site, projection, ready = _registered_cane_tool(session, initial, tool, pose, sites, origin)
            if aligned_site is not None:
                chosen_site = aligned_site
                highlighted = _Crop(chosen.marker, nominal, False)
                source = "甘蔗遮挡黄框、小镰刀、两帧地物与田格斜轴"
                added = ready if species == "mixed" else {chosen_site}
                planned.update(added)
                transit.update(added)
                attempt.planned = tuple(sorted(planned))
        if highlighted is not None and mapped is not None and projection is None:
            if _point_distance(tuple(mapped @ (*chosen_site, 1)), highlighted.ground) <= 17:
                projection = mapped.copy()
                projection[:, 2] += highlighted.ground - projection @ (*chosen_site, 1)
                source = map_source
        if highlighted is None or origin is None:
            attempt.reason = "镰刀或黄框未验证，未开始手势"
            session.save_snapshot("v2_harvest_start_unconfirmed")
            return dismiss_field_tool(session, mode), 0

        expected = highlighted.ground
        receipt_before, receipt_baseline = initial, old_projection
        if regular and species in ("cane", "mixed") and source != "固定地标":
            with attempt.measure("camera_calibration"):
                conflict, checked, fence_matrix, fence_ready = _sw_cane_tool(
                    session, tool, sites, expected, chosen_site)
            if conflict:
                if checked is None:
                    attempt.reason = "西南田篱笆与选中田位矛盾，未开始手势"
                    session.save_snapshot("v23_southwest_tool_pose_conflict")
                    return dismiss_field_tool(session, mode), 0
                chosen_site, projection = checked, fence_matrix
                source = "西南田篱笆与选中格交叉核对"
                receipt_before, receipt_baseline = tool, projection
                projected = safe_screen(sites, projection, centered_rows=True)
                mature_tool = {site for site, point in projected.items()
                               if _tool_marker_at(session, tool, point, "mixed") is not None}
                planned = fence_ready if species == "cane" else mature_tool
                transit = (set(sites) - mature_tool) | planned
                attempt.planned = tuple(sorted(planned))
        if projection is None:
            projection, source = reproject(session, atlas, initial, tool, old_projection,
                                           anchor=(chosen_site, expected), scale_bounds=tool_zoom)
        if (projection is None and regular and not chosen.big) or mixed:
            with attempt.measure("camera_calibration"):
                matched, extra_ready = _four_field_harvest_grid(
                    session, tool, sites, chosen_site, expected, old_projection[0, 0], species, large_plots=large_plots)
            if matched is not None:
                projection = matched
                source = "中央黄框与多行成熟镰刀复核"
                planned.update(extra_ready)
                transit.update(extra_ready)
                attempt.planned = tuple(sorted(planned))
        if projection is None and not chosen.big:
            observed = (*mode.empty, *mode.growing, *(crop.ground for crop in tool_crops if not crop.big))
            with attempt.measure("camera_calibration"):
                projection = lattice_projection((chosen_site, expected), set(sites) - large_plots,
                                                observed, old_projection[0, 0], scale_bounds=lattice_zoom)
            if projection is not None:
                source = "黄框与镰刀、裸土或幼苗的田格斜轴"
        if regular and fixed is None and projection is not None:
            # 开工具后经常已自动居中。当前工具实拍看见的同种成熟格并入同一手势。
            projected = safe_screen(sites, projection, centered_rows=True)
            cane_scale = projection[0, 0] * spacing() / 54 if species == "cane" else None
            added = {site for site, point in projected.items() if site not in planned
                     and _tool_marker_at(session, tool, point, species, cane_scale=cane_scale) is not None}
            planned.update(added)
            transit.update(added)
            attempt.planned = tuple(sorted(planned))
        attempt.pose = source or "仅核实中央黄框"
        if fixed and projection is None:
            attempt.reason = "起始黄框已确认，但固定路径缺工具镜头配准"
            return dismiss_field_tool(session, mode), 0
        route = (chosen_site,)
        display = {chosen_site: expected}
        if fixed:
            display = safe_screen(planned, projection)
            display[chosen_site] = expected
            attempt.tool_world_to_screen = projection.tolist()
            expand = getattr(session, "fixed_visible_sweep", False)
            with attempt.measure("fixed_geometry"):
                route, held_order = visible_prefix(fixed, chosen_site, display, expand=expand)
            if expand:
                attempt.fixed_variant = "visible_sweep"
        elif projection is not None and (not chosen.big or mixed):
            display = safe_screen(transit, projection, centered_rows=regular or mixed)
            display[chosen_site] = expected
            for site in large_plots - planned:
                display.pop(site, None)
            route = (mixed_field_route(display, chosen_site, sites) if mixed else
                     field_route(display, chosen_site, planned, spacing=spacing(), horizontal=regular) or (chosen_site,))
        edge = None
        if fixed:
            edge = edge_callback(session, attempt, tool, projection, planned, held_order, route, tool_screen="sickle")
        elif getattr(session, "plot_edge_probe", False):
            if projection is None or chosen.big:
                attempt.edge["result"] = "工具缺完整坐标或起点为黄金田，未启动推边"
            else:
                from farm_edge_probe import continue_harvest, edge_destination
                from farm_crop_rotation import _ripe_species, _secondary_marker

                def ripe_at(frame, site, point):
                    large = site in large_plots
                    marker = _secondary_marker(session, frame, point, large=large)
                    if species == "mixed":
                        return marker is not None
                    if species == "wheat":
                        return marker is not None and _crop(session.vision, frame, marker) is not None
                    return marker is not None and _ripe_species(frame, point, species, large=large)

                follow = edge_destination(projection, planned - set(route), display[route[-1]])
                if follow is not None:
                    _, boundary, _ = follow
                    approach = min((site for site in display if site not in large_plots),
                                   key=lambda site: _point_distance(display[site], boundary))
                    leg = field_route(display, route[-1], {approach}, spacing=spacing())
                    if approach in leg:
                        route = (*route, *leg[1:])

                def edge(last, reached):
                    return continue_harvest(session, attempt, tool, projection, transit - large_plots,
                                            spacing(), last, reached, ripe_at)

        if species != "mixed" and set(route) - planned:
            from farm_crop_rotation import _secondary_marker

            # 尺寸很小的过路格也可能有未纳入本次计划的同种或其它成熟植株。
            # 在同一操作前截图发现这种镰刀时，保留实际回执数量但不把整笔奖励摊给计划作物。
            for site in set(route) - planned:
                point = tuple(map(round, old_projection @ (*site, 1)))
                if _visible(*point) and _secondary_marker(session, initial, point, large=site in large_plots):
                    attempt.telemetry_reason = "unplanned_mature_transit"
                    break

        batch = None
        if fixed is None:
            from farm_pass import try_batch

            batch = try_batch(session, mode, attempt, origin, planned)
        if batch is None:
            if fixed is None and getattr(session, "pass_entitlement_seen", False):
                attempt.reason = "金色一键收获按钮待复查，本笔保留成熟作物"
                return dismiss_field_tool(session, mode), 0
            touched = take_route(session, attempt, origin, route, display, edge=edge)
        else:
            batch_view, touched = batch
        if not touched:
            attempt.reason = "触点未到起始黄框"
            return dismiss_field_tool(session, mode), 0

        with attempt.measure("post_confirmation"):
            result = batch_view if batch is not None else session.expect(
                lambda each: each.screen in ("map", "sickle", "full"),
                "收割手势结束后未确认游戏页面。", timeout=2.9, delay=.13)
            if result.screen == "sickle":
                result = dismiss_field_tool(session, result)
            if result.screen == "full":
                attempt.reason = "收割手势遇到仓满，剩余地块待复查"
                from farm_services import station_priority_map

                # 先在原镜头核对弹窗出现之前已经入仓的部分，再去腾仓。
                result = station_priority_map(session, result)
                if result.screen != "map":
                    return result, 0
            references = ((tool, projection),)
            if receipt_before is not tool:
                references += ((receipt_before, receipt_baseline),)
            edge_witness = getattr(attempt, "edge_receipt", None)
            if edge_witness is not None:
                references = (edge_witness, *references)

            latest = []

            def read(current, unresolved):
                frame = session.last_frame
                after_projection = receipt_projection(session, atlas, frame, (*latest, *references),
                                                      sites=sites if regular or mixed else ())
                if after_projection is None:
                    if unresolved != {chosen_site} or not _stationary_view(tool, frame):
                        return None
                    after_projection = old_projection.copy()
                    after_projection[:, 2] += expected - after_projection @ (*chosen_site, 1)
                else:
                    latest[:] = [(session.last_frame, after_projection)]
                bare, still_ripe, changed, clear = _harvest_receipts(
                    session, current, frame, after_projection, receipt_before, receipt_baseline,
                    unresolved, large_plots, species)
                return bare | clear, still_ripe, changed

            receipt_targets = touched & set(attempt.baseline_eligible) if fixed else touched
            result, confirmed, failed, effects = stable_receipts(session, result, receipt_targets, read)
            if (latest and latest[0][0] is session.last_frame and (confirmed or failed)
                    and hasattr(atlas, "remember_tool_receipt")):
                atlas.remember_tool_receipt(*latest[0], harvested=confirmed if regular else ())
            if result.screen == "full":
                attempt.reason = "收割手势遇到仓满，保留未核实余量"
            elif not attempt.reason and not (confirmed or failed or effects):
                attempt.reason = "收后未能复核同一世界田格"
                session.save_snapshot("v21_harvest_post_unregistered")
        attempt.confirmed = tuple(sorted(confirmed))
        attempt.known_failed = tuple(sorted(failed))
        attempt.effect_seen = tuple(sorted(effects))
        if not attempt.popup_interruption and "仓满" not in attempt.reason:
            session.plot_feedback(len(confirmed), len(touched))
        return result, len(confirmed)
