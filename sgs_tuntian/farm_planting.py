"""对着已识别的小麦种子栏进行一笔播种，确认麦苗和目标土色发生变化。"""
from dataclasses import replace
from math import hypot
from statistics import median
import cv2
import numpy as np
from farm_camera import viewport_transform


def open_seed(session, view, start=None, *, scale_bounds=(.85, 1.25)):
    from farm_logic import _central
    from farm_telemetry import checkpoint

    before_open = None
    selected = None
    if view.screen == "map":
        # 保留刚核对的原帧，供四田连续定位按帧身份复用。
        before_open = session.last_frame
        session._seed_telemetry_scope = (before_open, checkpoint(session))
        start = start or _central(view.empty)
        session.tap(start)
    if view.screen != "seed" or not {"wheat_seed", "selected_empty"} <= view.controls.keys():
        def selected_field(current):
            nonlocal selected
            if current.screen == "full":
                return True
            if current.screen != "seed" or "wheat_seed" not in current.controls:
                return False
            selected = current.controls.get("selected_empty")
            if selected is None and before_open is not None:
                matrix = viewport_transform(before_open, session.last_frame, scale_bounds=scale_bounds)
                if matrix is not None:
                    projected = matrix @ (*start, 1)
                    if hypot(projected[0]-480, projected[1]-269) <= 15:
                        selected = (480, 269)
            return selected is not None
        view = session.expect(selected_field, "没有同时确认小麦种子栏和选中地块。")
    if view.screen != "full":
        selected = selected or view.controls["selected_empty"]
        if "selected_empty" not in view.controls:
            view = replace(view, controls={**view.controls, "selected_empty": selected})
    return view, selected, before_open


def _screen_pitch(points):
    from farm_plot_path import _neighbors

    graph = _neighbors(dict.fromkeys(points))
    lengths = [min(abs(x - edge[0][0]) for edge in links)
               for (x, _), links in graph.items() if links]
    return median(lengths) if len(lengths) >= 5 else None


def seed_projection(before, after, start, selected, neighbours, visible):
    """种子工具会把点中的地居中。当地景出画时，按两条对角行和实时裸地复核缩放。"""
    if before is None or start is None or not neighbours:
        return None
    matrix = viewport_transform(before, after)
    if matrix is not None and hypot(*(matrix @ (*start, 1) - np.array(selected))) <= 15:
        return matrix
    old_pitch, tool_pitch = _screen_pitch(neighbours), _screen_pitch(visible)
    if old_pitch is None or tool_pitch is None:
        return None
    scale = tool_pitch / old_pitch
    if not .75 <= scale <= 1.35:
        return None
    matrix = np.float32(((scale, 0, selected[0] - start[0] * scale),
                         (0, scale, selected[1] - start[1] * scale)))
    confirmed_axes = set()
    matched = 0
    for point in neighbours:
        x, y = matrix @ (*point, 1)
        if hypot(x - selected[0], y - selected[1]) < 15:
            continue
        if any(hypot(x - a, y - b) <= 12 for a, b in visible):
            matched += 1
            dx, dy = x - selected[0], y - selected[1]
            if abs(dx) > 22 and abs(abs(dy) - abs(dx) / 2) < 9:
                confirmed_axes.add(dx * dy > 0)
    return matrix if matched >= 5 and len(confirmed_axes) == 2 else None


def _atlas_seed_projection(atlas, before, after, start, selected):
    if atlas is None or start is None:
        return None
    old_pose = atlas.locate(before)
    seed_pose = atlas.locate(after)
    if old_pose is None or seed_pose is None:
        return None
    matrix = cv2.invertAffineTransform(seed_pose) @ np.vstack((old_pose, (0., 0., 1.)))
    if not .75 <= matrix[0, 0] <= 1.35:
        return None
    return matrix if hypot(*(matrix @ (*start, 1) - selected)) <= 15 else None


def _move_held(session, previous, point):
    """移动已经按下的种子，不再点击，也不在滚屏阶段抬手。"""
    count = max(1, round(hypot(point[0] - previous[0], point[1] - previous[1]) / 15))
    for step in range(1, count + 1):
        session.wait(.013)
        fraction = step / count
        actual = tuple(round(a + (b - a) * fraction) for a, b in zip(previous, point))
        session.emulator.touch_move(*actual)
    session.wait(.037)


def _scroll_sowing(session, anchor, atlas, sites, last, landed):
    """沿当前田片的边缘滚屏，按已定位的新空格续走。输出用世界点核对。"""
    from farm_field_layout import regions
    from farm_plot_path import route_from

    known = set(sites)
    others = tuple(point for region in (getattr(session, 'field_regions', None) or regions())
                   for point in region.plots if point not in known)
    after = session.emulator.frame()
    if atlas.locate(after) is None or atlas.locate(anchor) is None:
        return set(), None
    projected_start = atlas.to_screen(sites)
    visited = {site for site, point in zip(sites, projected_start)
               if any(hypot(point[0] - x, point[1] - y) <= 17 for x, y in landed)}
    if len(visited) < 7 or atlas.locate(after) is None:
        return set(), None
    previous_x = atlas.to_world(((480, 269),))[0][0]
    outside = [(x, y) for site, (x, y) in zip(sites, atlas.to_screen(sites))
               if site not in visited and 128 < y < 369 and (x < 35 or x > 925)]
    if len(outside) < 3:
        return set(), None
    right = sum(x > 925 for x, _ in outside) >= len(outside) / 2
    edge_x = 940 if right else 20
    possible = [y for x, y in outside if (x > 925) == right]
    edge = edge_x, round(min(possible, key=lambda y: abs(y - last[1])))
    if abs(edge_x - last[0]) > 360:
        return set(), None

    # 一路扫到边缘可能碰到另一块田。只有路线和滚屏口都在本片方向时才继续。
    counterpart = atlas.to_screen(others)
    left, right_bound = sorted((last[0], edge[0]))
    for x, y in counterpart:
        if left - 23 < x < right_bound + 23:
            ratio = (x - last[0]) / (edge[0] - last[0]) if edge[0] != last[0] else 0.0
            line_y = last[1] + (edge[1] - last[1]) * ratio
            if abs(y - line_y) < 25:
                return set(), None

    # 先留下已播地的画面，再让游戏自动把新的边缘田带进来。
    grown = session.vision.inspect(after).growing
    witnessed = {site for site, (x, y) in zip(sites, atlas.to_screen(sites))
                 if site in visited and any(hypot(x - a, y - b) < 21 for a, b in grown)}
    _move_held(session, last, edge)
    result = None
    new_view = None
    for step in range(3):
        session.wait(.31)
        new_edge = (edge[0] - 3 if right else edge[0] + 3, edge[1] + (2 if step % 2 else -2))
        _move_held(session, edge, new_edge)
        edge = new_edge
        result = session.emulator.frame()
        if atlas.locate(result) is not None:
            moved = atlas.to_world(((480, 269),))[0][0] - previous_x
            if (moved if right else -moved) > 15:
                new_view = session.vision.inspect(result)
                break
    if new_view is None or new_view.screen not in ("map", "seed"):
        return witnessed, None
    visible = {}
    for site, (x, y) in zip(sites, atlas.to_screen(sites)):
        if site in visited or not (77 <= x <= 880 and 110 <= y <= 389):
            continue
        point = next((item for item in new_view.empty if hypot(item[0] - x, item[1] - y) <= 13), None)
        if point is not None:
            visible[point] = site
    if len(visible) < 2:
        return witnessed, None
    start = min(visible, key=lambda point: hypot(point[0] - edge[0], point[1] - edge[1]))
    if hypot(start[0] - edge[0], start[1] - edge[1]) > 165:
        return witnessed, None
    previous = edge
    completed = set()
    for point in route_from(tuple(visible), start, continuous=True):
        _move_held(session, previous, point)
        previous = point
        completed.add(visible[point])
    session.log(f"播种触点保持按住，随镜头移动续扫{len(completed)}格。")
    return witnessed, completed


def sow(session, view, start=None, neighbours=(), *, prepared=None, serpentine=False,
        restrict=False, continuous=False, field_sites=(), target_sites=None, fixed_route=None, known_actionable=None,
        allow_tool_empty=False):
    if fixed_route is not None and not (field_sites and start is not None and session.emulator.fast_touch):
        raise RuntimeError("固定播种路径需要确认起始格和连续触摸。")
    if field_sites and start is not None and session.emulator.fast_touch:
        return _sow_world(session, view, start, neighbours, prepared, tuple(field_sites), target_sites,
                          fixed_route=fixed_route, known_actionable=known_actionable, allow_tool_empty=allow_tool_empty)
    from farm_logic import _near
    from farm_plot_path import route_from

    view, selected, before_open = prepared if prepared is not None else open_seed(session, view, start)
    if view.screen == "full":
        return view, 0
    before = session.last_frame.copy()
    area = [selected] if restrict else list(view.empty)
    if before_open is not None and neighbours:
        # 将地图上已确认的裸地映射到打开工具后的新镜头，屋檐旁的格子也随同播种。
        matrix = seed_projection(before_open, before, start, selected, neighbours, view.empty)
        if restrict and matrix is None:
            matrix = _atlas_seed_projection(getattr(session, "_harvest_atlas", None),
                                            before_open, before, start, selected)
        if matrix is not None:
            for x, y in cv2.transform(np.float32([neighbours]), matrix)[0]:
                p = (round(float(x)), round(float(y)))
                if restrict:
                    p = next((candidate for candidate in view.empty
                              if hypot(candidate[0] - p[0], candidate[1] - p[1]) <= 12), None)
                if p is not None and not _near(p, area, 15):
                    area.append(p)
    area = [p for p in area if 76 < p[0] < 878 and 107 < p[1] < 388]
    route = route_from(area, selected, serpentine=serpentine, continuous=continuous) if session.emulator.fast_touch else [selected]
    origin = view.controls["wheat_seed"]
    previous_witness, rolled = set(), None
    def while_held(last, landed):
        nonlocal previous_witness, rolled
        atlas = getattr(session, "_harvest_atlas", None)
        if atlas is not None:
            previous_witness, rolled = _scroll_sowing(session, before, atlas, tuple(field_sites), last, landed)
    keep = (while_held if getattr(session, "experimental_edge_scroll", False) and continuous
            and field_sites and len(route) >= 9 else None)
    path = tuple(dict.fromkeys(session.drag_plots(origin, route, continuous=continuous, while_held=keep)))
    if not path:
        raise RuntimeError("种子拖动没有到达第一块亮边地。")
    try:
        new=session.expect(lambda v:v.screen=="full" or (v.screen=="map" and bool(v.growing)),
                           "播种后未发现麦苗。")
    except RuntimeError:
        session.plot_feedback(0, len(path))
        raise
    if new.screen=="full":
        return new,0
    matrix=viewport_transform(before,session.last_frame)
    def hits(dx,dy):
        return sum(_near((x+dx,y+dy),new.growing,16) for x,y in path)
    if matrix is not None:
        projected=cv2.transform(np.float32([path]),matrix)[0]
        before_growth = cv2.transform(np.float32([view.growing]), matrix)[0] if view.growing else ()
        planted = [p for p in new.growing if not _near(p, before_growth, 13)]
        count=sum(_near(p,planted,19) for p in projected)
    else:
        # 拖到画面边缘会轻微滚屏。用整批苗与原来空地的共同平移复核。
        shifts=[(gx-x,gy-y) for x,y in path for gx,gy in new.growing
                if hypot(gx-x,gy-y)<115]
        count=max((hits(dx,dy) for dx,dy in shifts),default=0)
        if len(path)==1 and not _near(selected,new.growing,32):
            count=0
    if rolled:
        atlas = session._harvest_atlas
        if atlas.locate(session.last_frame) is not None:
            confirmed = {site for site, point in zip(rolled, atlas.to_screen(tuple(rolled)))
                         if _near(point, new.growing, 19)}
            count = max(count, len(previous_witness)) + len(confirmed)
    session.plot_feedback(count, len(path) + len(rolled or ()))
    if not count:
        raise RuntimeError("播种后看到了麦苗，但未定位到刚才播的那批地。")
    session.log(f"拖播经过 {len(path) + len(rolled or ())} 块，确认 {count} 块出现麦苗。")
    return new,count


def verified_short_seed_route(frame, anchor, planned, observed, nominal_projection):
    """最小批次的同尺回退，只沿开工具后独立识别的计划内裸土走。"""
    from farm_field_layout import spacing
    from farm_harvest import _confirmed_empty
    from farm_plot_motion import field_route, safe_screen

    site, selected = anchor
    if not 2 <= len(planned) <= 12:
        return None, {}, ()
    projection = nominal_projection.copy()
    projection[:, 2] += selected - projection @ (*site, 1)
    mapped = safe_screen(planned - {site}, projection)
    if not mapped:
        return None, {}, ()
    bare_centers = {point for point in observed if hypot(*np.subtract(point, selected)) >= 18}
    display = {site: selected}
    used = set()
    for neighbor, point in mapped.items():
        candidates = [hit for hit in bare_centers if hypot(*np.subtract(hit, point)) <= 7]
        if (len(candidates) != 1 or candidates[0] in used
                or _confirmed_empty(frame, (candidates[0],), point) is None):
            continue
        display[neighbor] = candidates[0]
        used.add(candidates[0])
    route = field_route(display, site, planned, spacing=spacing())
    # 一点不等于校准。至少有一块独立确认的相邻裸田才接受这条小批路径。
    if len(set(route)) < 2:
        return None, {}, ()
    return projection, display, route


def _tool_verified_bare(frame, mapped, reported):
    """用播种工具画面补查已登记田位，逐格要求唯一裸土对应。"""
    from farm_harvest import _confirmed_empty

    possible = {}
    for site, point in mapped.items():
        hits = {hit for hit in reported if hypot(point[0] - hit[0], point[1] - hit[1]) <= 8}
        if len(hits) > 1:
            continue
        checked = _confirmed_empty(frame, hits, point, seed_tool=True)
        if checked is not None:
            possible[site] = checked
    return {site: hit for site, hit in possible.items() if tuple(possible.values()).count(hit) == 1}


_DIAMOND_SIDES = ((-1, 1), (1, 1), (-1, -1), (1, -1))


def _ground_edge_support(soil, grass, point, pitch, side, *, large=False):
    x, y = point
    sx, sy = side
    fractions = np.linspace(.24, .68, 9)
    radius = pitch * (1.79 if large else .88)
    columns = np.rint(x + sx * radius * fractions).astype(int)
    dy = radius * (1 - fractions) / 2
    inner = np.rint(y + sy * (dy - .105 * pitch)).astype(int)
    outer = np.rint(y + sy * (dy + .085 * pitch)).astype(int)
    if (columns.min() < 0 or columns.max() >= soil.shape[1]
            or min(inner.min(), outer.min()) < 54 or max(inner.max(), outer.max()) >= 403):
        return 0.
    return float(np.mean(soil[inner, columns] & grass[outer, columns]))


def _golden_ground_edges(soil, grass, point, pitch, *, large=False):
    """按菱形四条边比较内侧田土和外侧草色，叶片盖住格心时仍可确认形状。"""
    supports = [_ground_edge_support(soil, grass, point, pitch, side, large=large)
                for side in _DIAMOND_SIDES]
    if large:
        return sum(supports) >= 1.55 and sum(value >= 4 / 9 for value in supports) >= 3
    return sum(supports) >= 1.11 and sum(value >= 1 / 3 for value in supports) >= 2


def _golden_seed_projection(session, frame, sites, chosen, selected, previous_scale):
    from farm_crop_rotation import _secondary_marker
    from farm_field_layout import spacing
    from farm_harvest import _confirmed_empty
    from farm_plot_motion import golden_ring_projection

    step = spacing()
    def witness(site, point):
        if _confirmed_empty(frame, (), point, big=site == sites[0], seed_tool=True) is not None:
            return True
        marker = _secondary_marker(session, frame, point, large=site == sites[0])
        return marker is not None and abs(marker[0] - point[0]) <= 7

    trusted = golden_ring_projection(sites, chosen, selected, previous_scale, step, witness)
    if trusted is not None or len(sites) != 13 or chosen not in sites:
        return trusted

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    soil = cv2.inRange(hsv, (12, 95, 125), (26, 255, 255)) != 0
    grass = cv2.inRange(hsv, (29, 75, 0), (49, 255, 255)) != 0
    pitches = (41.5, 54., previous_scale * step)
    centers = {}

    def outline(site, point):
        # 先核对双宽的中央黄金格，避免把某个普通田边误认为本格黄框。
        axis = max(range(2), key=lambda i: abs(site[i] - chosen[i]))
        measured = (point[axis] - selected[axis]) * step / (site[axis] - chosen[axis])
        pitch = min(pitches, key=lambda value: abs(value - measured))
        if pitch not in centers:
            center = tuple(round(anchor + (world - origin) * pitch / step)
                           for anchor, world, origin in zip(selected, sites[0], chosen))
            centers[pitch] = _golden_ground_edges(soil, grass, center, pitch, large=True)
        return centers[pitch] and (site == sites[0] or _golden_ground_edges(soil, grass, point, pitch))

    return golden_ring_projection(sites, chosen, selected, previous_scale, step, outline)


def _rice_seed_projection(frame, view, sites, chosen, selected):
    """水稻遮住裸土时，以工具黄框和分离的水田中心校准普通田。"""
    from farm_field_layout import spacing
    from farm_plot_motion import lattice_projection

    mask = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), (73, 80, 115), (103, 255, 255))
    mask[:135] = 0
    mask[400:] = 0
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    water = [tuple(point) for point, (_, y, width, height, area) in zip(centers[1:], stats[1:])
             if 31 <= width <= 110 and 16 <= height <= 52 and 320 <= area <= 2350
             and 1.6 <= width / height <= 3.2 and y + height < 400]
    if len(water) < 6:
        return None
    return lattice_projection((chosen, selected), sites, (*view.empty, *water), 54 / spacing(),
                              scale_bounds=(.72, 1.15))


def _regular_seed_outline_projection(frame, view, sites, chosen, selected, previous_scale):
    """仅在黄框与实拍外轮廓、裸土中心一致时校准普通田。"""
    from farm_field_layout import spacing
    from farm_plot_motion import safe_screen

    step = spacing()
    xs, ys = zip(*sites)
    mid_x = (min(xs) + max(xs)) / 2
    low_y, high_y = min(ys), max(ys)
    outlines = []
    for x, y in sites:
        for sx, sy in _DIAMOND_SIDES:
            if not any(abs(nx - x - sx * step) <= 1 and abs(ny - y - sy * step / 2) <= 1
                       for nx, ny in sites):
                outlines.append(((x, y), (sx, sy)))
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    soil = cv2.inRange(hsv, (12, 95, 125), (26, 255, 255)) != 0
    grass = cv2.inRange(hsv, (29, 75, 0), (49, 255, 255)) != 0
    observed = {(x, y) for x, y in view.empty if hypot(x - selected[0], y - selected[1]) > 8}
    candidates = []
    for pitch in dict.fromkeys((54., 41.5, round(previous_scale * step, 1))):
        scale = pitch / step
        matrix = np.array(((scale, 0., selected[0] - chosen[0] * scale),
                           (0., scale, selected[1] - chosen[1] * scale)))
        visible = safe_screen(sites, matrix, centered_rows=True)
        bare = sum(any(hypot(point[0] - x, point[1] - y) <= 7 for x, y in observed)
                   for site, point in visible.items() if site != chosen)
        if bare < 2:
            continue
        support = [(site, side) for site, side in outlines if site in visible
                   and _ground_edge_support(soil, grass, visible[site], pitch, side) >= .55]
        axes = sum(sx == sy for _, (sx, sy) in support)
        # 仅凭上下边无法识别横向错一列。中段必须同时对上左右外缘。
        side_rows = ((y, sx) for (x, y), (sx, _) in support
                     if low_y + .49 * step < y < high_y - .49 * step and sx * (x - mid_x) > 0)
        sides = {direction: set() for direction in (-1, 1)}
        for y, direction in side_rows:
            sides[direction].add(y)
        both_sides = min(map(len, sides.values())) >= 2
        clipped_side = any(
            len(sides[direction]) >= 3 and not sides[-direction]
            and any(site not in visible for site, side in outlines if side[0] == -direction
                    and side[0] * (site[0] - mid_x) > 0)
            for direction in sides
        )
        # 左右有一侧出画时，用分布在多行的裸格来排除整体偏一行。
        enough_bare = bare >= 6 and bare >= .86 * len(observed)
        growth_fits = False
        if clipped_side and enough_bare:
            projected = [matrix @ (*site, 1) for site in sites]
            growth_fits = sum(any(hypot(a - x, b - y) <= 9 for a, b in projected)
                              for x, y in view.growing) >= max(5, .86 * len(view.growing))
        if len(support) >= 9 and min(axes, len(support) - axes) >= 3 and (both_sides or growth_fits):
            candidates.append((len(support), bare, pitch, matrix))
    if not candidates:
        return None
    hits, _, pitch, matrix = max(candidates, key=lambda item: item[:2])
    if any(abs(other_pitch / pitch - 1) > .035 and other_hits >= hits - 2
           for other_hits, _, other_pitch, _ in candidates):
        return None
    return matrix


def _recover_northeast_wheat_seed(vision, initial, start, tool, view, sites, selected):
    """先核实地图上的东北田，再用唯一的工具外轮廓修正开工具后的起点。"""
    from farm_field_layout import _northern_field_pose, four_field_regions
    from farm_harvest import _confirmed_empty
    from farm_plot_motion import safe_screen

    if view.screen != "seed" or set(sites) != set(four_field_regions()[1].plots):
        return None
    before = vision.inspect(initial)
    if before.screen != "map" or not any(hypot(start[0] - x, start[1] - y) <= 8 for x, y in before.empty):
        return None
    # 这里的输入是实拍格心。幼苗和裸土只为两片田的独立外缘提供位置，作物状态仍单独复核。
    centers = tuple(dict.fromkeys((*before.empty, *before.growing)))
    before_pose = _northern_field_pose(initial, centers)
    if before_pose is None:
        return None
    independent_site = before_pose @ (*start, 1)
    chosen = min(sites, key=lambda site: hypot(*(site - independent_site)))
    if hypot(*(chosen - independent_site)) > 4:
        return None

    before_projection = cv2.invertAffineTransform(before_pose)
    pitch_scale = before_projection[0, 0]
    projection = _regular_seed_outline_projection(tool, view, sites, chosen, selected, pitch_scale)
    if projection is None or any(_regular_seed_outline_projection(tool, view, sites, site, selected, pitch_scale)
                                 is not None for site in sites if site != chosen):
        return None
    bare = {site for site, point in safe_screen(sites, projection, centered_rows=True).items()
            if _confirmed_empty(tool, (), point, seed_tool=True) is not None}
    return (chosen, projection, before_projection, bare) if chosen in bare else None


def checked_seed_field(session, prepared, region, chosen):
    """只有实际选中框和重新配准的工具态能补充整田收空证据。"""
    from farm_harvest import _Crop, _confirmed_empty, _highlighted_crop
    from farm_plot_motion import lattice_projection, reproject, safe_screen

    view, selected, initial = prepared
    atlas = getattr(session, "_harvest_atlas", None)
    previous = atlas.locate(initial) if atlas is not None else None
    if previous is None or view.screen != "seed" or selected is None:
        return set()
    image = session.last_frame
    candidate = _Crop(selected, selected, chosen in region.large_plots)
    if _highlighted_crop(image, (candidate,), selected) is None:
        return set()
    old = cv2.invertAffineTransform(previous)
    anchor = chosen, selected
    projection, _ = reproject(session, atlas, initial, image, old, anchor=anchor, scale_bounds=(.56, 1.94))
    if projection is None and len(region.plots) == 13 and region.large_plots:
        projection = _golden_seed_projection(session, image, region.plots, chosen, selected, old[0, 0])
    if projection is None:
        projection = lattice_projection(anchor, set(region.plots) - set(region.large_plots), view.empty, old[0, 0])
    if projection is None:
        return {chosen}
    cells = safe_screen(region.plots, projection, centered_rows=True)
    return {chosen} | {site for site, point in cells.items()
                       if _confirmed_empty(image, view.empty, point, big=site in region.large_plots,
                                           seed_tool=True) is not None}


def _seed_crop_conflicts(vision, frame, view, sites, projection, crop, chosen, large_plots):
    """播种前重新验整片田。旧作物计划和历史台账不构成当前作物证据。"""
    from crop_vision import growing_crop, is_rice_ground
    from farm_crop_rotation import _ripe_species
    from farm_field_layout import spacing
    from farm_harvest import _confirmed_empty, _crop

    cells = {}
    if projection is not None:
        for site in sites:
            x, y = point = tuple(map(round, projection @ (*site, 1)))
            if 52 <= x <= 909 and 111 <= y <= 399 and not (x < 320 and y < 137):
                cells[site] = point
    wheat = tuple(match.ground for marker in view.ready if (match := _crop(vision, frame, marker))) if crop == "wheat" else ()
    uncertain, conflicts = set(sites) - cells.keys() - {chosen}, {}
    for site, point in cells.items():
        if site == chosen:
            continue
        large = site in large_plots
        if crop == "corn" and any(hypot(point[0] - x, point[1] - y) <= 11 for x, y in view.growing):
            conflicts[site] = "wheat"
            continue
        if _confirmed_empty(frame, (), point, big=large, seed_tool=True) is not None:
            continue
        if is_rice_ground(frame, point):
            if crop != "rice":
                conflicts[site] = "rice"
            continue
        kind = growing_crop(frame, point, scale=projection[0, 0] * spacing() / 27)
        if kind is not None:
            if kind != crop:
                conflicts[site] = kind
            continue
        if crop == "wheat" and any(hypot(point[0] - x, point[1] - y) <= 11
                                   for x, y in (*view.growing, *wheat)):
            continue
        if crop not in ("rice", "wheat") and _ripe_species(frame, point, crop, large=large):
            continue
        uncertain.add(site)
    return uncertain, conflicts


def _wheat_hud_sprout(frame, point, half_width):
    """任务条盖住田格中心时，核实同格留在条外的麦苗。"""
    x, y = map(round, point)
    if not (90 <= x < 350 and 126 <= y <= 207 and 35 <= half_width <= 64):
        return False
    half_crop = round(.38 * half_width)
    offsets = np.arange(-round(.46 * half_width), round(.23 * half_width) + 1)
    tile = frame[y + offsets[0]:y + offsets[-1] + 1, x - half_crop:x + half_crop + 1]
    if tile.shape[:2] != (len(offsets), 2 * half_crop + 1):
        return False
    leaves = cv2.inRange(cv2.cvtColor(tile, cv2.COLOR_BGR2HSV), (43, 106, 69), (108, 255, 255))
    screen_y = y + offsets
    leaves[(screen_y >= 151) & (screen_y <= 193)] = 0
    _, _, blobs, _ = cv2.connectedComponentsWithStats(leaves)
    minimum = max(24, round(.011 * half_width ** 2))
    return bool(any(area >= minimum and width >= 5 and height >= 3
                    for _, _, width, height, area in blobs[1:]))


def _rice_visible_upper_soil(frame, point, half_width):
    """任务条挡住格心时，在同一菱形的裸露上缘识别水田颜色。"""
    x, y = map(round, point)
    xs = np.arange(-round(half_width * .45), round(half_width * .45) + 1)
    ys = np.arange(-round(half_width * .40), -round(half_width * .08) + 1)
    inner = (abs(xs[None, :]) + 2 * abs(ys[:, None])) < .95 * half_width
    tile = frame[y + ys[0]:y + ys[-1] + 1, x + xs[0]:x + xs[-1] + 1]
    if tile.shape[:2] != inner.shape:
        return False
    water = cv2.inRange(cv2.cvtColor(tile, cv2.COLOR_BGR2HSV), (73, 80, 115), (103, 255, 255)) != 0
    return np.count_nonzero(water & inner) >= max(30, .20 * np.count_nonzero(inner))


def _sow_world(session, view, start, neighbours, prepared, sites, target_sites, *, crop="wheat",
               fixed_route=None, known_actionable=None, allow_tool_empty=False):
    from farm_camera import dismiss_field_tool
    from farm_field_layout import regions, spacing
    from farm_harvest import _Crop, _confirmed_empty, _highlighted_crop
    from farm_fixed_wheat_actions import checked_route, edge_callback, seed_receipt_targets, visible_prefix
    from farm_plot_motion import (
        _stationary_view, field_route, fixed_field_background_matches, lattice_projection, mixed_field_route,
        observe_operation, pick_site,
        receipt_projection, reproject, safe_screen, sites_from_screen, stable_receipts, take_route,
    )
    from crop_vision import changed_to_crop, seed_controls

    def plant_present(hsv, point):
        x, y = point
        patch = hsv[y-8:y+9, x-10:x+11]
        leaf = cv2.inRange(patch, (37, 100, 74), (104, 255, 245))
        gold_crop = cv2.inRange(patch, (9, 154, 222), (37, 255, 255))
        return np.mean((leaf | gold_crop) > 0) > .18

    atlas = getattr(session, "_harvest_atlas", None)
    initial = prepared[2] if prepared is not None else session.last_frame
    pose = atlas.locate(initial) if atlas is not None else None
    if pose is None:
        raise RuntimeError("播前地图未配准，不能跨入其他作物的田区。")
    chosen = pick_site(atlas, pose, sites, start)
    planned = set(target_sites if target_sites is not None else
                  fixed_route if fixed_route is not None else sites_from_screen(atlas, pose, sites, neighbours))
    if chosen is None or (target_sites is not None and chosen not in planned):
        raise RuntimeError("播种起始格不在本次作物的世界格计划内。")
    planned.add(chosen)
    fixed = checked_route(fixed_route, planned, sites)
    if fixed is not None:
        planned = set(fixed)
        chosen = tuple(map(int, chosen))
    if fixed is not None and crop != "wheat":
        raise ValueError("固定路径实验只允许播种小麦。")
    fixed_projection = cv2.invertAffineTransform(pose)
    initial_view = view if view.screen == "map" else session.vision.inspect(initial) if fixed else None
    tool_zoom = (.50, 2.60) if fixed else (.56, 1.94)
    lattice_zoom = (.65, max(1.58, 2.5 / fixed_projection[0, 0])) if fixed else (.65, 1.58)
    large_plots = set(getattr(session, 'field_large_plots', ())) or {
        world for region in regions() for world in region.large_plots
    }
    current_layout = getattr(session, "four_field_layout", False)
    regular = current_layout and len(sites) == 40
    mixed = current_layout and len(sites) == 13 and sites[0] in large_plots

    with observe_operation(session, "sow", crop, before=initial) as attempt:
        attempt.planned = tuple(sorted(planned))
        if fixed:
            attempt.fixed_order = fixed
            with attempt.measure("before_confirmation"):
                eligible = seed_receipt_targets(initial, initial_view, fixed_projection, planned, _confirmed_empty, chosen)
                if known_actionable is not None:
                    eligible &= set(known_actionable) | {chosen}
                attempt.baseline_eligible = tuple(sorted(eligible))
        with attempt.measure("tool_loading"):
            view, selected, _ = prepared if prepared is not None else open_seed(
                session, view, start, scale_bounds=tool_zoom if fixed else (.85, 1.25))
        if view.screen == "full":
            attempt.reason = "仓库容量已满"
            return view, 0
        frame = session.last_frame
        save = getattr(session, "plot_evidence", None)
        if save is not None:
            save("02_tool", frame)
        highlighted = _highlighted_crop(frame, (_Crop(selected, selected, chosen in large_plots),), selected)
        origin = view.controls.get("wheat_seed") if crop == "wheat" else seed_controls(frame).get(crop)
        if highlighted is None or origin is None:
            attempt.reason = "播前未确认黄框或所选种子，未开始手势"
            session.save_snapshot("v2_sow_start_unconfirmed")
            return dismiss_field_tool(session, view), 0

        projection, source = reproject(session, atlas, initial, frame, fixed_projection,
                                       anchor=(chosen, selected), scale_bounds=tool_zoom)
        if mixed and (verified := _golden_seed_projection(
                session, frame, sites, chosen, selected, fixed_projection[0, 0])) is not None:
            projection, source = verified, "黄金田黄框与外圈实拍田格"
        if projection is None and regular:
            with attempt.measure("camera_calibration"):
                projection = _rice_seed_projection(frame, view, sites, chosen, selected)
            if projection is not None:
                source = "黄框与同片水田中心"
        if projection is None and (chosen not in large_plots or mixed):
            with attempt.measure("camera_calibration"):
                for fit_sites in (planned - large_plots, set(sites) - large_plots):
                    projection = lattice_projection((chosen, selected), fit_sites,
                                                    (*view.empty, *view.growing), fixed_projection[0, 0],
                                                    scale_bounds=lattice_zoom)
                    if projection is not None:
                        break
            if projection is not None:
                source = "黄框与两条斜轴田格"
        if projection is None and regular:
            with attempt.measure("camera_calibration"):
                projection = _regular_seed_outline_projection(
                    frame, view, sites, chosen, selected, fixed_projection[0, 0])
            if projection is not None:
                source = "黄框与普通田外轮廓及裸土"
        recovered_ne = False
        if (projection is None and regular and not fixed and crop == "wheat"
                and (allow_tool_empty or getattr(session, "wheat_only", False))):
            with attempt.measure("camera_calibration"):
                recovery = _recover_northeast_wheat_seed(session.vision, initial, start, frame, view, sites, selected)
            if recovery is not None:
                chosen, projection, fixed_projection, planned = recovery
                attempt.planned = tuple(sorted(planned))
                attempt.tool_world_to_screen = projection.tolist()
                source = "北侧双田实拍外缘与东北田工具轮廓"
                recovered_ne = True
        display = {chosen: selected}
        route = (chosen,)
        if projection is None and fixed:
            attempt.reason = "起始黄框已确认，但固定路径缺工具镜头配准"
            return dismiss_field_tool(session, view), 0
        if projection is None and chosen not in large_plots:
            with attempt.measure("camera_calibration"):
                short, short_display, short_route = verified_short_seed_route(
                    frame, (chosen, selected), planned - large_plots, view.empty, fixed_projection)
            if short is not None:
                projection, display, route = short, short_display, short_route
                source = "黄框与同尺裸土逐格复核"
        else:
            short = None
        attempt.pose = source or "仅核实中央黄框"
        uncertain = set()
        if current_layout and fixed is None:
            # 补料田已经核实品种。镜头配准丢失时，只在已核对的中央黄框裸土补一格。
            reserved_single = (projection is None and getattr(session, "pass_reserved_seed", None) == crop
                               and chosen in planned and _confirmed_empty(
                                   frame, view.empty, selected, big=chosen in large_plots, seed_tool=True) is not None)
            with attempt.measure("before_confirmation"):
                uncertain, conflicts = _seed_crop_conflicts(
                    session.vision, frame, view, sites, projection, crop, chosen, large_plots)
            if (projection is None and not reserved_single) or conflicts:
                attempt.seed_crop_blocked = True
                attempt.reason = (f"整田作物待核，已保留空地。发现异种{len(conflicts)}格，"
                                  f"未辨明或遮挡{len(uncertain)}格")
                session.log(f"{getattr(session, 'active_field_key', '')} {attempt.reason}。")
                session.save_snapshot("v23_sow_crop_conflict")
                return dismiss_field_tool(session, view), 0
            if reserved_single:
                planned.intersection_update({chosen})
                attempt.planned = (chosen,)
            elif uncertain:
                planned.difference_update(uncertain)
                attempt.planned = tuple(sorted(planned))
                display = {site: point for site, point in display.items() if site not in uncertain}
                if short is not None:
                    route = field_route(display, chosen, planned, spacing=spacing()) or (chosen,)
        pure_wheat = crop == "wheat" and getattr(session, "wheat_only", False)
        if fixed:
            display = safe_screen(planned, projection)
            display[chosen] = selected
            attempt.tool_world_to_screen = projection.tolist()
            expand = getattr(session, "fixed_visible_sweep", False)
            with attempt.measure("fixed_geometry"):
                route, held_order = visible_prefix(fixed, chosen, display, expand=expand)
            if expand:
                attempt.fixed_variant = "visible_sweep"
        elif projection is not None and (chosen not in large_plots or mixed) and (short is None or pure_wheat):
            mapped = {site: point for site, point in safe_screen(sites, projection, centered_rows=regular or mixed).items()
                      if site not in uncertain and (mixed or site not in large_plots)}
            if not recovered_ne and (pure_wheat or ((regular or mixed) and allow_tool_empty)):
                # 工具栏有新证据时补上地图未检出的登记裸土，通行可经过已有作物。
                checked = _tool_verified_bare(
                    frame, {site: point for site, point in mapped.items() if site not in planned and site not in large_plots},
                    view.empty)
                if mixed:
                    for site in large_plots & mapped.keys() - planned:
                        point = mapped[site]
                        if _confirmed_empty(frame, view.empty, point, big=True, seed_tool=True) is not None:
                            checked[site] = point
                planned.update(checked)
                attempt.planned = tuple(sorted(planned))
                display.update(checked)
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            for site, point in mapped.items():
                if site in display:
                    continue
                # 小批回退仍须单独验证每一个未显示的落点。
                if (short is None and site in planned) or plant_present(hsv, point):
                    display[site] = point
            display[chosen] = selected
            if mixed:
                route = mixed_field_route(display, chosen, sites)
            else:
                route = field_route(display, chosen, planned, spacing=spacing(), horizontal=regular) or (chosen,)
        edge = None
        if fixed:
            edge = edge_callback(session, attempt, frame, projection, planned, held_order, route, tool_screen="seed")
        elif (projection is not None and short is None and chosen not in large_plots
                and getattr(session, "plot_edge_probe", False)):
            from farm_edge_probe import continue_field, edge_destination

            all_sites = {site for region in (getattr(session, 'field_regions', None) or regions()) for site in region.plots}
            prohibited = all_sites - planned

            def safe_motion(matrix, first, last, direction, held_frame):
                def near_segment(point, a, b, radius):
                    side = np.subtract(b, a)
                    relative = np.subtract(point, a)
                    ratio = np.clip(np.dot(relative, side) / max(1, np.dot(side, side)), 0, 1)
                    return np.linalg.norm(relative - ratio * side) <= radius

                hsv = cv2.cvtColor(held_frame, cv2.COLOR_BGR2HSV)
                drift_end = (last[0] + direction * 230, last[1])
                for site in prohibited:
                    point = tuple(map(round, matrix @ (*site, 1)))
                    if not (near_segment(point, first, last, 16) or
                            (direction and near_segment(point, (last[0] - direction * 230, last[1]), drift_end, 18))):
                        continue
                    x, y = point
                    if not (11 <= x <= 948 and 10 <= y <= 529 and plant_present(hsv, point)):
                        return False
                return True

            follow = edge_destination(projection, planned - set(route), display[route[-1]])
            if follow is not None:
                _, boundary, _ = follow
                approach = min(display, key=lambda site: hypot(*(np.subtract(display[site], boundary))))
                leg = field_route(display, route[-1], {approach}, spacing=spacing())
                if approach in leg:
                    route = (*route, *leg[1:])

                def edge(last, reached):
                    return continue_field(session, attempt, frame, projection, planned - large_plots,
                                          spacing(), last, reached,
                                          lambda image, site, point: _confirmed_empty(image, (), point) is not None,
                                          tool_screen="seed", safe_motion=safe_motion)

        batch = None
        if fixed is None:
            from farm_pass import try_batch

            batch = try_batch(session, view, attempt, origin, planned)
        if batch is None:
            touched = take_route(session, attempt, origin, route, display, edge=edge)
        else:
            batch_view, touched = batch
        if not touched:
            attempt.reason = "触点未到起始黄框"
            return dismiss_field_tool(session, view), 0

        with attempt.measure("post_confirmation"):
            after = batch_view if batch is not None else session.expect(
                lambda each: each.screen in ("map", "seed", "full"),
                "播种后未确认种子栏、地图或提示。", timeout=3.3, delay=.14)
            if after.screen == "seed":
                after = dismiss_field_tool(session, after)
            if after.screen == "full":
                attempt.reason = "播种遇到仓满，余量待复核"
                return after, 0
            references = ((frame, projection), (initial, fixed_projection))
            if (edge_witness := getattr(attempt, "edge_receipt", None)) is not None:
                references = (edge_witness, *references)

            latest = []
            fixed_background = (regular and chosen == getattr(session, "active_field_center", None)
                                and projection is not None and selected == (480, 269) and edge is None
                                and not getattr(attempt, "cross_screen", False))

            def read(current, unresolved):
                image = session.last_frame
                new_projection = receipt_projection(session, atlas, image, (*latest, *references),
                                                    sites=sites if regular or mixed else ())
                if new_projection is None and fixed_background:
                    with attempt.measure("fixed_background_receipt"):
                        if fixed_field_background_matches(frame, image, projection, sites):
                            new_projection = projection
                if new_projection is None:
                    # 单格手势已由黄框固定身份。种子栏收起但地图保持原位置时，仍可复核同格幼苗。
                    if unresolved != {chosen} or not _stationary_view(frame, image):
                        return None
                    if crop == "wheat":
                        planted = any(hypot(selected[0] - x, selected[1] - y) <= 13 for x, y in current.growing)
                    elif crop == "corn":
                        planted = (_confirmed_empty(frame, (), selected, seed_tool=True) is not None
                                   and changed_to_crop(frame, image, selected, selected, crop))
                    else:
                        planted = changed_to_crop(initial, image, start, selected, crop)
                    bare = _confirmed_empty(image, current.empty, selected, big=chosen in large_plots)
                    return ({chosen} if planted else set(), {chosen} if bare else set(), set())
                latest[:] = [(session.last_frame, new_projection)]
                positions = {
                    site: tuple(map(round, new_projection @ (*site, 1))) for site in sites
                }
                # 新苗只分给最近的登记格，避免邻近两格重复使用同一株来确认播种。
                visible_growing = set()
                for x, y in current.growing:
                    site = min(positions, key=lambda key: hypot(x - positions[key][0], y - positions[key][1]))
                    if hypot(x - positions[site][0], y - positions[site][1]) <= 16:
                        visible_growing.add(site)
                if crop == "wheat":
                    planted = visible_growing & unresolved
                    if regular and projection is not None:
                        half_width = spacing() * float(new_projection[0, 0])
                        for site in unresolved - planted:
                            if (_wheat_hud_sprout(image, positions[site], half_width)
                                    and _confirmed_empty(frame, (), projection @ (*site, 1), seed_tool=True) is not None):
                                planted.add(site)
                elif crop == "corn":
                    # 玉米逐格回执只用本次已配准的种子工具截图，避免拿相邻地块的土对比新苗。
                    scale = float(new_projection[0, 0]) * spacing() / 27
                    planted = set()
                    if projection is not None:
                        for site in unresolved:
                            source = projection @ (*site, 1)
                            if (_confirmed_empty(frame, (), source, seed_tool=True) is not None
                                    and changed_to_crop(frame, image, source, positions[site], crop, scale=scale)):
                                planted.add(site)
                else:
                    planted = {site for site in unresolved if changed_to_crop(
                        initial, image, fixed_projection @ (*site, 1), positions[site], crop)
                        or (projection is not None and (regular or mixed) and changed_to_crop(
                            frame, image, projection @ (*site, 1), positions[site], crop))}
                    if crop == "rice" and regular and projection is not None:
                        # 以开工具时该格的真裸土为底，退出工具后任务条遮住格心仍可辨同格碧水。
                        half_width = spacing() * float(new_projection[0, 0])
                        for site in unresolved - planted:
                            source = projection @ (*site, 1)
                            if (_confirmed_empty(frame, (), source, seed_tool=True) is not None and
                                    _rice_visible_upper_soil(image, positions[site], half_width)):
                                planted.add(site)
                still_bare = {
                    site for site in unresolved - planted
                    if _confirmed_empty(image, current.empty, positions[site], big=site in large_plots)
                }
                return planted, still_bare, set()

            receipt_targets = touched & set(attempt.baseline_eligible) if fixed else touched
            after, confirmed, failed, effects = stable_receipts(session, after, receipt_targets, read)
            if (latest and latest[0][0] is session.last_frame and (confirmed or failed)
                    and hasattr(atlas, "remember_tool_receipt")):
                atlas.remember_tool_receipt(*latest[0])
            if not (confirmed or failed or effects):
                attempt.reason = "播后无法同两帧核对本笔田格"
                session.save_snapshot("v21_sow_post_unregistered")
            if batch is not None and not confirmed and after.screen == "map":
                session._pass_sow_uncertain = True
        attempt.confirmed = tuple(sorted(confirmed))
        attempt.known_failed = tuple(sorted(failed))
        attempt.effect_seen = tuple(sorted(effects))
        if not attempt.popup_interruption:
            session.plot_feedback(len(confirmed), len(touched))
        return after, len(confirmed)
