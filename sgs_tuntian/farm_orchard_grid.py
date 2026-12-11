"""用固定地标还原果园5×5田格，规划相邻格螺旋并读取田格状态。"""
from collections import deque
from functools import lru_cache
from math import hypot
import cv2
import numpy as np
from farm_field_layout import FieldAtlas
from orchard_vision import (
    _ORCHARD_SCALES, _points, _template, orchard_fruit, orchard_growing, orchard_landmark, ripe_orchard_trees,
)

_STATIC = (("sign", (587, 123)), ("cart", (901, 304)),
           ("fence", (574, 449)), ("pebble", (695, 418)), ("rock", (359, 94)))
_SCALES = (.71, .77, .85, .92, 1., 1.08, 1.16, 1.24, 1.30, 1.40, 1.52)


WORLD_CENTER = (1246, 349)
FIELD_WORLD_CENTER = (735, 103)
_WORLD_ZOOM = 1.30
_FIELD_WORLD_ZOOM = .585
ORCHARD_CENTER = (2, 2)
SQUARE_SPIRAL = (
    ORCHARD_CENTER, (2, 1), (1, 1), (1, 2), (1, 3), (2, 3), (3, 3), (3, 2), (3, 1),
    (3, 0), (2, 0), (1, 0), (0, 0), (0, 1), (0, 2), (0, 3), (0, 4),
    (1, 4), (2, 4), (3, 4), (4, 4), (4, 3), (4, 2), (4, 1), (4, 0),
)


def spiral_route(start, walkable, *, targets=None, limit=None, can_cross=None):
    """按中心向外顺序扫田，遮挡格用安全的相邻格绕过。"""
    if start not in walkable:
        return ()
    remaining = set(walkable) if targets is None else set(walkable) & targets
    count = int(start in remaining)
    remaining.discard(start)
    route, visited = [start], {start}

    def connect(origin, goal):
        queue = deque(((origin, ()),))
        seen = {origin}
        while queue:
            (row, col), path = queue.popleft()
            if (row, col) == goal:
                return path
            for site in ((row, col - 1), (row - 1, col), (row, col + 1), (row + 1, col)):
                if site in walkable and site not in seen and (can_cross is None or can_cross((row, col), site)):
                    seen.add(site)
                    queue.append((site, (*path, site)))
        return ()

    for goal in SQUARE_SPIRAL:
        if not remaining or (limit is not None and count >= limit):
            break
        if goal not in walkable or goal in visited:
            continue
        for site in connect(route[-1], goal):
            route.append(site)
            visited.add(site)
            if site in remaining:
                remaining.remove(site)
                count += 1
                if not remaining or (limit is not None and count >= limit):
                    return tuple(route)
    return tuple(route)


def _atlas_pose(frame, atlas):
    transform = atlas.locate(frame)
    if transform is None:
        return None
    center, zoom = (FIELD_WORLD_CENTER, _FIELD_WORLD_ZOOM) if isinstance(atlas, FieldAtlas) else (WORLD_CENTER, _WORLD_ZOOM)
    (x, y), = atlas.to_screen((center,), transform)
    return float(x), float(y), zoom / float(transform[0, 0])


def pose(frame, atlas=None):
    if atlas is not None:
        indexed = _atlas_pose(frame, atlas)
        if indexed is not None:
            # 正在麦田的已定位视角可能完全看不到果园。已知在画面外时无需全屏再找围栏。
            return indexed if any(_safe(*point) for point in plots(indexed).values()) else None
    stone = orchard_landmark(frame)
    if stone:
        x, y, scale = stone
        return (x-382*scale, y+146*scale, scale)
    poses = []
    for name, (rx, ry) in _STATIC:
        parts = _points(frame, f"orchard_anchor_{name}", _SCALES, .89, (0, 22, 960, 503))
        if len(parts) != 1:
            continue
        x, y, scale = parts[0]
        candidate = (x+(430-rx)*scale, y+(322-ry)*scale, scale)
        if any(abs(scale-prev[2]) < .09 and hypot(candidate[0]-prev[0], candidate[1]-prev[1]) < 23
               for prev in poses):
            return candidate
        poses.append(candidate)
    # 地图放大后石碑和围栏会出界，用成熟果树、宝盒或月牙在两条格轴的位置恢复中心。
    return _fruit_pose(frame)


def _fruit_pose(frame):
    bounds = (18, 33, 954, 482)
    positions = []
    for name, threshold, offset, factor in (
        ("orchard_intermediate", .83, (12, 23), 1.0),
        ("orchard_growing", .85, (0, 15), 1.15),
    ):
        for x, y, raw in _points(frame, name, _ORCHARD_SCALES, threshold, bounds):
            scale = raw / factor
            positions.append((x + offset[0]*scale, y + offset[1]*scale, scale))
    # 边角的果冠和镰刀可见时，根部可能越过触摸安全区。它可证明格网间距，不能作为点击点。
    harvest = {mark: (ground, scale) for mark, ground, scale in (*orchard_fruit(frame), *ripe_orchard_trees(frame))}
    positions.extend((*ground, scale/1.24) for ground, scale in harvest.values())
    if len(positions) < 6:
        return None
    coords = np.array(positions)
    zoom = float(np.median(coords[:, 2]))
    dx, dy = np.abs(coords[:, None, :2] - coords[None, :, :2]).transpose(2, 0, 1)
    neighbors = (dx > 65*zoom) & (dx < 100*zoom) & (np.abs(2*dy-dx) < 8*zoom)
    if not np.any(neighbors):
        return None
    step = float(np.median(dx[neighbors]))
    x, y = coords[:, 0], coords[:, 1]
    axes = np.column_stack((x*.5+y, y-x*.5)) / step
    origin = axes[0]
    offsets = np.rint(axes-origin)
    good = np.max(np.abs(axes-origin-offsets), axis=1) < .12
    offsets = offsets[good]
    unique = np.unique(offsets, axis=0)
    if (len(unique) < 6 or not np.all(np.ptp(unique, axis=0) == 4)
            or any(len(np.unique(axis)) < 3 for axis in unique.T)):
        return None
    fixed = np.median(axes[good]-offsets, axis=0) + offsets.min(axis=0) + 2
    return (float((fixed[0]-fixed[1])*step), float(fixed.sum()*step/2), step/83)


def plots(camera):
    x, y, scale = camera
    return {(row,col): (round(x + (col-row)*83*scale), round(y + (row+col-4)*41.5*scale))
            for row in range(5) for col in range(5)}


def orchard_tool_camera(before, after, camera):
    """工具打开后地标部分出画时，从同一片地的视口变换恢复果园格网。"""
    if camera is None:
        return None
    from farm_camera import viewport_transform

    transform = viewport_transform(before, after, scale_bounds=(.65, 1.55))
    if transform is None:
        return None
    x, y = transform @ (*camera[:2], 1)
    return float(x), float(y), camera[2] * float(transform[0, 0])


def _safe(x, y, *, tool=False):
    return 42 <= x <= 925 and 71 <= y <= 443 and not (
        (x < 312 and y < 134) or (not tool and x < 343 and 142 < y < 197))


_OTHER_GROWTH = {
    "dragon": ("orchard_dragon_growth", -30, .79),
    "peach": ("orchard_peach_growth", -38, .79),
}


@lru_cache(maxsize=48)
def _growth_templates(crop, scale_percent):
    name, offset, threshold = _OTHER_GROWTH[crop]
    scales = (round(scale_percent * factor) / 100 for factor in (.92, 1., 1.08))
    return tuple((_template(name, scale), round(offset * scale), threshold)
                 for scale in scales)


@lru_cache(maxsize=48)
def _peach_foregrounds(scale_percent):
    masks = []
    for template, _, _ in _growth_templates("peach", scale_percent):
        hsv = cv2.cvtColor(template, cv2.COLOR_BGR2HSV)
        leaves = cv2.inRange(hsv, (47, 75, 80), (90, 255, 255))
        trunk = cv2.inRange(hsv, (20, 83, 88), (34, 255, 177))
        masks.append(leaves | trunk)
    return tuple(masks)


def orchard_other_growth(frame, camera, cells=None, *, tool=False):
    """核对现有桃树和火龙树形状，供判空保护和播种回执交叉检查。"""
    if frame is None or camera is None:
        return {}
    cells = plots(camera) if cells is None else cells
    scale = camera[2]
    scale_percent = round(100 * scale)
    margin = max(5, round(10 * scale))
    found = {}
    hsv = None
    for key, (x, y) in cells.items():
        if not _safe(x, y, tool=tool):
            continue
        matches = []
        for crop in _OTHER_GROWTH:
            scores = []
            for index, (template, offset, threshold) in enumerate(_growth_templates(crop, scale_percent)):
                h, w = template.shape[:2]
                left, top = x - w // 2, y + offset - h // 2
                x0, y0 = max(0, left - margin), max(0, top - margin)
                region = frame[y0:top+h+margin, x0:left+w+margin]
                if region.shape[0] >= h and region.shape[1] >= w:
                    score = float(cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED).max())
                    if score >= threshold:
                        scores.append(score)
                    elif crop == "peach" and score >= .60:
                        # 苗顶伸到田外时，草地或石碑可降低整块相似度。按真实绿叶和树干重验，并要求贴合本格。
                        mask = _peach_foregrounds(scale_percent)[index]
                        result = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED, mask=mask)
                        result = np.nan_to_num(result, nan=-1., posinf=-1., neginf=-1.)
                        _, foreground, _, (dx, dy) = cv2.minMaxLoc(result)
                        if foreground >= .86 and hypot(x0 + dx - left, y0 + dy - top) <= 7 * scale:
                            scores.append(float(foreground))
                        elif key[0] < 4 and key[1] < 4:
                            # 正下方成树挡住苗根时，对准格心只核对仍露出的上半株。
                            if hsv is None:
                                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                            if _grown_tree(hsv, x, y + round(83 * scale), scale):
                                tip = round(.61 * h)
                                upper = template[:tip]
                                region_top = region[:tip + region.shape[0] - h]
                                partial = cv2.matchTemplate(region_top, upper, cv2.TM_CCOEFF_NORMED)
                                _, top_score, _, (dx, dy) = cv2.minMaxLoc(partial)
                                if top_score >= .87 and hypot(x0 + dx - left, y0 + dy - top) <= 4 * scale:
                                    patch = region_top[dy:dy+tip, dx:dx+w]
                                    foreground = float(cv2.matchTemplate(patch, upper, cv2.TM_CCOEFF_NORMED,
                                                                         mask=mask[:tip])[0, 0])
                                    if np.isfinite(foreground) and foreground >= .90:
                                        scores.append(float(top_score))
            if scores:
                matches.append((max(scores), crop))
        matches.sort(reverse=True)
        if matches and (len(matches) == 1 or matches[0][0] - matches[1][0] >= .08):
            found[key] = matches[0][1]
    return found


def _growth_cover(hsv, x, y, scale):
    # 未有同生长期模板时，落点上方成片叶色仍足以否决裸地，留待后续识别。
    reach = round(11 * scale)
    top, bottom = y - round(37 * scale), y - round(5 * scale)
    if not reach or top < 0:
        return False
    patch = hsv[top:bottom, x-reach:x+reach+1]
    leaves = cv2.inRange(patch, (35, 90, 92), (89, 255, 248))
    return (float(np.mean(leaves > 0)) >= .18
            and np.count_nonzero(np.sum(leaves > 0, axis=1) > max(2, .22 * reach)) >= 9 * scale)


def _grown_tree(hsv, x, y, scale):
    """在格心同时核对贴地树干、两侧树冠及树根下的果园土。"""
    height, width = hsv.shape[:2]
    if (y - round(90 * scale) < 28 or y + round(12 * scale) >= height
            or x - round(42 * scale) < 0 or x + round(42 * scale) > width):
        return False

    def fraction(left, top, right, bottom, low, high):
        x0, y0, x1, y1 = (round(value * scale) for value in (left, top, right, bottom))
        patch = hsv[y+y0:y+y1, max(0, x+x0):min(width, x+x1)]
        return float(np.mean(cv2.inRange(patch, low, high) > 0))

    bark = (16, 73, 79), (33, 218, 182)
    leaves = (36, 110, 80), (92, 255, 224)
    soil = (12, 54, 148), (30, 170, 229)
    return (fraction(-8, -24, 8, -3, *bark) >= .35
            and fraction(-8, -34, 8, -13, *bark) >= .35
            and fraction(-18, 2, 18, 12, *soil) >= .85
            and fraction(-45, -90, -13, -39, *leaves) >= .22
            and fraction(13, -90, 45, -39, *leaves) >= .22)


@lru_cache(maxsize=4)
def _canopy_visibility(height, width, tool):
    visible = np.full((height, width), 255, np.uint8)
    visible[:24] = 0
    visible[:132, :306] = 0
    if not tool:
        visible[151:191, :342] = 0
    return visible


def _covered_tree(frame, hsv, x, y, lower_y, scale, *, tool=False, references=()):
    """根部重叠时，只复核与同列下方已确认成树互相吻合的独立树冠。"""
    height, width = frame.shape[:2]
    radius, top, bottom = (round(value * scale) for value in (44, 111, 45))
    margin = round(3 * scale)
    if x - radius - margin < 0 or x + radius + margin > width or y - top - margin < 24:
        return False
    if not _grown_tree(hsv, x, lower_y, scale):
        return False
    visible = _canopy_visibility(height, width, tool)
    expected_marker_y = y - round(61 * scale)
    if not visible[expected_marker_y, x]:
        return False
    leaf_range = ((38, 92, 75), (90, 255, 243))
    # 保留至少三分之一未被任务条覆盖的真实树冠，三个相似度必须落在同一位置。
    shifts = sorted(((dx, dy) for dx in range(-margin, margin+1) for dy in range(-margin, margin+1)
                     if dx*dx + dy*dy <= margin*margin), key=lambda point: point[0]**2 + point[1]**2)
    # 下邻证明根部会重叠。同帧已确认成树的边侧树冠可替代下邻中被其它植物盖住的参照纹理。
    for ref_x, ref_y in dict.fromkeys(((x, lower_y), *references)):
        if ref_x - radius < 0 or ref_x + radius > width or ref_y - top < 24:
            continue
        reference = np.s_[ref_y-top:ref_y-bottom, ref_x-radius:ref_x+radius]
        clean = visible[reference]
        model = frame[reference]
        silhouette = cv2.inRange(hsv[reference], *leaf_range)
        for dx, dy in shifts:
            site = np.s_[y-top+dy:y-bottom+dy, x-radius+dx:x+radius+dx]
            available = visible[site] & clean
            foreground = available & silhouette
            if cv2.countNonZero(available) < .33 * available.size or cv2.countNonZero(foreground) < 55 * scale**2:
                continue
            leaves = cv2.inRange(hsv[site], *leaf_range)
            shape = cv2.matchTemplate(leaves, silhouette, cv2.TM_CCOEFF_NORMED, mask=available)[0, 0]
            if not np.isfinite(shape) or shape < .45:
                continue
            appearance = cv2.matchTemplate(frame[site], model, cv2.TM_CCOEFF_NORMED, mask=available)[0, 0]
            colors = cv2.matchTemplate(frame[site], model, cv2.TM_CCOEFF_NORMED, mask=foreground)[0, 0]
            if appearance < .66 or colors < .62 or not np.isfinite(appearance + colors):
                continue
            # 有疑似镰刀时留待成熟复核，不把弱的采收信号覆盖为生长中。
            scans = tuple(round(scale * factor, 2) for factor in (1.22, 1.33, 1.43, 1.52))
            bounds = (x - round(25*scale), max(24, y - round(125*scale)),
                      x + round(25*scale), y - round(36*scale))
            marks = _points(frame, "ripe_sickle", scans, .75, bounds)
            return not any(abs(mx-x) <= 11*scale and 48*scale <= y-my <= 117*scale for mx,my,_ in marks)
    return False


@lru_cache(maxsize=48)
def _closed_box_templates(scale_percent):
    scales = (round(scale_percent * factor) / 100 for factor in (.94, .99, 1.04))
    return tuple((_template("orchard_intermediate", scale), scale) for scale in scales)


def _closed_box_at(frame, hsv, x, y, scale):
    """用格心限定匹配区域，复核全屏模板漏掉的完整或被树冠遮挡的闭盒。"""
    height, width = frame.shape[:2]
    margin = max(3, round(6 * scale))
    for template, box_scale in _closed_box_templates(round(scale * 100)):
        h, w = template.shape[:2]
        left = x - round(12 * box_scale) - w // 2
        top = y - round(23 * box_scale) - h // 2
        x0, y0 = max(0, left - margin), max(28, top - margin)
        x1, y1 = min(width, left + w + margin), min(height, top + h + margin)
        if x1 - x0 < w or y1 - y0 < h:
            continue
        patch = frame[y0:y1, x0:x1]
        result = cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (dx, dy) = cv2.minMaxLoc(result)
        if score >= .77 and hypot(x0 + dx - left, y0 + dy - top) <= 5 * scale:
            return True
        # 树冠通常先遮住斜立宝盒的中下部。两个长度的盒顶必须在同一位置吻合。
        canopy = hsv[top+round(.45*h):top+round(.80*h), left+round(.45*w):left+round(.88*w)]
        if not canopy.size or np.mean(cv2.inRange(canopy, (35, 90, 48), (93, 255, 255)) > 0) < .30:
            continue
        search_rows = patch.shape[0] - h
        tip, upper = round(.35*h), round(.45*h)
        tip_scores = cv2.matchTemplate(patch[:tip+search_rows], template[:tip], cv2.TM_CCOEFF_NORMED)
        upper_scores = cv2.matchTemplate(patch[:upper+search_rows], template[:upper], cv2.TM_CCOEFF_NORMED)
        joint_scores = np.minimum(tip_scores / .75, upper_scores / .72)
        _, score, _, (dx, dy) = cv2.minMaxLoc(joint_scores)
        if score >= 1. and hypot(x0 + dx - left, y0 + dy - top) <= 3.5 * scale:
            return True
    return False


def _ripe_peach_at(frame, hsv, x, y, scale):
    """树冠颜色会削弱全屏镰刀匹配，桃实和格心上方的镰刀须同时成立。"""
    height, width = frame.shape[:2]
    side = round(30 * scale)
    inner = round(12 * scale)
    if x - side < 0 or x + side >= width or y - round(76 * scale) < 0:
        return False

    def fruit_on_both_sides(top, bottom, minimum):
        if top < 0:
            return False
        return all(np.mean(cv2.inRange(patch, (0, 85, 130), (13, 255, 255)) > 0) >= minimum
                   for patch in (hsv[top:bottom, x-side:x-inner], hsv[top:bottom, x+inner:x+side]))

    if not fruit_on_both_sides(max(0, y - round(89 * scale)), y - round(51 * scale), .07):
        return False

    # 果树缩放后镰刀在更靠近格心的高度出现，横向仍必须与本格重合。
    margin = max(3, round(4 * scale))
    for factor in (1.19, 1.23, 1.30, 1.36, 1.43, 1.50):
        template = _template("ripe_sickle", round(scale * factor, 2))
        h, w = template.shape[:2]
        x0 = x - w // 2 - margin
        y0 = max(14, y - round(65*scale) - h // 2)
        x1 = min(width, x0 + w + 2*margin)
        y1 = min(height, y - round(51*scale) + (h+1) // 2)
        if x1 - x0 < w or y1 - y0 < h:
            continue
        result = cv2.matchTemplate(frame[y0:y1, x0:x1], template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (dx, dy) = cv2.minMaxLoc(result)
        marker_y = y0 + dy + h // 2
        if (score >= .74 and abs(dx - margin) <= 3.5 * scale
                and fruit_on_both_sides(marker_y - round(24 * scale), marker_y, .14)):
            return True
    return False


def soil_probe_point(frame, point, scale):
    """提供遮挡格可点的裸土肩部，是否为空仍由游戏的播种栏核实。"""
    x, y = point
    tap = x - round(25 * scale), y - round(14 * scale)
    if not _safe(x, y) or not _safe(*tap) or y - round(53 * scale) < 28:
        return None
    hsv = cv2.cvtColor(frame[y-round(53*scale):y, x-round(35*scale):x+round(30*scale)],
                      cv2.COLOR_BGR2HSV)
    ox, oy = round(35 * scale), round(53 * scale)
    bands = ((-30, -47, 26, -31, .97), (-23, -53, 17, -37, .95), (-30, -19, -20, -9, .99))
    for left, top, right, bottom, required in bands:
        x0, y0, x1, y1 = (round(value * scale) for value in (left, top, right, bottom))
        patch = hsv[oy+y0:oy+y1, ox+x0:ox+x1]
        if (not patch.size or np.mean(cv2.inRange(patch, (12, 54, 148), (30, 170, 229)) > 0) < required
                or patch[..., 2].std() >= 6.5):
            return None
    scales = tuple(round(scale*factor, 2) for factor in (1.02, 1.16, 1.30, 1.43, 1.53))
    bounds = (x-round(24*scale), max(28, y-round(123*scale)), x+round(24*scale), y-round(40*scale))
    markers = _points(frame, "ripe_sickle", scales, .76, bounds)
    if any(abs(sx-x) <= 10*scale and 49*scale <= y-sy <= 112*scale for sx,sy,_ in markers):
        return None
    return tap


def read(frame, camera, *, other_growth=None, tool=False):
    cells = plots(camera)
    scale = camera[2]
    ripe = orchard_fruit(frame)
    growth = orchard_growing(frame)
    if other_growth is None:
        other_growth = orchard_other_growth(frame, camera, cells, tool=tool)
    # 已明确为固定果园格后，可按中心上方的镰刀补认被邻近宝盒挡住的格。
    sickles = _points(frame, "ripe_sickle", (1., 1.1, 1.22, 1.33, 1.45, 1.58, 1.72, 1.86), .85,
                      (8, 28, 951, 463))
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    states = {}
    rooted = []
    obscured = {}
    for key,(x,y) in cells.items():
        if not _safe(x, y, tool=tool):
            continue
        markers = [p for p,ground,_ in ripe if hypot(ground[0]-x,ground[1]-y)<20*scale]
        markers.extend((sx,sy) for sx,sy,_ in sickles if hypot(sx-x,sy-(y-61*scale)) < 10*scale)
        if markers or _ripe_peach_at(frame, hsv, x, y, scale):
            states[key]="成熟"
            continue
        if key in other_growth or any(hypot(gx-x,gy-(y-18*scale)) < 38*scale for gx,gy in growth):
            states[key]="再生"
            continue
        if _grown_tree(hsv, x, y, scale):
            # 成树图标可能比宝盒镰刀高。若疑似本格的图标出现，保留待核对。
            if not any(abs(sx-x) <= 12*scale and 69*scale <= y-sy <= 123*scale for sx,sy,_ in sickles):
                states[key]="再生"
                rooted.append((x, y))
            continue
        if _closed_box_at(frame, hsv, x, y, scale):
            states[key]="再生"
            continue
        obscured[key] = (x, y)

    references = (min(rooted), max(rooted)) if rooted else ()
    for key, (x, y) in obscured.items():
        lower = cells.get((key[0] + 1, key[1] + 1))
        if lower and _covered_tree(frame, hsv, x, y, lower[1], scale, tool=tool, references=references):
            states[key]="再生"
            continue
        if _growth_cover(hsv, x, y, scale):
            continue
        w,h=round(32*scale),round(18*scale)
        patch=hsv[y-h:y+h+1,x-w:x+w+1]
        soil=cv2.inRange(patch,(12,54,148),(30,170,229))
        if patch.size and np.mean(soil>0)>.90 and patch[...,2].std()<13:
            states[key]="空地"
            continue
        # 隔壁成熟格的图标可盖在本格下沿。上半格仍是平整干土时据此认空。
        h, w = round(17 * scale), round(28 * scale)
        upper = hsv[y-h:y+1, max(0, x-w):x+w+1]
        soil = cv2.inRange(upper, (12, 54, 148), (30, 170, 229))
        if np.mean(soil > 0) >= .96 and upper[..., 2].std() < 8:
            states[key]="空地"
    return cells, states

