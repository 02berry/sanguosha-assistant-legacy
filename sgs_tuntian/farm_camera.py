"""在已识别的屯田地图上有限地拖动视角，寻找当前画面之外的目标。"""

from __future__ import annotations

from math import hypot
from time import monotonic

import cv2
import numpy as np


STEP_X = 275
STEP_Y = 150
MAX_SWIPES = 20
SEARCH_SECONDS = 35
MAP_CENTER = (480, 270)
SWIPE_CENTER = (502, 282)
_POSITIONS = (
    (1, 0), (2, 0), (2, 1), (1, 1), (0, 1), (-1, 1), (-2, 1),
    (-2, 0), (-1, 0), (-1, -1), (0, -1), (1, -1), (2, -1),
    (2, -2), (1, -2), (0, -2), (-1, -2), (-2, -2),
    (-2, 2), (-1, 2), (0, 2), (1, 2), (2, 2),
)


def viewport_transform(before, after, *, scale_bounds=(.85, 1.25)):
    """返回同一地图区域从前一帧到后一帧的变换，匹配不足时返回 None。"""
    if before is None or after is None or before.shape != after.shape:
        return None
    mask = np.zeros(before.shape[:2], dtype=np.uint8)
    mask[55:407, :950] = 255
    mask[:211, :340] = 0
    sift = cv2.SIFT_create(nfeatures=500)
    first = sift.detectAndCompute(cv2.cvtColor(before, cv2.COLOR_BGR2GRAY), mask)
    second = sift.detectAndCompute(cv2.cvtColor(after, cv2.COLOR_BGR2GRAY), mask)
    if first[1] is None or second[1] is None:
        return None
    pairs = cv2.BFMatcher().knnMatch(first[1], second[1], k=2)
    good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < 0.72 * pair[1].distance]
    if len(good) < 16:
        return None
    source = np.float32([first[0][match.queryIdx].pt for match in good])
    target = np.float32([second[0][match.trainIdx].pt for match in good])
    matrix, inliers = cv2.estimateAffinePartial2D(
        source, target, method=cv2.RANSAC, ransacReprojThreshold=2.5
    )
    if matrix is None or int(inliers.sum()) < max(16, len(good) * 0.35):
        return None
    if not scale_bounds[0] <= matrix[0, 0] <= scale_bounds[1] or abs(matrix[0, 1]) > 0.015:
        return None
    inlier_points = source[inliers.ravel().astype(bool)]
    if float(np.ptp(inlier_points[:, 0])) < 65 or float(np.ptp(inlier_points[:, 1])) < 40:
        return None
    return matrix


def _offset(matrix):
    x, y = matrix @ (*MAP_CENTER, 1)
    return round(x - MAP_CENTER[0]), round(y - MAP_CENTER[1])


def _direction(vector):
    x, y = vector
    return (
        0 if abs(x) * 2 < abs(y) else (1 if x > 0 else -1 if x < 0 else 0),
        0 if abs(y) * 2 < abs(x) else (1 if y > 0 else -1 if y < 0 else 0),
    )


def _bounded(vector):
    x, y = vector
    ratio = max(1.0, abs(x) / STEP_X, abs(y) / STEP_Y)
    return round(x / ratio), round(y / ratio)


def _positions(preferred):
    default = tuple((x * STEP_X, y * STEP_Y) for x, y in _POSITIONS)
    if not preferred or preferred == (0, 0):
        return default
    dx, dy = preferred
    scale = max(abs(dx) / STEP_X, abs(dy) / STEP_Y)
    # 已知地标方向时先走四步直线，可覆盖果园与旧工坊区之间的距离。
    ray = tuple((round(dx / scale * step), round(dy / scale * step)) for step in range(1, 5))
    if abs(dx) >= abs(dy):
        sign_x = 1 if dx >= 0 else -1
        sign_y = 1 if dy >= 0 else -1
        fallback = tuple((sign_x * x, sign_y * y) for x, y in default)
    else:
        sign_x = 1 if dx >= 0 else -1
        sign_y = 1 if dy >= 0 else -1
        fallback = tuple((sign_x * round(y * STEP_X / STEP_Y),
                          sign_y * round(x * STEP_Y / STEP_X)) for x, y in default)
    return ray + fallback

def _pan(session, delta, purpose):
    session.wait(0)
    start_x = SWIPE_CENTER[0] - delta[0] // 2
    start_y = SWIPE_CENTER[1] - delta[1] // 2
    session.emulator.swipe(start_x, start_y, start_x + delta[0], start_y + delta[1], 490)
    session.wait(0.18)
    return session.expect(
        lambda each: each.screen == "map",
        f"搜索{purpose}时滑动后无法确认屯田地图。",
        timeout=2.8,
    )


def seek(session, current_view, predicate, *, purpose, preferred=None, reference=None):
    """在地图视角中寻找目标。preferred 是首选手势方向，reference 可选目标截图。"""
    if current_view.screen != "map":
        raise RuntimeError(f"当前页面不能拖动地图寻找{purpose}。")
    if predicate(current_view):
        return current_view

    session.log(f"当前视角找不到{purpose}，开始搜索地图。")
    targets = iter(_positions(preferred))
    goal = next(targets, None)
    position = (0, 0)
    deadline = monotonic() + SEARCH_SECONDS
    failures = 0
    swipes = 0
    seen = [(0, 0)]
    blocked = {}
    while goal is not None and swipes < MAX_SWIPES and monotonic() < deadline:
        session.wait(0)
        previous = session.last_frame
        anchor_matrix = viewport_transform(reference, previous) if reference is not None else None
        anchor_offset = _offset(anchor_matrix) if anchor_matrix is not None else (0, 0)
        if hypot(*anchor_offset) > 45 and failures == 0:
            delta = _bounded((-anchor_offset[0], -anchor_offset[1]))
        else:
            if any(hypot(goal[0] - x, goal[1] - y) <= 40 for x, y in seen):
                goal = next(targets, None)
                continue
            delta = _bounded((goal[0] - position[0], goal[1] - position[1]))

        direction = _direction(delta)
        edge = blocked.get(direction)
        if edge is not None and hypot(position[0] - edge[0], position[1] - edge[1]) < 100:
            goal = next(targets, None)
            continue
        current_view = _pan(session, delta, purpose)
        swipes += 1
        if predicate(current_view):
            session.log(f"在第{swipes}次拖动后找到{purpose}。")
            return current_view
        matrix = viewport_transform(previous, session.last_frame)
        if matrix is None:
            session.wait(0.25)
            current_view = session.expect(
                lambda each: each.screen == "map",
                f"搜索{purpose}时画面尚未稳定。",
                timeout=2.0,
            )
            if predicate(current_view):
                session.log(f"在第{swipes}次拖动后找到{purpose}。")
                return current_view
            matrix = viewport_transform(previous, session.last_frame)
            if matrix is None:
                raise RuntimeError(f"搜索{purpose}时无法确认拖动方向，已停止移动。")

        moved_x, moved_y = _offset(matrix)
        length = hypot(moved_x, moved_y)
        if (not 0.97 <= matrix[0, 0] <= 1.03 or length > 1.55 * hypot(*delta)
                or (length > 18 and moved_x * delta[0] + moved_y * delta[1] <= 0)):
            raise RuntimeError(f"搜索{purpose}时地图出现异常缩放或反向位移。")
        position = (position[0] + moved_x, position[1] + moved_y)
        seen.append(position)
        if length < 14:
            blocked[direction] = position
            failures += 1
            goal = next(targets, None)
            if failures >= 3:
                raise RuntimeError(f"搜索{purpose}时连续拖动均未移动地图，可能已到边界。")
        else:
            failures = 0
            if hypot(goal[0] - position[0], goal[1] - position[1]) <= 50:
                goal = next(targets, None)

    raise RuntimeError(f"拖动地图{swipes}次后仍未找到{purpose}。")



def seek_landmark(session, view, predicate, *, purpose, world, preferred=None, reference=None, allow_reset=True):
    """先按已标定的世界坐标接近地标，再在地图上按画面补找。"""
    if view.screen != "map":
        raise RuntimeError(f"未确认屯田地图，无法寻找{purpose}。")
    if predicate(view):
        return view

    from farm_atlas import Atlas

    try:
        atlas = getattr(session, "_service_atlas", None)
        if atlas is None:
            atlas = Atlas(session)
            session._service_atlas = atlas
        position = atlas.locate(session.last_frame)
        if position is None and allow_reset:
            from farm_entry import return_to_farm_entrance

            view = return_to_farm_entrance(session, view)
            if predicate(view):
                return view
            position = atlas.locate(session.last_frame)
        if position is not None:
            view = atlas.goto(world, view, accept=predicate)
            if predicate(view):
                return view
    except RuntimeError as error:
        view = session.expect(
            lambda current: current.screen == "map",
            f"从地图地标定位回退时无法确认{purpose}所在地图。",
        )
        session.log(f"{purpose}地图定位中断，改用画面搜索。{error}")
    return seek(session, view, predicate, purpose=purpose, preferred=preferred, reference=reference)


def field_tool_exit_point(frame):
    """找播收工具旁颜色连续、没有按钮覆盖的草地。"""
    if frame is None or frame.shape[:2] != (540, 960):
        return None
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    turf = cv2.inRange(hsv, (35, 78, 125), (76, 218, 243))
    for y in (344, 315, 373, 223, 251, 390, 410, 294):
        for x in (118, 188, 260, 788, 852, 724, 651, 575, 355, 480, 44, 76, 900, 927):
            if (hypot(x - 480, y - 269) < 70 or (y >= 389 and 171 < x < 791)
                    or (x >= 850 and 114 <= y <= 224)):
                continue
            patch = turf[y - 12 : y + 13, x - 12 : x + 13]
            patch_hsv = hsv[y - 12 : y + 13, x - 12 : x + 13]
            if np.count_nonzero(patch) >= 0.98 * patch.size and np.std(patch_hsv[:, :, 0]) <= 4:
                return x, y
    return None


def dismiss_field_tool(session, view):
    if view.screen == "map":
        return view
    if view.screen not in ("seed", "sickle"):
        raise RuntimeError("只有确认小麦播种或镰刀工具时才能点草地返回。")
    point = field_tool_exit_point(session.last_frame)
    if point is None:
        raise RuntimeError("当前工具旁边没有识别到可用于返回地图的草地。")
    session.tap(point)
    result = session.expect(lambda each: each.screen in ("map", "building_upgrade"),
                            "关闭小麦工具后没有确认回到地图。")
    if result.screen == "building_upgrade":
        session.tap_control(result, "close", "误开建筑详情后未找到退出按钮。")
        result = session.expect(lambda each: each.screen == "map", "退出建筑详情后未确认屯田地图。")
    return result
