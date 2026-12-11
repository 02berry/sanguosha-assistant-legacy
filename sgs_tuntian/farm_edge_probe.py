"""使用经校验的横向镜头移动继续一笔收割。默认独立实测选项。"""

from math import hypot
from time import monotonic

import cv2
import numpy as np

from farm_camera import viewport_transform
from farm_plot_motion import field_route, safe_screen, tool_point


def _frame(session):
    with session.current_plot_operation.measure("edge_capture"):
        frame = session.emulator.frame()
    frame.flags.writeable = False
    return frame


def edge_destination(projection, remaining, cursor):
    """只探测开工具前已登记成熟、开工具后在横向边缘的格。"""
    candidates = []
    for site in remaining:
        x, y = projection @ (*site, 1)
        if not 102 <= y <= 405:
            continue
        direction = -1 if -125 <= x < 59 and y >= 209 else (1 if 902 < x <= 1085 else 0)
        if direction:
            edge = 947 if direction > 0 else 13, min(379, max(209 if direction < 0 else 107, round(y)))
            candidates.append((direction, edge, site))
    if not candidates:
        return None
    directions = {-1: sum(direction < 0 for direction, _, _ in candidates),
                   1: sum(direction > 0 for direction, _, _ in candidates)}
    direction, edge, target = min(candidates, key=lambda choice: (
        -directions[choice[0]], hypot(choice[1][0] - cursor[0], choice[1][1] - cursor[1]),
    ))
    return direction, edge, target


def _fixed_destination(projection, target):
    """固定路线只为下一格移动镜头，不跳到另一段可见的田。"""
    x, y = projection @ (*target, 1)
    if tool_point((x, y)):
        return None
    if x < 59 or (x < 340 and 98 <= y <= 207):
        return (-1, 0), (13, round(np.clip(y - 24, 210, 379))), target
    if x > 902:
        return (1, 0), (947, round(np.clip(y - 24, 104, 379))), target
    if y < 98:
        return (0, -1), (round(np.clip(x, 353, 812)), 18), target
    if y > 382:
        return (0, 1), (round(np.clip(x, 202, 785)), 522), target
    return None


def _held_field(session, frame, witness, tool_screen="sickle", *, geometry_only=False):
    if not geometry_only:
        screen = session.vision.inspect(frame).screen
        if screen in ("map", tool_screen):
            return True
        if screen != "unknown":
            return False
    if witness is None:
        return False
    # 手指持镰刀时，正常大镰刀栏和地图角标同时消失。头像的高频纹理仍应原位，
    # 背景明亮程度保持和操作前相同；接下来的配准另查地图几何，不能只凭当前未知页继续。
    rect = np.abs(frame[19:73, 23:84].astype(np.int16) - witness[19:73, 23:84])
    if np.mean(rect.max(axis=2) <= 16) < .86:
        return False
    area = frame[95:424, 61:916]
    old = witness[95:424, 61:916]
    current_light = float(np.quantile(area.max(axis=2), .76))
    prior_light = float(np.quantile(old.max(axis=2), .76))
    return current_light >= .91 * prior_light and current_light >= 175


def _relocate(session, reference, frame, projection, cursor, *, limit, axis=(1, 0)):
    operation = session.current_plot_operation
    with operation.measure("edge_calibration"):
        relative = viewport_transform(reference, frame, scale_bounds=(.975, 1.025))
        if relative is None:
            atlas = getattr(session, "_harvest_atlas", None)
            absolute = atlas.locate(frame) if atlas is not None else None
            if absolute is None:
                return None
            current = cv2.invertAffineTransform(absolute)
            relative = current @ np.vstack((cv2.invertAffineTransform(projection), (0., 0., 1.)))
            if abs(float(relative[0, 0]) - 1) > .026:
                return None
    dx, dy = relative @ (*cursor, 1) - cursor
    movement, across = (dx, dy) if axis[0] else (dy, dx)
    if abs(across) > 25 or abs(movement) > limit:
        return None
    joined = relative @ np.vstack((projection, (0., 0., 1.)))
    return joined, float(movement)


def _move(session, start, end, deadline, *, dwell=.048):
    steps = max(1, round(hypot(end[0] - start[0], end[1] - start[1]) / 18))
    for index in range(1, steps + 1):
        session.wait(.014)
        if monotonic() >= deadline:
            return False
        fraction = index / steps
        point = tuple(round(a + (b - a) * fraction) for a, b in zip(start, end))
        session.emulator.touch_move(*point)
    if dwell:
        session.wait(dwell)
    return monotonic() < deadline


def _continue_gentle(session, attempt, before, projection, sites, next_path, last, frames,
                     deadline, tool_screen, safe_motion):
    """触点到达左右近边后立即向内撤，让相机动作受一个短脉冲限制。"""
    from itertools import takewhile

    trace = attempt.edge
    if not next_path:
        return (), frames
    destination = _fixed_destination(projection, next_path[0])
    if not destination or not destination[0][0]:
        trace["result"] = "下一格需纵向跟随或不在当前安全横扫范围，抬手补位"
        return (), frames
    axis, edge, target = destination
    direction = axis[0]
    if not 98 <= projection[1] @ (*target, 1) <= 382:
        trace["result"] = "单纯横移无法把下一格带入作业窗口，抬手补位"
        return (), frames
    trace.update(direction="right" if direction > 0 else "left", initial_target=target,
                 start_pointer=last, mode="gentle")
    reference, pointer = before, last
    total = 0.
    for index, distance_from_edge in enumerate((49, 32, 17), 1):
        trigger = (959 - distance_from_edge if direction > 0 else distance_from_edge, edge[1])
        parking = (min(795, trigger[0] - 115) if direction > 0 else max(164, trigger[0] + 115), trigger[1])
        if hypot(trigger[0] - pointer[0], trigger[1] - pointer[1]) > 220:
            trace["result"] = "最终田格离近边过远，抬手补位"
            return (), frames
        if safe_motion is not None and (
            not safe_motion(projection, pointer, trigger, axis, reference)
            or not safe_motion(projection, trigger, parking, axis, reference)
        ):
            trace["result"] = "推边或离边路线可能触及本区以外的田格，抬手"
            return (), frames
        if not _move(session, pointer, trigger, deadline, dwell=0):
            trace["result"] = "触点到达边缘前超时，抬手"
            return (), frames
        session.wait(.037)
        session.emulator.touch_move(*parking)
        session.wait(.085)
        settled = _frame(session)
        frames[f"edge_gentle_{index}"] = settled
        trace.update(pointer=trigger, parked=parking)
        if not _held_field(session, settled, reference, tool_screen, geometry_only=True):
            trace["result"] = "短推边后的画面未核实，抬手"
            return (), frames
        update = _relocate(session, reference, settled, projection, parking, limit=118, axis=axis)
        if update is None:
            trace["frames"].append(None)
            trace["result"] = "短推边后无法确认小幅平移，已撤入并抬手"
            return (), frames
        projection, movement = update
        trace["frames"].append(round(movement, 1))
        total += movement
        reference, pointer = settled, parking
        if direction * total > 8 or abs(total) > 118:
            trace["result"] = "短推边方向或总幅度超出校验，抬手"
            return (), frames
        if direction * total <= -11:
            attempt.edge_receipt = reference, projection
            trace["camera_shift_verified"] = True
            break
        if monotonic() >= deadline:
            break
    if not trace["camera_shift_verified"]:
        trace["result"] = "短推边未核实镜头移动，抬手补位"
        return (), frames
    display = safe_screen(sites, projection)
    continuation = tuple(takewhile(display.__contains__, next_path))
    if not continuation:
        trace["result"] = "镜头已小幅跟随，下一格尚不可操作，抬手补位"
        return (), frames
    first = display[continuation[0]]
    if hypot(first[0] - pointer[0], first[1] - pointer[1]) > 185 or (
            safe_motion is not None and not safe_motion(projection, pointer, first, (0, 0), reference)):
        trace["result"] = "短推边后的接续线未通过安全检查，抬手补位"
        return (), frames
    trace.update(world_to_screen=projection.tolist(), first_new_point=first, first_visible_target=continuation[0])
    extra = []
    for site in continuation:
        point = display[site]
        if not _move(session, pointer, point, deadline):
            break
        extra.append(site)
        pointer = point
    trace["extra_path"] = extra
    trace["extra_screen_path"] = [display[site] for site in extra]
    trace["result"] = "原触点小幅跟随并续扫" if extra else "镜头小幅跟随已核实，未确认续扫落点"
    return tuple(extra), frames


def continue_field(session, attempt, tool, tool_projection, sites, spacing, last, initial_touched, eligible,
                   *, tool_screen="sickle", safe_motion=None, fixed_route=None):
    """同一触点推边与续扫。播种还会先校验边缘移动是否经过其它计划的田。"""
    trace = attempt.edge = {"result": "", "frames": [], "camera_shift_verified": False}
    frames = {}
    deadline = monotonic() + 4.15
    remaining = set(attempt.planned) - set(initial_touched)
    next_path = fixed_route[len(initial_touched):] if fixed_route is not None else ()
    if not remaining:
        trace["result"] = "第一笔固定视角已覆盖可用目标"
        return (), frames

    before = _frame(session)
    frames["edge_01_before"] = before
    if not _held_field(session, before, tool, tool_screen, geometry_only=fixed_route is not None):
        trace["result"] = "手势中看到未经确认的页面，立即抬手"
        return (), frames
    tracked = _relocate(session, tool, before, tool_projection, last, limit=14)
    if tracked is None:
        trace["result"] = "按住后第一帧与工具前校准不一致，立即抬手"
        return (), frames
    start_projection, _ = tracked
    if fixed_route is not None and getattr(session, "fixed_gentle_edge", False):
        return _continue_gentle(session, attempt, before, start_projection, sites, next_path, last, frames,
                                deadline, tool_screen, safe_motion)
    if fixed_route is None:
        destination = edge_destination(start_projection, remaining, last)
    else:
        destination = _fixed_destination(start_projection, next_path[0]) if next_path else None
    if destination is None:
        trace["result"] = "没有已核实可滚动的路径边缘目标"
        return (), frames
    direction, edge, lead = destination
    if fixed_route is None:
        # 推边指针先擦过目标上方；镜头跟随后才收取该格。
        edge = edge[0], max(210 if direction < 0 else 104, edge[1] - 24)
        axis = (direction, 0)
    else:
        axis = direction
    sign = axis[0] or axis[1]
    if hypot(edge[0] - last[0], edge[1] - last[1]) > 370:
        trace["result"] = "最后一格离边缘探针超过370像素"
        return (), frames
    directions = {(-1, 0): "left", (1, 0): "right", (0, -1): "up", (0, 1): "down"}
    trace.update(direction=directions[axis], initial_target=lead, pointer=edge, start_pointer=last)
    if safe_motion is not None and not safe_motion(start_projection, last, edge, direction, before):
        trace["result"] = "推边线或可能跟随区间覆盖其它作物计划田位"
        return (), frames
    if not _move(session, last, edge, deadline):
        trace["result"] = "推边尚未结束，达到本次保持时限"
        return (), frames

    update = None
    for index in range(6):
        session.wait(.14)
        shifted = _frame(session)
        frames[f"edge_02_{index+1}"] = shifted
        if not _held_field(session, shifted, before, tool_screen, geometry_only=fixed_route is not None):
            trace["result"] = "推进屏边期间农田画面消失，抬手"
            return (), frames
        update = _relocate(session, before, shifted, start_projection, edge, limit=225, axis=axis)
        trace["frames"].append(None if update is None else round(update[1], 1))
        if update is not None and sign * update[1] < -18:
            break
        if monotonic() >= deadline:
            break
    if update is None or sign * update[1] >= -18:
        trace["result"] = "未在时限内核对到同向的镜头跟随，抬手"
        return (), frames
    trace["camera_shift_verified"] = True
    shifted_projection, _ = update
    attempt.edge_receipt = shifted, shifted_projection
    # 立即离开会滚动的外圈。实机左移第一帧172像素，原864停靠点仍会多滚约184像素。
    lead_x, lead_y = map(round, shifted_projection @ (*lead, 1))
    parking = ((max(215, min(741, lead_x)), edge[1]) if axis[0]
               else (edge[0], max(135, min(372, lead_y))))
    if fixed_route is not None and safe_motion is not None and not safe_motion(
            shifted_projection, edge, parking, (0, 0), shifted):
        trace["result"] = "离边停靠线经过计划外田位，立即抬手"
        return (), frames
    session.wait(0)
    session.emulator.touch_move(*parking)
    trace["parked"] = parking
    projection, reference = shifted_projection, shifted
    settled = False
    for index in range(3):
        session.wait(.12)
        stopped = _frame(session)
        frames[f"edge_03_{index+1}"] = stopped
        if not _held_field(session, stopped, shifted, tool_screen, geometry_only=fixed_route is not None):
            trace["result"] = "推边进入未经确认的页面，立即抬手"
            return (), frames
        update = _relocate(session, reference, stopped, projection, parking, limit=230, axis=axis)
        if update is None:
            trace["result"] = "离边后定位失效，立即抬手"
            return (), frames
        projection, movement = update
        reference = stopped
        trace.setdefault("inward_frames", []).append(round(movement, 1))
        attempt.edge_receipt = reference, projection
        if abs(movement) < 8:
            settled = True
            break
        if monotonic() >= deadline:
            break
    if not settled:
        trace["result"] = "镜头持续移动，抬手等下一笔"
        return (), frames

    display = safe_screen(sites, projection)
    if fixed_route is not None:
        from itertools import takewhile
        continuation = tuple(takewhile(display.__contains__, next_path))
        if not continuation:
            trace["result"] = "镜头已移动，但下一固定格仍不在安全窗口"
            return (), frames
        first = continuation[0]
    else:
        targets = {site for site in remaining & display.keys() if eligible(reference, site, display[site])}
        if not targets:
            trace["result"] = "已跟到新的镜头，但原定目标的场上状态有待核实"
            return (), frames
        first = min(targets, key=lambda site: hypot(display[site][0] - parking[0], display[site][1] - parking[1]))
    distance = hypot(display[first][0] - parking[0], display[first][1] - parking[1])
    if distance > 245 or not tool_point(display[first]):
        trace["result"] = "新目标未进入可可靠持续的作业范围"
        return (), frames
    if safe_motion is not None:
        if fixed_route is None:
            display = {site: point for site, point in display.items() if site in targets}
        if not safe_motion(projection, parking, display[first], 0, reference):
            trace["result"] = "新镜头至续扫起点之间存在其它计划田位"
            return (), frames
    if fixed_route is None:
        continuation = field_route(display, first, targets, spacing=spacing)[:7]
    trace["world_to_screen"] = projection.tolist()
    trace["first_visible_target"] = first
    trace["first_new_point"] = display[first]
    previous, extra = parking, []
    for site in continuation:
        point = display[site]
        if not _move(session, previous, point, deadline):
            break
        extra.append(site)
        previous = point
    trace["result"] = "按住续扫已验证新视角" if extra else "已读新视角，未在时限内续扫"
    trace["extra_path"] = list(extra)
    trace["extra_screen_path"] = [display[cell] for cell in extra]
    attempt.edge_receipt = reference, projection
    return tuple(extra), frames


continue_harvest = continue_field

