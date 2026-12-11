"""从实机推边记录估算边界、镜头响应与田格几何。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from farm_field_layout import left_lattice_cells, spacing


MODES = {"seed": "seed", "sow": "seed", "sickle": "sickle", "harvest": "sickle",
         "map": "map", "ordinary": "map"}
EDGES = {"left": (0, 1), "right": (0, -1), "top": (1, 1), "bottom": (1, -1)}
_DISPLACEMENT = 4.0
_MIN_QUIET_MS = 240
_MAX_LAST_GAP_MS = 120
_MIN_MARGIN = 12


def _finite(*values):
    return all(isinstance(x, (float, int)) and isfinite(x) for x in values)


def _percent(pixel, dimension):
    return round(100 * pixel / max(1, dimension - 1), 2) if pixel is not None else None


def _rows(row, axis, direction):
    observations = []
    for sample in row.get("samples", ()):
        t, dx, dy = (sample.get(key) for key in ("t_ms", "dx", "dy"))
        if sample.get("ok", True) and _finite(t, dx, dy):
            drift = (dx, dy)
            observations.append((t, direction * drift[axis], drift[1 - axis]))
    ordered = {entry[0]: entry for entry in observations}
    return sorted(ordered.values())


def analyze_trial(row):
    """关闭测试后仍保留绝对位移；阈值之间和无法配准的区间单列。"""
    mode = MODES.get(row.get("mode"))
    edge = row.get("edge")
    position = row.get("position", ())
    enter, park = row.get("t_enter_ms", 0), row.get("t_park_ms")
    info = {"mode": mode, "edge": edge, "position": position, "status": "unknown",
            "reason": row.get("reason", ""), "sample_count": 0}
    for key in ("photo", "baseline_photo", "trigger_photo", "settled_photo"):
        if key in row:
            info[key] = row[key]
    if row.get("invalid") or mode not in ("seed", "sickle") or edge not in EDGES:
        return info
    if len(position) != 2 or not _finite(*position, enter) or (
        park is not None and (not _finite(park) or park < enter)
    ):
        info["reason"] = "输入时间或探测坐标缺失"
        return info
    axis, direction = EDGES[edge]
    trace = _rows(row, axis, direction)
    info["sample_count"] = len(trace)
    before = [p for p in trace if p[0] <= enter]
    base_axis = median([p[1] for p in before]) if before else 0
    base_cross = median([p[2] for p in before]) if before else 0
    if before and max(abs(p[1] - base_axis) for p in before) > 2.5:
        info["reason"] = "进入边缘前镜头仍在移动"
        return info
    trace = [(t, signed - base_axis, cross - base_cross) for t, signed, cross in trace]
    end = park if park is not None else (trace[-1][0] if trace else enter)
    held = [p for p in trace if enter <= p[0] <= end]
    observed = [p for p in trace if enter <= p[0] <= end + 320]
    if not observed:
        info["reason"] = "探测期无有效配准帧"
        return info

    crossing = [p for p in observed if p[1] >= _DISPLACEMENT and abs(p[2]) <= 4 + .32 * p[1]]
    largest = max(p[1] for p in observed)
    if len(crossing) >= 2:
        onset = crossing[0][0]
        quiet = [t for t, value, _ in observed if t < onset and value <= 2]
        info.update(status="triggered", reason="", peak_px=round(largest, 2),
                    trigger_latency_ms=[round(max(0, max(quiet, default=enter) - enter)), round(onset - enter)])
        velocity = [
            (new[1] - old[1]) * 1000 / (new[0] - old[0])
            for old, new in zip(held, held[1:])
            if new[0] > onset and new[1] - old[1] >= 2 and new[0] - old[0] <= 250
            and abs(new[2] - old[2]) <= 4 + .32 * (new[1] - old[1])
        ]
        info["speed_px_s"] = round(median(velocity), 1) if velocity else None
        info["speed_intervals"] = len(velocity)
        tail = [p for p in trace if park is not None and p[0] >= park]
        for index in range(len(tail) - 2):
            stretch = tail[index:]
            if stretch[-1][0] - stretch[0][0] < 80:
                continue
            if max(x[1] for x in stretch) - min(x[1] for x in stretch) > 2:
                continue
            if max(x[2] for x in stretch) - min(x[2] for x in stretch) > 2:
                continue
            active_before = tail[index - 1][0] if index else park
            info["stop_latency_ms"] = [round(active_before - park), round(stretch[0][0] - park)]
            if held and park - held[-1][0] <= _MAX_LAST_GAP_MS:
                # 起用最后一张撤回前画面，保守包括撤回前到真正撤回之间的少量位移。
                info["upper_stop_drift_px"] = round(abs(stretch[-1][1] - held[-1][1]), 2)
            break
        return info

    enough = bool(len(held) >= 3 and held[-1][0] - enter >= _MIN_QUIET_MS
                  and end - held[-1][0] <= _MAX_LAST_GAP_MS)
    if enough and max(max(abs(p[1]), abs(p[2])) for p in observed) <= 2:
        info.update(status="stationary", reason="", observed_quiet_ms=round(held[-1][0] - enter))
    else:
        info["reason"] = ("停留或有效帧不足，未判定" if not enough
                          else "位移未达到重复同向触发条件，未判定")
    return info


def _median_range(values):
    return {"count": len(values), "median": round(median(values), 2),
            "min": round(min(values), 2), "max": round(max(values), 2)} if values else {"count": 0}


def _edge_budget(records, edge, dimensions):
    axis, _ = EDGES[edge]
    size = dimensions[axis]
    reverse = edge in ("right", "bottom")

    def depth(pixel):
        return size - 1 - pixel if reverse else pixel

    counts = defaultdict(Counter)
    for record in records:
        position = record["position"]
        if len(position) == 2 and _finite(*position) and 0 <= position[axis] < size:
            counts[tuple(position)][record["status"]] += 1
    triggers, quiet = [], []
    for position, group in counts.items():
        d = depth(position[axis])
        if group["triggered"] and not group["stationary"]:
            triggers.append((d, group["triggered"]))
        if group["stationary"] and not group["triggered"]:
            quiet.append((d, group["stationary"]))
    last_trigger = max((d for d, n in triggers), default=None)
    valid_quiet = [(d, n) for d, n in quiet if last_trigger is None or d > last_trigger]
    first_quiet = min((d for d, n in valid_quiet), default=None)
    quiet_repeat = min((d for d, n in valid_quiet if n >= 2), default=None)
    repeat_trigger = max((d for d, n in triggers if n >= 2), default=None)
    inconsistent = sum(
        bool(group["triggered"] and group["stationary"]) for group in counts.values()
    ) + sum(last_trigger is not None and d <= last_trigger for d, _ in quiet)
    drift = [r["upper_stop_drift_px"] for r in records if "upper_stop_drift_px" in r]
    margin = max(_MIN_MARGIN, ceil(max(drift) + _DISPLACEMENT)) if drift else _MIN_MARGIN
    point_groups = [
        {"position": list(position), "status_counts": dict(group)}
        for position, group in sorted(counts.items())
    ]
    bound = None if first_quiet is None else depth(first_quiet + margin)
    strong_bound = None if quiet_repeat is None else depth(quiet_repeat + margin)
    # 范围只引用曾测到静止的坐标。对正反各不足两次的触发区间保留临时记录。
    first_trigger_pixel = depth(last_trigger) if last_trigger is not None else None
    first_quiet_pixel = depth(first_quiet) if first_quiet is not None else None
    trigger_bracket = sorted((first_trigger_pixel, first_quiet_pixel)) if (
        first_trigger_pixel is not None and first_quiet_pixel is not None) else None
    return {
        "trial_count": len(records), "status_counts": dict(Counter(x["status"] for x in records)),
        "trial_positions": point_groups, "contradictory_positions": inconsistent,
        "outermost_stationary_px": first_quiet_pixel, "innermost_trigger_px": first_trigger_pixel,
        "trigger_bracket_px": trigger_bracket,
        "trigger_bracket_percent": [_percent(value, size) for value in trigger_bracket] if trigger_bracket else None,
        "bracket_repeated": (repeat_trigger is not None and repeat_trigger == last_trigger
                             and quiet_repeat is not None and quiet_repeat == first_quiet and not inconsistent),
        "repeated_trigger_bracket_px": sorted((depth(repeat_trigger), depth(quiet_repeat))) if (
            repeat_trigger is not None and quiet_repeat is not None and not inconsistent) else None,
        "recommended_margin_px": margin, "margin_based_on_stop_observation": bool(drift),
        "candidate_safe_bound_px": bound if bound is not None and 0 <= bound < size else None,
        "candidate_safe_bound_percent": _percent(bound, size) if bound is not None and 0 <= bound < size else None,
        "repeated_safe_bound_px": strong_bound if strong_bound is not None and
                                  0 <= strong_bound < size and not inconsistent else None,
        "latency_lower_ms": _median_range([r["trigger_latency_ms"][0] for r in records if "trigger_latency_ms" in r]),
        "latency_upper_ms": _median_range([r["trigger_latency_ms"][1] for r in records if "trigger_latency_ms" in r]),
        "speed_px_s": _median_range([r["speed_px_s"] for r in records if r.get("speed_px_s") is not None]),
        "stop_lower_ms": _median_range([r["stop_latency_ms"][0] for r in records if "stop_latency_ms" in r]),
        "stop_upper_ms": _median_range([r["stop_latency_ms"][1] for r in records if "stop_latency_ms" in r]),
        "stop_drift_upper_px": _median_range(drift),
    }


def _rect(edge_reports, key):
    left, top, right, bottom = (edge_reports[name][key] for name in ("left", "top", "right", "bottom"))
    if all(x is not None for x in (left, top, right, bottom)) and left < right and top < bottom:
        return [left, top, right, bottom]
    return None


def analyze_trials(rows, width=960, height=540):
    """给出各方向测得的开区间，四边无静止证据时不拼出安全矩形。"""
    examined = [analyze_trial(row) for row in rows]
    modes = {}
    for mode in ("seed", "sickle"):
        reports = {side: _edge_budget([r for r in examined if r["mode"] == mode and r["edge"] == side],
                                     side, (width, height)) for side in EDGES}
        modes[mode] = {"edges": reports, "candidate_safe_rect_px": _rect(reports, "candidate_safe_bound_px"),
                       "repeated_safe_rect_px": _rect(reports, "repeated_safe_bound_px")}
    intersection = {}
    for key in ("candidate_safe_rect_px", "repeated_safe_rect_px"):
        first, second = (modes[mode][key] for mode in ("seed", "sickle"))
        if first and second:
            l, t = max(first[0], second[0]), max(first[1], second[1])
            r, b = min(first[2], second[2]), min(first[3], second[3])
            intersection[key] = [l, t, r, b] if l < r and t < b else None
        else:
            intersection[key] = None
    for group in (*modes.values(), intersection):
        rectangle = group["candidate_safe_rect_px"]
        group["candidate_safe_rect_percent"] = [
            _percent(value, dimension) for value, dimension in zip(rectangle, (width, height, width, height))
        ] if rectangle else None
    return {"viewport_px": [width, height], "modes": modes, "overlap": intersection, "trials": examined,
            "basis": "同一触点下镜头内容相对基准图的像素位移",
            "rectangle_evidence": "矩形来自四边各自探测；斜向折返点和界面遮挡须用实际拖线另验。",
            "timing_evidence": "延迟以最后静止帧与首次有效运动帧夹出，无法核实时留空。"}


def _matrix(row, prefix=""):
    forward = row.get(prefix + "world_to_screen")
    backward = row.get(prefix + "screen_to_world")
    if forward is None and backward is None:
        return None
    raw = np.asarray(forward if forward is not None else backward, dtype=float)
    if raw.shape != (2, 3) or not np.isfinite(raw).all():
        return None
    if not .06 <= abs(float(np.linalg.det(raw[:, :2]))) <= 16:
        return None
    if forward is not None:
        return raw
    return np.linalg.inv(np.vstack((raw, (0, 0, 1))))[:2]


def _cell_values(matrix):
    points = np.asarray(list(left_lattice_cells()), dtype=float)
    cx, cy = points[0]
    nominal = spacing()
    delta = points - [cx, cy]
    coordinates = np.rint(np.column_stack(((delta[:, 0] + 2 * delta[:, 1]) / (2 * nominal),
                                             (-delta[:, 0] + 2 * delta[:, 1]) / (2 * nominal))))
    lattice = np.linalg.lstsq(np.column_stack((coordinates, np.ones(len(coordinates)))), points, rcond=None)[0]
    a, b = matrix[:, :2] @ lattice[0], matrix[:, :2] @ lattice[1]
    _, corners = next(iter(left_lattice_cells().values()))
    shape = corners @ matrix[:, :2].T
    pitch_x = abs(float(a[0] - b[0]))
    stagger = abs(float(a[0])) % pitch_x if pitch_x else 0
    return {"cell_width_px": round(float(np.ptp(shape[:, 0])), 2),
            "cell_height_px": round(float(np.ptp(shape[:, 1])), 2),
            "same_row_pitch_px": round(pitch_x, 2),
            "next_row_pitch_px": round(float(abs(a[1] + b[1]) / 2), 2),
            "next_row_stagger_px": round(min(stagger, pitch_x - stagger), 2),
            "pixel_scale": round(float(np.linalg.norm(matrix[:, 0])), 4),
            "horizontal_row_tilt_px": round(float(abs(a[1] - b[1])), 3)}


def _load_photo(directory, name):
    if not name or not directory:
        return None
    path = Path(directory) / name
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR) if path.is_file() else None


def screen_geometry(frame, anchor=None):
    """仅用一张截图内同类田格中心的相对位移，避开绝对地图配准误差。"""
    from farm_vision import FarmVision

    view = FarmVision().inspect(frame)
    candidates = []
    for feature, points in (("empty_cell_centers", view.empty), ("harvest_markers", view.ready)):
        if anchor is not None:
            points = [point for point in points if abs(point[0] - anchor[0]) <= 410
                      and abs(point[1] - anchor[1]) <= 280]
        if len(points) < 5:
            continue
        points = np.asarray(points, dtype=float)
        delta = (points[:, None, :] - points[None, :, :]).reshape(-1, 2)
        dx, dy = delta.T
        neighbors = (18 <= dx) & (dx <= 69) & (.42 * dx <= abs(dy)) & (abs(dy) <= .60 * dx)
        steps = delta[neighbors]
        for center in sorted(set(tuple(map(int, v)) for v in steps)):
            positive = steps[(abs(steps[:, 0] - center[0]) <= 2) &
                             (abs(steps[:, 1] - abs(center[1])) <= 2)]
            negative = steps[(abs(steps[:, 0] - center[0]) <= 2) &
                             (abs(steps[:, 1] + abs(center[1])) <= 2)]
            if min(len(positive), len(negative)) < 3:
                continue
            left, right = np.median(negative, axis=0), np.median(positive, axis=0)
            base_pitch = left[0] + right[0]
            row_steps = dx[(abs(dy) <= 2) & (abs(dx - base_pitch) <= 4)]
            if len(row_steps) < 3:
                continue
            candidates.append(((min(len(positive), len(negative)), len(row_steps), -base_pitch),
                               feature, left, right, row_steps))
    if not candidates:
        return None
    _, feature, left, right, row_steps = max(candidates, key=lambda x: x[0])
    pitch = float(np.median(row_steps))
    row_step = float((right[1] - left[1]) / 2)
    value = {"cell_width_px": round(pitch, 2), "cell_height_px": round(2*row_step, 2),
             "same_row_pitch_px": round(pitch, 2), "next_row_pitch_px": round(row_step, 2),
             "next_row_stagger_px": round(float(min(left[0], right[0])), 2),
             "pixel_scale": round(pitch / _cell_values(np.eye(2, 3))["same_row_pitch_px"], 4),
             "source": feature, "independent_same_row_pairs": len(row_steps),
             "diagonal_steps_px": [left.tolist(), right.tolist()],
             "extent_basis": "普通田相接菱形格网的占位宽高，区别于发光边框。"}
    if anchor is not None and view.screen == "seed":
        x, y = map(round, anchor)
        half_x, half_y = round(.58 * pitch), round(1.25 * row_step)
        left_px, top_px, right_px, bottom_px = x-half_x, y-half_y, x+half_x+1, y+half_y+1
        if 0 <= left_px < right_px <= frame.shape[1] and 0 <= top_px < bottom_px <= frame.shape[0]:
            hsv = cv2.cvtColor(frame[top_px:bottom_px, left_px:right_px], cv2.COLOR_BGR2HSV)
            bright = cv2.inRange(hsv, (19, 76, 215), (39, 255, 255))
            _, _, stats, _ = cv2.connectedComponentsWithStats(bright)
            matches = []
            for l, t, w, h, area in stats[1:]:
                if .60 * pitch <= w < pitch and row_step <= h < 2.15 * row_step and area > w:
                    if abs(l + w/2 - half_x) <= 7 and abs(t + h/2 - half_y) <= 5:
                        matches.append((area, w, h))
            if matches:
                _, w, h = max(matches)
                value["selected_glow_width_px"], value["selected_glow_height_px"] = int(w), int(h)
    return value


def fit_tool_geometry(rows, width=960, height=540, *, photos_dir=None):
    """解析登记斜轴的投影和开工具前后红框或黄框位置，缺姿态的输入不参与求值。"""
    center = np.asarray([(width - 1) / 2, (height - 1) / 2])
    result = []
    for row in rows:
        before, matrix = _matrix(row, "map_"), _matrix(row)
        mode = MODES.get(row.get("mode"))
        if mode is None or row.get("invalid"):
            continue
        record = {"mode": mode, "placement": row.get("placement"), "photo": row.get("photo")}
        if matrix is not None:
            record.update(_cell_values(matrix))
            record["geometry_source"] = "registered_pose"
        anchor, selected = row.get("anchor_world"), row.get("selected_point")
        observed_map = row.get("map_selected_point")
        directory = row.get("photo_directory", photos_dir)
        if directory is not None:
            record["photo_directory"] = str(directory)
        photo, map_photo = (_load_photo(directory, row.get(key)) for key in ("photo", "map_photo"))
        own_geometry = screen_geometry(photo, selected) if photo is not None else None
        map_geometry = screen_geometry(map_photo, observed_map) if map_photo is not None else None
        if own_geometry is not None:
            record.update(own_geometry)
            record["geometry_source"] = "screen_spacing"
        if observed_map is not None and selected is not None and len(observed_map) == len(selected) == 2:
            if _finite(*observed_map, *selected):
                record["map_anchor_observed_px"] = list(observed_map)
                record["anchor_observed_px"] = list(selected)
                record["recenter_observed_px"] = (np.asarray(selected) - observed_map).round(2).tolist()
                record["anchor_offset_from_view_center_px"] = (np.asarray(selected) - center).round(2).tolist()
        if map_geometry is not None:
            record["map_screen_geometry"] = map_geometry
        if own_geometry is not None and map_geometry is not None:
            record["open_zoom_ratio"] = round(own_geometry["same_row_pitch_px"] / map_geometry["same_row_pitch_px"], 4)
            record["zoom_source"] = "paired_screen_spacing"
        if matrix is not None and anchor is not None and len(anchor) == 2 and _finite(*anchor):
            at = matrix @ (*anchor, 1)
            record["projected_anchor_px"] = at.round(2).tolist()
            if "anchor_offset_from_view_center_px" not in record:
                record["anchor_offset_from_view_center_px"] = (at - center).round(2).tolist()
            if selected is not None and len(selected) == 2 and _finite(*selected):
                residual = float(np.linalg.norm(at - selected))
                record["anchor_match_error_px"] = round(residual, 2)
                record["anchor_observed_px"] = list(selected)
                if residual > 12:
                    record["anchor_valid"] = False
                else:
                    record["anchor_valid"] = True
            if before is not None:
                record["map_anchor_px"] = (before @ (*anchor, 1)).round(2).tolist()
                if "open_zoom_ratio" not in record:
                    record["open_zoom_ratio"] = round(record["pixel_scale"] / float(np.linalg.norm(before[:, 0])), 4)
                    record["zoom_source"] = "registered_pose"
        if row.get("hud") is not None:
            record["hud"] = row["hud"]
        result.append(record)
    aggregates = {}
    for mode in ("map", "seed", "sickle"):
        eligible = [r for r in result if r["mode"] == mode and (r.get("anchor_valid") is not False
                    or r.get("geometry_source") == "screen_spacing")]
        if mode == "map":
            eligible.extend(r["map_screen_geometry"] for r in result if "map_screen_geometry" in r)
        keys = ("cell_width_px", "cell_height_px", "same_row_pitch_px",
                "next_row_pitch_px", "next_row_stagger_px", "pixel_scale", "open_zoom_ratio")
        aggregates[mode] = {key: _median_range([row[key] for row in eligible if key in row]) for key in keys}
    return {"geometry": aggregates, "frames": result, "basis": "普通田登记点拟合后按实拍变换投影"}


_ORDER = ("left", "top", "right", "bottom")
_COLORS = {"triggered": (78, 139, 255), "stationary": (236, 200, 89),
           "unknown": (149, 163, 173), "confirmed": (128, 218, 120),
           "provisional": (231, 192, 133)}
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _edge_line(canvas, side, coord, color, dashed):
    height, width = canvas.shape[:2]
    along = height if EDGES[side][0] == 0 else width
    for start in range(0, along, 18 if dashed else along):
        end = min(along - 1, start + 10) if dashed else along - 1
        points = ((coord, start), (coord, end)) if EDGES[side][0] == 0 else ((start, coord), (end, coord))
        cv2.line(canvas, *points, color, 2 if not dashed else 1, cv2.LINE_AA)


def draw_safe_overlay(frame, report, mode):
    """叠加实测直线和留白边界，不把未测的四边连成矩形。"""
    mode = MODES.get(mode, mode)
    height, width = frame.shape[:2]
    if (width, height) != tuple(report["viewport_px"]):
        raise ValueError("叠加图的原图分辨率与推边试验不匹配。")
    measurements = report["modes"].get(mode, {})
    edges = measurements.get("edges", {})
    rectangle = measurements.get("repeated_safe_rect_px")
    candidate = measurements.get("candidate_safe_rect_px")
    main = frame.copy()
    if rectangle or candidate:
        l, t, r, b = rectangle or candidate
        color = _COLORS["confirmed" if rectangle else "provisional"]
        tint = main.copy()
        cv2.rectangle(tint, (l, t), (r, b), color, -1)
        main = cv2.addWeighted(tint, .14, main, .86, 0)
    for side in _ORDER:
        edge = edges.get(side, {})
        for key, style, dash in (("innermost_trigger_px", "triggered", True),
                                 ("outermost_stationary_px", "stationary", True),
                                 ("repeated_safe_bound_px", "confirmed", False)):
            if (coord := edge.get(key)) is not None:
                _edge_line(main, side, round(coord), _COLORS[style], dash)
        if (edge.get("repeated_safe_bound_px") is None
                and (coord := edge.get("candidate_safe_bound_px")) is not None):
            _edge_line(main, side, round(coord), _COLORS["provisional"], True)
        for item in edge.get("trial_positions", ()):
            stats = item["status_counts"]
            if stats.get("triggered", 0) and stats.get("stationary", 0):
                key = "unknown"
            else:
                key = max(("triggered", "stationary", "unknown"), key=lambda k: stats.get(k, 0))
            point = tuple(map(round, item["position"]))
            cv2.circle(main, point, 6, (18, 20, 22), -1, cv2.LINE_AA)
            cv2.circle(main, point, 4, _COLORS[key], -1, cv2.LINE_AA)
    blank = np.full((height, 294, 3), (34, 38, 44), dtype=np.uint8)
    panel = np.concatenate((main, blank), axis=1)
    x = width + 14

    def caption(label, y, *, color=(235, 240, 244), size=.43):
        cv2.putText(panel, label, (x, y), _FONT, size, color, 1, cv2.LINE_AA)

    caption({"seed": "SOWING TOOL", "sickle": "HARVEST TOOL", "map": "MAP VIEW"}.get(mode, mode), 26, size=.65)
    caption(f"Original game pixels: {width} x {height}", 46)
    caption("Dashed lines project the probes", 69)
    caption("Reference only between tested points", 86)
    for index, side in enumerate(_ORDER):
        edge = edges.get(side, {})
        high = edge.get("innermost_trigger_px")
        low = edge.get("outermost_stationary_px")
        safe = edge.get("repeated_safe_bound_px")
        preliminary = edge.get("candidate_safe_bound_px")
        axis = "X" if EDGES[side][0] == 0 else "Y"
        y = 117 + index * 65
        caption(f"{side.upper():<6} {axis}   {edge.get('trial_count', 0)} attempts", y, size=.52)
        caption(f"Trigger {high if high is not None else '--'}   Quiet {low if low is not None else '--'}", y+18)
        if safe is not None:
            caption(f"Inward bound {safe} px (repeated quiet)", y+36, color=_COLORS["confirmed"])
        elif preliminary is not None:
            caption(f"Inward bound {preliminary} px (tentative)", y+36, color=_COLORS["provisional"])
        else:
            caption("Inward bound unresolved", y+36, color=_COLORS["unknown"])
    if rectangle or candidate:
        rect = rectangle or candidate
        caption("Four-side working envelope", 399, color=_COLORS["confirmed"] if rectangle else _COLORS["provisional"])
        caption(str(rect), 418)
    else:
        caption("Four-side envelope unresolved", 399, color=_COLORS["unknown"])
    for j, (label, color) in enumerate((
        ("orange / recorded trigger", "triggered"), ("cyan / recorded quiet", "stationary"),
        ("green / inward from repeated quiet", "confirmed"), ("gray / uncertain probe", "unknown"),
    )):
        caption(label, 454 + j * 17, color=_COLORS[color])
    return panel


def write_safe_overlay(path, frame, report, mode):
    out = Path(path)
    rendered = draw_safe_overlay(frame, report, mode)
    ok, png = cv2.imencode(".png", rendered)
    if not ok:
        raise OSError("无法保存实测安全范围叠加图。")
    png.tofile(out)
    return out


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, nargs="+", default=[])
    parser.add_argument("--geometry", type=Path, nargs="+", default=[])
    parser.add_argument("--run", action="append", type=Path, default=[],
                        help="读这个目录下全部推边与田格配准记录，可重复传入。")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overlay-photo", action="append", default=[], metavar="MODE=PNG")
    parser.add_argument("--overlay-dir", type=Path)
    args = parser.parse_args()
    trials = args.trials + [folder / "边缘逐步实测.jsonl" for folder in args.run
                            if (folder / "边缘逐步实测.jsonl").is_file()]
    geometry = args.geometry + [folder / "工具与田格几何.jsonl" for folder in args.run
                                if (folder / "工具与田格几何.jsonl").is_file()]
    data = analyze_trials([row for item in dict.fromkeys(trials) for row in read_jsonl(item)])
    if geometry:
        data["tool_geometry"] = fit_tool_geometry([
            {**row, "photo_directory": item.parent} for item in dict.fromkeys(geometry) for row in read_jsonl(item)
        ])
    if args.overlay_photo:
        destination = args.overlay_dir or args.output.parent
        destination.mkdir(parents=True, exist_ok=True)
        for mapping in args.overlay_photo:
            mode, sep, source = mapping.partition("=")
            if not sep or mode not in MODES:
                parser.error("--overlay-photo 需要输入 seed=播种.png、sickle=收割.png 或 map=全景.png")
            file = Path(source)
            frame = cv2.imdecode(np.fromfile(file, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise OSError(f"无法打开实测图 {file}")
            write_safe_overlay(destination / f"{mode}_安全范围.png", frame, data, mode)
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
