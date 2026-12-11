"""按旧全景格心、开工具后的实拍比例和界面遮挡评估屯田候选摆放。"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from itertools import product
import json
from math import dist
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from farm_atlas import _hud_mask
from farm_field_layout import regions, spacing
from farm_orchard_grid import FIELD_WORLD_CENTER, _FIELD_WORLD_ZOOM, plots as fruit_cells
from farm_plot_motion import field_route, tool_point


ROOT = Path(__file__).resolve().parent
TOOL_CENTER = (480, 269)
# 实拍田格工具画面独立配准得到0.4480～0.4491，单位为世界像素/逻辑屏像素。
TOOL_SCALE = .4486
FRUIT_SCALE = .585
MAP_SCALE = .49975
PLANS = {
    "current": "Current registered fields",
    "rectangle": "Strict rectangle: 23 x 4",
    "compact": "Compact rectangle: four corners removed",
    "zoned": "Two staggered production zones",
}
HUD = cv2.erode(_hud_mask(), np.ones((9, 9), np.uint8))


def _basis(point, origin, pitch):
    x, y = point[0] - origin[0], point[1] - origin[1]
    return round((x * .5 + y) / pitch), round((y - x * .5) / pitch)


def _world(cell, origin, pitch):
    u, v = cell
    return round(origin[0] + (u - v) * pitch), round(origin[1] + (u + v) * pitch * .5)


def proposals():
    """候选都保留右侧的6×6、原黄金田及固定果园，只评价左田位置变化。"""
    left, right = regions()
    origin = left.plots[0]
    existing = set(left.plots)
    # 当前布局已经是11×8带4格续行。严格矩形必须使用整数因子23×4。
    strict = tuple(product(range(-6, 17), range(2, 6)))
    remove = {(0, 0), (0, 7), (11, 0), (11, 7)}
    compact = tuple(cell for cell in product(range(12), range(8)) if cell not in remove)
    # 分区之间空一斜行，形成独立长短作物区。该布置只供比较，不批准移动。
    zones = tuple(product(range(-1, 5), range(8))) + tuple(product(range(6, 11), range(8)))
    zones += tuple((11, col) for col in range(2, 6))
    fruit = fruit_cells((*FIELD_WORLD_CENTER, _FIELD_WORLD_ZOOM))
    common = {
        "right": tuple(sorted(set(right.plots) - set(right.large_plots))),
        "gold": right.large_plots,
        "orchard": tuple(fruit.values()),
    }
    versions = {"current": tuple(sorted(existing))}
    # 保留与原登记格几何相同的位置。这样坐标小数四舍五入不会造成虚假搬迁。
    snap = {_basis(point, origin, spacing()): point for point in existing}
    for name, cells in (("rectangle", strict), ("compact", compact), ("zoned", zones)):
        versions[name] = tuple(snap.get(cell, _world(cell, origin, spacing())) for cell in cells)
    assert all(len(one) == len(set(one)) == 92 for one in versions.values())
    return {name: {"left": shape, **common} for name, shape in versions.items()}


def _map_visible(center, point, harvest, *, large=False, fruit=False):
    x, y = _project(point, center, MAP_SCALE)
    if not (46 <= x <= 914 and 98 <= y <= 426 and HUD[y, x]):
        return False
    if not harvest:
        return True
    offset = 36 if fruit else spacing() * (.83 if large else .59)
    mark = y - round(offset / MAP_SCALE)
    return 88 <= mark <= 449 and not (x < 314 and mark < 134 or x < 342 and 139 <= mark <= 201)


def _project(point, anchor, scale):
    return tuple(round(center + (value - origin) / scale)
                 for center, value, origin in zip(TOOL_CENTER, point, anchor))


def _safe(point, anchor, scale, action, fruit):
    x, y = _project(point, anchor, scale)
    if fruit:
        return 47 <= x <= 915 and 101 <= y <= 394 and not (x < 341 and y <= 207)
    return tool_point((x, y))


def _touch_cuts(points, *, scale, pitch, action, field, anchor_dx=0, anchor_dy=0):
    """贪心选择可触达的边缘黄框，运行与游戏相同的相邻格蛇形规划器。"""
    known = set(points)
    pending, choices = set(points), []
    while pending:
        previews = []
        for anchor in sorted(pending):
            shifted = anchor[0] + anchor_dx, anchor[1] + anchor_dy
            visible = {point for point in known if _safe(point, shifted, scale, action, field == "orchard")}
            if anchor not in visible:
                continue
            edge = sum(.70 * pitch < abs(other[0] - anchor[0]) < 1.28 * pitch
                       and abs(abs(other[1] - anchor[1]) - abs(other[0] - anchor[0]) * .5) < 5
                       for other in known) < 4
            previews.append((len(pending & visible), edge, anchor, visible, shifted))
        best = None
        for _, is_edge, anchor, visible, shifted in sorted(previews, key=lambda item: item[:3], reverse=True)[:12]:
            display = {point: _project(point, shifted, scale) for point in visible}
            path = field_route(display, anchor, pending, spacing=pitch)
            touched = set(path) & pending
            length = sum(dist(display[a], display[b]) for a, b in zip(path, path[1:]))
            score = (len(touched), is_edge, -length)
            if best is None or score > best[0]:
                best = score, path, touched, length, shifted, anchor
        if best is None or not best[2]:
            break
        _, path, touched, length, shifted, anchor = best
        pending -= touched
        choices.append({"anchor_world": anchor, "after_tool_center_world": shifted, "target_world": sorted(touched),
                        "route_world": path, "covered": len(touched), "path_screen_px": round(length, 2)})
    return choices, pending


def _wall_clock_coefficients():
    """从可复核手势的路径与阶段耗时估算。小样本只用于方案比较。"""
    samples = defaultdict(list)
    for entry in sorted((ROOT / "test_temp/v2_motion").glob("*/operation.json")):
        row = json.loads(entry.read_text(encoding="utf-8-sig"))
        operation = row.get("operation", {})
        path = operation.get("path", ())
        parts = operation.get("timing_ms", {})
        elapsed, hand = operation.get("elapsed_ms"), parts.get("gesture")
        if row.get("tempo") != "normal" or len(path) < 5 or not elapsed or not hand or not row.get("confirmed"):
            continue
        length = sum(dist(a, b) for a, b in zip(path, path[1:])) / TOOL_SCALE
        samples[row["action"]].append({"seconds_per_px": hand / 1000 / length,
                                     "non_gesture_seconds": max(0, (elapsed - hand) / 1000),
                                     "proof": entry.relative_to(ROOT).as_posix()})
    return {
        action: {"seconds_per_px": median(row["seconds_per_px"] for row in rows),
                 "non_gesture_seconds": median(row["non_gesture_seconds"] for row in rows),
                 "samples": rows}
        for action, rows in samples.items()
    }


def _navigation_cost():
    samples = []
    trace = ROOT / "test_temp/v22_fields/02_normal/trace.jsonl"
    if trace.is_file():
        for index, line in enumerate(trace.read_text(encoding="utf-8-sig").splitlines(), 1):
            row = json.loads(line)
            if row.get("type") == "camera_move" and row.get("progress") and row.get("elapsed_ms"):
                samples.append({"seconds": row["elapsed_ms"] / 1000, "reference": f"{trace.relative_to(ROOT)}:{index}"})
    return {"median_successful_pan_seconds": median(row["seconds"] for row in samples) if samples else None,
            "samples": samples}


def _layout_conflicts(points, field):
    """只计算已登记田和果园的几何冲突。完整可放置地带没有校准。"""
    def overlaps(left, right, guard):
        return sum(any(abs(a[0] - b[0]) + 2 * abs(a[1] - b[1]) < guard for b in right) for a in left)

    left = points[field]
    return {"right": overlaps(left, points["right"], spacing() * .95),
            "gold": overlaps(left, points["gold"], spacing() * 1.55),
            "orchard": overlaps(left, points["orchard"], spacing() * 1.37)}


def evaluate(versions):
    coefficients = _wall_clock_coefficients()
    coefficients["camera"] = _navigation_cost()
    rows, routes = [], {}
    for version, fields in versions.items():
        conflicts = _layout_conflicts(fields, "left")
        for zone, points in fields.items():
            pitch = 83 * _FIELD_WORLD_ZOOM if zone == "orchard" else spacing()
            nominal = FRUIT_SCALE if zone == "orchard" else TOOL_SCALE
            for action in ("sow", "harvest"):
                evidence = coefficients.get(action, {})
                for label, factor, dx, dy in (("nominal", 1, 0, 0), ("zoom_in_10pct", .9, 0, 0),
                                               ("center_shift", 1, -20, 12)):
                    scale = nominal * factor
                    cuts, remaining = _touch_cuts(points, scale=scale, pitch=pitch, action=action,
                                                  field=zone, anchor_dx=dx, anchor_dy=dy)
                    line = sum(x["path_screen_px"] for x in cuts)
                    count = sum(x["covered"] for x in cuts)
                    first = max((x["covered"] for x in cuts), default=0)
                    # 区内相邻手势开工具即自动移镜。此下界不含进入田区的长距离导航。
                    between = sum(a["after_tool_center_world"] != b["after_tool_center_world"]
                                  for a, b in zip(cuts, cuts[1:]))
                    additional = sum(not _map_visible(a["after_tool_center_world"], b["anchor_world"],
                                                      action == "harvest", large=zone == "gold", fruit=zone == "orchard")
                                     for a, b in zip(cuts, cuts[1:]))
                    estimate = (len(cuts) * evidence["non_gesture_seconds"] + line * evidence["seconds_per_px"]
                                if zone in ("left", "right") and evidence else None)
                    pan_seconds = coefficients["camera"]["median_successful_pan_seconds"]
                    complete_estimate = estimate + additional * pan_seconds if estimate is not None and pan_seconds else None
                    rows.append({"layout": version, "region": zone, "action": action, "assumption": label,
                                 "world_per_screen": round(scale, 4), "registered_plots": len(points),
                                 "map_single_view_max": max(sum(_map_visible(anchor, point, action == "harvest",
                                                                           large=zone == "gold",
                                                                           fruit=zone == "orchard")
                                                               for point in points) for anchor in points),
                                 "best_single_tool_cover": first, "total_touch_cover": count,
                                 "coverage_pct": round(100 * count / len(points), 2),
                                 "hands": len(cuts), "tool_recenters": between,
                                 "extra_map_pan_lower_bound_within_region": additional,
                                 "total_route_px": round(line, 2),
                                 "estimated_seconds_excl_map_navigation": round(estimate, 2) if estimate is not None else None,
                                 "estimated_seconds_from_first_valid_anchor": (
                                     round(complete_estimate, 2) if complete_estimate is not None else None),
                                 "known_conflict_right": conflicts["right"] if zone == "left" else 0,
                                 "known_conflict_gold": conflicts["gold"] if zone == "left" else 0,
                                 "known_conflict_orchard": conflicts["orchard"] if zone == "left" else 0})
                    if label == "nominal":
                        routes[f"{version}/{zone}/{action}"] = {"batches": cuts, "unreachable": sorted(remaining)}
    return rows, routes, coefficients


def _paint(versions, rows, routes):
    canvas = np.full((1040, 1550, 3), (243, 248, 248), dtype=np.uint8)
    colours = {"left": (71, 122, 91), "right": (147, 124, 67), "gold": (65, 177, 221), "orchard": (164, 101, 95)}
    route_colors = ((30, 76, 183), (183, 88, 26), (122, 51, 135), (43, 139, 172), (141, 79, 33))
    pointset = [p for fields in versions.values() for points in fields.values() for p in points]
    min_x, max_x = min(p[0] for p in pointset), max(p[0] for p in pointset)
    min_y, max_y = min(p[1] for p in pointset), max(p[1] for p in pointset)
    ratio = min(650 / (max_x - min_x), 334 / (max_y - min_y))
    title_font = cv2.FONT_HERSHEY_DUPLEX
    cv2.putText(canvas, "Tuntian V2.2  /  field layout, world coordinates", (36, 45), title_font,
                .93, (35, 54, 47), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Common scale. Grid coordinates in CSV. Colored routes show separate held harvest gestures.",
                (39, 75), cv2.FONT_HERSHEY_SIMPLEX, .54, (55, 75, 66), 1, cv2.LINE_AA)
    for index, (name, fields) in enumerate(versions.items()):
        ox, oy = 38 + (index % 2) * 768, 102 + (index // 2) * 445
        cv2.rectangle(canvas, (ox - 10, oy), (ox + 716, oy + 424), (226, 236, 232), 1, cv2.LINE_AA)
        cv2.putText(canvas, PLANS[name], (ox + 4, oy + 32), title_font, .65, (35, 54, 47), 1, cv2.LINE_AA)

        def project(p):
            return ox + 16 + round((p[0] - min_x) * ratio), oy + 58 + round((p[1] - min_y) * ratio)

        for field, points in fields.items():
            pitch = (83 * _FIELD_WORLD_ZOOM if field in ("orchard", "gold") else spacing()) * ratio
            dx, dy = round(pitch * .88), round(pitch * .44)
            for site in points:
                x, y = project(site)
                polygon = np.array(((x - dx, y), (x, y - dy), (x + dx, y), (x, y + dy)))
                cv2.fillConvexPoly(canvas, polygon, colours[field], cv2.LINE_AA)
                cv2.polylines(canvas, [polygon], True, (228, 244, 237), 1, cv2.LINE_AA)
        for k, line in enumerate(routes[f"{name}/left/harvest"]["batches"]):
            path = np.array([project(p) for p in line["route_world"]])
            colour = route_colors[k % len(route_colors)]
            if len(path) > 1:
                cv2.polylines(canvas, [path], False, colour, 2, cv2.LINE_AA)
            cv2.circle(canvas, project(line["anchor_world"]), 5, (247, 248, 246), -1, cv2.LINE_AA)
            cv2.circle(canvas, project(line["anchor_world"]), 5, colour, 2, cv2.LINE_AA)
        measure = next(row for row in rows if (row["layout"], row["region"], row["action"], row["assumption"])
                       == (name, "left", "harvest", "nominal"))
        details = (f"Left: {measure['total_touch_cover']}/92 in {measure['hands']} gestures"
                   f" | {measure['total_route_px']:.0f} px | estimate {measure['estimated_seconds_excl_map_navigation']} s")
        cv2.putText(canvas, details, (ox + 6, oy + 409), cv2.FONT_HERSHEY_SIMPLEX,
                    .48, (55, 75, 66), 1, cv2.LINE_AA)
    for index, (field, label) in enumerate((("left", "Left land"), ("right", "Right land"), ("gold", "Golden plot"),
                                           ("orchard", "Orchard"))):
        x = 39 + 181 * index
        cv2.rectangle(canvas, (x, 1010), (x + 12, 1022), colours[field], -1)
        cv2.putText(canvas, label, (x + 20, 1022), cv2.FONT_HERSHEY_SIMPLEX, .54, (55, 75, 66), 1, cv2.LINE_AA)
    return canvas


def write_layout(output):
    output.mkdir(parents=True, exist_ok=True)
    versions = proposals()
    rows, routes, coefficients = evaluate(versions)
    with (output / "布局覆盖量化.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output / "布局田格坐标.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("layout", "region", "cell", "world_x", "world_y", "moved_from_current"))
        for version, fields in versions.items():
            for field, points in fields.items():
                for order, (x, y) in enumerate(points, 1):
                    writer.writerow((version, field, order, x, y, (x, y) not in versions["current"][field]))
    (output / "布局路径和耗时基准.json").write_text(
        json.dumps({"routes": routes, "wall_clock_basis": coefficients}, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    cv2.imencode(".png", _paint(versions, rows, routes))[1].tofile(output / "土地布局候选.png")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "test_temp/v22_model")
    arguments = parser.parse_args()
    write_layout(arguments.output)
