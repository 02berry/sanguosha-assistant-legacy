
"""离线计算屯田固定安全窗、两片等量水平布局及蛇形扫线。"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
from dataclasses import dataclass
import json
from math import ceil, hypot
from pathlib import Path

import cv2
import numpy as np

from farm_fixed_wheat_plan import sites_by_index
from farm_world_ledger import WorldLedger


FRAME = (960, 540)
Cell = tuple[int, int]
Rect = tuple[float, float, float, float]


@dataclass(frozen=True)
class Tool:
    name: str
    safe: Rect
    tile: tuple[float, float]
    anchor: tuple[float, float]
    pitch: tuple[float, float, float]
    hud: tuple[Rect, ...]
    full_tile_in_safe: bool = True

    def project(self, cell: Cell, parity: int) -> tuple[float, float]:
        col, row = cell
        across, down, offset = self.pitch
        stagger = (row + parity) % 2 - parity
        return self.anchor[0] + across * col + offset * stagger, self.anchor[1] + down * row

    def edges(self, point):
        x, y = point
        w, h = self.tile
        return ((x - w/2, y), (x, y-h/2), (x+w/2, y), (x, y+h/2))

    def accepts(self, point):
        x, y = point
        w, h = self.tile
        inset_x, inset_y = (w/2,h/2) if self.full_tile_in_safe else (0,0)
        if not (self.safe[0]+inset_x <= x <= self.safe[2]-inset_x
                and self.safe[1]+inset_y <= y <= self.safe[3]-inset_y
                and w/2 <= x <= FRAME[0]-w/2 and h/2 <= y <= FRAME[1]-h/2):
            return False
        return all(_outside_diamond(point, self.tile, rect) for rect in self.hud)

    def connects(self, first, last):
        return all(not _segment_enters(first, last, rect) for rect in self.hud)


def _rect(values):
    left, top, right, bottom = map(float, values)
    if not (0 <= left < right <= FRAME[0] and 0 <= top < bottom <= FRAME[1]):
        raise ValueError(f"屏幕矩形越界或宽高无效 {values}")
    return left, top, right, bottom


def _read_tools(datasets, *, full_tile_in_safe=True):
    tools = []
    for name in ("seed", "sickle"):
        if name not in datasets:
            raise ValueError(f"缺少 {name} 工具的实测参数")
        raw = datasets[name]
        w, h = map(float, raw["tile"])
        if "safe" in raw:
            safe = _rect(raw["safe"])
        else:
            l, t, r, b = _rect(raw["edge_safe"])
            ml, mt, mr, mb = map(float, raw.get("margin", (0, 0, 0, 0)))
            if min(ml, mt, mr, mb) < 0:
                raise ValueError("安全余量不能为负。")
            safe = _rect((l+ml, t+mt, r-mr, b-mb))
        pitch = tuple(map(float, raw.get("pitch", (w, h/2, w/2))))
        if min(w, h, *pitch) <= 0 or pitch[2] >= pitch[0]:
            raise ValueError(f"{name} 田格或交错间距无效。")
        anchors = raw.get("anchors", [raw["anchor"]] if "anchor" in raw else [])
        if not anchors:
            raise ValueError(f"缺少 {name} 开工具后的起手格锚点。")
        for index, sample in enumerate(anchors, 1):
            x, y = map(float, sample)
            if not (0 <= x <= FRAME[0] and 0 <= y <= FRAME[1]):
                raise ValueError(f"{name} 起手锚点超出屏幕。")
            label = name if len(anchors) == 1 else f"{name}_{index}"
            tools.append(Tool(label, safe, (w, h), (x, y), pitch,
                              tuple(_rect(h) for h in raw.get("hud", ())),
                              full_tile_in_safe=full_tile_in_safe))
    return tools


def _outside_diamond(point, tile, rect):
    """轴对齐遮挡与菱形的精确交叉判定，允许外切。"""
    x, y = point
    w, h = tile
    l, t, r, b = rect
    dx = max(l - x, 0, x - r)
    dy = max(t - y, 0, y - b)
    return 2 * dx / w + 2 * dy / h >= 1.


def _segment_enters(first, last, rect):
    """检查格心线单笔是否穿过游戏界面的矩形屏蔽物。"""
    low, high = 0., 1.
    for a, b, lo, hi in zip(first, last, rect[:2], rect[2:]):
        d = b-a
        if not d:
            if not lo <= a <= hi:
                return False
            continue
        p, q = sorted(((lo-a)/d, (hi-a)/d))
        low, high = max(low, p), min(high, q)
        if low > high:
            return False
    return True


def _lattice(tools, parity):
    across = ceil(FRAME[0] / min(t.pitch[0] for t in tools)) + 2
    down = ceil(FRAME[1] / min(t.pitch[1] for t in tools)) + 2
    available = set()
    for row in range(-down, down+1):
        for col in range(-across, across+1):
            point = col, row
            if all(t.accepts(t.project(point, parity)) for t in tools):
                available.add(point)
    if (0, 0) not in available:
        return set()
    return set(_graph(available, (0, 0), parity, tools)[0])


def _neighbors(cell, parity):
    x, y = cell
    stagger = (y+parity) % 2
    yield x-1, y
    yield x+1, y
    for dy in (-1, 1):
        yield x, y+dy
        yield x + (1 if stagger else -1), y+dy


def _graph(available, start, parity, tools):
    parents = {start: None}
    distance = {start: 0}
    queue = deque((start,))
    while queue:
        cell = queue.popleft()
        for neighbor in _neighbors(cell, parity):
            if neighbor not in available or neighbor in parents:
                continue
            if not all(tool.connects(tool.project(cell, parity), tool.project(neighbor, parity)) for tool in tools):
                continue
            parents[neighbor] = cell
            distance[neighbor] = distance[cell] + 1
            queue.append(neighbor)
    return parents, distance


def _path(cells, parity, tools):
    groups = defaultdict(list)
    for cell in cells:
        groups[cell[1]].append(cell)
    rows = [sorted(values) for _, values in sorted(groups.items())]
    parents, distance = _graph(cells, (0, 0), parity, tools)
    options = []
    for oriented in (rows, rows[::-1]):
        for backwards in (False, True):
            sweep = [cell for i, row in enumerate(oriented)
                     for cell in (row[::-1] if bool(i % 2) != backwards else row)]
            start = sweep[0]
            if start not in distance:
                continue
            parts = list(zip(sweep, sweep[1:]))
            if any(b not in set(_neighbors(a, parity)) or
                   not all(t.connects(t.project(a, parity), t.project(b, parity)) for t in tools)
                   for a, b in parts):
                continue
            lead = []
            while start is not None:
                lead.append(start)
                start = parents[start]
            path = (*lead[::-1], *sweep[1:])
            length = sum(hypot(*(np.subtract(tools[0].project(a, parity), tools[0].project(b, parity))))
                         for a, b in zip(path, path[1:]))
            options.append((length, len(lead)-1, path))
    return min(options) if options else None


def _best_horizontal(eligible, parity, tools):
    """逐行动态规划，保留触达起手格的一笔横扫最大组合。"""
    if not eligible:
        return 0, ()
    by_row = defaultdict(list)
    for col, row in eligible:
        by_row[row].append(col)
    states = {}
    previous_row = min(by_row)-1
    best = (0, ())
    for row, columns in sorted(by_row.items()):
        if row != previous_row+1:
            states.clear()
        entries = {}
        columns.sort()

        def record(key, count, parts):
            if key not in entries or count > entries[key][0]:
                entries[key] = count, parts

        for start_index, start_col in enumerate(columns):
            for end_index in range(start_index, len(columns)):
                end_col = columns[end_index]
                if end_col-start_col != end_index-start_index:
                    break
                end_cell = end_col, row
                if end_index > start_index and not all(
                    tool.connects(tool.project((end_col-1,row),parity),tool.project(end_cell,parity))
                    for tool in tools
                ):
                    break
                tiles = end_index-start_index+1
                contains = row==0 and start_col<=0<=end_col
                segment = (row,start_col,end_col)
                for direction in (-1, 1):
                    begin, end = ((start_col,row),end_cell) if direction>0 else (end_cell,(start_col,row))
                    record((end,direction,contains),tiles,(segment,))
                    for neighbor in _neighbors(begin,parity):
                        if neighbor[1] != previous_row:
                            continue
                        if not all(tool.connects(tool.project(neighbor,parity),tool.project(begin,parity))
                                   for tool in tools):
                            continue
                        for included in (False,True):
                            previous = states.get((neighbor,-direction,included))
                            if previous is not None:
                                count, parts = previous
                                record((end,direction,contains or included),tiles+count,(*parts,segment))
        candidate = max((value for (_,_,seen), value in entries.items() if seen),default=(0,()))
        if candidate[0] > best[0]:
            best = candidate
        states, previous_row = entries,row
    return best


def _horizontal_capacity(eligible, parity, tools):
    return _best_horizontal(eligible,parity,tools)[0]


def _from_row_segments(segments, parity, tools):
    cells = frozenset((col,row) for row, start, stop in segments for col in range(start,stop+1))
    path = _path(cells,parity,tools) if cells else None
    if path is None:
        return None
    length, lead_count, trail = path
    return (_minimum_margin(cells,parity,tools),length,lead_count,cells,parity,(0,-segments[0][0]),trail)


def _profile_candidates(count, max_rows):
    for rows in range(1, min(count, max_rows)+1):
        common, extra = divmod(count, rows)
        if common < 1:
            continue
        orders = [list(range(rows)), list(reversed(range(rows))),
                  sorted(range(rows), key=lambda i: (abs(i-(rows-1)/2), i)),
                  sorted(range(rows), key=lambda i: (i % 2, i)),
                  sorted(range(rows), key=lambda i: (1-i % 2, i))]
        for extras in {tuple(sorted(order[:extra])) for order in orders}:
            for align in (0, 1):
                lengths = [common + (index in extras) for index in range(rows)]
                # 两种短行端点都检查，让交错时最长的横扫仍有相邻折返。
                lines = [tuple(range(align if n == common and extra else 0,
                                     (align if n == common and extra else 0) + n))
                         for n in lengths]
                yield tuple(tuple((col, row) for col in line) for row, line in enumerate(lines))


def _minimum_margin(cells, parity, tools):
    values = []
    for tool in tools:
        l, t, r, b = tool.safe
        hw, hh = (n/2 for n in tool.tile) if tool.full_tile_in_safe else (0,0)
        for site in cells:
            x, y = tool.project(site, parity)
            values.append(min(x-l-hw, r-x-hw, y-t-hh, b-y-hh))
    return min(values)


def _candidates(count, eligible, tools, *, max_rows):
    fits = {}
    for shape in _profile_candidates(count, max_rows):
        raw = tuple(cell for row in shape for cell in row)
        for col, row in raw:
            shifted = frozenset((a-col, b-row) for a, b in raw)
            parity = row % 2
            if shifted <= eligible[parity]:
                key = len(shape), tuple(len(row) for row in shape)
                # 先按边缘净距粗筛，每一类再校验完整扫线，保留不同锚点备选。
                margin = _minimum_margin(shifted, parity, tools)
                fits.setdefault(key, []).append((margin, parity, shifted, (col, row)))
    results = []
    for variants in fits.values():
        valid = []
        # 同一规格的所有合格锚点都存在，保守优先余量最大的点，再选最短首段。
        for margin, parity, cells, anchor in sorted(variants, key=lambda a: -a[0]):
            path = _path(cells, parity, tools)
            if path is None:
                continue
            length, lead_count, trail = path
            valid.append((margin, length, lead_count, cells, parity, anchor, trail))
            if len(valid) >= 5:
                break
        if valid:
            results.append(min(valid, key=lambda result: (-result[0], result[1], result[2])))
    return sorted(results, key=lambda result: (-result[0], result[1], result[2]))


def _existing_layout(tools):
    source = tuple((u, v) for u, v in sites_by_index())
    fixed = {(u - (u+v)//2, u+v) for u, v in source}
    best = None
    for col, row in fixed:
        cells = frozenset((a-col, b-row) for a, b in fixed)
        parity = row % 2
        accepted = {cell for cell in cells if all(t.accepts(t.project(cell, parity)) for t in tools)}
        reachable = set(_graph(accepted, (0, 0), parity, tools)[0]) if (0, 0) in accepted else set()
        score = len(reachable), len(accepted), _minimum_margin(cells, parity, tools)
        if best is None or score > best[0]:
            best = score, cells, parity, accepted, reachable
    _, cells, parity, accepted, reachable = best
    return {
        "total": len(cells), "safe": len(accepted), "reachable": len(reachable), "parity": parity,
        "cells": sorted(cells), "safe_cells": sorted(accepted), "reachable_cells": sorted(reachable),
    }


def _landmark(cells, parity, tools, large, *, near=(0,0), excluded=(), preferred_side=None):
    """在田块边缘外为一格水面和四格粮仓分别预留空位。"""
    low_x, high_x = min(x for x, _ in cells), max(x for x, _ in cells)
    low_y, high_y = min(y for _, y in cells), max(y for _, y in cells)
    offsets = ((c, r) for r in range(low_y-6, high_y+1) for c in range(low_x-5, high_x+6))
    forbidden = set(cells) | set(excluded)
    choices = []
    for col, row in offsets:
        middle = col + (1 if (row+parity) % 2 else 0)
        footprint = ((col, row), (middle-1, row+1), (middle, row+1), (col, row+2)) if large else ((col,row),)
        if any(cell in forbidden for cell in footprint):
            continue
        behind = max(y for _, y in footprint) <= low_y-3
        left = max(x for x, _ in footprint) <= low_x-2
        right = min(x for x, _ in footprint) >= high_x+2
        if not (behind or left or right):
            continue
        side = "left" if left else "right" if right else "back"
        projected = {t.name: [t.project(cell, parity) for cell in footprint] for t in tools}
        visible = all(
            5+t.tile[0]/2 <= x <= FRAME[0]-5-t.tile[0]/2
            and 5+t.tile[1]/2 <= y <= FRAME[1]-5-t.tile[1]/2
            and all(_outside_diamond((x,y), t.tile, h) for h in t.hud)
            for t in tools for x,y in projected[t.name]
        )
        if not (large or visible):
            continue
        # 一格水面用于识别起手一侧，粮仓侧重反侧开阔空地与点击居中。
        distance = 2*abs(col-near[0])+abs(row-near[1])
        score = (preferred_side is not None and side != preferred_side,
                 not visible, distance, not behind, row, col)
        choices.append((score, {"area": len(footprint), "placement": side,
                                "cells": footprint,"projected": projected,
                                "visible_in_tool_view": visible,
                                "role": "active_click_to_center" if large else "passive_visual",
                                "building_silhouette_verified": False}))
    return min(choices,key=lambda option: option[0])[1] if choices else None


def _row_export(cells):
    by_row = defaultdict(list)
    for col, row in sorted(cells, key=lambda c: (c[1], c[0])):
        by_row[row].append(col)
    return [{"row_number": number, "row_offset": row, "columns": cols, "tiles": len(cols)}
            for number, (row, cols) in enumerate(sorted(by_row.items()), 1)]


def _placement(cells, parity, landmarks):
    def x_half(cell):
        col,row=cell
        return 2*col+(row+parity)%2-parity

    left=min(x_half(cell) for cell in cells)
    top=min(row for _,row in cells)
    return {
        "horizontal_unit": "半个同行中心间距",
        "vertical_unit": "相邻水平行的中心间距",
        "origin": "x=0 取整片最左的田格中心，y=0 取第一行中心",
        "rows": [{"row":item["row_number"], "x_start":x_half((min(item["columns"]),item["row_offset"]))-left,
                  "y":item["row_offset"]-top, "count":item["tiles"], "x_step":2}
                 for item in _row_export(cells)],
        "opening": {"x":-left,"y":-top},
        "landmarks": {name:[{"x":x_half(cell)-left,"y":cell[1]-top} for cell in entry["cells"]]
                      for name,entry in landmarks.items() if entry is not None},
        "pair_spacing": "各片同规格，沿同行方向并排时，相邻外缘至少空出一个完整田格宽度。",
    }


def _export_candidate(candidate, tools, include_landmarks=False):
    margin, length, repeat, cells, parity, anchor, trail = candidate
    rows = _row_export(cells)
    value = {"total": len(cells), "parity": parity, "rows": rows,
             "rows_spec": [row["tiles"] for row in rows],
             "opening_anchor_row_col": [anchor[1]+1, sorted(c for c, r in cells if r==0).index(0)+1],
             "border_margin_px": round(margin, 2), "path_length_px_first_mode": round(length, 2),
             "entry_transit_steps": repeat, "route": list(trail), "cells": sorted(cells),
             "projected": {t.name: [t.project(cell, parity) for cell in trail] for t in tools}}
    if include_landmarks:
        near = trail[repeat]
        water = _landmark(cells, parity, tools, False, near=near)
        opposite = {"left":"right","right":"left","back": "right"}
        side = opposite[water["placement"]] if water else "right"
        storage = _landmark(cells, parity, tools, True, near=near,
                            excluded=water["cells"] if water else (), preferred_side=side)
        landmarks = {"decoration_1": water, "warehouse_4": storage}
        value.update(landmarks)
        value["placement"] = _placement(cells, parity, landmarks)
    return value


def solve(data):
    boundary = data.get("boundary_model", "full")
    if boundary not in {"full","cursor"}:
        raise ValueError("boundary_model 只能取 full 或 cursor。")
    tools = _read_tools(data["modes"], full_tile_in_safe=boundary=="full")
    actual_inventory = sum(tile.kind == "ordinary" for tile in WorldLedger().geometry.values())
    ordinary = int(data.get("ordinary", actual_inventory))
    if ordinary <= 0 or ordinary > actual_inventory:
        raise ValueError(f"普通田库存必须在当前登记的 1–{actual_inventory} 之间。")
    plot_count = int(data.get("plots",2))
    if plot_count not in (2,3):
        raise ValueError("两片或三片等规格农田可做比较。")
    eligible = {parity: _lattice(tools, parity) for parity in (0,1)}
    # 实际两阶段的共同几何容量。非矩形容量包含边角槽位，不是整齐种植建议。
    raw_capacity = max(map(len, eligible.values()))
    unrestricted = [_best_horizontal(eligible[parity],parity,tools) for parity in (0,1)]
    horizontal_capacity = max(item[0] for item in unrestricted)
    max_rows = max((max(y for _,y in e)-min(y for _,y in e)+1 for e in eligible.values() if e), default=0)
    candidates = []
    target = min(horizontal_capacity, ordinary//plot_count)
    for count in range(target, 0, -1):
        candidates = _candidates(count, eligible, tools, max_rows=max_rows)
        if candidates:
            break
    unrestricted_shapes = [_from_row_segments(segments,parity,tools)
                           for parity,(count,segments) in enumerate(unrestricted) if count==horizontal_capacity]
    unrestricted_shapes = [shape for shape in unrestricted_shapes if shape is not None]
    all_rows = max(unrestricted_shapes,key=lambda shape: (shape[0],-shape[1]),default=None)
    if all_rows is not None and len(all_rows[3]) <= ordinary//plot_count:
        profile = _row_export(all_rows[3])
        widths = [row["tiles"] for row in profile]
        starts = [min(row["columns"]) for row in profile]
        ends = [max(row["columns"]) for row in profile]
        compact = max(widths)-min(widths)<=1 and max(starts)-min(starts)<=1 and max(ends)-min(ends)<=1
        if compact and (not candidates or len(all_rows[3]) > len(candidates[0][3])
                        or len(all_rows[3]) == len(candidates[0][3]) and all_rows[0] > candidates[0][0]):
            candidates.insert(0,all_rows)
    projections = [{"name": t.name, "safe": t.safe, "tile": t.tile, "anchor": t.anchor,
               "pitch": t.pitch, "hud": t.hud} for t in tools]
    by_mode = {}
    for mode in ("seed","sickle"):
        relevant = [tool for tool in tools if tool.name.startswith(mode)]
        visible = {parity: _lattice(relevant,parity) for parity in (0,1)}
        by_mode[mode] = {
            "geometry_capacity_upper_bound": max(map(len,visible.values())),
            "row_serpentine_capacity": max(_horizontal_capacity(visible[p],p,relevant) for p in (0,1)),
            "current_oblique_safe": _existing_layout(relevant)["safe"],
        }
    return {
        "inventory_ordinary": ordinary, "inventory_golden_excluded": sum(t.kind=="golden" for t in WorldLedger().geometry.values()),
        "plot_count": plot_count, "equal_target_per_field": ordinary//plot_count,
        "two_equal_target_per_field": ordinary//2, "geometry_capacity_upper_bound": raw_capacity,
        "unrestricted_row_serpentine_capacity": horizontal_capacity,
        "unrestricted_row_candidate": _export_candidate(all_rows,tools) if all_rows is not None else None,
        "boundary_model": boundary,
        "basis": ("整块田格均在防移镜安全窗内。" if boundary=="full" else "所有操作格心与折返线在防移镜安全窗内，田格辐角可伸出防移镜窗。")
                 + "完整田格须入画且无HUD覆盖，路径不穿HUD。",
        "input_provenance": data.get("provenance"), "modes": projections, "individual_modes": by_mode,
        "current_oblique": _existing_layout(tools),
        "recommendation": _export_candidate(candidates[0], tools, True) if candidates else None,
        "candidates": [_export_candidate(item, tools) for item in candidates[:8]],
        "unused_ordinary": ordinary - plot_count * len(candidates[0][3]) if candidates else ordinary,
    }



def _label(image, words, at, size=.57, color=(224, 240, 234)):
    cv2.putText(image, words, at, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def _polygon(image, vertices, fill, line):
    points = np.rint(vertices).astype(np.int32)
    cv2.fillConvexPoly(image, points, fill, cv2.LINE_AA)
    cv2.polylines(image, (points,), True, line, 1, cv2.LINE_AA)


def _screen_model(tool, cells, parity, *, accepted, route=(), decoration=None, title):
    canvas = np.full((FRAME[1], FRAME[0], 3), (29, 39, 37), dtype=np.uint8)
    l, t, r, b = map(round, tool.safe)
    cv2.rectangle(canvas, (l,t), (r,b), (43, 62, 50), -1)
    cv2.rectangle(canvas, (l,t), (r,b), (97, 219, 157), 2)
    for a,b,c,d in map(lambda h: tuple(map(round,h)), tool.hud):
        cv2.rectangle(canvas, (a,b), (c,d), (79, 52, 80), -1)
    for cell in cells:
        point = tool.project(cell, parity)
        match = cell in accepted
        _polygon(canvas, tool.edges(point), (69, 115, 66) if match else (71, 63, 123),
                 (135, 207, 139) if match else (127, 100, 202))
    if decoration:
        for cell in decoration:
            point = tool.project(cell, parity)
            _polygon(canvas, tool.edges(point), (50, 153, 216), (147, 222, 253))
    projected = [tuple(map(round,tool.project(tuple(cell),parity))) for cell in route]
    for index, (a,b) in enumerate(zip(projected,projected[1:]), 1):
        if a == b:
            continue
        if index % 3 == 0:
            cv2.arrowedLine(canvas, a, b, (194, 244, 248), 1, cv2.LINE_AA, tipLength=.20)
        else:
            cv2.line(canvas, a,b, (194, 244, 248), 1, cv2.LINE_AA)
    if projected:
        cv2.circle(canvas, projected[0], 7, (113, 255, 222), -1, cv2.LINE_AA)
        cv2.circle(canvas, projected[-1], 5, (73, 174, 255), -1, cv2.LINE_AA)
    else:
        cv2.circle(canvas, tuple(map(round,tool.anchor)), 6, (113, 255, 222), -1, cv2.LINE_AA)
    banner = np.full((48, FRAME[0], 3), (21, 32, 31), dtype=np.uint8)
    _label(banner, title, (14, 22), .62)
    _label(banner, f"Tool {tool.name}  |  Green: safe cell  |  Purple: HUD  |  Red: unsafe cell", (14,40), .43)
    return np.vstack((banner, canvas))


def _blueprint(candidate, tool, plot_count):
    cells = tuple(map(tuple, candidate["cells"]))
    parity = candidate["parity"]
    route = candidate["route"]
    deco = candidate.get("decoration_1")
    warehouse = candidate.get("warehouse_4")
    reference = {c: np.asarray(tool.project(c, parity), dtype=float) for c in cells}
    water_cells = deco["cells"] if deco else ()
    granary_cells = warehouse["cells"] if warehouse else ()
    for cell in (*water_cells,*granary_cells):
        cell = tuple(cell)
        reference[cell] = np.asarray(tool.project(cell, parity), dtype=float)
    extremes = np.asarray(list(reference.values()))
    low, high = extremes.min(0), extremes.max(0)
    sx, sy = high - low + tool.tile
    # 用一致网格比例绘制互不相交的区域，实际可用地形留待核验。
    gap = tool.pitch[0]
    total_w = plot_count*sx + (plot_count-1)*gap
    scale = min(1., 1390/total_w, 515/sy)
    w, h = (max(950, round(total_w*scale) + 155), max(330, round(sy*scale) + 157))
    img = np.full((h,w,3),(27,43,40),dtype=np.uint8)
    _label(img,f"{plot_count} identical wheat plots  |  placement schematic",(29,30),.78)
    _label(img,f"Rows: {' / '.join(map(str,candidate['rows_spec']))}  |  "
               f"Opening tile: row {candidate['opening_anchor_row_col'][0]}, "
               f"col {candidate['opening_anchor_row_col'][1]}",(29,57),.57)
    half_w,half_h = (amount*scale/2 for amount in tool.tile)
    left = (w-total_w*scale)/2 + half_w
    def xy(cell, plot):
        x,y=(reference[tuple(cell)]-low)*scale
        return int(round(x+left+plot*(sx+gap)*scale)), int(round(y+103+half_h))
    for plot in range(plot_count):
        for cx, cy in cells:
            x,y=xy((cx,cy),plot)
            _polygon(img,((x-half_w,y),(x,y-half_h),(x+half_w,y),(x,y+half_h)),
                     (70,115,73),(133,190,144))
        for i,(a,b) in enumerate(zip(route,route[1:])):
            start,end=xy(a,plot),xy(b,plot)
            if i%3==0:
                cv2.arrowedLine(img,start,end,(196,238,246),1,cv2.LINE_AA,tipLength=.16)
            else:
                cv2.line(img,start,end,(187,227,233),1,cv2.LINE_AA)
        for blocks,fill,line in ((water_cells,(175,124,51),(222,193,129)),
                                  (granary_cells if plot==0 else (), (70,161,202),(179,231,252))):
            for cell in blocks:
                x,y=xy(cell,plot)
                _polygon(img,((x-half_w,y),(x,y-half_h),(x+half_w,y),(x,y+half_h)),fill,line)
        cv2.circle(img,xy((0,0),plot),7,(113,255,222),-1,cv2.LINE_AA)
        cv2.circle(img,xy(route[-1],plot),5,(73,174,255),-1,cv2.LINE_AA)
    _label(img,"Blue: passive water  |  Gold: active granary  |  Mint dot: opening tile  |  Orange dot: last tile",
           (29,h-26),.52)
    return img


def _png(path, array):
    ok, data = cv2.imencode(".png", array)
    if not ok:
        raise RuntimeError(f"不能编码布局图 {path}")
    data.tofile(path)


def _instructions(result):
    current = result["current_oblique"]
    candidate = result["recommendation"]
    count = result["plot_count"]
    plots = "两片" if count==2 else "三片"
    lines = [
        "# 固定视角摆田计算",
        "",
        result["basis"],
        "",
        f"普通田 {result['inventory_ordinary']} 格，黄金田 {result['inventory_golden_excluded']} 格单独保留。"
        f"{plots}同规分配的目标是每片 {result['equal_target_per_field']} 格。",
        f"按输入的两工具共同安全区，现有斜向左田 {current['safe']}/{current['total']} 格实际几何能入窗，"
        f"从起手格连续走可达 {current['reachable']} 格。"
        f"共同安全窗内最多有 {result['geometry_capacity_upper_bound']} 个可达格位，"
        f"按逐行折返、放开近长方形限制时的计算容量是 {result['unrestricted_row_serpentine_capacity']} 格。", "",
    ]
    if candidate is None:
        lines.append("输入约束下暂未找到具有连续蛇形路径的等量近长方形方案。")
        return "\n".join(lines) + "\n"
    placement = candidate["placement"]
    row = candidate["opening_anchor_row_col"]
    lines.extend((f"推荐每片 {candidate['total']} 格，{plots}共 {candidate['total']*count} 格，"
                  f"暂余 {result['unused_ordinary']} 块普通田。工具先点第 {row[0]} 行从左数第 {row[1]} 格，"
                  "黄框确认后沿图中起始短段到首个横扫端点，再逐行往返。",
                  "", f"{placement['origin']}。x 每单位为半个同行格距，y 每单位为一条水平行距。",
                  "", "| 第几行 | 该行起点 x | 该行 y | 田格数 |", "|---:|---:|---:|---:|"))
    for item in placement["rows"]:
        lines.append(f"| {item['row']} | {item['x_start']} | {item['y']} | {item['count']} |")
    lines.extend(("", "同一行的后续格每次向右加 2 个 x 单位。"+placement["pair_spacing"], ""))
    for name, label in (("decoration_1","一格蓝色水面"),("warehouse_4","四格粮仓")):
        projected = placement["landmarks"].get(name)
        if projected is None:
            lines.append(f"- {label}在共同画幅内暂未找到无遮挡的理论位置。")
            continue
        points = "、".join(f"({item['x']}, {item['y']})" for item in projected)
        use = ("仅作视觉地标，点击不居中。" if name=="decoration_1" else
               "图只画一座现有粮仓。按用户实测可点击居中，放在田块反侧空地，并在开工具前使用。")
        lines.append(f"- {label}的格心位置为 {points}。{use}")
    lines.extend(("", "图上位置是相对摆放方案，实际可建地面、粮仓屋顶及动态提示的遮挡仍需核对。"))
    return "\n".join(lines) + "\n"


def write_layout(config, directory):
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    result = solve(config)
    tools = _read_tools(config["modes"], full_tile_in_safe=result["boundary_model"]=="full")
    current, candidate = result["current_oblique"], result["recommendation"]
    panels=[]
    for tool in (next(t for t in tools if t.name.startswith("seed")),
                 next(t for t in tools if t.name.startswith("sickle"))):
        existing = _screen_model(tool, current["cells"], current["parity"],
                                 accepted=set(current["safe_cells"]),
                                 title=f"Current oblique layout  |  safe {current['safe']} / {current['total']}")
        if candidate is None:
            panels.append(existing)
            continue
        deco = candidate.get("decoration_1")
        proposed = _screen_model(tool,candidate["cells"],candidate["parity"],
                                 accepted={tuple(c) for c in candidate["cells"]},
                                 route=candidate["route"], decoration=deco["cells"] if deco else None,
                                 title=f"Proposed horizontal layout  |  {candidate['total']} cells per plot")
        panels.append(np.hstack((existing,proposed)))
    _png(directory/"固定视角布局对比.png", np.vstack(panels))
    if candidate is not None:
        plot_name = "两片" if result["plot_count"]==2 else "三片"
        _png(directory/f"{plot_name}同规格摆放图.png",_blueprint(candidate,tools[0],result["plot_count"]))
    (directory/"布局计算.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (directory/"推荐摆放说明.md").write_text(_instructions(result), encoding="utf-8")
    return result


if __name__ == "__main__":
    argp = argparse.ArgumentParser(description=__doc__)
    argp.add_argument("measurements", type=Path)
    argp.add_argument("output", type=Path)
    args = argp.parse_args()
    values = json.loads(args.measurements.read_text(encoding="utf-8-sig"))
    result = write_layout(values, args.output)
    chosen = result["recommendation"]
    print(json.dumps({"geometry_capacity_upper_bound":result["geometry_capacity_upper_bound"],
                      "row_serpentine_capacity":result["unrestricted_row_serpentine_capacity"],
                      "current_safe":result["current_oblique"]["safe"],
                      "per_plot":chosen["total"] if chosen else None,
                      "rows":chosen["rows_spec"] if chosen else None},ensure_ascii=False))
