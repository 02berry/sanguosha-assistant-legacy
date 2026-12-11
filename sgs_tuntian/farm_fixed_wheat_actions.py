"""把预先登记的左田斜行安全投到一次保持触点的操作里。"""

from math import hypot

import numpy as np

from farm_field_layout import regions, spacing


def checked_route(route, planned, field_sites):
    if route is None:
        return None
    order = tuple(tuple(map(int, site)) for site in route)
    targets = set(order)
    if not order or targets != set(planned) or not targets <= set(field_sites) & set(regions()[0].plots):
        raise ValueError("固定路径必须覆盖本次计划登记的左田格。")
    step = spacing()
    for first, second in zip(order, order[1:]):
        dx, dy = abs(first[0] - second[0]), abs(first[1] - second[1])
        if abs(dx - step) > 2 or abs(dy - step / 2) > 2:
            raise ValueError("固定路径包含未沿相邻斜轴的跳格。")
    return order


def visible_prefix(order, anchor, display, *, expand=False):
    """只走从选中格连通的安全前缀；开工具前不按作物状态裁掉中间田格。"""
    start = order.index(anchor)
    forwards = order[start:]
    backwards = order[start::-1]
    candidates = (
        (*forwards, *order[-2::-1]) if start else forwards,
        (*backwards, *order[1:]) if start != len(order) - 1 else backwards,
    )
    coverage = []
    goals = set(order)
    for candidate in candidates:
        seen, planned = set(), []
        for site in candidate:
            planned.append(site)
            seen.add(site)
            if seen == goals:
                break
        prefix = []
        for site in planned:
            if site not in display:
                break
            prefix.append(site)
        coverage.append((tuple(prefix), tuple(planned)))
    prefix, full = max(coverage, key=lambda pair: (len(set(pair[0])), -len(pair[1])))
    if not expand or len(set(prefix)) >= len(display):
        return prefix, full

    from farm_plot_motion import field_route

    # 工具视口把完整 S 路裁成碎段时，沿黄框可达的斜行连成其最大的安全连通区。
    # 中间是否有作物不参与选路，跨区格子不会进入 display。
    inside = field_route(display, anchor, goals, spacing=spacing())
    if len(set(inside)) <= len(set(prefix)):
        return prefix, full
    unvisited = goals - set(inside)
    if not unvisited:
        return inside, inside
    outside = field_route({site: site for site in goals}, inside[-1], unvisited, spacing=spacing())
    # 如完整蛇形的续扫起点要先经过水平方向的安全连接格，将它们计入本笔后再推边。
    for index, site in enumerate(outside[1:], 1):
        if site not in display:
            return (*inside, *outside[1:index]), (*inside, *outside[1:])
    return (*inside, *outside[1:]), (*inside, *outside[1:])


def edge_clear(prohibited, matrix, first, last, direction, *, drift_limit=230):
    """推边和离边直线保持在本次左田计划附近，不能经过未授权田心。"""
    points = np.asarray(prohibited, dtype=float).reshape(-1, 2)
    if not len(points):
        return True
    pixels = points @ matrix[:, :2].T + matrix[:, 2]
    vx, vy = direction if isinstance(direction, tuple) else (direction, 0)
    drift = np.asarray((vx * drift_limit, vy * drift_limit), dtype=float)
    segments = [(np.asarray(first), np.asarray(last))]
    if vx or vy:
        segments.append((np.asarray(last) - drift, np.asarray(last) + drift))
    for start, end in segments:
        segment = end - start
        fractions = np.clip((pixels - start) @ segment / max(1, segment @ segment), 0, 1)
        distance = np.linalg.norm(pixels - start - fractions[:, None] * segment, axis=1)
        if np.any(distance <= 18):
            return False
    return True


def projected_cells(sites, transform):
    return {site: tuple(map(round, transform @ (*site, 1))) for site in sites}


def seed_receipt_targets(frame, view, projection, targets, confirmed_empty, anchor):
    """空地预证据只影响‘新增’计数，不阻断固定播种路线。"""
    seen = {anchor}
    for site, point in projected_cells(targets, projection).items():
        x, y = point
        if 45 <= x < 915 and 92 < y < 429 and confirmed_empty(frame, view.empty, point) is not None:
            seen.add(site)
    return seen


def edge_callback(session, attempt, tool, projection, sites, order, prefix, *, tool_screen):
    if not getattr(session, "plot_edge_probe", False) or len(prefix) >= len(order):
        return None
    from farm_edge_probe import continue_field

    prohibited = tuple(site for region in regions() for site in region.plots if site not in sites)
    drift_limit = 118 if getattr(session, "fixed_gentle_edge", False) else 230

    def follow(last, reached):
        return continue_field(session, attempt, tool, projection, sites, spacing(), last, reached,
                              None, tool_screen=tool_screen,
                              safe_motion=lambda matrix, first, end, axis, frame: edge_clear(
                                  prohibited, matrix, first, end, axis, drift_limit=drift_limit), fixed_route=order)

    return follow
