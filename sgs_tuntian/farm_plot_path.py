"""在等距农田上选一条从黄框开始的连续斜行，避免从田块中间提前走入死角。"""
from collections import deque
from math import hypot
from statistics import median


def _neighbors(points):
    graph = {}
    for x, y in points:
        adjacent = []
        for point in points:
            dx, dy = point[0] - x, point[1] - y
            if 28 <= abs(dx) <= 83 and abs(abs(dy) - abs(dx) * 0.5) <= 10:
                adjacent.append((point, 1 if dx * dy > 0 else -1, 1 if dx > 0 else -1,
                                 round(hypot(dx, dy))))
        graph[x, y] = adjacent
    return graph


def _best(graph, start):
    best = [start]
    # 两种斜行方向、起步方向和换行方向。优先覆盖格数相同的整行。
    for axis in (-1, 1):
        for initial in (-1, 1):
            for across in (-1, 1):
                direction = initial
                path = [start]
                seen = {start}
                while len(path) < 32:
                    choices = [edge for edge in graph[path[-1]] if edge[0] not in seen]
                    if not choices:
                        break
                    point, slope, sign, _ = min(choices, key=lambda edge: (
                        edge[1] != axis,
                        edge[2] != (direction if edge[1] == axis else across),
                        edge[3],
                    ))
                    if slope != axis:
                        direction *= -1
                    seen.add(point)
                    path.append(point)
                if len(path) > len(best):
                    best = path
                if len(best) == min(32, len(graph)):
                    return best
    return best


def _adjacent_rows(graph):
    nearest = [min(abs(point[0] - edge[0][0]) for edge in edges)
               for point, edges in graph.items() if edges]
    if not nearest:
        return graph
    spacing = median(nearest)
    return {
        point: [edge for edge in edges if .76 * spacing <= abs(point[0] - edge[0][0]) <= 1.26 * spacing]
        for point, edges in graph.items()
    }


def _snake(graph, start, *, limit=32):
    best, turns = [start], 0
    # 一行走到头才换到相邻斜行，并反向。遇缺格就收笔，下一笔再从确知的地块起手。
    for axis in (-1, 1):
        for initial in (-1, 1):
            for across in (-1, 1):
                direction = initial
                path, seen = [start], {start}
                switches = 0
                while len(path) < limit:
                    edges = [edge for edge in graph[path[-1]] if edge[0] not in seen]
                    ahead = [edge for edge in edges if edge[1] == axis and edge[2] == direction]
                    if not ahead:
                        ahead = [edge for edge in edges if edge[1] != axis and edge[2] == across]
                        if not ahead:
                            break
                        direction *= -1
                        switches += 1
                    point = min(ahead, key=lambda edge: edge[3])[0]
                    path.append(point)
                    seen.add(point)
                if (len(path), -switches) > (len(best), -turns):
                    best, turns = path, switches
    return best


def _join_unswept(graph, start, swept):
    # 只经过同片已扫过的相邻格，绕开不明缺口再进入下一段斜行。
    queue = deque([start])
    previous = {start: None}
    while queue:
        here = queue.popleft()
        for neighbor, *_ in graph[here]:
            if neighbor in previous:
                continue
            previous[neighbor] = here
            if neighbor not in swept:
                bridge = [neighbor]
                while previous[bridge[-1]] != start:
                    bridge.append(previous[bridge[-1]])
                return bridge[::-1]
            queue.append(neighbor)
    return []


def continuous_route(graph, start):
    """沿相邻斜行覆盖从黄框可达的整片，必要时经已扫格回到下一行。"""
    path = _snake(graph, start, limit=len(graph))
    swept = set(path)
    while len(swept) < len(graph):
        bridge = _join_unswept(graph, path[-1], swept)
        if not bridge:
            break
        next_row = {
            point: [edge for edge in edges if edge[0] not in swept]
            for point, edges in graph.items()
            if point not in swept
        }
        segment = _snake(next_row, bridge[-1], limit=len(next_row))
        path.extend(bridge[:-1])
        path.extend(segment)
        swept.update(segment)
    return path


def route_from(points, start, *, serpentine=False, continuous=False):
    points = [start, *(p for p in points if hypot(p[0]-start[0], p[1]-start[1]) > 15)]
    graph = _neighbors(dict.fromkeys(points))
    if continuous:
        return continuous_route(_adjacent_rows(graph), start)
    if serpentine:
        return _snake(_adjacent_rows(graph), start)
    return _best(graph, start)


def choose_start(points, center=(480, 269), *, serpentine=False):
    if len(points) == 1:
        return points[0]
    graph = _neighbors(points)
    if serpentine:
        graph = _adjacent_rows(graph)
    plan = _snake if serpentine else _best

    def distance(p):
        return hypot(p[0]-center[0], p[1]-center[1])
    # 只试靠近当前画面的端点和拐角；优先连续覆盖，再比较移动距离。
    starts = sorted(graph, key=lambda p: (len(graph[p]) if graph[p] else 5, distance(p)))[:12]
    best = min(points, key=distance)
    covered = 0
    for start in [best, *starts]:
        length = len(plan(graph, start, limit=len(graph)) if serpentine else plan(graph, start))
        if length > covered or length == covered and distance(start) < distance(best):
            best, covered = start, length
    return best

