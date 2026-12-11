
"""左田固定几何与不跨区的蛇形路径。"""
from collections import deque
from functools import lru_cache

from farm_field_layout import left_lattice_cells, spacing


@lru_cache(maxsize=1)
def sites_by_index():
    cells = left_lattice_cells()
    x0, y0 = next(iter(cells))
    pitch = spacing()
    return {
        (round(((x - x0) + 2 * (y - y0)) / (2 * pitch)),
         round((-(x - x0) + 2 * (y - y0)) / (2 * pitch))): (int(x), int(y))
        for x, y in cells
    }


def zones(mode):
    index = sites_by_index()
    if mode == "A":
        return (("整田", frozenset(index)),)
    if mode != "B":
        raise ValueError("固定播收方案须为 A 或 B。")
    return tuple((label, frozenset(cell for cell in index if start <= cell[1] < start + 4))
                 for label, start in (("上半区", 0), ("下半区", 4)))


def _from_cell(source, paths):
    parents = {source: None}
    pending = deque((source,))
    while pending:
        a, b = pending.popleft()
        for candidate in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
            if candidate in paths and candidate not in parents:
                parents[candidate] = (a, b)
                pending.append(candidate)
    return parents


def _segment(source, target, accessible):
    if sum(abs(a-b) for a,b in zip(source,target)) == 1:
        return (target,)
    parents = _from_cell(source, accessible)
    if target not in parents:
        return ()
    result = []
    while target != source:
        result.append(target)
        target = parents[target]
    return tuple(reversed(result))


def _snake(cells, axis, major, minor):
    lines = sorted({tile[axis] for tile in cells}, reverse=major < 0)
    result = []
    for i, line in enumerate(lines):
        order = (minor < 0) != bool(i % 2)
        row = sorted((cell for cell in cells if cell[axis] == line), key=lambda cell: cell[1-axis], reverse=order)
        result.extend(row)
    return tuple(result)


def endpoints(cells):
    return {snake[0] for axis in (0, 1) for major in (-1, 1) for minor in (-1, 1)
            if (snake := _snake(cells, axis, major, minor))}


def route_for(cells, start, needs=None, *, rightward=False):
    """根据田格斜轴排蛇形，必要过渡只经过同一区相邻格。"""
    if start not in cells:
        raise ValueError("起始田位不在本区。")
    needs = cells if needs is None else set(needs) & cells
    registered = sites_by_index()
    best = None
    for axis in (1, 0):
        for major in (1, -1):
            for minor in (1, -1):
                route = [start]
                visited = {start}
                for target in _snake(cells, axis, major, minor):
                    if target in visited or target not in needs:
                        continue
                    advance = _segment(route[-1], target, cells)
                    route.extend(advance)
                    visited.update(advance)
                first_right = (len(route) > 1 and registered[route[1]][0] > registered[start][0])
                score = (len(visited & needs), bool(rightward and first_right), -len(route))
                if best is None or score > best[0]:
                    best = score, route
    return tuple(registered[index] for index in best[1])

