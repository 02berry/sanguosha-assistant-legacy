"""按月牙儿优先，在果园真空格拖播可确认库存的种子。"""

from dataclasses import dataclass, field
from functools import lru_cache
from math import hypot
from pathlib import Path

from time import monotonic, time

import cv2
import numpy as np

from crop_vision import _find as _crop_find, _template as _crop_template
from farm_camera import field_tool_exit_point, viewport_transform
from farm_harvest import _Crop, _highlighted_crop
from farm_inventory import _read_flat
from farm_orchard_grid import SQUARE_SPIRAL, orchard_tool_camera, plots, spiral_route
from farm_orchard_shop import _asset
from orchard_vision import orchard_growing


@dataclass(frozen=True)
class OrchardTray:
    seed: tuple[int, int]
    stock: int | None
    alternatives: dict = field(default_factory=dict)


@dataclass(frozen=True)
class OrchardSeedDebit:
    site: tuple[int, int]
    crop: str
    stocks: dict[str, int | None]
    planted_monotonic: float
    planted_at: float


_CROPS = {"moon": "月牙儿", "peach": "桃树", "dragon": "火龙树"}
_SEED_DEBIT_MAX_AGE = 4 * 60


def _three_cards(frame):
    if frame is None or frame.shape != (540, 960, 3):
        return ()
    for y in (421, 416, 481, 485):
        blue, green, red = frame[y, 155:805].astype(np.int16).T
        tan = ((red >= 227) & (204 <= green) & (green <= 225)
               & (164 <= blue) & (blue <= 202) & (red - blue >= 35))
        columns = np.flatnonzero(tan) + 155
        nearby = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
        points = [int(np.median(span)) for span in nearby if 53 <= len(span) <= 78]
        if (len(points) == 3 and abs(points[1] - 480) <= 12
                and all(83 <= right - left <= 99 for left, right in zip(points, points[1:]))):
            return tuple(points)
    return ()


def _gold(image):
    return cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), (7, 86, 163), (42, 255, 255))


def _seed_score(frame, x, template):
    card = _gold(frame[418:483, x - 37:x + 37])
    best = 0.0
    point = None
    for scale in (.72, .80, .90, 1.0, 1.10):
        mark = cv2.resize(template, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        height, width = mark.shape
        if height > card.shape[0] or width > card.shape[1]:
            continue
        coef = cv2.matchTemplate(card, mark, cv2.TM_CCORR_NORMED)
        _, score, _, (dx, dy) = cv2.minMaxLoc(coef)
        if score > best:
            best = score
            point = x - 37 + dx + width // 2, 418 + dy + height // 2
    return best, point


@lru_cache(maxsize=2)
def _tray_asset(species):
    path = Path(__file__).resolve().parent / "assets" / "vision" / f"orchard_tray_{species}.png"
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def inspect_orchard_tray(frame):
    """确认三卡果园播种栏、月牙儿形状和对应种子库存。"""
    cards = _three_cards(frame)
    if not cards:
        return None
    product = _asset("orchard_confirm_moon")
    if product is None:
        return None
    mark = _gold(product)
    choices = sorted(
        ((_seed_score(frame, x, mark), x) for x in cards),
        reverse=True, key=lambda entry: entry[0][0],
    )
    (score, point), center = choices[0]
    if score < .86 or score - choices[1][0][0] < .10:
        return None
    def stock_at(x):
        icon = _crop_template("stock_marker")
        anchor = _crop_find(frame, icon, (x - 32, 489, x + 13, 513))
        if anchor is None or anchor[0] < .92:
            return None
        left = anchor[1][2] + 2
        pixels = frame[491:508, left:x + 36, 1].astype(np.float32)
        return _read_flat(np.clip((232 - pixels) / 97, 0, 1), max_length=4, style="orchard_seed_stock")

    alternatives = {}
    for species in ("peach", "dragon"):
        target = _tray_asset(species)
        scores = sorted(
            (float(cv2.matchTemplate(frame[417:486, x-37:x+37], target, cv2.TM_CCOEFF_NORMED).max()), x)
            for x in cards if x != center)
        (score, x), (other, _) = scores[-1], scores[-2]
        if score >= .92 and score - other >= .09:
            alternatives[species] = ((x, 451), stock_at(x))
            continue
        # 截图库低置信时，用游戏透明种子原图校验两个槽位的同一品类。
        from farm_native_raster import find_sprite

        native = []
        for slot in cards:
            if slot == center:
                continue
            match = find_sprite(frame, f"{species}_seed", (slot-39, 412, slot+39, 492),
                                (.60, .625, .65, .675, .70), .65)
            if match and abs(match[1][0] - slot) <= 10:
                native.append((match[0], slot))
        native.sort(reverse=True)
        if native and native[0][0] >= .81 and (len(native) == 1 or native[0][0] - native[1][0] >= .08):
            x = native[0][1]
            alternatives[species] = ((x, 451), stock_at(x))
    return OrchardTray(point, stock_at(center), alternatives)


def _visible(point):
    x, y = point
    return 50 <= x <= 910 and 145 <= y <= 385 and not (x < 339 and y <= 206)


def _mapped(matrix, point):
    # 两张画面之间保持同一平面。镜头平移、缩放后重新取屏幕落点。
    return tuple(map(round, matrix @ (*point, 1)))


def _confirmed_square(session, frame, first, stock, *, map_frame=None, map_camera=None):
    """用同一格黄框重算果园中心，在已识别的格上连接连续螺旋路径。"""
    from farm_orchard_grid import _growth_cover, read

    camera = _orchard_camera(session, frame) or orchard_tool_camera(map_frame, frame, map_camera)
    if camera is None:
        return None
    cells, states = read(frame, camera, tool=True)
    x, y = cells[first]
    yellow = _highlighted_crop(frame, (_Crop((480, 269), (480, 269), True),), expected=(480, 269))
    if yellow is None or hypot(yellow.ground[0] - x, yellow.ground[1] - y) > 15:
        return None
    dx, dy = yellow.ground[0] - x, yellow.ground[1] - y
    safe = {key: (x + dx, y + dy) for key, (x, y) in cells.items()
            if 128 <= x + dx <= 835 and 119 <= y + dy <= 399}
    if first not in safe:
        return None
    # 种子栏盖住的坐标不参与拖播。田格中间仅在平整干土复核通过时补认裸地。
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    scale = camera[2]
    for key, (x, y) in safe.items():
        if key in states or _growth_cover(hsv, x, y, scale):
            continue
        w, h = round(28 * scale), round(15 * scale)
        patch = hsv[y-h:y+h, x-w:x+w]
        soil = cv2.inRange(patch, (12, 54, 148), (30, 170, 229))
        if float(np.mean(soil > 0)) > .94 and patch[..., 2].std() < 11:
            states[key] = "空地"
    empty = {key for key in safe if states.get(key) == "空地"} | {first}
    walkable = safe.keys() & (states.keys() | {first})
    route = spiral_route(first, walkable, targets=empty, limit=stock)[:36]
    return route, empty.intersection(route), safe


def _orchard_camera(session, frame):
    from farm_orchard_grid import pose

    atlas = getattr(session, "_harvest_atlas", None) or getattr(session, "_orchard_field_atlas", None)
    return pose(frame) or (pose(frame, atlas) if atlas is not None else None)


def _probe_yellow(session, before, frame, camera, first):
    """复核探查点入栏后仍为同一世界格，拒绝邻格或无法配准的选择。"""
    direct = _orchard_camera(session, frame)
    relative = orchard_tool_camera(before, frame, camera)
    if direct is None and relative is None:
        return None
    expected = plots(direct or relative)[first]
    if hypot(expected[0] - 480, expected[1] - 269) > 15:
        return None
    if direct is not None and relative is not None:
        second = plots(relative)[first]
        if hypot(expected[0] - second[0], expected[1] - second[1]) > 12:
            return None
    cells = plots(direct or relative)
    candidates = tuple(_Crop(point, point, True) for point in cells.values()
                       if 130 <= point[0] <= 835 and 119 <= point[1] <= 399)
    selected = _highlighted_crop(frame, candidates, expected=expected)
    return expected if selected is not None and selected.ground == expected else None


def _verify_square(session, crop, attempted):
    from farm_orchard_grid import orchard_other_growth

    camera = _orchard_camera(session, session.last_frame)
    if camera is None:
        return (), ()
    cells = plots(camera)
    if crop == "moon":
        markers = orchard_growing(session.last_frame)
        grown = {key for key, (x, y) in cells.items()
                 if any(hypot(x - px, y - 18 * camera[2] - py) < 31 * camera[2] for px, py in markers)}
    else:
        grown = {key for key, species in orchard_other_growth(session.last_frame, camera, cells).items()
                 if species == crop}
    return tuple(cells[key] for key in sorted(attempted)), tuple(cells[key] for key in sorted(grown & attempted))


def _leave_tray(session):
    if inspect_orchard_tray(session.last_frame) is None:
        raise RuntimeError("未确认果园播种栏，不能点击草地退出。")
    grass = field_tool_exit_point(session.last_frame)
    if grass is None:
        raise RuntimeError("果园播种栏旁没有找到可确认的空草地。")
    session.tap(grass)
    return session.expect(lambda current: current.screen == "map", "关闭果园播种栏后未确认地图。")


class OrchardSowAnchorError(RuntimeError):
    def __init__(self, point):
        super().__init__(f"果园疑似空地{point}未打开播种栏")
        self.point = point


def _seed_stocks(tray):
    return {"moon": tray.stock, **{crop: option[1] for crop, option in tray.alternatives.items()}}


def _check_previous_debit(session, tray):
    """借下一次正常打开的果园栏，核对刚才已定位的一次单格拖种。"""
    pending = getattr(session, "orchard_seed_debit_pending", None)
    if pending is None:
        return
    session.orchard_seed_debit_pending = None
    after = _seed_stocks(tray)
    old, new = pending.stocks.get(pending.crop), after.get(pending.crop)
    if (monotonic() - pending.planted_monotonic > _SEED_DEBIT_MAX_AGE or old is None or new != old - 1
            or any(crop != pending.crop and count is not None and after.get(crop) is not None
                   and after[crop] != count for crop, count in pending.stocks.items())):
        return
    from farm_field_trace import trace

    session.orchard_seed_debit_receipt = pending
    trace(session, "orchard_soil_probe_debit", site=pending.site, crop=pending.crop, before=old, after=new)
    session.log(f"果园第{pending.site}格{_CROPS[pending.crop]}补种由同种种子库存{old}→{new}确认。")


def run_orchard_sowing(session, view, empty_cells, *, camera=None, soil_probe=None, single_site=False):
    """从给定截图中的真实裸地播一笔，返回新地图与已核对的播种格数。"""
    if view.screen != "map":
        raise RuntimeError("从屯田地图的果园真空格才能启动补种。")
    session.orchard_last_sow = None
    points = tuple({tuple(map(round, cell)) for cell in empty_cells if _visible(cell)})
    if not points:
        return view, 0
    if len(points) > 25:
        raise RuntimeError("果园待播点超出25格，已暂停核对地图。")
    first = None
    if camera is not None:
        cells = plots(camera)
        first = next((key for key in SQUARE_SPIRAL if cells[key] in points), None)
    if single_site and (first is None or len(points) != 1):
        return view, 0
    start = cells[first] if first is not None else min(points, key=lambda point: (
        hypot(point[0] - 480, point[1] - 269), point
    ))
    original = session.last_frame.copy()
    if soil_probe is not None:
        from farm_orchard_grid import soil_probe_point

        if first is None or len(points) != 1 or soil_probe_point(original, start, camera[2]) != soil_probe:
            return view, 0
        start = soil_probe
    session.tap(start)
    tray = None

    def opened(current):
        nonlocal tray
        if current.screen == "full":
            return True
        tray = inspect_orchard_tray(session.last_frame)
        return tray is not None

    try:
        tool = session.expect(opened, "点果园裸地后没有确认到月牙儿播种栏。", timeout=2.8)
    except RuntimeError:
        current = session.inspect()
        if current.screen == "map" and inspect_orchard_tray(session.last_frame) is None:
            raise OrchardSowAnchorError(start) from None
        raise
    if tool.screen == "full":
        return tool, 0
    _check_previous_debit(session, tray)
    if tray.stock is None:
        safe = _leave_tray(session)
        session.log("月牙儿种子数量读不清，本次果园跳过补种。")
        return safe, 0
    crop, seed, stock = "moon", tray.seed, tray.stock
    if stock == 0:
        for species in ("peach", "dragon"):
            option = tray.alternatives.get(species)
            if option and option[1]:
                crop, (seed, stock) = species, option
                break
        if crop == "moon":
            safe = _leave_tray(session)
            now = monotonic()
            session.orchard_seed_retry_at = now + 10 * 60
            if getattr(session, "service_history", None) is not None and now - getattr(
                session, "moon_last_bulletin", -float("inf")) > 8 * 60:
                session.moon_need_bulletin = True
                session.bulletin_next_check = now
            message = ("已确认三种果园种子均为零。" if len(tray.alternatives) == 2
                       and all(option[1] == 0 for option in tray.alternatives.values())
                       else "月牙儿为零，其它种子库存未全部核对。")
            session.log(message + "保留空格待复查，未购买种子。")
            return safe, 0

    session.orchard_seed_retry_at = 0.0
    before = session.last_frame.copy()
    before.setflags(write=False)
    if soil_probe is not None or single_site:
        from farm_field_trace import trace

        selected = _probe_yellow(session, original, before, camera, first)
        trace(session, "orchard_single_sow_selected" if single_site else "orchard_soil_probe_selected",
              site=first, tap=start, selected=selected)
        if selected is None:
            safe = _leave_tray(session)
            session.log(f"果园第{first}格未核对到本格黄框，保留待查。")
            return safe, 0
        planted_monotonic, planted_at = monotonic(), time()
        session.drag(seed, (selected,))
        result = session.expect(lambda current: current.screen in ("map", "full"),
                                f"果园单格拖播{_CROPS[crop]}后没有确认地图或仓满提示。")
        if result.screen == "full":
            return result, 0
        touched, confirmed = _verify_square(session, crop, {first})
        if len(touched) == 1 and not confirmed:
            session.orchard_seed_debit_pending = OrchardSeedDebit(first, crop, _seed_stocks(tray),
                                                                  planted_monotonic, planted_at)
        session.orchard_last_sow = crop, stock, touched, confirmed
        session.log(f"果园第{first}格核对了播种栏与本格黄框，补种后实拍确认{len(confirmed)}格。")
        return result, len(confirmed)
    square = (_confirmed_square(session, before, first, stock, map_frame=original, map_camera=camera)
              if first is not None and session.emulator.fast_touch else None)
    if square is not None:
        route, targets, projected = square
        landed = session.drag_plots(seed, tuple(projected[key] for key in route), continuous=True)
        result = session.expect(lambda current: current.screen in ("map", "full"),
                                f"拖播{_CROPS[crop]}后没有确认地图或仓满提示。")
        if result.screen == "full":
            return result, 0
        attempted = {key for key, point in zip(route, landed) if key in targets and point == projected[key]}
        touched, confirmed = _verify_square(session, crop, attempted)
        session.orchard_last_sow = crop, stock, touched, confirmed
        session.log(f"{_CROPS[crop]}种子栏库存{stock}，方形路径经过{len(attempted)}格空地，"
                    f"播后按果园格号核实新苗{len(confirmed)}格。")
        return result, len(confirmed)
    transform = viewport_transform(original, before)
    selected = _mapped(transform, start) if transform is not None else (480, 269)
    candidates = [selected]
    if 0 < hypot(selected[0] - 480, selected[1] - 269) <= 23:
        candidates.append((480, 269))
    origin = None
    for point in candidates:
        # 点击曾可能带来镜头移动。只有同一块旁的黄色菱形轮廓吻合才拖种。
        probe = _Crop(point, point, True)
        match = _highlighted_crop(before, (probe,))
        if match is not None:
            origin = match.ground
            break
    if origin is None:
        safe = _leave_tray(session)
        session.log("未核对到果园所选空地的黄色轮廓，本次暂不拖播。")
        return safe, 0

    # 果园格网未复核时只播已确认黄框的一格，留待镜头稳定后再走螺旋。
    targets = (origin,)

    def growth(frame):
        if crop == "moon":
            return orchard_growing(frame)
        from farm_orchard_grid import orchard_other_growth, plots, pose

        camera = pose(frame, getattr(session, "_harvest_atlas", None)) or pose(frame)
        if camera is None:
            return ()
        cells = plots(camera)
        return tuple(cells[key] for key, species in orchard_other_growth(frame, camera, cells).items()
                     if species == crop)

    earlier = growth(before)
    session.drag(seed, targets)
    result = session.expect(lambda current: current.screen in ("map", "full"),
                            f"拖播{_CROPS[crop]}后没有确认地图或仓满提示。")
    if result.screen == "full":
        return result, 0
    change = viewport_transform(before, session.last_frame)
    if change is None:
        session.log(f"{_CROPS[crop]}拖播后未配准，仍需用果园固定25格复核。")
        return result, 0
    old = [_mapped(change, point) for point in earlier]
    new = [point for point in growth(session.last_frame)
           if not any(hypot(point[0] - x, point[1] - y) <= 16 for x, y in old)]
    attempted = tuple(dict.fromkeys(targets))
    confirmed = []
    for point in attempted:
        x, y = _mapped(change, point)
        signal = min((mark for mark in new if abs(mark[0] - x) <= 22 and -65 <= mark[1] - y <= 16),
                     key=lambda mark: hypot(mark[0] - x, mark[1] - y + 20), default=None)
        if signal is not None:
            confirmed.append((x, y))
            new.remove(signal)
    session.orchard_last_sow = crop, stock, tuple(_mapped(change, point) for point in attempted), tuple(confirmed)
    session.log(f"{_CROPS[crop]}种子栏库存{stock}，拖播经过{len(attempted)}格，画面核实新苗{len(confirmed)}格。")
    return result, len(confirmed)
