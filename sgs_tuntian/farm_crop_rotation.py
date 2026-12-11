"""按补库需求种非小麦作物，并保留实测地块和待成熟信息。"""

from dataclasses import dataclass
from functools import lru_cache
from math import hypot
from pathlib import Path
from time import monotonic, time
import json
import sys

import cv2
import numpy as np

from crop_vision import (
    batch_crop_supported, calibrated, changed_to_crop, crop_detail, crop_info_visible, crop_panel_visible,
    is_rice_ground, is_ripe_soy_ground, seed_controls, seed_inventory,
)
from farm_atlas import _hud_mask
from farm_camera import dismiss_field_tool, field_tool_exit_point
from farm_crop_sale import stocks
from farm_harvest import (
    _Crop, _LARGE_EDGES, _SMALL_EDGES, _confirmed_empty, _map_point, _path, _registration,
)
from farm_ripe_body import cane_close_body, crop_sickle, ripe_body


_CROPS = {"rice": "水稻", "soy": "大豆", "cane": "甘蔗", "corn": "玉米", "pumpkin": "南瓜"}
_ROOT = Path(__file__).resolve().parent
_BOOTSTRAP = _ROOT / "assets" / "rotation_observed_plots.json"
_MEASURED = _ROOT / "assets" / "rotation_measured_yields.json"
_HARVEST_EVIDENCE = ("rice", "soy", "cane", "corn", "pumpkin")
_SECONDARY_RETRY_SECONDS = 75
_MAP_SAFE = _hud_mask()


@dataclass(frozen=True)
class CropGrowth:
    crop: str
    world: tuple[int, int] | None
    yield_count: int | None
    ready_at: float | None
    info_seconds: int | None
    due_wall: float | None


def _ledger_path(session=None):
    base = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else _ROOT
    if getattr(session, "four_field_layout", False):
        name = "四田轮作地块.json"
    else:
        name = "分区轮作地块.json" if hasattr(session, "field_large_plots") else "轮作地块.json"
    from farm_target_profile import scoped_path
    return scoped_path(base / "logs" / name)


def _large_plot(session, world):
    return tuple(world) in getattr(session, "field_large_plots", {(1085, 755)})


@lru_cache(maxsize=1)
def measured_yields():
    return json.loads(_MEASURED.read_text(encoding="utf-8")) if _MEASURED.is_file() else {}


def _seen_harvest(crop, world, due):
    measured = measured_yields().get(crop)
    return (measured is not None and list(world) in measured.get("harvested", ()) and
            due is not None and due <= measured.get("observed_at", 0))


def _load(session):
    path = _ledger_path(session)
    four_fields = getattr(session, "four_field_layout", False)
    source = path if path.is_file() or four_fields or hasattr(session, "field_large_plots") else _BOOTSTRAP
    if not source.is_file():
        return {}
    try:
        snapshot = json.loads(source.read_text(encoding="utf-8"))
        results = {}
        for item in snapshot:
            key = item["crop"]
            if key not in _CROPS:
                continue
            world = tuple(map(int, item["world"]))
            due = item.get("due_wall")
            if not four_fields and _seen_harvest(key, world, due):
                continue
            eta = monotonic() + max(0, due - time()) if due is not None else None
            results[world] = CropGrowth(key, world, item.get("yield_count"), eta,
                                        item.get("info_seconds"), due)
        return results
    except (OSError, TypeError, ValueError, KeyError) as error:
        raise RuntimeError(f"轮作记录无法读取：{source.name}。") from error


def rotation_plots(session):
    ledger = _ledger_path(session)
    if not hasattr(session, "secondary_plots") or getattr(session, "_rotation_ledger", ledger) != ledger:
        session.secondary_plots = _load(session)
    session._rotation_ledger = ledger
    return session.secondary_plots


def secondary_at(session, world):
    return rotation_plots(session).get(tuple(world))


def _save(session):
    path = _ledger_path(session)
    payload = [{"crop": record.crop, "world": list(record.world), "yield_count": record.yield_count,
                "info_seconds": record.info_seconds, "due_wall": record.due_wall}
               for record in rotation_plots(session).values() if record.world is not None]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def read_seed_stocks(frame):
    """种子栏从小麦到南瓜的仓库存量。无法读清的数量为 None。"""
    return seed_inventory(frame)


def deficits(counts, minimum=20):
    return {key: minimum - count for key, count in counts.items()
            if key in _CROPS and count is not None and count < minimum}


def read_deficits(session, view, minimum=20):
    if view.screen == "seed":
        return view, deficits(read_seed_stocks(session.last_frame), minimum)
    from farm_warehouse import _close, _open

    opened = _open(session, view)
    inventory = {key: item.count for key, item in stocks(session.last_frame).items()}
    after = _close(session, opened)
    return after, deficits(inventory, minimum)


def secondary_supported(crop):
    return crop in _CROPS and calibrated(crop)


def _register(session, crop, world, detail=None, *, persist=True):
    from farm_recipe_catalog import load_catalog
    from farm_wheat_debuff import crop_growth_seconds

    recipe = load_catalog().get(_CROPS[crop])
    measured = detail.seconds if detail is not None else None
    now = monotonic()
    duration = measured if measured is not None else crop_growth_seconds(session, crop, now=now)
    due = time() + duration if duration is not None else None
    ready = now + duration if duration is not None else None
    observed = detail.amount if detail is not None else None
    if observed is None and world is not None and not _large_plot(session, world):
        observed = measured_yields().get(crop, {}).get("units_per_small_plot") or (recipe.output if recipe else None)
    record = CropGrowth(crop, tuple(world) if world is not None else None, observed, ready,
                        detail.seconds if detail is not None else None, due)
    if record.world is not None:
        rotation_plots(session)[record.world] = record
        if persist:
            _save(session)
    return record


def _sow_secondary(session, view, point, crop, *, world=None):
    """从已核对的六类种子栏播一块，并读详情中的实测倒计时。"""
    if not secondary_supported(crop):
        return view, None
    from farm_planting import open_seed

    view, selected, _ = open_seed(session, view, point)
    if view.screen == "full":
        return view, None
    icons = seed_controls(session.last_frame)
    if crop not in icons:
        raise RuntimeError("种子栏六类作物没有全部核对成功。")
    before = session.last_frame.copy()
    session.drag(icons[crop], (selected,))
    after = session.expect(lambda current: current.screen in ("map", "full"),
                           f"拖播{_CROPS[crop]}后没有确认地图。")
    if after.screen == "full":
        return after, None
    marker = _registration(session, before, session.last_frame)
    position = tuple(map(round, _map_point(marker, selected))) if marker is not None else None
    if position is None or hypot(position[0]-selected[0], position[1]-selected[1]) > 60:
        atlas = getattr(session, "_harvest_atlas", None)
        pose = atlas.locate(session.last_frame) if atlas is not None and world is not None else None
        if pose is not None:
            from farm_plot_motion import safe_screen

            position = safe_screen((world,), cv2.invertAffineTransform(pose)).get(world)
        else:
            position = None
        if position is None:
            session.log(f"{_CROPS[crop]}播种后世界田格离屏或待配准，稍后复查。")
            return after, None
    visual = changed_to_crop(before, session.last_frame, selected, position, crop)
    entry = _register(session, crop, world) if visual else None
    if entry and entry.ready_at is not None and entry.yield_count is not None:
        return after, entry
    after, detail, identified = _read_planted_detail(session, after, crop, position)
    if detail is not None or (identified and entry is None):
        entry = _register(session, crop, world, detail)
    return dismiss_crop_detail(session, after), entry


def _read_planted_detail(session, view, crop, position):
    session.tap(position)
    detail = None
    identified = False

    def confirmed(current):
        nonlocal detail, identified
        if current.screen != "map":
            return False
        found = crop_detail(session.last_frame, crop)
        if found is not None:
            detail = found
            identified = True
            return True
        if crop == "cane" and crop_info_visible(session.last_frame, crop):
            identified = True
            return True
        return False

    try:
        view = session.expect(confirmed, f"未确认{_CROPS[crop]}地块的实际倒计时。", timeout=4.0)
    except RuntimeError:
        view = session.inspect()
        confirmed(view)
        if view.screen == "map" and not identified:
            identified = crop_info_visible(session.last_frame, crop)
    if detail is not None:
        units = f"，产量{detail.amount}" if detail.amount is not None else ""
        session.log(f"{_CROPS[crop]}播种已确认，界面剩余{detail.seconds}秒{units}。")
    elif identified:
        session.log(f"{_CROPS[crop]}播种已确认，暂未读清倒计时。")
    else:
        session.log(f"已操作{_CROPS[crop]}地块，倒计时待核对，保留观察。")
    return view, detail, identified


def dismiss_crop_detail(session, view):
    """在已知地图详情上找新鲜的安全草地，返回经确认的地图或由调用者处理其他页面。"""
    if view.screen != "map" or not crop_panel_visible(session.last_frame):
        return view

    def clear(current):
        return current.screen == "map" and not crop_panel_visible(session.last_frame)

    for _ in range(2):
        if crop_panel_visible(session.last_frame):
            grass = field_tool_exit_point(session.last_frame)
            if grass is None:
                raise RuntimeError("作物详情仍打开，未找到可确认的空草地。")
            session.tap(grass)
        try:
            return session.expect(clear, "关闭作物详情后未确认干净的地图。", timeout=1.15, delay=.12)
        except RuntimeError:
            view = session.inspect()
            if view.screen != "map":
                return view
    raise RuntimeError("作物详情关闭后仍未确认干净的地图。")


def _batch_route(session, stage, selected, world, plots, before_open, limit, visible=()):
    if before_open is None or _large_plot(session, world):
        return ((world, selected),)
    from farm_field_layout import spacing
    from farm_planting import seed_projection
    from farm_plot_motion import field_route, lattice_projection, reproject, safe_screen

    atlas = getattr(session, "_harvest_atlas", None)
    old = atlas.locate(before_open) if atlas is not None else None
    if old is not None:
        old_projection = cv2.invertAffineTransform(old)
        matrix, _ = reproject(session, atlas, before_open, stage, old_projection, anchor=(world, selected))
        if matrix is None:
            matrix = lattice_projection((world, selected), plots, visible, old_projection[0, 0])
        if matrix is not None:
            display = {site: point for site, point in safe_screen(plots, matrix).items()
                       if site == world or (not _large_plot(session, site) and
                       (_confirmed_empty(stage, visible, point) is not None or
                        any(hypot(point[0] - x, point[1] - y) <= 11 for x, y in visible)))}
            display[world] = selected
            route = field_route(display, world, set(plots), spacing=spacing())
            return tuple((site, display[site]) for site in route[:limit])
    matrix = seed_projection(before_open, stage, plots[world], selected, tuple(plots.values()), visible)
    if matrix is None:
        return ((world, selected),)
    ids = {selected: world}
    for other, point in plots.items():
        if other == world or _large_plot(session, other):
            continue
        x, y = map(round, _map_point(matrix, point))
        if 76 < x < 878 and 107 < y < 388 and _confirmed_empty(stage, (), (x, y)) is not None:
            ids[x, y] = other
    from farm_plot_path import route_from
    path = route_from(tuple(ids), selected, serpentine=True, continuous=True)
    return tuple((ids[point], point) for point in path[:limit])


def _sow_secondary_batch(session, view, start, crop, *, world, plots, missing, prepared=None):
    """同一种子一次走连续相邻地，逐格验证，再读第一格的公共播种计时。"""
    from farm_planting import open_seed

    name = _CROPS[crop]
    recorded = measured_yields().get(crop, {}).get("units_per_small_plot", 1)
    limit = min(20, (missing + recorded - 1) // recorded)
    touch = getattr(session.emulator, "fast_touch", False)
    if not secondary_supported(crop) or limit < 1:
        return view, ()
    if limit == 1 or not touch or not batch_crop_supported(crop):
        view, growth = _sow_secondary(session, view, start, crop, world=world)
        return view, (growth,) if growth is not None else ()

    view, selected, before_open = prepared if prepared is not None else open_seed(session, view, start)
    if view.screen == "full":
        return view, ()
    stage = session.last_frame.copy()
    route = _batch_route(session, stage, selected, world, plots, before_open, limit, view.empty)
    if len(route) < 2:
        view, growth = _sow_secondary(session, view, start, crop, world=world)
        return view, (growth,) if growth is not None else ()
    origin = seed_controls(stage).get(crop)
    from farm_harvest import _highlighted_crop
    if _highlighted_crop(stage, (_Crop(selected, selected, _large_plot(session, world)),), selected) is None:
        raise RuntimeError(f"{name}工具中原来选中的黄框没有实拍证据，稍后复查。")
    if origin is None:
        raise RuntimeError(f"未核对到{name}种子所在的六种普通作物播种栏。")
    touched = session.drag_plots(origin, (point for _, point in route), continuous=True)
    if not touched:
        raise RuntimeError(f"{name}拖动没有到达已选地块。")
    attempted = {site: point for site, point in route if point in touched}
    found = {}

    def confirmed(current):
        nonlocal found
        if current.screen == "full":
            return True
        if current.screen != "map":
            return False
        after = session.last_frame
        matrix = _registration(session, stage, after)
        if matrix is None:
            return False
        points = {site: tuple(map(round, _map_point(matrix, point))) for site, point in attempted.items()}
        seen = {site: point for site, point in points.items()
                if changed_to_crop(stage, after, attempted[site], point, crop)}
        if len(seen) >= len(found):
            found = seen
        return len(seen) == len(attempted)

    try:
        view = session.expect(confirmed, f"没有全部核对到{name}的实拍幼苗。", timeout=2.2)
    except RuntimeError:
        view = session.inspect()
        confirmed(view)
        if view.screen not in ("map", "seed", "full"):
            raise
    session.plot_feedback(len(found), len(attempted))
    if not found:
        session.log(f"{name}拖播落点{len(attempted)}块，实际幼苗待复查。")
        return view, ()
    records = tuple(_register(session, crop, site, persist=False) for site in found)
    _save(session)
    session.log(f"{name}一次拖播落点{len(attempted)}块，已核对{len(records)}块幼苗。")
    if view.screen != "map" or all(record.ready_at is not None and record.yield_count is not None for record in records):
        return view, records
    matrix = _registration(session, stage, session.last_frame)
    if matrix is None:
        return view, records
    positions = [tuple(map(round, _map_point(matrix, attempted[site]))) for site in found]
    visible = [point for point in positions if 76 < point[0] < 878 and 107 < point[1] < 388]
    if not visible:
        return view, records
    position = min(visible, key=lambda point: hypot(point[0] - 480, point[1] - 269))
    view, detail, _ = _read_planted_detail(session, view, crop, position)
    if detail is not None:
        records = tuple(_register(session, crop, site, detail, persist=False) for site in found)
        _save(session)
    return dismiss_crop_detail(session, view), records


def _ripe_species(frame, point, crop, *, large=False):
    if crop == "soy" and cane_close_body(frame, point, large=large):
        return False
    if crop == "soy" and large:
        x, y = point
        # 大田中央是多株之间的缝。分开的豆荚至少有两处匹配才算同一格。
        return sum(any(is_ripe_soy_ground(frame, (x + round(dx * scale), y + round(dy * scale)))
                       for scale in (.88, 1., 1.12))
                   for dx, dy in ((-61, -19), (-30, -1), (60, -17))) >= 2
    if crop == "rice":
        # 成熟稻穗会盖住碧水。调用处还独立核对同格镰刀。
        return is_rice_ground(frame, point, minimum=.09)
    if crop == "soy":
        return is_ripe_soy_ground(frame, point) or ripe_body(frame, point, "soy")
    return ripe_body(frame, point, crop, large=large)


def _map_crop_ground(point):
    x, y = point
    return 45 <= x <= 915 and 87 <= y <= 426 and bool(_MAP_SAFE[y, x])


def _map_secondary_marker(session, frame, point, *, large=False):
    if not _map_crop_ground(point):
        return None
    x, y = point
    # 镰刀至少露出一段浅色圆边。普通幼苗在此处没有圆边，先跳过较慢的多尺度模板匹配。
    strip = frame[y - (82 if large else 56):y - 11, x - 17:x + 18]
    rim = cv2.inRange(strip, (180, 205, 225), (255, 255, 255))
    if cv2.countNonZero(rim) < 14:
        return None
    marker = _secondary_marker(session, frame, point, large=large)
    if marker is not None and _MAP_SAFE[marker[1], marker[0]]:
        return marker
    return None


def discover_ripe_secondary(session, view, sites, empty):
    """核对图集上没登记的成熟作物。先留在会话中，收后按原有台账核验。"""
    if view.screen != "map":
        return False
    ledger = rotation_plots(session)
    frame = session.last_frame
    found = False
    for world, (x, y) in sites.items():
        if world in ledger or world in empty:
            continue
        large = _large_plot(session, world)
        if _map_secondary_marker(session, frame, (x, y), large=large) is None:
            continue
        matching = [crop for crop in _HARVEST_EVIDENCE if _ripe_species(frame, (x, y), crop, large=large)]
        if len(matching) == 1:
            crop = matching[0]
            ledger[world] = CropGrowth(crop, world, None, None, None, None)
            session.log(f"发现未登记的成熟{_CROPS[crop]}，复核后收取地块 {world}。")
            found = True
    return found


def inspect_secondary_ready(session, view, world, screen_point):
    crop = secondary_at(session, world)
    if crop is None or view.screen != "map" or not secondary_supported(crop.crop):
        return None
    x, y = map(round, screen_point)
    point = x, y
    if not _map_crop_ground(point):
        return None
    now = monotonic()
    frame = session.last_frame
    large = _large_plot(session, world)
    marker = _map_secondary_marker(session, frame, point, large=large)
    if marker is None and (any(hypot(x - a, y - b) <= 11 for a, b in view.empty)
                          and _confirmed_empty(frame, view.empty, point, big=large) is not None):
        rotation_plots(session).pop(tuple(world), None)
        _save(session)
        session.log(f"轮作地块 {tuple(world)} 已核对为空，解除保留。")
        return None
    retry = getattr(session, "_secondary_marker_retry", {}).get((tuple(world), crop.due_wall), 0.0)
    if retry > now:
        return None
    # 同格镰刀和作物主体都成立时，以实时成熟画面为准。历史倒计时只供排程使用。
    return marker if marker is not None and _ripe_species(frame, point, crop.crop, large=large) else None


def _secondary_marker(session, frame, point, *, large=False, selected=False):
    x, y = point
    marker = session.vision._find(
        frame, "ripe_sickle", (x - 24, y - (82 if large else 56), x + 25, y - 11), .85,
        scales=(.72, .82, .93, 1., 1.06, 1.18, 1.3, 1.45, 1.6, 1.8, 1.95),
    )
    if marker is not None and abs(marker[0] - x) <= 10:
        return marker
    observed = crop_sickle(frame, point, selected=selected)
    if observed is not None or not selected:
        return observed
    from farm_native_raster import find_sprite

    # 仅在工具态已选登记格的窄范围补认原图。通用地图扫描保留现有严格关联。
    genuine = find_sprite(frame, "ordinary_sickle",
                          (x - 24, y - (82 if large else 56), x + 25, y - 10),
                          (.19, .21, .23, .25, .27, .29), .80)
    return genuine[1] if genuine and abs(genuine[1][0] - x) <= 10 else None


def _selected_secondary(frame, point, *, large=False):
    x, y = point
    margin = 111 if large else 68
    if not margin <= x < 960 - margin or not 118 <= y <= 405:
        return False
    # 豆荚会挡住黄框下半部。两条上缘在同一个尺寸内形成连续锐角。
    left, top = max(0, x - 122), y - 73
    right, bottom = min(960, x + 123), y + 20
    blue, green, red = np.moveaxis(frame[top:bottom, left:right], 2, 0).astype(np.int16)
    gold = ((green >= 197) & (red >= 227) & (green - blue >= 85)
            & (-12 <= red - green) & (red - green <= 56))
    border = cv2.dilate(gold.astype(np.uint8), np.ones((3, 3), np.uint8))
    rays = (_LARGE_EDGES if large else _SMALL_EDGES)[:, (0, 3)]
    xx = rays[..., 0] + x - left
    yy = rays[..., 1] + y - top
    edges = border[yy, xx].mean(axis=2)
    return np.max(np.min(edges, axis=1)) >= .73


def _harvest_feedback(session, reference, current, points):
    if current.screen not in ("map", "sickle"):
        return set()
    frame = session.last_frame
    matrix = _registration(session, reference, frame)
    if matrix is None:
        return set()
    empty = set()
    for world, point in points.items():
        large = _large_plot(session, world)
        x, y = map(round, _map_point(matrix, point))
        if not 45 <= x <= 915 or not 118 <= y <= 418 or _secondary_marker(session, frame, (x, y), large=large):
            continue
        if any(_confirmed_empty(frame, current.empty, (x, y + shift), big=large) is not None
               for shift in (0, -6)):
            empty.add(world)
    return empty


def _secondary_harvest_path(session, start, ground, marker, crop, places, before, transform):
    first = _Crop(marker, ground, _large_plot(session, start))
    if (first.big or crop.due_wall is None
            or not getattr(session.emulator, "fast_touch", False)):
        return {start: ground}
    targets = {first: start}
    frame = session.last_frame
    for world, point in places.items():
        if world == start or _large_plot(session, world):
            continue
        other = secondary_at(session, world)
        if (other is None or other.crop != crop.crop or other.due_wall is None
                or abs(other.due_wall - crop.due_wall) > 8
                or other.ready_at is None or other.ready_at > monotonic() + 2):
            continue
        if not _ripe_species(before, point, crop.crop) or _secondary_marker(session, before, point) is None:
            continue
        x, y = map(round, _map_point(transform, point))
        if not (76 < x < 878 and 118 < y < 388) or not _ripe_species(frame, (x, y), crop.crop):
            continue
        sign = _secondary_marker(session, frame, (x, y))
        if sign is not None:
            targets[_Crop(sign, (x, y), False)] = world
    return {targets[step]: step.ground for step in _path(tuple(targets), first)}


def _marker_target(session, before, world, screen_point, frame):
    from farm_atlas import Atlas

    # 调用方的地块来自世界地图。回到地图后用新截图配准，并在可两次定位时查回全局。
    transfer = _registration(session, before, frame)
    projected = _map_point(transfer, screen_point) if transfer is not None else None
    try:
        atlas = getattr(session, "_harvest_atlas", None)
        if atlas is None:
            atlas = session._harvest_atlas = Atlas(session)
        earlier, current = atlas.locate(before), atlas.locate(frame)
    except RuntimeError:
        earlier, current = None, None
    if earlier is not None:
        (origin,) = atlas.to_screen((world,), earlier)
        if hypot(origin[0] - screen_point[0], origin[1] - screen_point[1]) > 14:
            return None
    if current is not None:
        (target,) = atlas.to_screen((world,), current)
        if projected is not None and hypot(target[0] - projected[0], target[1] - projected[1]) > 14:
            return None
        projected = target if earlier is not None or projected is not None else None
    if projected is None:
        return None
    x, y = map(round, projected)
    return (x, y) if 68 <= x <= 891 and 118 <= y <= 405 else None


def _retry_small_marker(session, opened, original, world, screen_point, crop):
    """大镰刀无法确认时，退回地图，重新定位当前地块后只点一次小镰刀。"""
    field = dismiss_field_tool(session, opened)
    before = session.last_frame
    point = _marker_target(session, original, world, screen_point, before)
    large = _large_plot(session, world)
    if point is None or not _ripe_species(before, point, crop.crop, large=large):
        return field, set()
    marker = _secondary_marker(session, before, point, large=large)
    if marker is None:
        return field, set()
    retries = getattr(session, "_secondary_marker_retry", None)
    if retries is None:
        retries = session._secondary_marker_retry = {}
    key = world, crop.due_wall
    retries[key] = monotonic() + _SECONDARY_RETRY_SECONDS
    session.tap(marker)

    def changed(current):
        return current.screen == "full" or (current.screen == "map" and
                bool(_harvest_feedback(session, before, current, {world: point})))

    name = _CROPS[crop.crop]
    try:
        after = session.expect(changed, f"{name}小镰刀点按后未连续核对到裸土。", timeout=3.5)
    except RuntimeError:
        after = session.inspect()
        if after.screen == "sickle":
            after = dismiss_field_tool(session, after)
        if after.screen not in ("map", "full"):
            raise
        session.log(f"{name}小镰刀未确认收取，保留地块等待复查。")
        return after, set()
    if after.screen == "full":
        return after, set()
    retries.pop(key, None)
    return after, {world}


def _harvest_tool_target(session, before, tool, world, screen_point, crop):
    """回配成功时用原田位。近景无法定位时，仅从同作物的中央黄框起手。"""
    large = _large_plot(session, world)
    matrix = _registration(session, before, tool)
    if matrix is not None:
        point = tuple(map(round, _map_point(matrix, screen_point)))
        if _selected_secondary(tool, point, large=large):
            marker = _secondary_marker(session, tool, point, large=large, selected=True)
            if marker is not None:
                return point, marker, matrix

    center = (480, 269)
    if _selected_secondary(tool, center, large=large) and _ripe_species(tool, center, crop, large=large):
        marker = _secondary_marker(session, tool, center, large=large, selected=True)
        if marker is not None:
            return center, marker, None
    return None, None, None


def _harvest_secondary_batch(session, view, world, screen_point, *, neighbours=None, field_sites=()):
    world = tuple(world)
    if inspect_secondary_ready(session, view, world, screen_point) is None:
        return view, ()
    crop = secondary_at(session, world)
    name = _CROPS[crop.crop]
    mixed = len(field_sites) == 13 and getattr(session, "four_field_layout", False)
    if field_sites and session.emulator.fast_touch and (mixed or not _large_plot(session, world)):
        # 直接核对同种成熟，不再要求隔壁作物来自同一批播种时间。
        from farm_harvest import _harvest_world

        frame = session.last_frame
        targets = {
            other for other, point in (neighbours or {}).items()
            if (mixed or not _large_plot(session, other)) and (record := secondary_at(session, other)) is not None
            and record.crop == crop.crop and _ripe_species(frame, point, crop.crop, large=_large_plot(session, other))
            and _secondary_marker(session, frame, point, large=_large_plot(session, other)) is not None
        }
        targets.add(world)
        if len(targets) > 1 or mixed or getattr(session, "pass_entitlement_seen", False):
            current, _ = _harvest_world(session, view, screen_point, (), field_sites, targets, species=crop.crop)
            confirmed = session.last_plot_operation.confirmed
            if confirmed:
                for site in confirmed:
                    rotation_plots(session).pop(site, None)
                    session.log(f"已确认收取{name}地块 {site}。")
                _save(session)
            return current, confirmed
    if getattr(session, "pass_entitlement_seen", False):
        # 会员批收始终以金色按钮为回执。留下这一批，等可核实的普通镰刀工具。
        return view, ()
    before = session.last_frame.copy()
    session.tap(screen_point)

    def remember(current, confirmed):
        if confirmed:
            for site in sorted(confirmed):
                rotation_plots(session).pop(site, None)
                session.log(f"已确认收取{name}地块 {site}。")
            _save(session)
        if current.screen == "sickle":
            current = dismiss_field_tool(session, current)
        return current, tuple(sorted(confirmed))

    try:
        opened = session.expect(
            lambda current: current.screen in ("sickle", "full") or
            bool(_harvest_feedback(session, before, current, {world: screen_point})),
            f"未确认{name}的大镰刀工具。", timeout=4.0,
        )
    except RuntimeError:
        opened = session.inspect()
        if opened.screen == "map":
            session.log(f"{name}地块未打开镰刀，稍后复查。")
            return opened, ()
        if opened.screen not in ("sickle", "full"):
            raise
    if opened.screen == "full":
        return opened, ()
    if opened.screen == "map":
        return remember(opened, {world})
    tool = session.last_frame.copy()
    origin = opened.controls.get("sickle_tool")
    ground, marker, transform = (_harvest_tool_target(session, before, tool, world, screen_point, crop.crop)
                                 if origin is not None else (None, None, None))
    if marker is None:
        retries = getattr(session, "_secondary_marker_retry", None)
        if retries is None:
            retries = session._secondary_marker_retry = {}
        retries[world, crop.due_wall] = monotonic() + _SECONDARY_RETRY_SECONDS
        failure = "可拖动镰刀" if origin is None else "同一田位的黄框和小镰刀"
        session.log(f"{name}地块未核对到{failure}，返回地图复核原地块。")
        field, confirmed = _retry_small_marker(session, opened, before, world, screen_point, crop)
        return remember(field, confirmed)
    if transform is None:
        session.log(f"{name}近景已核对中央黄框，先收本格，回地图按原田位核对。")
        path = {world: ground}
        reference, feedback_points = before, {world: screen_point}
    else:
        path = _secondary_harvest_path(session, world, ground, marker, crop, neighbours or {}, before, transform)
        reference, feedback_points = tool, path
    if len(path) > 1:
        landed = session.drag_plots(origin, tuple(path.values()), continuous=True)
        path = {site: point for site, point in path.items() if point in landed}
        feedback_points = path
    else:
        session.drag(origin, (ground,))
    if not path:
        current = session.inspect()
        if current.screen == "sickle":
            current = dismiss_field_tool(session, current)
        return current, ()

    previous, confirmed = set(), set()

    def settled(current):
        nonlocal previous
        visible = _harvest_feedback(session, reference, current, feedback_points)
        confirmed.update(previous & visible)
        previous = visible
        return current.screen == "full" or len(confirmed) == len(path)

    try:
        after = session.expect(settled, f"没有全部核对到{name}收取后的裸土。", timeout=5.5)
    except RuntimeError:
        after = session.inspect()
        if after.screen not in ("map", "sickle", "full"):
            raise
        settled(after)
    if len(path) > 1:
        session.plot_feedback(len(confirmed), len(path))
        session.log(f"{name}一笔收割落点{len(path)}块，核对收后裸土{len(confirmed)}块。")
    elif not confirmed and after.screen != "full":
        session.log(f"{name}地块收取结果待复查，保留台账。")
    return remember(after, confirmed)


def harvest_mixed_world(session, view, sites, *, field_sites, exclude=()):
    """综合模式补扫田内品种不明但已有独立成熟镰刀证据的已登记格。"""
    from farm_harvest import _harvest_world
    from farm_plot_path import choose_start

    if view.screen != "map" or not session.emulator.fast_touch:
        return view, ()
    frame = session.last_frame
    blocked = set(exclude)
    mature = {
        world: point for world, point in sites.items()
        if world not in blocked
        and _map_secondary_marker(session, frame, point, large=_large_plot(session, world)) is not None
    }
    if not mature:
        return view, ()
    ordinary = [point for site, point in mature.items() if not _large_plot(session, site)]
    center = getattr(session, "active_field_center", None)
    if getattr(session, "four_field_layout", False) and center is not None:
        world = min(mature, key=lambda site: (hypot(site[0] - center[0], site[1] - center[1]), site))
        target = mature[world]
    else:
        target = choose_start(tuple(ordinary or mature.values()), (160, 150), serpentine=True)
    current, _ = _harvest_world(session, view, target, (), field_sites, mature, species="mixed")
    confirmed = session.last_plot_operation.confirmed
    if confirmed:
        for site in confirmed:
            rotation_plots(session).pop(site, None)
        _save(session)
    return current, confirmed


def _record_secondary(session, action, crop, receipts, before, since):
    if not receipts:
        return
    from farm_telemetry import record_action

    large_count = sum(world is not None and _large_plot(session, world) for world in receipts)
    land = ("golden" if large_count == len(receipts) else
            "mixed" if large_count else "ordinary" if None not in receipts else None)
    record_action(
        session, action, item=crop, quantity=len(receipts), land_type=land, unit="plots",
        before=before, after=session.last_frame, since=since, confidence="verified",
        reason="mixed_land_types" if land == "mixed" else "legacy_unregistered_land" if land is None else None,
        evidence={"world_receipts": receipts, "legacy_rotation": True},
    )


def sow_secondary(session, view, point, crop, *, world=None):
    from farm_telemetry import checkpoint

    before, since = session.last_frame, checkpoint(session)
    after, result = _sow_secondary(session, view, point, crop, world=world)
    if result is not None:
        _record_secondary(session, "sow", crop, (result.world,), before, since)
    return after, result


def sow_secondary_batch(session, view, start, crop, *, world, plots, missing, prepared=None):
    from farm_telemetry import checkpoint

    before = prepared[2] if prepared is not None else session.last_frame
    since = checkpoint(session, before)
    after, results = _sow_secondary_batch(session, view, start, crop, world=world, plots=plots,
                                          missing=missing, prepared=prepared)
    _record_secondary(session, "sow", crop, tuple(result.world for result in results), before, since)
    return after, results


def harvest_secondary_batch(session, view, world, screen_point, *, neighbours=None, field_sites=()):
    from farm_telemetry import checkpoint

    before, since = session.last_frame, checkpoint(session)
    last_operation = getattr(session, "last_plot_operation", None)
    registered = secondary_at(session, world)
    after, results = _harvest_secondary_batch(session, view, world, screen_point, neighbours=neighbours,
                                             field_sites=field_sites)
    if registered is not None and last_operation is getattr(session, "last_plot_operation", None):
        _record_secondary(session, "harvest", registered.crop, results, before, since)
    return after, results


def harvest_secondary(session, view, world, screen_point):
    view, confirmed = harvest_secondary_batch(session, view, world, screen_point)
    return view, bool(confirmed)
