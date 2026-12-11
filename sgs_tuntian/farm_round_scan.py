"""同一视角内先识别作物，再以菱形裸土比例寻找可补种的麦田。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from math import hypot

import cv2
import numpy as np

from crop_vision import growing_crop


@dataclass(frozen=True)
class PatchScan:
    ready: tuple
    empty: dict
    growing: int
    sites: dict
    ready_sites: dict = field(default_factory=dict)
    growing_sites: dict = field(default_factory=dict)
    ground_conflict: bool = False


def _near(point, candidates, distance):
    return any(hypot(point[0] - x, point[1] - y) <= distance for x, y in candidates)


@lru_cache(maxsize=12)
def _diamonds(half_x, half_y):
    yy, xx = np.ogrid[-half_y:half_y + 1, -half_x:half_x + 1]
    distance = np.abs(xx) / half_x + np.abs(yy) / half_y
    return distance <= 0.98, distance <= 0.68, distance <= 0.34


def _evidence(hsv, x, y, scale, geometry):
    half_x, half_y, diamond, inner, core = geometry
    patch = hsv[y - half_y:y + half_y + 1, x - half_x:x + half_x + 1]
    if patch.shape[:2] != diamond.shape:
        return None
    soil = cv2.inRange(patch, (15, 124, 162), (23, 184, 219)) != 0
    leaf = cv2.inRange(patch, (42, 111, 80), (78, 247, 221)) != 0
    gold = cv2.inRange(patch, (10, 153, 222), (35, 255, 255)) != 0
    white = cv2.inRange(patch, (0, 0, 216), (179, 64, 255)) != 0
    area = float(np.mean(soil[diamond]))
    core_soil = float(np.mean(soil[core]))
    overlap = False
    if area >= .65 and core_soil >= .80:
        upper = inner[:half_y]
        lower = inner[half_y:]
        center = soil[half_y-1:half_y+2, half_x-2:half_x+3]
        foreground = leaf | gold | white
        # 相邻作物会遮住本格下半部，真正露出的上半块和落点仍应保持一整片同色裸土。
        overlap = (np.mean(center) >= .95 and np.mean(soil[:half_y][upper]) >= .97
                   and np.mean(soil[half_y:][lower]) <= .83
                   and np.mean(foreground[half_y:][lower]) >= .09)
    # 叶片或金黄作物进入内圈时，先保留生长状态。两者仅在外围出现时才视作遮挡。
    leafy = np.count_nonzero(leaf[inner]) >= max(8, round(14 * scale * scale))
    golden = np.mean(gold[core]) >= 0.13
    return (
        area, core_soil, float(np.mean((gold | white)[diamond & ~inner])), leafy or golden, overlap,
    )


def _lower_crop(point, view, pitch):
    """下方两条斜边相交处的邻田，会把镰刀或苗尖投到当前空地的下沿。"""
    x, y = point
    return (any(abs(mx - x) <= .20 * pitch and .24 * pitch <= my - y <= .56 * pitch
                for mx, my in view.ready)
            or any(abs(gx - x) <= .24 * pitch and .73 * pitch <= gy - y <= 1.12 * pitch
                   for gx, gy in view.growing))


def scan_patch(atlas, frame, view, plots, secondary=(), *, spacing=None, large_plots=()):
    if view.screen != "map":
        return PatchScan((), {}, 0, {})
    if atlas.locate(frame) is None:
        if spacing is not None:
            return PatchScan((), {}, 0, {})
        # 当前画面本身已确认时仍可收割，并从清晰的完整空田播种。
        # 整块裸土再验中心颜色。无配准时不安排轮作，播麦仍须打开普通田的六种种子栏。
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        empty = {}
        for x, y in view.empty:
            if not (53 < x < 904 and 94 < y < 412) or _near((x, y), view.growing, 16):
                continue
            core = hsv[y-7:y+8, x-15:x+16]
            soil = cv2.inRange(core, (15, 124, 162), (23, 184, 219))
            if np.mean(soil > 0) >= .94:
                empty[x, y] = (x, y)
        return PatchScan(tuple(view.ready), empty, len(view.growing), {})

    scale = 1.0 / atlas.transform[0, 0]
    tile = spacing if spacing is not None else 54
    half_x, half_y = round(tile * .76 * scale), round(tile * .37 * scale)
    geometry = half_x, half_y, *_diamonds(half_x, half_y)
    big_geometry = 2 * half_x, 2 * half_y, *_diamonds(2 * half_x, 2 * half_y)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # 三块规则田同形。出现草地或河边错配时，不能只凭绿色判整片都在生长。
    ground = cv2.inRange(hsv, (12, 94, 105), (26, 255, 255)) != 0 if spacing is not None and len(plots) == 40 else None
    water = cv2.inRange(hsv, (73, 80, 115), (103, 255, 255)) != 0 if ground is not None else None
    ground_sites = ground_hits = 0
    sites, unplanted = {}, {}
    ready_sites, growing_sites = {}, {}
    seeded_ratios = []
    planted = 0
    protected = []
    marker_radius = max(8, min(18, round(tile * .3 * scale)))
    for world, screen in zip(plots, atlas.to_screen(plots)):
        x, y = map(round, screen)
        if not (max(35, half_x) < x < min(924, 960 - half_x)
                and 87 < y < 435 and atlas.mask[y, x]):
            continue
        point = x, y
        sites[world] = point
        large = world in large_plots if spacing is not None else world == (1085, 755)
        evidence = _evidence(hsv, x, y, scale, big_geometry if large and spacing is not None else geometry)
        if evidence is None:
            continue
        area, core, overlay, plants, overlap = evidence
        marker_height = tile * (.83 if large else .59)
        marker = (x, y - round(marker_height * scale))
        lower_overlap = spacing is not None and not large and overlap and _lower_crop(point, view, tile * scale)
        species = (growing_crop(frame, point, scale=scale * tile / 27, hsv=hsv, include_tall_corn=not large)
                   if spacing is not None and not lower_overlap and (plants or core < .88) else None)
        if ground is not None:
            window = np.s_[y-half_y:y+half_y+1, x-half_x:x+half_x+1]
            warm = np.mean(ground[window][geometry[2]]) >= .14
            # 水稻高叶会盖住格心，只在有植株且整个菱形仍露出水田时补认。
            if not warm and plants and species is None:
                water_ratio = np.mean(water[window][geometry[2]])
                if .13 <= water_ratio <= .78:
                    species = "rice"
            ground_sites += 1
            ground_hits += bool(warm or species == "rice")
        if world in secondary:
            planted += 1
            protected.append(marker)
            # 当前仍要看见植株。已核播种的品种保留，避免邻株遮挡时用幼苗外形改错倒计时。
            if species is not None or (plants and not lower_overlap):
                item = secondary.get(world) if isinstance(secondary, Mapping) else None
                planted_crop = getattr(item, "crop", None)
                confirmed = getattr(item, "due_wall", None) is not None
                growing_sites[world] = planted_crop if confirmed and planted_crop else species or planted_crop
            continue
        mature = [point for point in view.ready if _near(marker, (point,), marker_radius if spacing is not None else 15 * scale)]
        if mature:
            ready_sites[world] = min(mature, key=lambda point: hypot(point[0] - marker[0], point[1] - marker[1]))
            seeded_ratios.append(area)
            continue
        if species is not None:
            planted += 1
            growing_sites[world] = species
            seeded_ratios.append(area)
            continue
        if _near(point, view.growing, 16 * scale):
            planted += 1
            growing_sites[world] = "wheat"
            seeded_ratios.append(area)
            continue
        if lower_overlap:
            unplanted[world] = (point, area, core, overlay, True)
            continue
        if plants:
            planted += 1
            growing_sites[world] = None
            seeded_ratios.append(area)
            continue
        unplanted[world] = (point, area, core, overlay, False)

    # 同视角已种田提供土色上限；保留余量后才能接受新的裸田。
    reference = float(np.quantile(seeded_ratios, 0.80)) if seeded_ratios else 0.0
    regular_floor = min(.88, max(.70, reference + .10))
    covered_floor = min(.78, max(.56, reference + .06))
    empty = {}
    for world, (point, area, core, overlay, overlap) in unplanted.items():
        if (overlap or (core >= 0.88 and area >= regular_floor)
                or (core >= 0.95 and overlay >= 0.13 and area >= covered_floor)):
            empty[world] = point
    if spacing is not None:
        if ground_sites >= 9 and ground_hits * 4 < ground_sites:
            return PatchScan((), {}, 0, sites, ground_conflict=True)
        # 相邻格争同一把镰刀时，只把位置最近的格作为逐格证据。
        by_marker = {}
        for world, marker in ready_sites.items():
            x, y = sites[world]
            height = tile * (.83 if world in large_plots else .59) * scale
            gap = hypot(marker[0] - x, marker[1] - y + height)
            if marker not in by_marker or gap < by_marker[marker][0]:
                by_marker[marker] = (gap, world)
        ready_sites = {world: marker for marker, (_, world) in by_marker.items()}
        ready = tuple(ready_sites.values())
        return PatchScan(ready, empty, planted, sites, ready_sites, growing_sites)
    # 布局移动后可接手画面中真实裸田。已有坐标优先，本帧要同时通过裸土面积及颜色核验。
    reconstructed = []
    for point in view.empty:
        if _near(point, tuple(sites.values()) + tuple(reconstructed), 21 * scale):
            continue
        x, y = point
        if not (half_x + 3 < x < 956 - half_x and 96 < y < 420 and atlas.mask[y, x]):
            continue
        evidence = _evidence(hsv, x, y, scale, geometry)
        if evidence is None:
            continue
        area, core, _, plants, _ = evidence
        if plants or core < .94 or area < regular_floor:
            continue
        world = tuple(round(value) for value in atlas.to_world((point,))[0])
        if _near(world, secondary, 15):
            continue
        sites[world] = point
        empty[world] = point
        reconstructed.append(point)

    ready = tuple(point for point in view.ready if not _near(point, protected, 15 * scale))
    return PatchScan(ready, empty, planted, sites)
