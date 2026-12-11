"""把已登记的耕地和实拍地标定位到同一个全景坐标系。"""
from dataclasses import dataclass, replace
from functools import lru_cache
import json
from math import hypot
from pathlib import Path

import cv2
import numpy as np

from farm_atlas import Atlas, Reference


_LAYOUT = Path(__file__).resolve().parent / "assets" / "field_layout"


@dataclass(frozen=True)
class FieldRegion:
    key: str
    name: str
    world: tuple[int, int]
    plots: tuple[tuple[int, int], ...]
    large_plots: tuple[tuple[int, int], ...] = ()
    viewpoints: tuple[tuple[int, int], ...] = ()


@lru_cache(maxsize=1)
def _calibration():
    return json.loads((_LAYOUT / "regions.json").read_text(encoding="utf-8"))


def regions():
    measured = _calibration()
    return tuple(
        FieldRegion(row["key"], row["name"], tuple(row["world"]),
                    tuple(map(tuple, row["plots"])), tuple(map(tuple, row.get("large_plots", ()))),
                    tuple(map(tuple, row.get("viewpoints", ()))))
        for row in measured["regions"]
    )


def spacing():
    return _calibration()["spacing"]


@lru_cache(maxsize=1)
def _four_field_calibration():
    return json.loads((_LAYOUT / "four_fields.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def four_field_regions():
    """三片横向规则田及一片黄金混合田，沿用果园与设施的世界坐标系。"""
    step = spacing()
    regions = []
    for entry in _four_field_calibration()["regions"]:
        x, y = entry["anchor"]
        large = ()
        if entry["shape"] == "staggered_8_by_5":
            plots = tuple((round(x + (2 * col - row % 2) * step), round(y + row * step / 2))
                          for row in range(8) for col in range(5))
            center = plots[4 * 5 + 2]
        elif entry["shape"] == "gold_ring_4_by_4":
            # 一个四格黄金田的触点在中心，由十二个普通田位围绕。
            ring = ((-1, -2), (0, -3), (1, -2), (2, -1), (3, 0), (2, 1), (1, 2),
                    (0, 3), (-1, 2), (-2, 1), (-3, 0), (-2, -1))
            center = round(x), round(y)
            large = (center,)
            plots = (*large, *((round(x + col * step), round(y + row * step / 2)) for col, row in ring))
        else:
            raise ValueError(f"未登记的四田形状：{entry['shape']}")
        regions.append(FieldRegion(entry["key"], entry["name"], center, plots, large, (center,)))
    return tuple(regions)


@lru_cache(maxsize=1)
def left_lattice_cells():
    """左田按两条斜轴拟合整片田，保留现有世界坐标和田格编号。"""
    points = np.asarray(regions()[0].plots, dtype=np.float64)
    step = spacing()
    nominal = np.array(((step, step / 2), (-step, step / 2)))
    continuous = (points - points[0]) @ np.linalg.inv(nominal)
    indices = np.rint(continuous).astype(int)
    base = {(column, row) for column in range(11) for row in range(8)}
    ends = {(column, row) for column in (-1, 11) for row in range(2, 6)}
    if (len(indices) != len(base | ends) or set(map(tuple, indices)) != base | ends
            or np.max(np.abs(continuous - indices)) > .1):
        raise ValueError("左田登记与8×11加两端各4格不一致。")
    basis = np.column_stack((indices, np.ones(len(indices))))
    transform = np.linalg.lstsq(basis, points, rcond=None)[0]
    # 相邻菱形共用从田格中心相距半步的四条边。
    corner_offsets = np.array(((-.5, .5), (-.5, -.5), (.5, -.5), (.5, .5)))
    cells = {}
    for registered, index in zip(points, indices):
        center = np.r_[index, 1] @ transform
        corners = center + corner_offsets @ transform[:2]
        cells[tuple(registered.astype(int))] = (center, corners)
    return cells


def _northern_field_pose(frame, empty, *, mature_wheat=()):
    """北侧相邻两片田各用一条可见外缘校准，排除重复格阵导致的整行错位。"""
    bare = tuple(point for point in empty if 35 <= point[0] <= 910 and 110 <= point[1] <= 440)
    wheat = tuple(point for point in mature_wheat if 35 <= point[0] <= 937 and 110 <= point[1] <= 440)
    if len(bare) < 14:
        return None
    points = np.asarray((*bare, *wheat), dtype=float)
    if len(set(map(tuple, points))) != len(points):
        return None
    dx, dy = np.abs(points[:, None] - points[None]).transpose(2, 0, 1)
    steps = dx[(31 < dx) & (dx < 65) & (np.abs(dx - 2 * dy) <= 3)]
    if len(steps) < 16:
        return None
    pitch = float(np.median(steps))
    if np.mean(np.abs(steps - pitch) <= 2) < .72:
        return None
    scale = spacing() / pitch
    north, east = four_field_regions()[:2]
    world = np.asarray((*north.plots, *east.plots))
    split = len(north.plots)
    north_ids = frozenset(range(split))
    shift = (world[None] - points[:, None] * scale).reshape(-1, 2)
    # 同一偏移的候选先合并，再在命中的真实格心上精配准。
    centers = np.unique(np.rint(shift / 2), axis=0) * 2
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, (28, 70, 105), (51, 255, 255)) != 0
    soil = cv2.inRange(hsv, (12, 94, 105), (26, 255, 255)) != 0
    lo_x, hi_x = north.world[0] + spacing(), east.world[0] - spacing()
    lo_y, hi_y = east.plots[0][1] - 110, north.world[1] + 80
    mid = np.array((480, 270))

    def exposed_edge(projection, matching, start, direction):
        count = 0
        for index in range(start, start + 5):
            x, y = projection[index]
            if index not in matching or not (34 <= x <= 937 and 110 <= y <= 425):
                continue
            inside = y + direction * round(.19 * pitch)
            beyond = y + direction * round(.43 * pitch)
            if ((x < 340 and min(inside, beyond) < 205) or max(inside, beyond) > 445
                    or x + round(.34 * pitch) + 2 >= frame.shape[1]):
                continue
            left, right = x - round(.34 * pitch), x + round(.34 * pitch)
            if all(soil[inside - 2:inside + 3, column - 2:column + 3].mean() > .60
                   and grass[beyond - 2:beyond + 3, column - 2:column + 3].mean() > .60
                   for column in (left, right)):
                count += 1
        return count

    candidates = []
    seen = set()
    for offset in centers:
        x, y = offset + mid * scale
        if not (lo_x <= x <= hi_x and lo_y <= y <= hi_y):
            continue
        projected = (world - offset) / scale
        distances = np.linalg.norm(projected[None] - points[:, None], axis=2)
        valid = distances.min(axis=1) < 5
        if np.count_nonzero(valid) < .88 * len(points):
            continue
        matching = distances[valid].argmin(axis=1)
        unique = frozenset(matching.tolist())
        if unique in seen or len(unique) != len(matching) or min(len(unique & north_ids),
                                                                 len(unique - north_ids)) < 5:
            continue
        seen.add(unique)
        exact = (world[matching] - points[valid] * scale).mean(axis=0)
        projection = np.rint((world - exact) / scale).astype(int)
        outer_support = [max(exposed_edge(projection, unique, start, -1),
                             exposed_edge(projection, unique, start + split - 5, 1))
                         for start in (0, split)]
        if min(outer_support) >= 2:
            candidates.append((len(unique), exact))
    if not candidates:
        return None
    score, optimum = max(candidates, key=lambda item: item[0])
    if any(count >= score - 2 and np.linalg.norm(optimum - other) > 4 for count, other in candidates):
        return None
    return np.array(((scale, 0., optimum[0]), (0., scale, optimum[1])))


def _drag_bare_field_pose(frame, empty, before, motion):
    """移镜前镜头有效、移镜后整片裸田四十格都能对上时，用独立田缘复核位移。"""
    if len(empty) < 40:
        return None
    points = np.asarray(empty, dtype=float)
    reference = cv2.invertAffineTransform(before)
    pitch = spacing() / before[0, 0]
    tolerance = min(20., .42 * pitch)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, (28, 70, 105), (53, 255, 255)) != 0
    soil = cv2.inRange(hsv, (12, 94, 105), (26, 255, 255)) != 0

    def exterior(row, direction):
        support = 0
        for x, y in row:
            x, y = round(x), round(y)
            inner = y + direction * round(.19 * pitch)
            outside = y + direction * round(.44 * pitch)
            side = round(.35 * pitch)
            if not (x - side >= 3 and x + side < 957 and 76 <= outside <= 444):
                continue
            if x < 345 and 132 <= min(inner, outside) <= 204:
                continue
            if all(soil[inner-2:inner+3, px-2:px+3].mean() >= .6
                   and grass[outside-2:outside+3, px-2:px+3].mean() >= .6
                   for px in (x-side, x+side)):
                support += 1
        return support >= 2

    candidates = []
    for region in four_field_regions()[:3]:
        world = np.column_stack((np.asarray(region.plots), np.ones(40)))
        expected = world @ reference.T + motion
        distances = np.linalg.norm(expected[:, None] - points[None], axis=2)
        nearest = distances.argmin(axis=1)
        shift = np.median(points[nearest] - expected, axis=0)
        if np.linalg.norm(shift) > tolerance:
            continue
        actual = expected + shift
        distances = np.linalg.norm(actual[:, None] - points[None], axis=2)
        nearest = distances.argmin(axis=1)
        if len(set(nearest)) != 40 or distances.min(axis=1).max() > 4.5:
            continue
        if not exterior(actual[:5], -1) or not exterior(actual[-5:], 1):
            continue
        projection = reference.copy()
        projection[:, 2] += motion + (points[nearest] - expected).mean(axis=0)
        candidates.append(cv2.invertAffineTransform(projection))
    return candidates[0] if len(candidates) == 1 else None


def _receipt_replaces_alias(current, receipt, confirmed, empty):
    """同一笔已收的格心能在实拍中成片对上时，排除紧邻同形田的定位。"""
    if len(confirmed) < 6 or len(empty) < 6:
        return False
    world = np.column_stack((np.asarray(sorted(confirmed)), np.ones(len(confirmed))))
    pixels = np.asarray(empty)

    def hits(projection):
        distance = np.linalg.norm((world @ projection.T)[:, None] - pixels[None], axis=2)
        nearest = distance.argmin(axis=1)
        return len(set(nearest[distance.min(axis=1) <= 7]))

    direct = hits(receipt)
    return direct >= 6 and hits(cv2.invertAffineTransform(current)) <= min(2, direct - 5)


class FieldAtlas(Atlas):
    """使用实拍全景的田位、地标和已经独立核对过的平移/比例。"""

    def __init__(self, session=None, *, four_fields=None):
        self.four_fields = bool(getattr(session, "four_field_layout", False) if four_fields is None else four_fields)
        super().__init__(session, directory=_LAYOUT)
        self._tracked_frame = None
        self._tracked_pose = None
        self._last_map_anchor = None
        self._bare_field_frame = None
        self._receipt_frame = None
        self._workstation_mask = cv2.erode(self.mask, np.ones((9, 9), np.uint8))

    def _visible_plots(self, region, points, projected, scale, harvest):
        visible = set()
        for world, position in zip(points, projected):
            x, y = map(round, position)
            if not (46 <= x <= 914 and 98 <= y <= 426 and self._workstation_mask[y, x]):
                continue
            if harvest:
                height = spacing() * (.83 if world in region.large_plots else .59) / scale
                marker = y - round(height)
                if not 88 <= marker <= 449 or (x < 314 and marker < 134) or (x < 342 and 139 <= marker <= 201):
                    continue
            visible.add(world)
        return visible

    def workstation_visibility(self, region, *, center=None, harvest=False):
        """以当前镜头或指定屏幕中心估算可读的登记格。只用于选视角。"""
        if self.transform is None:
            return set()
        scale = float(self.transform[0, 0])
        if center is None:
            projected = self.to_screen(region.plots)
        else:
            sx, sy = center
            projected = ((480 + (x - sx) / scale, 270 + (y - sy) / scale) for x, y in region.plots)
        return self._visible_plots(region, region.plots, projected, scale, harvest)

    def best_workstation(self, region, points=None, *, avoid=(), harvest=False):
        """用登记格找互补镜头。持久台账中的遮挡格仍要以实拍归类。"""
        wanted = set(region.plots if points is None else points) & set(region.plots)
        predefined = region.viewpoints or (region.world,)
        if not wanted:
            return None
        candidates = tuple(dict.fromkeys((*predefined, *region.plots)))
        candidates = tuple(point for point in candidates if all(hypot(
            point[0] - prior[0], point[1] - prior[1]) > 10 for prior in avoid))
        if not candidates:
            return None
        if self.transform is None:
            return candidates[0]
        cx, cy = self.to_world(((480, 270),))[0]
        current = len(wanted & self.workstation_visibility(region, harvest=harvest))
        best, score = None, (current, float("-inf"))
        for sx, sy in candidates:
            count = len(wanted & self.workstation_visibility(region, center=(sx, sy), harvest=harvest))
            travel = hypot(sx - cx, sy - cy)
            if count > current and (count, -travel) > score:
                best, score = (sx, sy), (count, -travel)
        return best

    def _gesture(self, frame, delta):
        # 每步留足重叠建筑与田缘，可在绝对定位丢失时确认相对位移。
        length = hypot(*delta)
        limit = 205 if self.four_fields else 270
        if length > limit:
            delta = tuple(part * limit / length for part in delta)
        return super()._gesture(frame, delta)

    def _drag_map(self, gesture):
        """固定登记镜头需要按停止点落位，避免释放时的惯性二次平移。"""
        session = self.session
        if not session.emulator.fast_touch:
            return super()._drag_map(gesture)
        previous = session.last_frame
        before = self.locate(previous)
        independently_located = before is not None and self._tracked_frame is not previous
        start, end = gesture
        steps = max(4, round(hypot(end[0] - start[0], end[1] - start[1]) / 10))
        session.wait(0)
        try:
            session.emulator.touch_down(*start)
            session.wait(.045)
            for step in range(1, steps + 1):
                session.wait(.022)
                part = step / steps
                session.emulator.touch_move(*(round(a + (b-a) * part) for a, b in zip(start, end)))
            # 上举前重复发出静止坐标，游戏不再沿拖动方向加速滑出两到三倍。
            for _ in range(4):
                session.wait(.06)
                session.emulator.touch_move(*end)
        finally:
            session.emulator.touch_up()
        session.wait(.17)
        view = session.expect(lambda view: view.screen == "map", "移镜后未回到屯田地图。", delay=.12)
        frame = session.last_frame
        absolute = self.locate(frame)
        if before is not None:
            motion = np.asarray(end) - start
            if self.four_fields and absolute is not None:
                center = np.array((480., 270., 1.))
                displacement = cv2.invertAffineTransform(absolute) @ np.append(before @ center, 1.) - center[:2]
                allowed = max(24., .18 * np.linalg.norm(motion))
                if np.linalg.norm(displacement - motion) > allowed:
                    # 两片同形同作物田可能错配为整片位移。相机不可能在短拖后瞬移过去。
                    absolute = None
                    self._tracked_frame, self._tracked_pose = frame, None
                    self._posed_frame = None
                    self._last_verified = before
                    self._last_map_anchor = previous, before
            if (absolute is None and not self.track(previous, before, frame, expected=motion)
                    and self.four_fields and independently_located):
                pose = _drag_bare_field_pose(frame, view.empty, before, motion)
                if pose is not None:
                    self._tracked_frame, self._tracked_pose = frame, pose
                    self._bare_field_frame = frame
                    self._posed_frame = None
        return view

    def _locate(self, frame):
        live_view = (self.session.vision.inspect(frame)
                     if self.four_fields and self.session is not None and frame is not None
                     and frame is self.session.last_frame else None)
        map_frame = live_view is not None and live_view.screen == "map"
        if frame is not None and frame is self._tracked_frame:
            self._last_match = None
            if self._tracked_pose is not None:
                self._last_match = "同一田区的上一帧"
                if frame is self._bare_field_frame:
                    self._last_match = "移镜后四十格裸田与外缘"
                elif frame is self._receipt_frame:
                    self._last_match = "已收田的同格裸土回执"
            self.transform = self._tracked_pose
        else:
            self.transform = super()._locate(frame)
            if map_frame and self.transform is None and self._last_map_anchor is not None:
                before, pose = self._last_map_anchor
                if before is not frame and self.remember_stationary_return(before, pose, frame):
                    self._last_match = "静止地图的相邻帧"
                    self.transform = self._tracked_pose
            if map_frame and self.transform is None:
                self.transform = _northern_field_pose(frame, live_view.empty)
                if self.transform is None and len(live_view.empty) >= 14 and len(live_view.ready) >= 5:
                    from farm_harvest import _crop

                    # 一片收空、一片待收时，以已见镰刀和小麦外形补齐第二片的格心。
                    mature = tuple(crop.ground for mark in live_view.ready
                                   if (crop := _crop(self.session.vision, frame, mark)) is not None
                                   and not crop.big)
                    if len(mature) >= 5:
                        self.transform = _northern_field_pose(frame, live_view.empty, mature_wheat=mature)
                if self.transform is not None:
                    self._last_match = "北侧两片田的独立外缘"
                    self._last_verified = self.transform
        if map_frame and self.transform is not None:
            self._last_map_anchor = frame, self.transform
        return self.transform

    def _locate_by_paired_edges(self, frame):
        return None if self.four_fields else super()._locate_by_paired_edges(frame)

    def _locate_by_south_corner(self, frame):
        return None if self.four_fields else super()._locate_by_south_corner(frame)

    def _locate_by_field_boundary(self, frame):
        return None if self.four_fields else super()._locate_by_field_boundary(frame)

    def remember_tool_receipt(self, frame, world_to_screen, *, harvested=()):
        """后验两帧已归到同一地图时，下一轮继续沿用本次实拍坐标。"""
        if frame is None or world_to_screen is None:
            return
        current = self.locate(frame)
        replace_alias = False
        if current is not None and self.four_fields and self.session is not None and len(harvested) >= 6:
            view = self.session.vision.inspect(frame)
            replace_alias = view.screen == "map" and _receipt_replaces_alias(
                current, world_to_screen, harvested, view.empty)
        if current is None or replace_alias:
            self._tracked_frame = frame
            self._tracked_pose = cv2.invertAffineTransform(world_to_screen)
            self._posed_frame = None
            if replace_alias:
                from farm_field_trace import save_evidence, trace

                self._receipt_frame = frame
                self._last_verified = self._tracked_pose
                self._last_map_anchor = frame, self._tracked_pose
                trace(self.session, "harvest_receipt_relocated", field=getattr(self.session, "active_field_key", None),
                      confirmed=len(harvested), before=current.tolist(), after=self._tracked_pose.tolist())
                patch = getattr(self.session, "field_patch_id", 0)
                save_evidence(self.session, f"patch_{patch:03d}_harvest_receipt_relocated", frame)

    def remember_stationary_return(self, before, verified_pose, after):
        """无地图手势的面板退出后，只在前后实拍证实同一视角时接续定位。"""
        if (before is None or after is None or verified_pose is None
                or before.shape != (540, 960, 3) or after.shape != before.shape
                or verified_pose.shape != (2, 3) or not np.isfinite(verified_pose).all()
                or verified_pose[0, 0] <= 0):
            return False
        source, reference = self._features(after), self._features(before)
        center = np.array((480., 270., 1.))

        def stationary(fit):
            return (fit is not None and fit.inliers >= 24 and fit.coverage >= 5 and fit.error <= 1.25
                    and abs(fit.transform[0, 0] - 1.) <= .015
                    and np.linalg.norm(fit.transform @ center - center[:2]) <= 6.)

        guided = self._fit(source, reference, prior=(0., 0.))
        if not stationary(guided):
            return False
        # 大片同作物田有周期纹理，只根据预期零位移找邻点可能得到假恒等。
        independent = self._fit(source, reference)
        if not stationary(independent) or np.linalg.norm((guided.transform - independent.transform) @ center) > 2.:
            return False
        self._tracked_frame = after
        self._tracked_pose = verified_pose @ np.vstack((independent.transform, (0., 0., 1.)))
        if self._posed_frame is after:
            self._posed_frame = None
        return True

    def track(self, before, verified_pose, frame, *, expected=None):
        """只在同一片田连续操作时，从已独立校准的前帧找回当前镜头。"""
        if before is None or frame is None or verified_pose is None:
            return False
        current, previous = self._features(frame), self._features(before)
        fit = self._fit(current, previous)
        if self.four_fields and expected is not None:
            # 已知在空地上拖了多少。只匹配这次位移附近的纹理，消除规则田之间的整格歧义。
            guided = self._fit(current, previous, prior=-np.asarray(expected, dtype=np.float32))
            if guided is not None:
                fit = guided
        if fit is None:
            return False
        center = np.array((480., 270., 1.))
        pose = verified_pose @ np.vstack((fit.transform, (0., 0., 1.)))
        if np.linalg.norm((pose - verified_pose) @ center) > 230:
            return False
        if expected is not None:
            if abs(float(pose[0, 0] / verified_pose[0, 0]) - 1) > .04:
                return False
            observed = cv2.invertAffineTransform(pose) @ np.append(verified_pose @ center, 1.) - center[:2]
            if np.linalg.norm(observed - expected) > max(18, .16 * np.linalg.norm(expected)):
                return False
        self._tracked_frame, self._tracked_pose = frame, pose
        if self._posed_frame is frame:
            self._posed_frame = None
        return True

    def _reference_features(self, image, rectangles, to_original=None, *, boundary=None):
        features = self._features(image)
        if not (rectangles or boundary) or features.descriptors is None:
            return features
        points = features.points
        if to_original is not None:
            points = cv2.transform(points[None], to_original)[0]
        x, y = points.T
        keep = np.zeros(len(points), dtype=bool)
        for left, top, right, bottom in rectangles:
            keep |= (left <= x) & (x < right) & (top <= y) & (y < bottom)
        if boundary:
            contour = np.asarray(boundary["contour"], np.float32)
            width = boundary["outer_width"]
            # 只取田缘外露的土边、草地和固定建筑。成熟作物所在的格心不会参与配准。
            keep |= np.array([
                -width <= cv2.pointPolygonTest(contour, tuple(map(float, point)), True) <= 1.0
                for point in points
            ])
        return replace(features, points=features.points[keep], descriptors=features.descriptors[keep])

    def _features(self, frame, mask=None):
        return super()._features(frame, self._scene_mask if self.four_fields and mask is None else mask)

    def _load(self, directory):
        original = _calibration()["references"]
        if self.four_fields:
            # 防止头像、任务横条、工具栏的固定纹理把三块相同的田都认到同一位置。
            self._scene_mask = self.mask.copy()
            self._scene_mask[:66] = 0
            self._scene_mask[:203, :330] = 0
            self._scene_mask[399:, 174:776] = 0
            self._scene_mask[438:] = 0
            references = tuple(ref for ref in original if ref.get("landmarks") and not ref.get("boundary"))
            references += tuple(_four_field_calibration()["references"])
        else:
            references = original
        for reference in references:
            file = directory / reference["file"]
            image = cv2.imdecode(np.fromfile(file, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (540, 960):
                raise RuntimeError(f"分区田地图参考图尺寸错误：{file.name}")
            matrix = np.asarray(reference["screen_to_world"], np.float64)
            landmarks = reference.get("landmarks", ())
            boundary = reference.get("boundary")
            features = self._reference_features(image, landmarks, boundary=boundary)
            if matrix.shape != (2, 3):
                raise RuntimeError(f"分区田地图缺少足够可核对的地标：{file.name}")
            if features.descriptors is None or len(features.points) < 14:
                if self.four_fields and reference in original:
                    # 一些旧镜头的狭小有效区被新版 HUD 掩膜裁掉，仍保留其它固定地景。
                    continue
                raise RuntimeError(f"分区田地图缺少足够可核对的地标：{file.name}")
            self.references.append(Reference(file.name, matrix, features))
            if matrix[0, 0] < .75 and not self.four_fields:
                # 广角与近景比例超过地图配准的单步范围时，额外保留同一实拍的全景比例。
                wide = cv2.warpAffine(image, matrix, (960, 540))
                wide_features = self._reference_features(wide, landmarks, cv2.invertAffineTransform(matrix),
                                                         boundary=boundary)
                self.references.append(Reference(file.stem + "_wide", np.eye(2, 3), wide_features))

    def _recovery_gesture(self, frame, attempt):
        gesture = super()._recovery_gesture(frame, attempt)
        if gesture is not None:
            return gesture
        # 入口也可能保留上次镜头。只拖可核对的净草地，等地标重新配准再操作田块。
        hints = ((-145, 78), (181, 63), (83, -175))
        return self._gesture(frame, hints[attempt])
