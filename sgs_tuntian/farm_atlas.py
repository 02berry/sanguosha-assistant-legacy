"""用屯田参考帧定位相机，并沿地面平移到已知世界位置。"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import atan2, degrees, hypot
from pathlib import Path

import cv2
import numpy as np


_ATLAS_ROOT = Path(__file__).resolve().parent / "assets" / "field_atlas"
_GAME_SIZE = (540, 960)
# 采图时相邻参考帧的实际画面平移量，用于约束规则地块间的相似匹配。
_RECORDED_MOTION = {
    ("01_upper.png", "02_strip.png"): (8, -210),
    ("02_strip.png", "03_lower_entry.png"): (-253, -119),
    ("03_lower_entry.png", "04_lower_west.png"): (-315, -82),
    ("04_lower_west.png", "05_lower_center.png"): (-353, -110),
    ("05_lower_center.png", "06_lower_east.png"): (-325, 100),
    ("06_lower_east.png", "07_lower_tip.png"): (-17, 165),
}


# 只采标志性的岩石、木牌、水槽和建筑部件。耕地、作物和按钮不作备用锚点。
_LANDMARK_CROPS = {
    "01_upper.png": ((149, 213, 226, 334), (385, 164, 470, 246), (369, 386, 517, 454)),
    "02_strip.png": ((378, 175, 518, 249), (458, 251, 523, 316), (667, 359, 734, 408)),
    "03_lower_entry.png": ((419, 241, 480, 279), (519, 300, 624, 388), (692, 188, 753, 232)),
    "04_lower_west.png": ((209, 206, 325, 312), (560, 223, 691, 282), (760, 169, 851, 251)),
    "05_lower_center.png": ((397, 60, 490, 140), (247, 82, 337, 149)),
    "06_lower_east.png": ((288, 74, 374, 131), (72, 195, 156, 243)),
    "07_lower_tip.png": ((272, 240, 360, 300), (538, 53, 647, 111), (54, 332, 151, 411)),
}
_LANDMARK_SCALES = (0.70, 0.77, 0.84, 0.92, 1.0, 1.08, 1.16, 1.26, 1.36)


@dataclass(frozen=True)
class _Features:
    points: np.ndarray
    descriptors: np.ndarray | None


@dataclass(frozen=True)
class Reference:
    name: str
    transform: np.ndarray
    features: _Features


@dataclass(frozen=True)
class _Landmark:
    world: tuple[float, float]
    scale: float
    sized: tuple


@dataclass(frozen=True)
class _Fit:
    transform: np.ndarray
    inliers: int
    coverage: int
    error: float

    @property
    def score(self):
        return self.inliers + 3 * self.coverage - 3 * self.error


def _hud_mask():
    mask = np.zeros(_GAME_SIZE, np.uint8)
    mask[27:527, 17:944] = 255
    mask[:134, :312] = 0
    mask[:68, 504:855] = 0
    mask[:68, 881:] = 0
    mask[140:205, :339] = 0
    mask[444:, :177] = 0
    mask[445:, 509:] = 0
    return mask


def _compose(after, before):
    full = np.vstack((before, (0.0, 0.0, 1.0)))
    return after @ full


def _transform_points(points, transform):
    xy = np.asarray(tuple(points), dtype=np.float64).reshape(-1, 2)
    if not len(xy):
        return ()
    projected = xy @ transform[:, :2].T + transform[:, 2]
    return tuple(map(tuple, projected.tolist()))


def _single(point, transform):
    return _transform_points((point,), transform)[0]


def _same_camera(pose, other, pixels):
    scale = other[0, 0]
    center_shift = (pose - other) @ np.array((480., 270., 1.))
    return abs(pose[0, 0] - scale) <= .025 * scale and hypot(*center_shift) <= pixels * scale


class CameraPoseUnavailable(RuntimeError):
    """无法在当前地图截图上确定镜头所在位置。"""


class Atlas:
    """01 图像的 960×540 像素坐标作为全局定位基准。"""

    def __init__(self, session=None, directory=None):
        self.session = session
        self.mask = _hud_mask()
        self.sift = cv2.SIFT_create(nfeatures=1650, contrastThreshold=0.018)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.references = []
        self.landmarks = []
        self.transform = None
        self._last_match = None
        self._last_verified = None
        self._posed_frame = None
        self._posed_transform = None
        self._posed_match = None
        self._east_edge = None
        self._south_world = None
        self._load(Path(directory) if directory is not None else _ATLAS_ROOT)

    def _features(self, frame, mask=None):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = self.sift.detectAndCompute(gray, self.mask if mask is None else mask)
        if descriptors is None:
            return _Features(np.empty((0, 2), np.float32), None)
        # 匀开视野内的特征，避免一片重复耕地占据多数匹配点。
        per_cell = {}
        keep = []
        for index in sorted(range(len(keypoints)), key=lambda i: -keypoints[i].response):
            x, y = keypoints[index].pt
            cell = int(x // 120), int(y // 90)
            if per_cell.get(cell, 0) >= 38:
                continue
            keep.append(index)
            per_cell[cell] = per_cell.get(cell, 0) + 1
        points = np.asarray([keypoints[i].pt for i in keep], dtype=np.float32)
        return _Features(points, np.ascontiguousarray(descriptors[keep]))

    def _fit(self, source, reference, prior=None):
        lhs, rhs = source.descriptors, reference.descriptors
        if lhs is None or rhs is None or min(len(lhs), len(rhs)) < 14:
            return None
        if prior is not None:
            projected = source.points + np.asarray(prior, dtype=np.float32)
            distance = projected[:, None, :] - reference.points[None, :, :]
            nearby = (np.sum(distance ** 2, axis=2) <= 31 ** 2).astype(np.uint8)
            forward = self.matcher.knnMatch(lhs, rhs, k=2, mask=nearby)
            reverse = self.matcher.knnMatch(rhs, lhs, k=2, mask=np.ascontiguousarray(nearby.T))
        else:
            forward = self.matcher.knnMatch(lhs, rhs, k=2)
            reverse = self.matcher.knnMatch(rhs, lhs, k=2)

        def preferred(options):
            if len(options) == 2 and options[0].distance < 0.76 * options[1].distance:
                return options[0]
            if prior is not None and len(options) == 1 and options[0].distance < 175:
                return options[0]
            return None

        supported = {a.queryIdx: a.trainIdx for options in reverse if (a := preferred(options)) is not None}
        matches = [a for options in forward if (a := preferred(options)) is not None and
                   supported.get(a.trainIdx) == a.queryIdx]
        minimum = 9 if prior is not None else 14
        if len(matches) < minimum:
            return None
        src = np.asarray([source.points[m.queryIdx] for m in matches], dtype=np.float32)
        ref = np.asarray([reference.points[m.trainIdx] for m in matches], dtype=np.float32)
        matrix, flags = cv2.estimateAffinePartial2D(src, ref, method=cv2.RANSAC,
                                                    ransacReprojThreshold=2.8,
                                                    maxIters=2400, confidence=0.997)
        if matrix is None or flags is None:
            return None
        selected = flags[:, 0] != 0
        count = int(selected.sum())
        if count < minimum or count < 0.43 * len(matches):
            return None
        a, b = src[selected], ref[selected]
        spans = np.ptp(a, axis=0)
        cells = {(int(x // 135), int(y // 105)) for x, y in a}
        width, height, coverage = (60, 38, 2) if prior is not None else (100, 67, 4)
        if spans[0] < width or spans[1] < height or len(cells) < coverage:
            return None
        scale = hypot(matrix[0, 0], matrix[1, 0])
        angle = abs(degrees(atan2(matrix[1, 0], matrix[0, 0])))
        if not 0.68 <= scale <= 1.48 or angle > 1.2:
            return None
        # 视角只平移与缩放。抑制 RANSAC 从动画和锯齿误差引入的小角度。
        shift = np.median(b - a * scale, axis=0)
        if prior is not None and (abs(scale - 1.0) > 0.05 or np.linalg.norm(shift - np.asarray(prior)) > 30):
            return None
        error = float(np.median(np.linalg.norm(a * scale + shift - b, axis=1)))
        if error > 2.0:
            return None
        transform = np.array(((scale, 0.0, shift[0]), (0.0, scale, shift[1])), dtype=np.float64)
        return _Fit(transform, count, len(cells), error)

    def _load(self, directory):
        paths = sorted(directory.glob("*.png"))
        if not paths:
            raise RuntimeError(f"未找到屯田参考图：{directory}")
        for path in paths:
            img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None or img.shape[:2] != _GAME_SIZE:
                raise RuntimeError(f"屯田参考图必须是 960×540：{path.name}")
            features = self._features(img)
            if features.descriptors is None or len(features.points) < 14:
                raise RuntimeError(f"参考图中可用于定位的地景不足：{path.name}")
            if not self.references:
                transform = np.eye(2, 3, dtype=np.float64)
            else:
                candidates = []
                previous = self.references[-1]
                motion = _RECORDED_MOTION.get((previous.name, path.name))
                if motion is not None:
                    fit = self._fit(features, previous.features, prior=(-motion[0], -motion[1]))
                    if fit is not None:
                        candidates.append((fit.score, _compose(previous.transform, fit.transform)))
                if not candidates:
                    for ref in reversed(self.references):
                        fit = self._fit(features, ref.features)
                        if fit is not None:
                            candidates.append((fit.score, _compose(ref.transform, fit.transform)))
                if not candidates:
                    raise RuntimeError(f"参考图与前面的地图缺少可确认的重叠：{path.name}")
                transform = max(candidates, key=lambda value: value[0])[1]
            self.references.append(Reference(path.name, transform, features))
            if path.name == "05_lower_center.png":
                soil = self._soil(img)
                corner = self._south_corner(soil, range(195, 437, 9), range(735, 924, 9))
                if corner is not None:
                    self._south_world = _single(corner, transform)
            if path.name == "06_lower_east.png":
                boundary = self._field_boundary(img)
                if boundary is not None:
                    soil, tip, _ = boundary
                    self._east_edge = (_single(tip, transform), tip, soil)
            for x, y, right, bottom in _LANDMARK_CROPS.get(path.name, ()):
                patch = img[y:bottom, x:right]
                sized = tuple((scale, cv2.resize(patch, None, fx=scale, fy=scale,
                                                interpolation=cv2.INTER_LINEAR))
                              for scale in _LANDMARK_SCALES)
                center = (x + (right - x) // 2, y + (bottom - y) // 2)
                self.landmarks.append(_Landmark(_single(center, transform), transform[0, 0], sized))

    def _soil(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (15, 112, 148), (25, 202, 229))
        return cv2.bitwise_and(mask, self.mask)

    def _field_outline(self, frame):
        raw = self._soil(frame)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        closed = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        outline = max(contours, key=cv2.contourArea)
        if cv2.contourArea(outline) < 72000:
            return None
        shape = np.zeros_like(raw)
        cv2.drawContours(shape, (outline,), 0, 255, cv2.FILLED)
        return shape, raw, outline

    def _field_boundary(self, frame):
        field = self._field_outline(frame)
        if field is None:
            return None
        shape, raw, outline = field
        x = int(outline[:, 0, 0].max())
        if not 330 < x < 933:
            return None
        ys = np.flatnonzero(shape[:, x - 1])
        if not len(ys):
            return None
        y = int(np.median(ys))
        if not 106 <= y < 392:
            return None
        return shape, (x, y), raw

    def _plot_spacing(self, raw):
        # 生长状态改变时土色强度会变，耕地菱形间距保持不变。
        values = raw.astype(np.float32) / 255
        interior = cv2.GaussianBlur(values, (0, 0), 14) > 0.45
        high = values - cv2.GaussianBlur(values, (0, 0), 3)
        scores = []
        for dx in range(34, 77):
            dy = round(dx / 2)
            pairs = ((np.s_[:-dy, :-dx], np.s_[dy:, dx:]),
                     (np.s_[:-dy, dx:], np.s_[dy:, :-dx]))
            strength = []
            for lhs, rhs in pairs:
                valid = interior[lhs] & interior[rhs]
                if np.count_nonzero(valid) < 2700:
                    strength.append(0.0)
                    continue
                a, b = high[lhs][valid], high[rhs][valid]
                energy = float((a @ a) * (b @ b)) ** 0.5
                strength.append(float(a @ b) / energy if energy else 0.0)
            scores.append((min(strength), dx))
        top, next_best = sorted(scores, reverse=True)[:2]
        if top[0] < 0.63 or top[0] - next_best[0] < 0.14:
            return None
        return top[1]

    @staticmethod
    def _south_corner(soil, west_x, east_x):
        def edge(columns, slope):
            observations = []
            for x in columns:
                ys = np.flatnonzero(soil[:, x])
                if len(ys) > 16:
                    observations.append(ys[-1] - slope * x)
            if len(observations) < 9:
                return None
            intercept = float(np.median(observations))
            if np.count_nonzero(np.abs(np.asarray(observations) - intercept) <= 5) < .70 * len(observations):
                return None
            return intercept

        west = edge(west_x, 0.5)
        east = edge(east_x, -0.5)
        if west is None or east is None:
            return None
        return east - west, (east + west) / 2

    def _locate_by_south_corner(self, frame):
        if self._south_world is None:
            return None
        field = self._field_outline(frame)
        if field is None:
            return None
        shape, raw, outline = field
        y = int(outline[:, 0, 1].max())
        if not 250 <= y < 427:
            return None
        xs = np.flatnonzero(shape[y - 1, :])
        if not len(xs):
            return None
        x = int(np.median(xs))
        if not 214 <= x <= 746 or np.any(self.mask[y + 12:y + 20, x - 20:x + 20] == 0):
            return None
        corner = self._south_corner(shape, range(x - 180, x - 24, 8), range(x + 25, x + 180, 8))
        if corner is None or hypot(corner[0] - x, corner[1] - y) > 13:
            return None
        spacing = self._plot_spacing(raw)
        if spacing is None:
            return None
        scale = 54.0 / spacing
        shift = np.asarray(self._south_world) - np.asarray(corner) * scale
        return np.array(((scale, 0.0, shift[0]), (0.0, scale, shift[1])))

    def _locate_by_paired_edges(self, frame):
        if self._south_world is None or self._east_edge is None:
            return None
        field = self._field_outline(frame)
        if field is None:
            return None
        shape, _, outline = field
        bottom = int(outline[:, 0, 1].max())
        if not 246 <= bottom <= 426:
            return None
        columns = np.flatnonzero(shape[bottom - 1])
        if not len(columns):
            return None
        south_x = int(np.median(columns))
        east_x = int(outline[:, 0, 0].max())
        if not (92 <= south_x <= 746 and south_x + 360 <= east_x < 927):
            return None
        east_y = np.flatnonzero(shape[:, east_x - 1])
        if not len(east_y) or not 94 <= float(np.median(east_y)) < 392:
            return None

        south = self._south_corner(
            shape, range(max(18, south_x - 178), south_x - 22, 6),
            range(south_x + 24, min(923, south_x + 182), 7),
        )
        if south is None or hypot(south[0] - south_x, south[1] - bottom) > 11:
            return None
        east = (east_x, float(np.median(east_y)))
        world_south = np.asarray(self._south_world)
        world_east = np.asarray(self._east_edge[0])
        screen_delta = np.asarray(east) - south
        world_delta = world_east - world_south
        scale = float((world_delta @ screen_delta) / (screen_delta @ screen_delta))
        if not 0.68 <= scale <= 1.48 or np.linalg.norm(screen_delta * scale - world_delta) > 6:
            return None

        # 已登记的南尖和东尖同屏时，整条下斜边必须相符才采用两点配准。
        # 作物生长会遮住格内的土色，外轮廓仍保留，不依赖逐格裸土周期。
        checks = tuple(range(round(south[0]) + 28, east_x - 24, 14))
        distance = []
        for x in checks:
            edge_y = south[1] - (x - south[0]) * 0.5
            actual = np.flatnonzero(shape[:, x])
            if len(actual) > 14 and self.mask[round(edge_y), x]:
                distance.append(abs(actual[-1] - edge_y))
        if len(distance) < max(24, 0.76 * len(checks)) or np.quantile(distance, .82) > 5:
            return None
        shift = (world_south + world_east - scale * (np.asarray(south) + east)) / 2
        return np.array(((scale, 0.0, shift[0]), (0.0, scale, shift[1])))

    def _locate_by_field_boundary(self, frame):
        if self._east_edge is None:
            return None
        boundary = self._field_boundary(frame)
        if boundary is None:
            return None
        shape, tip, raw = boundary
        spacing = self._plot_spacing(raw)
        if spacing is None:
            return None
        world, origin, reference = self._east_edge
        scale = 54.0 / spacing
        # 最东端同时具有东西向缺口和连续的东南斜边。只比较这片边界，
        # 不用田中重复格子的纹理来决定全局位置。
        offsets_x, offsets_y = np.meshgrid(np.arange(-240, 21, 3), np.arange(-110, 121, 3))
        ref_x, ref_y = origin[0] + offsets_x, origin[1] + offsets_y
        x = np.rint(tip[0] + offsets_x / scale).astype(int)
        y = np.rint(tip[1] + offsets_y / scale).astype(int)
        valid = (x >= 18) & (x < 944) & (y >= 27) & (y < 527)
        yy, xx = y[valid], x[valid]
        valid[valid] &= self.mask[yy, xx] != 0
        if np.count_nonzero(valid) < 0.76 * valid.size:
            return None
        want = reference[ref_y[valid], ref_x[valid]] > 0
        seen = shape[y[valid], x[valid]] > 0
        union = np.count_nonzero(want | seen)
        if (union == 0 or np.count_nonzero(want & seen) < 0.91 * union or
                np.count_nonzero(want == seen) < 0.90 * len(want)):
            return None
        shift = np.asarray(world) - np.asarray(tip) * scale
        return np.array(((scale, 0.0, shift[0]), (0.0, scale, shift[1])))

    def _landmark_matches(self, frame):
        # 遮挡模板区域超过约一成时放弃，以免把 UI 边缘当成地标。
        occupancy = cv2.integral((self.mask > 0).astype(np.uint8))
        matches = []
        for anchor in self.landmarks:
            peaks = []
            for scale, target in anchor.sized:
                h, w = target.shape[:2]
                overlap = occupancy[h:, w:] - occupancy[:-h, w:] - occupancy[h:, :-w] + occupancy[:-h, :-w]
                score = cv2.matchTemplate(frame, target, cv2.TM_CCOEFF_NORMED)
                score[overlap < 0.88 * h * w] = -1
                _, high, _, (x, y) = cv2.minMaxLoc(score)
                if high >= 0.83:
                    peaks.append((high, x + w // 2, y + h // 2, scale))
            if not peaks:
                continue
            peaks.sort(reverse=True)
            score, x, y, scale = peaks[0]
            if any(other > score - 0.034 and hypot(x - ox, y - oy) > 40
                   for other, ox, oy, _ in peaks[1:]):
                continue
            matches.append((score, np.array((x, y)), np.array(anchor.world), anchor.scale / scale))
        return matches

    def _locate_by_landmarks(self, frame):
        matches = self._landmark_matches(frame)
        candidates = []
        for lhs, rhs in combinations(matches, 2):
            world_delta = rhs[2] - lhs[2]
            screen_delta = rhs[1] - lhs[1]
            if np.linalg.norm(screen_delta) < 65 or np.linalg.norm(world_delta) < 65:
                continue
            scale = float(world_delta @ screen_delta / (screen_delta @ screen_delta))
            if not 0.68 <= scale <= 1.48 or np.linalg.norm(world_delta - screen_delta * scale) > 6:
                continue
            shift = (lhs[2] + rhs[2] - (lhs[1] + rhs[1]) * scale) / 2
            good = []
            for score, screen, world, zoom in matches:
                if abs(zoom / scale - 1.0) > 0.10 or np.linalg.norm(screen * scale + shift - world) > 6:
                    continue
                if all(np.linalg.norm(world - seen) > 48 for _, seen in good):
                    good.append((score, world))
            if len(good) >= 2:
                matrix = np.array(((scale, 0.0, shift[0]), (0.0, scale, shift[1])))
                candidates.append((sum(score for score, _ in good), matrix))
        if not candidates:
            return None
        candidates.sort(key=lambda option: -option[0])
        top, best = candidates[0]
        center = _single((480, 270), best)
        for score, matrix in candidates[1:]:
            if score < top - 0.20:
                break
            alternate = _single((480, 270), matrix)
            if hypot(center[0] - alternate[0], center[1] - alternate[1]) > 27:
                return None
        return best

    def locate(self, frame):
        """返回画面到全局的 2×3 矩阵。定位不唯一时返回 None。"""
        if frame is not None and not frame.flags.writeable:
            if frame is self._posed_frame:
                self.transform = self._posed_transform
                self._last_match = self._posed_match
                return self.transform
            result = self._locate(frame)
            self._posed_frame = frame
            self._posed_transform = result
            self._posed_match = self._last_match
            return result
        return self._locate(frame)

    def _locate(self, frame):
        self.transform = None
        self._last_match = None
        if frame is None or frame.shape[:2] != _GAME_SIZE:
            return None
        features = self._features(frame)
        candidates = []
        for index, reference in enumerate(self.references):
            fit = self._fit(features, reference.features)
            if fit is not None:
                candidates.append((fit.score, index, _compose(reference.transform, fit.transform)))
        if not candidates:
            self.transform = self._locate_by_paired_edges(frame)
            self._last_match = "东南双边界"
            if self.transform is None:
                self.transform = self._locate_by_field_boundary(frame)
                self._last_match = "东侧耕地边界"
            if self.transform is None:
                self.transform = self._locate_by_south_corner(frame)
                self._last_match = "南角耕地边界"
            if self.transform is None:
                self.transform = self._locate_by_landmarks(frame)
                self._last_match = "地标" if self.transform is not None else None
            if self.transform is not None:
                self._last_verified = self.transform
            return self.transform
        candidates.sort(key=lambda value: value[0], reverse=True)
        lead_score, ref_index, transform = candidates[0]
        center = _single((480, 270), transform)
        for score, _, alternate in candidates[1:]:
            if score < 0.82 * lead_score:
                break
            other = _single((480, 270), alternate)
            if hypot(center[0] - other[0], center[1] - other[1]) > 34:
                self.transform = self._locate_by_landmarks(frame)
                self._last_match = "地标" if self.transform is not None else None
                if self.transform is not None:
                    self._last_verified = self.transform
                return self.transform
        self._last_match = self.references[ref_index].name
        self.transform = transform
        self._last_verified = transform
        return transform

    def to_world(self, points, transform=None):
        matrix = self.transform if transform is None else transform
        if matrix is None:
            raise RuntimeError("未确认当前屯田视角的位置。")
        return _transform_points(points, matrix)

    def to_screen(self, points, transform=None):
        matrix = self.transform if transform is None else transform
        if matrix is None:
            raise RuntimeError("未确认当前屯田视角的位置。")
        return _transform_points(points, cv2.invertAffineTransform(matrix))

    def _gesture(self, frame, delta):
        dx, dy = delta
        h, w = _GAME_SIZE
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        grass = cv2.inRange(hsv, (35, 70, 110), (80, 225, 245))
        gestures = []
        for y in range(92, 443, 30):
            for x in range(57, 910, 42):
                if not self.mask[y, x]:
                    continue
                if np.count_nonzero(grass[y - 9:y + 10, x - 9:x + 10]) < 344:
                    continue
                patch = hsv[y - 9:y + 10, x - 9:x + 10]
                if patch[:, :, 0].std() > 4.0 or patch[:, :, 2].std() > 9.5:
                    continue
                ratio_x = ((w - 28 - x) / dx if dx > 0 else (x - 28) / -dx) if dx else 1.0
                ratio_y = ((h - 87 - y) / dy if dy > 0 else (y - 82) / -dy) if dy else 1.0
                fraction = min(1.0, 430.0 / hypot(dx, dy), ratio_x, ratio_y)
                if fraction <= 0:
                    continue
                end_x, end_y = round(x + dx * fraction), round(y + dy * fraction)
                if (hypot(end_x - x, end_y - y) < 16 or not self.mask[end_y, end_x]):
                    continue
                gestures.append((fraction - float(patch[:, :, 2].std()) * 0.001, (x, y), (end_x, end_y)))
        if not gestures:
            return None
        _, start, end = max(gestures, key=lambda item: item[0])
        return start, end

    def _recovery_gesture(self, frame, attempt):
        soil = self._soil(frame)
        is_dense_field = np.count_nonzero(soil) > 0.19 * np.count_nonzero(self.mask)
        if is_dense_field:
            # 在下沿麦田缺地标时，把视野拉回有羊圈、围栏和岩石的一侧。
            hints = ((184, 80), (193, 104), (172, -58))
        elif self._last_verified is not None:
            # 界面切换后的第一帧仍可能处于近景，仅在草地上作短距离找回。
            x, _ = _single((480, 270), self._last_verified)
            hints = ((148, 67), (148, -79), (-115, 68)) if x > 900 else (
                (117, 70), (-164, -23), (149, -92)
            )
        else:
            return None
        return self._gesture(frame, hints[attempt])

    def _drag_map(self, gesture):
        start, end = gesture
        if hypot(end[0] - start[0], end[1] - start[1]) >= 150:
            # 大段转场复用地图搜索已经采用的匀速 490ms 滑动。
            self.session.wait(0)
            self.session.emulator.swipe(*start, *end, 490)
        else:
            self.session.drag(start, (end,))
        self.session.wait(0.34)
        return self.session.expect(lambda current: current.screen == "map", "拖动后未回到屯田地图。")

    def _confirm_turn(self, pose):
        def stable(current):
            nonlocal pose
            latest = self.locate(self.session.last_frame) if current.screen == "map" else None
            confirmed = latest is not None and pose is not None and _same_camera(latest, pose, 6)
            pose = latest
            return confirmed

        view = self.session.expect(stable, "拖动回摆时未能确认稳定的屯田视角。", timeout=1.5, delay=0.12)
        return view, pose

    def goto(self, global_point, view, *, anchor=(480, 270), tolerance=28, max_steps=9, accept=None,
             work_here=None, on_move=None, allow_route=None):
        """在地图里把世界位置移到指定画面锚点附近。"""
        if self.session is None:
            raise RuntimeError("地图导航需要一个正在运行的屯田会话。")
        previous = None
        previous_pose = older_pose = None
        stagnant = 0
        recoveries = 0

        def drag(gesture, pose, *, recovery=False):
            nonlocal view
            from time import monotonic

            begin = monotonic()
            if allow_route is not None and not allow_route(pose, global_point, gesture, recovery):
                raise CameraPoseUnavailable("最近两次在相同方向无进展，本轮暂停重复移镜。")
            error = None
            try:
                view = self._drag_map(gesture)
                return view
            except RuntimeError as exc:
                error = str(exc)
                raise
            finally:
                if on_move is not None:
                    latest = self.locate(self.session.last_frame) if error is None else None
                    on_move(pose, latest, gesture, recovery, round((monotonic() - begin) * 1000), error)

        for step in range(max_steps + 1):
            frame = self.session.last_frame
            if view.screen != "map":
                raise RuntimeError("未处于屯田地图，暂停地图平移。")
            pose = self.locate(frame)
            if pose is None and work_here is not None and work_here(view):
                return view
            while pose is None and recoveries < 3:
                gesture = self._recovery_gesture(frame, recoveries)
                if gesture is None:
                    break
                recoveries += 1
                view = drag(gesture, pose, recovery=True)
                frame = self.session.last_frame
                pose = self.locate(frame)
                if pose is None and work_here is not None and work_here(view):
                    return view
            if pose is None:
                raise CameraPoseUnavailable("没有可靠的屯田地图位置，暂停地图平移。")
            reversed_to_old = (older_pose is not None and _same_camera(pose, older_pose, 12)
                               and not _same_camera(pose, previous_pose, 24))
            if reversed_to_old:
                # 地图界面可在滑动动画中先被识别，复拍定位后再判断是否真的回摆。
                view, pose = self._confirm_turn(pose)
                frame = self.session.last_frame
            if accept is not None and accept(view):
                return view
            (point,) = self.to_screen((global_point,))
            dx, dy = anchor[0] - point[0], anchor[1] - point[1]
            if hypot(dx, dy) <= tolerance:
                return view
            if reversed_to_old and _same_camera(pose, older_pose, 12):
                raise RuntimeError("地图反复回到同一视角，本次暂停拖动。")
            if previous is not None:
                stagnant = stagnant + 1 if hypot(point[0] - previous[0], point[1] - previous[1]) < 6 else 0
            if stagnant >= 2 or step == max_steps:
                break
            gesture = self._gesture(frame, (dx, dy))
            if gesture is None:
                raise RuntimeError("当前视野没有可用于安全拖动的空地。")
            view = drag(gesture, pose)
            previous = point
            older_pose, previous_pose = previous_pose, pose
        raise RuntimeError("地图拖动后仍未到达目标视野。")
