"""识别固定果园中的月光宝盒、成熟火龙果和桃树。"""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


_ASSETS = Path(__file__).resolve().parent / "assets" / "vision"
_ORCHARD_SCALES = (0.78, 0.85, 0.93, 1.0, 1.07, 1.15, 1.24, 1.35, 1.46, 1.56, 1.64, 1.76, 1.9)
_MARKER_SCALES = (0.80, 0.88, 0.96, 1.03, 1.10, 1.18, 1.27, 1.37, 1.46, 1.57, 1.69, 1.82, 1.96)


@lru_cache(maxsize=196)
def _template(name, scale):
    path = _ASSETS / f"{name}.png"
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"果园模板无法读取：{path.name}")
    if scale != 1.0:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    return image


_frame_cache = {}
_cached_frame = None


def _points(frame, name, scales, threshold, bounds):
    global _cached_frame
    key = name, tuple(scales), threshold, bounds
    if frame is not _cached_frame or frame.flags.writeable:
        _frame_cache.clear()
        _cached_frame = frame
    elif key in _frame_cache:
        return _frame_cache[key]
    x0, y0, x1, y1 = bounds
    roi = frame[y0:y1, x0:x1]
    coarse = cv2.resize(roi, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    candidates = []
    for scale in scales:
        target = _template(name, scale)
        h, w = target.shape[:2]
        if w > roi.shape[1] or h > roi.shape[0]:
            continue
        small = cv2.resize(target, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        scores = cv2.matchTemplate(coarse, small, cv2.TM_CCOEFF_NORMED)
        peaks = (scores == cv2.dilate(scores, np.ones((5, 5), np.uint8))) & (scores >= threshold - .18)
        for y, x in zip(*np.nonzero(peaks)):
            left, top = max(0, int(x)*2-3), max(0, int(y)*2-3)
            local = roi[top:int(y)*2+h+4, left:int(x)*2+w+4]
            if local.shape[0] < h or local.shape[1] < w:
                continue
            response = cv2.matchTemplate(local, target, cv2.TM_CCOEFF_NORMED)
            _, score, _, (dx, dy) = cv2.minMaxLoc(response)
            if score >= threshold:
                candidates.append((score, x0+left+dx+w//2, y0+top+dy+h//2, scale))
    accepted = []
    for _, x, y, scale in sorted(candidates, reverse=True):
        if all((x - px)**2 + (y - py)**2 > 19**2 for px, py, _ in accepted):
            accepted.append((x, y, scale))
    _frame_cache[key] = accepted
    return accepted


def _accessible(x, y):
    if not (25 <= x <= 933 and 77 <= y <= 451):
        return False
    if (x < 310 and y < 131) or (x < 339 and 145 <= y <= 202):
        return False
    return True


def _ripe_tree(hsv, x, y, scale):
    """从同一枚镰刀两侧和下方读取果实、肉质茎或树干；麦田也有相同镰刀。"""
    h, w = hsv.shape[:2]

    def fraction(left, top, right, bottom, low, high):
        x0, x1 = x + round(left * scale), x + round(right * scale)
        y0, y1 = y + round(top * scale), y + round(bottom * scale)
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            return 0.
        patch = hsv[y0:y1, x0:x1]
        return cv2.countNonZero(cv2.inRange(patch, low, high)) / (patch.shape[0] * patch.shape[1])

    if fraction(-12, 15, 12, 36, (35, 148, 68), (52, 255, 177)) >= .20:
        red = (0, 130, 180), (9, 245, 255)
        return (fraction(-42, -34, -15, -1, *red) >= .08
                and fraction(15, -34, 42, -1, *red) >= .08)
    return (fraction(-8, 16, 9, 37, (9, 100, 79), (23, 210, 176)) >= .48
            and fraction(-31, -24, 31, -4, (0, 76, 220), (13, 160, 255)) >= .085)


def ripe_orchard_trees(frame):
    """包括可用来定位、但地面落点被HUD遮挡的果树；调用方单独核对操作区域。"""
    if frame is None or frame.shape[:2] != (540, 960):
        return ()
    key = ("ripe_orchard_trees",)
    if not frame.flags.writeable and frame is _cached_frame and key in _frame_cache:
        return _frame_cache[key]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # 草地、麦穗和商城上的少量红字无需逐倍率做果树匹配。
    colored = cv2.inRange(hsv[30:465:3, 8:953:3], (0, 76, 180), (13, 245, 255))
    if cv2.countNonZero(colored) < 18:
        return ()
    marks = _points(frame, "ripe_sickle", _MARKER_SCALES, .75, (4, 25, 956, 477))
    found = tuple(((x, y), (x, round(y + 48 * scale)), scale) for x, y, scale in marks
                  if _ripe_tree(hsv, x, y, scale))
    if not frame.flags.writeable:
        _frame_cache[key] = found
    return found


def orchard_fruit(frame):
    if frame is None or frame.shape[:2] != (540, 960):
        return ()
    bodies = _points(frame, "orchard_ripe", _ORCHARD_SCALES, .79, (1, 34, 957, 489))
    markers = _points(frame, "ripe_sickle", _MARKER_SCALES, .83, (1, 29, 959, 462))
    found = {}
    for x, y, scale in bodies:
        mx, my = x + 13 * scale, y - 27 * scale
        match = min(markers, key=lambda p: (p[0]-mx)**2+(p[1]-my)**2, default=None)
        if match and (match[0]-mx)**2 + (match[1]-my)**2 <= (10*scale)**2:
            sx, sy = match[:2]
            ground = (sx, round(sy + 48 * scale))
            if _accessible(*ground):
                found[ground] = ((sx, sy), ground, scale)
    for fruit in ripe_orchard_trees(frame):
        marker, ground, scale = fruit
        if _accessible(*ground) and all(abs(marker[0]-p[0]) + abs(marker[1]-p[1]) > 10*scale
                                        for p, _, _ in found.values()):
            found[ground] = fruit
    return tuple(found.values())


def orchard_ripe(frame):
    return tuple(marker for marker, ground, scale in orchard_fruit(frame))


def selected_orchard(frame):
    items = _points(frame, "orchard_selected_yield", (1.0,), .91, (34, 110, 930, 426))
    return (items[0][0], items[0][1] - 14) if len(items) == 1 else None


def orchard_growing(frame):
    """返回还在生长的月牙中心，供播种后核验。"""
    if frame is None or frame.shape[:2] != (540, 960):
        return ()
    bounds = (18, 33, 954, 482)
    crescents = _points(frame, "orchard_growing", _ORCHARD_SCALES, 0.85, bounds)
    closed_boxes = _points(frame, "orchard_intermediate", _ORCHARD_SCALES, 0.83, bounds)
    # 刚播的月芽可能被邻格镰刀遮住底部。用真实月芽的窄幅上半身找同一目标。
    tips = _points(frame, "orchard_seedling_tip", _ORCHARD_SCALES, 0.93, bounds)
    visible = [(x, y + round(5 * scale)) for x, y, scale in tips]
    for x, y, _ in crescents + closed_boxes:
        if all((x - px) ** 2 + (y - py) ** 2 > 18 ** 2 for px, py in visible):
            visible.append((x, y))
    return tuple(sorted(visible))


def orchard_info(frame):
    """识别选中生长中月光宝盒时出现的品名。"""
    if frame is None or frame.shape[:2] != (540, 960):
        return False
    return bool(_points(frame, "orchard_info", (1.0,), 0.93, (385, 230, 580, 294)))



def orchard_landmark(frame):
    hits = _points(frame, "orchard_stone", (.70, .76, .84, .92, 1., 1.10, 1.18, 1.30, 1.44, 1.56), .72, (0, 20, 960, 477))
    return hits[0] if hits else None
