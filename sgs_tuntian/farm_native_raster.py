"""用现有游戏透明原图作为局部识别证据，忽略背景和弱透明边缘。"""

from functools import lru_cache
from math import hypot
from pathlib import Path

import cv2
import numpy as np


_ASSETS = Path(__file__).resolve().parent / "assets" / "native_raster"


@lru_cache(maxsize=24)
def _scaled(name, scale, opacity=112, saturation=0):
    file = _ASSETS / f"{name}.png"
    if not file.is_file():
        return None
    source = cv2.imdecode(np.fromfile(file, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if source is None or source.ndim != 3 or source.shape[2] != 4:
        return None
    height, width = (max(1, round(size * scale)) for size in source.shape[:2])
    reduced = cv2.resize(source, (width, height), interpolation=cv2.INTER_AREA)
    strong = reduced[:, :, 3] >= opacity
    if saturation:
        hsv = cv2.cvtColor(reduced[:, :, :3], cv2.COLOR_BGR2HSV)
        strong &= hsv[:, :, 1] >= saturation
    rect = cv2.boundingRect(strong.astype(np.uint8))
    x, y, w, h = rect
    if w < 4 or h < 4:
        return None
    cut = reduced[y:y+h, x:x+w]
    mask = strong[y:y+h, x:x+w].astype(np.uint8)
    return cut[:, :, :3].copy(), mask, (width / 2 - x, height / 2 - y)


def find_sprites(frame, name, box, scales, threshold, *, spacing=18, opacity=112, saturation=0):
    """在语义范围内返回置信度和中心。多个比例的同一个物品只返回一次。"""
    if frame is None or frame.ndim != 3:
        return ()
    left, top, right, bottom = box
    patch = frame[max(0, top):bottom, max(0, left):right, :3]
    candidates = []
    for scale in scales:
        data = _scaled(name, scale, opacity, saturation)
        if data is None:
            continue
        target, mask, (dx, dy) = data
        if target.shape[0] > patch.shape[0] or target.shape[1] > patch.shape[1]:
            continue
        scores = cv2.matchTemplate(patch, target, cv2.TM_CCOEFF_NORMED, mask=mask)
        scores = np.nan_to_num(scores, nan=-1, posinf=-1, neginf=-1)
        maxima = (scores >= threshold) & (scores == cv2.dilate(scores, np.ones((7, 7), np.uint8)))
        for y, x in zip(*np.nonzero(maxima)):
            candidates.append((float(scores[y, x]), (round(x + max(0, left) + dx),
                                                     round(y + max(0, top) + dy))))
    kept = []
    for score, point in sorted(candidates, reverse=True):
        if all(hypot(point[0] - other[0], point[1] - other[1]) >= spacing for _, other in kept):
            kept.append((score, point))
    return tuple(kept)


def find_sprite(frame, name, box, scales, threshold, **options):
    found = find_sprites(frame, name, box, scales, threshold, **options)
    return found[0] if found else None
