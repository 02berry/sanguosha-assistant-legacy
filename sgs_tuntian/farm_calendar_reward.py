"""从屯田地图的四时册历横条识别已完成、可领奖的任务。"""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


_ASSETS = Path(__file__).with_name("assets") / "calendar"


@lru_cache(maxsize=None)
def _template(name):
    return cv2.imdecode(np.fromfile(_ASSETS / f"{name}.png", dtype=np.uint8), cv2.IMREAD_GRAYSCALE)


def _match(frame, name, bounds, threshold):
    x, y, right, bottom = bounds
    image = cv2.cvtColor(frame[y:bottom, x:right], cv2.COLOR_BGR2GRAY)
    template = _template(name)
    scores = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, point = cv2.minMaxLoc(scores)
    return (x + point[0], y + point[1]) if score >= threshold else None


def _calendar_point(frame):
    icon = _match(frame, "icon", (25, 142, 82, 185), .91)
    caption = _match(frame, "caption", (12, 174, 94, 207), .89)
    if icon is None or caption is None:
        return None
    if abs(icon[0] - caption[0] - 13) > 3 or abs(caption[1] - icon[1] - 32) > 3:
        return None
    return icon[0] + 124, icon[1] + 23


def calendar_banner_visible(frame):
    """当前有清晰的任务横幅，可用于核对下一项是否出现。"""
    if frame is None or frame.shape != (540, 960, 3) or frame.dtype != np.uint8:
        return False
    backdrop = frame[156:163, 101:181]
    light = (backdrop[:, :, 1] >= 199) & (backdrop[:, :, 2] >= 231)
    return np.mean(light) >= .85 and _calendar_point(frame) is not None


def ready_calendar(frame):
    """只有册历图标、名称及高亮黄底横条同时可见时才返回可点击位置。"""
    if frame is None or frame.shape != (540, 960, 3) or frame.dtype != np.uint8:
        return None
    # 浅色待完成任务也有一条金边。可领奖时，底边和它上方的较宽一条均会变亮。
    band = frame[175:195, 101:181].astype(np.int16)
    blue, green, red = np.moveaxis(band, 2, 0)
    edge = np.mean((red >= 235) & (green >= 177) & (blue <= 142) & (green - blue >= 56), axis=1)
    body = np.mean((red >= 234) & (green >= 203) & (blue <= 196) & (red - blue >= 53), axis=1)
    if not any(edge[row] >= .88 and np.min(body[row - 5:row - 2]) >= .88 for row in range(5, len(edge))):
        return None
    return _calendar_point(frame)
