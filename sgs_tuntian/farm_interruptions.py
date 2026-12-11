"""识别会中断屯田作业的顶层弹窗和页面。"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


_ASSETS = Path(__file__).with_name("assets") / "interruptions"
REQUIRED_TEMPLATES = (
    "idle_message", "idle_lobby", "idle_reconnect", "level_heading", "level_reward", "level_confirm",
    "wheat_event_title", "wheat_event_dismiss", "build_catalog_tabs", "build_catalog_close",
    "farm_ranking_tab", "farm_ranking_caption", "farm_ranking_close",
    "farm_fate_title", "farm_fate_caption", "farm_fate_close",
)


@dataclass(frozen=True)
class Interruption:
    kind: str
    point: tuple[int, int]


@lru_cache(maxsize=None)
def _template(name):
    return cv2.imdecode(np.fromfile(_ASSETS / f"{name}.png", dtype=np.uint8), cv2.IMREAD_GRAYSCALE)


def _match(frame, name, bounds, minimum):
    left, top, right, bottom = bounds
    patch = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    template = _template(name)
    if template is None or any(a < b for a, b in zip(patch.shape, template.shape)):
        return None
    values = cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)
    _, value, _, (x, y) = cv2.minMaxLoc(values)
    if value < minimum:
        return None
    height, width = template.shape
    return left + x + width // 2, top + y + height // 2


def _green_button(frame, point, offset):
    x, y = point
    fill = frame[y - 5:y + 6, (x - offset, x + offset)].reshape(-1, 3)
    blue, green, red = fill.T.astype(np.int16)
    return np.mean((green >= 151) & (green - blue >= 50) & (green - red >= 14)) >= .80


def _idle_disconnect(frame):
    margin = frame[(178, 210, 280, 178, 210, 280), (289, 289, 289, 666, 666, 666)]
    if np.count_nonzero(np.all(margin >= (185, 215, 234), axis=1)) < 5:
        return None
    text = _match(frame, "idle_message", (300, 211, 661, 276), .93)
    if text is None:
        return None
    back = _match(frame, "idle_lobby", (323, 313, 469, 377), .91)
    retry = _match(frame, "idle_reconnect", (487, 304, 646, 382), .92)
    if back is None or retry is None or not _green_button(frame, retry, 49):
        return None
    if not (159 <= retry[0] - back[0] <= 181 and abs(retry[1] - back[1]) <= 4
            and abs((retry[0] + back[0]) / 2 - text[0]) <= 10 and 91 <= retry[1] - text[1] <= 109):
        return None
    return Interruption("idle_disconnect", retry)


def _level_up(frame):
    strip = frame[175:412:59, (48, 79, 861, 914)]
    if np.count_nonzero(np.all(strip >= (179, 192, 199), axis=2)) < 15:
        return None
    button = _match(frame, "level_confirm", (353, 443, 608, 518), .92)
    if button is None or not _green_button(frame, button, 73):
        return None
    # 升到不同等级会改变数字与奖励。只匹配固定标题与奖励标签，数值不入图谱。
    heading = _match(frame, "level_heading", (324, 61, 542, 129), .91)
    if heading is None:
        return None
    if not 366 <= button[1] - heading[1] <= 400:
        return None
    reward = _match(frame, "level_reward", (501, 253, 668, 321), .89)
    if not (reward and 178 <= button[1] - reward[1] <= 207 and 79 <= reward[0] - button[0] <= 127):
        # 解锁多种建筑的升级画面使用多行奖励，塔像随奖励列宽左移。
        from farm_beginner_guide import _match as guide_match
        if guide_match(frame, "level_tower", (42, 154, 459, 396), .94) is None:
            return None
    return Interruption("level_up", button)


def _field_event(frame):
    blue, green, red = frame[180, 675]
    if not (blue >= 230 and 212 <= green <= 242 and 185 <= red <= 220):
        return None
    # 事件标题和关闭按钮固定。作物和倍率由关闭后的地图状态面板单独核对。
    if not _match(frame, "wheat_event_title", (391, 198, 533, 250), .94):
        return None
    dismiss = _match(frame, "wheat_event_dismiss", (397, 403, 566, 451), .94)
    if dismiss is not None:
        return Interruption("wheat_slow_event", dismiss)
    return None


def _detour_panel(frame):
    ivory = (186, 223, 236)
    if np.all(frame[98, 250] >= ivory) and np.all(frame[95, 785] >= ivory):
        close = _match(frame, "build_catalog_close", (862, 54, 938, 129), .92)
        if close and _match(frame, "build_catalog_tabs", (23, 232, 120, 343), .94):
            return Interruption("build_catalog", close)
    if np.all(frame[401, 735] >= ivory):
        close = _match(frame, "farm_ranking_close", (842, 25, 917, 103), .92)
        if (close and _match(frame, "farm_ranking_tab", (109, 106, 181, 249), .93)
                and _match(frame, "farm_ranking_caption", (229, 408, 333, 451), .94)):
            return Interruption("farm_ranking", close)
    if np.all(frame[91, 452] >= ivory):
        close = _match(frame, "farm_fate_close", (835, 85, 912, 160), .92)
        if (close and _match(frame, "farm_fate_title", (160, 34, 293, 91), .93)
                and _match(frame, "farm_fate_caption", (467, 92, 650, 146), .93)):
            return Interruption("farm_fate", close)
    return None


def inspect_interruption(frame):
    """只返回已核对、处于最上层并且可点的操作位置。"""
    if frame is None or frame.shape != (540, 960, 3) or frame.dtype != np.uint8:
        return None
    return _idle_disconnect(frame) or _level_up(frame) or _field_event(frame) or _detour_panel(frame)
