"""从终结一击的画面识别提示顺序和两个圆盘的实际按钮位置。"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

# 在 480×270 的游戏画面内定位按钮，搜索结果用于确定实际点击中心。
PAD_CENTERS = {
    "up": (89, 163),
    "down": (89, 232),
    "left": (54, 197),
    "right": (123, 197),
    "wind": (390, 163),
    "thunder": (390, 232),
    "fire": (356, 197),
    "lightning": (425, 197),
}
DIRECTION_ACTIONS = ("up", "down", "left", "right")
_GLOW_AXIS = np.arange(-16, 17)
_GLOW_DISTANCE = _GLOW_AXIS[:, None] ** 2 + _GLOW_AXIS[None, :] ** 2
_GLOW_RING = (_GLOW_DISTANCE >= 12 ** 2) & (_GLOW_DISTANCE <= 16 ** 2)


@dataclass(frozen=True)
class StrikeObservation:
    """一次读屏识别到的圆盘、连招、已完成前缀与剩余时间比例。"""

    present: bool = False
    sequence: tuple[str, ...] = ()
    pads: dict[str, tuple[int, int]] = field(default_factory=dict)
    progress: int | None = None
    remaining: float | None = None


@lru_cache(maxsize=4)
def _templates(assets: Path) -> dict[str, tuple[np.ndarray, ...]]:
    templates = {}
    for action in PAD_CENTERS:
        path = assets / f"strike_{action}.png"
        if not path.is_file():
            return {}
        glyph = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if glyph is None:
            return {}
        samples = []
        for size in (31, 33, 35, 37, 39):
            square = cv2.resize(glyph, (size, size), interpolation=cv2.INTER_AREA)
            # 上方提示和按键的圆环亮度不同，仅匹配内圈的图案。
            border = round(size * 0.21)
            samples.append(square[border:-border, border:-border].copy())
        templates[action] = tuple(samples)
    return templates


def _best_match(
    gray: np.ndarray,
    samples: tuple[np.ndarray, ...],
    center: tuple[int, int],
    reach: int,
) -> tuple[float, tuple[int, int]]:
    x, y = center
    best_score, best_point = 0.0, center
    for sample in samples:
        radius = sample.shape[0] // 2
        reach_to_edge = reach + radius
        image = gray[
            y - reach_to_edge:y + reach_to_edge + 1,
            x - reach_to_edge:x + reach_to_edge + 1,
        ]
        scores = cv2.matchTemplate(image, sample, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x_local, y_local) = cv2.minMaxLoc(scores)
        if score > best_score:
            best_score = score
            best_point = x + x_local - reach, y + y_local - reach
    return best_score, best_point


def _pads(
    gray: np.ndarray, templates: dict[str, tuple[np.ndarray, ...]],
) -> dict[str, tuple[int, int]]:
    visible = {}
    for action, center in PAD_CENTERS.items():
        score, point = _best_match(gray, templates[action], center, 8)
        if score >= 0.76:
            visible[action] = point
    return visible


def _both_pads_visible(visible: dict[str, tuple[int, int]]) -> bool:
    directions = sum(action in visible for action in DIRECTION_ACTIONS)
    elements = len(visible) - directions
    return directions >= 3 and elements >= 3


def _prompt_centers(gray: np.ndarray) -> list[tuple[int, int]]:
    left, top = 66, 28
    region = cv2.GaussianBlur(gray[top:77, left:414], (3, 3), 0)
    circles = cv2.HoughCircles(
        region, cv2.HOUGH_GRADIENT, dp=1, minDist=23, param1=65, param2=24,
        minRadius=13, maxRadius=18,
    )
    if circles is None:
        return []
    centers = sorted(
        (int(x + 0.5) + left, int(y + 0.5) + top)
        for x, y, _radius in circles[0]
        if 43 <= y + top <= 59 and 91 <= x + left <= 389
    )
    return centers if 1 <= len(centers) <= 9 else []


def _forms_centered_row(points: list[tuple[int, int]]) -> bool:
    center = (points[0][0] + points[-1][0]) / 2
    heights = [y for _, y in points]
    if abs(center - 240) > 8 or max(heights) - min(heights) > 4:
        return False
    gaps = [x_right - x_left for (x_left, _), (x_right, _) in zip(points, points[1:])]
    return not gaps or (31 <= min(gaps) and max(gaps) <= 41 and max(gaps) - min(gaps) <= 5)


def _color_signature(frame: np.ndarray, point: tuple[int, int]) -> tuple[float, np.ndarray]:
    x, y = point
    core = frame[y - 8:y + 9, x - 8:x + 9].astype(np.float32)
    spread = float(np.mean(np.ptp(core, axis=2)))
    blue, green, red = core.mean(axis=(0, 1))
    return spread, np.array([red - green, green - blue])


def _confirmation_glow(frame: np.ndarray, center: tuple[int, int]) -> bool:
    x, y = center
    edge = frame[y - 16:y + 17, x - 16:x + 17][_GLOW_RING].astype(np.int16)
    blue, green, red = edge.T
    # 实测按对后出现一圈金光。只看徽章边缘，避免把箭头本身或红闪当成确认。
    gold = (red >= 229) & (green >= 167) & (red - green < 80) & (green - blue > 63)
    return float(np.mean(gold)) >= .17


def _is_confirmed(
    frame: np.ndarray, badge_center: tuple[int, int], pad_center: tuple[int, int], glowing: bool,
) -> bool | None:
    spread, signature = _color_signature(frame, badge_center)
    if spread <= 8:
        return False
    if glowing and spread >= 16:
        return True
    pad_spread, pad_signature = _color_signature(frame, pad_center)
    normalization = np.linalg.norm(signature) * np.linalg.norm(pad_signature)
    if spread < max(16, pad_spread * 0.27) or normalization <= 0:
        return None
    # 只接受与对应圆盘按键色相相符的高亮，避免把点错时的红色闪光识别成火字。
    similarity = float(signature @ pad_signature / normalization)
    return True if similarity >= 0.99 else None


def _confirmed_prefix(states: list[bool | None]) -> int | None:
    if None in states:
        return None
    count = states.count(True)
    return count if all(states[:count]) else None


def _timer_remaining(frame: np.ndarray) -> float | None:
    # 秒杀条的金色实色仅覆盖两行，左右两端在画面宽度的 20.4% 和 79.6%。
    stripe = frame[75:77, 98:382].astype(np.int16)
    blue, green, red = stripe.transpose(2, 0, 1)
    gold = (red >= 220) & (red - green >= 25) & (green - blue >= 65) & (blue < 155)
    lit = np.any(gold, axis=0)
    if not np.all(lit[:3]):
        return None
    end = np.flatnonzero(lit)[-1] + 1
    if np.mean(lit[:end]) < 0.98:
        return None
    return float(end / len(lit))


def observe_strike(frame: np.ndarray, assets: Path) -> StrikeObservation:
    """识别终结一击。圆盘坐标对应输入的960×540画面。"""
    templates = _templates(Path(assets))
    if frame.shape != (540, 960, 3) or not templates:
        return StrikeObservation()
    half_frame = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(half_frame, cv2.COLOR_BGR2GRAY)
    visible = _pads(gray, templates)
    if not _both_pads_visible(visible):
        return StrikeObservation()
    pads = {action: (x * 2, y * 2) for action, (x, y) in visible.items()}
    remaining = _timer_remaining(half_frame)
    unreadable = StrikeObservation(present=True, pads=pads, remaining=remaining)
    centers = _prompt_centers(gray)
    if not centers:
        return unreadable

    actions = []
    matched_centers = []
    states = []
    for center in centers:
        candidates = sorted(
            (*_best_match(gray, samples, center, 4), action)
            for action, samples in templates.items()
        )
        confidence, matched_center, action = candidates[-1]
        # 属性字徽章在灰态下的明暗变化较大，其笔画与其它模板的分差更显著。
        minimum, margin = (0.81, 0.08) if action in DIRECTION_ACTIONS else (0.72, 0.13)
        glowing = _confirmation_glow(half_frame, matched_center)
        if glowing:
            # 金光会盖住部分笔画，仍须辨认胜出图案并保持与其它按键的分差。
            minimum = .73 if action in DIRECTION_ACTIONS else .55
        if confidence < minimum or confidence - candidates[-2][0] < margin or action not in visible:
            return unreadable
        actions.append(action)
        matched_centers.append(matched_center)
        states.append(_is_confirmed(half_frame, matched_center, visible[action], glowing))
    if not _forms_centered_row(matched_centers):
        return unreadable
    return StrikeObservation(True, tuple(actions), pads, _confirmed_prefix(states), remaining)


def inspect_strike(frame: np.ndarray, assets: Path) -> tuple[bool, list[tuple[int, int]] | None]:
    """兼容完整连招读取，返回尚未点击的按键位置。"""
    strike = observe_strike(frame, assets)
    if not strike.sequence or strike.progress is None:
        return strike.present, None
    return strike.present, [strike.pads[action] for action in strike.sequence[strike.progress:]]


def read_strike(frame: np.ndarray, assets: Path) -> list[tuple[int, int]] | None:
    """完整识别后返回依次点击的按钮中心。"""
    return inspect_strike(frame, assets)[1]
