"""从已结算的钓获画面识别鱼名和实际品质。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from fish_match import glyph_name, prepare_matcher, sprite_species
from vision import ASSETS, Vision


QUALITIES = ("普通", "稀有", "史诗", "传奇", "神话")
_BADGES = tuple(zip(QUALITIES, ("normal", "rare", "epic", "legendary", "mythic")))
_NAME_LINE = (slice(165, 204), slice(414, 664))


@dataclass(frozen=True)
class CatchIdentity:
    name: str | None = None
    quality: str | None = None


def _match_quality(vision: Vision) -> str | None:
    # 同一位置的五种竖向品质牌，可直接用客户端透明贴图交叉对照。
    matches = sorted(
        (max(vision.find(f"catch_quality_{key}", (20, 73, 102, 220), scale).score
             for scale in (.68, .70, .72, .74, .76)), label)
        for label, key in _BADGES
    )
    score, label = matches[-1]
    return label if score >= .78 and score - matches[-2][0] >= .13 else None


def _name_ink(gray: np.ndarray) -> np.ndarray:
    # 字体深浅略随结算动画变化，以这一行的浅色底板估计前景。
    return (gray < max(100, np.median(gray) - 63)).astype(np.float32)


@lru_cache(maxsize=4)
def _name_templates(assets: Path) -> tuple:
    templates = []
    for path in sorted(assets.glob("catch_name_*.png")):
        gray = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is not None:
            name = path.stem.removeprefix("catch_name_")
            templates.append((name, _name_ink(gray)))
    return tuple(templates)


def _known_name(line: np.ndarray, assets: Path) -> str | None:
    observed = _name_ink(line)
    ink_count = np.count_nonzero(observed)
    if ink_count < 30:
        return None
    padded = cv2.copyMakeBorder(observed, 2, 2, 2, 2, cv2.BORDER_CONSTANT)
    scores = []
    for name, template in _name_templates(assets):
        hit = cv2.matchTemplate(padded, template, cv2.TM_CCORR).max()
        union = ink_count + np.count_nonzero(template) - hit
        if union > 0:
            scores.append((hit / union, name))
    scores.sort(reverse=True)
    if scores and scores[0][0] >= .76 and (len(scores) == 1 or scores[0][0] - scores[1][0] >= .14):
        return scores[0][1]
    return None


def prepare_catch_recognition(assets: Path = ASSETS) -> None:
    assets = Path(assets)
    _name_templates(assets)
    prepare_matcher(assets)


def identify_catch(frame: np.ndarray, assets: Path = ASSETS) -> CatchIdentity:
    """识别单次成功结算。素材比对不足时，保留实际品质与未知鱼名。"""
    assets = Path(assets)
    vision = Vision(assets)
    vision.inspect(frame)
    result = vision.retry()
    if result is None or not result[1]:
        return CatchIdentity()
    quality = _match_quality(vision)
    if quality is None:
        return CatchIdentity()
    line = vision.gray[_NAME_LINE]
    displayed_name = _known_name(line, assets) or glyph_name(_name_ink(line).astype(np.uint8), assets)
    if displayed_name is not None:
        return CatchIdentity(displayed_name, quality)
    species = sprite_species(vision.frame, assets)
    # 草鱼和教学鱼共享图案，通过名称区分。
    name = species["name"] if species and not species.get("aliases") else None
    return CatchIdentity(name, quality)
