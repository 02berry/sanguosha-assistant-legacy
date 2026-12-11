"""用预编入的客户端鱼图和结算字体比对钓获身份。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np


_SPRITE_ROI = (slice(100, 415), slice(15, 365))
_SPRITE_SIZE = 468
_COARSE_FACTOR = .10
_FINE_FACTOR = .20
_COARSE_SCALES = (.56, .63, .70, .77, .82)
_FINE_SCALES = (.54, .57, .60, .62, .65, .68, .70, .72, .74, .76, .78, .80, .83)


@dataclass(frozen=True)
class _Sprite:
    color: np.ndarray
    mask: np.ndarray
    offset: tuple[int, int]
    detail: np.ndarray | None
    detail_mask: np.ndarray | None


def _detail_image(color):
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return gray - cv2.GaussianBlur(gray, (5, 5), 1.2)


def _sprite_templates(ids, sprites, factor, scales, *, detailed=False):
    template_sets = {}
    for fish_id, source in zip(ids, sprites):
        templates = []
        for scale in scales:
            size = round(_SPRITE_SIZE * scale * factor)
            sprite = cv2.resize(source, (size, size), interpolation=cv2.INTER_AREA)
            mask = np.uint8(sprite[:, :, 3] >= 242)
            x, y, width, height = cv2.boundingRect(mask)
            if np.count_nonzero(mask) < 18:
                continue
            crop = np.s_[y:y+height, x:x+width]
            color = np.ascontiguousarray(sprite[crop][:, :, :3])
            mask = np.ascontiguousarray(mask[crop])
            templates.append(_Sprite(
                color,
                mask,
                (size // 2 - x, size // 2 - y),
                _detail_image(color) if detailed else None,
                cv2.erode(mask, np.ones((5, 5), np.uint8), borderType=cv2.BORDER_CONSTANT,
                          borderValue=0).astype(bool) if detailed else None,
            ))
        template_sets[int(fish_id)] = tuple(templates)
    return template_sets


@lru_cache(maxsize=2)
def _sprite_bank(assets: Path):
    catalog = assets / "fish_catalog"
    try:
        with np.load(catalog / "sprites.npz", allow_pickle=False) as bank:
            ids, sprites = bank["ids"], bank["sprites"]
        species = json.loads((catalog / "index.json").read_text(encoding="utf-8"))["species"]
    except OSError:
        return {}, {}, {}
    return (
        species,
        _sprite_templates(ids, sprites, _COARSE_FACTOR, _COARSE_SCALES),
        _sprite_templates(ids, sprites, _FINE_FACTOR, _FINE_SCALES, detailed=True),
    )


def _score_sprite(roi, sprite, factor, detail):
    # 将搜索限制在结算动画的鱼图范围，避免把底板或房间背景当作鱼图。
    width = roi.shape[1] - sprite.color.shape[1] + 1
    height = roi.shape[0] - sprite.color.shape[0] + 1
    dx, dy = sprite.offset
    x1, x2 = max(0, round(142 * factor)-dx), min(width, round(204 * factor)-dx)
    y1, y2 = max(0, round(134 * factor)-dy), min(height, round(218 * factor)-dy)
    if x1 >= x2 or y1 >= y2:
        return 1.
    crop = roi[y1:y2+sprite.color.shape[0]-1, x1:x2+sprite.color.shape[1]-1]
    scores = cv2.matchTemplate(crop, sprite.color, cv2.TM_SQDIFF_NORMED, mask=sprite.mask)
    color_score, _, point, _ = cv2.minMaxLoc(np.where(np.isfinite(scores), scores, 1.))
    if detail is None:
        return color_score
    dx, dy = x1 + point[0], y1 + point[1]
    patch = detail[dy:dy+sprite.color.shape[0], dx:dx+sprite.color.shape[1]]
    mask = sprite.detail_mask
    # 图形内部的纹理必须对上，防止将结算底色认成同色鱼身。
    observed, reference = patch[mask], sprite.detail[mask]
    magnitude = np.linalg.norm(observed) * np.linalg.norm(reference)
    correlation = float(observed @ reference / magnitude) if magnitude else 0.
    if correlation < .2:
        return 1.
    return color_score + .07 * (1. - min(1., correlation))


def _rank_sprites(roi, bank, factor, ids):
    reduced = cv2.resize(roi, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    detail = _detail_image(reduced) if factor == _FINE_FACTOR else None
    return sorted(
        (min((_score_sprite(reduced, sprite, factor, detail) for sprite in bank[fish_id]), default=1.), fish_id)
        for fish_id in ids
    )


def sprite_species(frame: np.ndarray, assets: Path):
    species, coarse, fine = _sprite_bank(assets)
    if not coarse:
        return None
    roi = frame[_SPRITE_ROI]
    shortlist = _rank_sprites(roi, coarse, _COARSE_FACTOR, coarse)[:7]
    ranked = _rank_sprites(roi, fine, _FINE_FACTOR, (fish_id for _, fish_id in shortlist))
    score, fish_id = ranked[0]
    if score > .095 or (len(ranked) > 1 and ranked[1][0] - score < .015):
        return None
    return species.get(str(fish_id))


@lru_cache(maxsize=2)
def _glyph_bank(assets: Path):
    try:
        with np.load(assets / "fish_names.npz", allow_pickle=False) as bank:
            names, masks, shapes = bank["names"], bank["masks"].astype(bool), bank["shapes"]
    except OSError:
        return None
    return names, masks, shapes[:, 1] / shapes[:, 0]


def glyph_name(ink: np.ndarray, assets: Path) -> str | None:
    bank = _glyph_bank(assets)
    x, y, width, height = cv2.boundingRect(ink)
    if bank is None or height < 12 or width < height * 1.2:
        return None
    names, masks, ratios = bank
    candidates = np.flatnonzero(np.abs(ratios / (width / height) - 1) <= .18)
    if not candidates.size:
        return None
    observed = cv2.resize(ink[y:y+height, x:x+width].astype(np.float32),
                          (masks.shape[2], masks.shape[1]), interpolation=cv2.INTER_AREA) >= .5
    selected = masks[candidates]
    intersection = np.count_nonzero(selected & observed, axis=(1, 2))
    union = np.count_nonzero(selected | observed, axis=(1, 2))
    scores = intersection / union
    ranked = np.argsort(scores)
    best = ranked[-1]
    if scores[best] < .68 or (len(ranked) > 1 and scores[best] - scores[ranked[-2]] < .10):
        return None
    return str(names[candidates[best]])


def prepare_matcher(assets: Path) -> None:
    """在钓鱼开始前预读素材，第一条鱼同样走预编入库。"""
    _sprite_bank(assets)
    _glyph_bank(assets)
