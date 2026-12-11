"""Measure isolated one-cell water landmarks on a captured farm map."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class WaterCell:
    center: tuple[float, float]
    bounds: tuple[int, int, int, int]
    area: int
    extent: float
    diamond_iou: float


def _diamond_iou(component: np.ndarray) -> float:
    height, width = component.shape
    diamond = np.zeros((height, width), dtype=np.uint8)
    tips = np.array(
        [(width // 2, 0), (width - 1, height // 2),
         (width // 2, height - 1), (0, height // 2)],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(diamond, tips, 1)
    return np.count_nonzero(component & diamond) / np.count_nonzero(component | diamond)


def detect_water_cells(
    frame: np.ndarray, *, expected_grid_width: float | None = None,
) -> tuple[WaterCell, ...]:
    """Return full, isolated candidates in BGR capture coordinates.

    Expected grid width, if known, is the same-row distance between ordinary
    plot centers at the current zoom. Keep multiple matches explicit so callers
    can disambiguate by projected position or another map reference.
    """
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (80, 85, 135), (106, 255, 255))
    _, labels, regions, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)

    scale = width / 960.0
    minimum_width, maximum_width = 21 * scale, 112 * scale
    if expected_grid_width is not None:
        minimum_width = max(minimum_width, expected_grid_width * 0.47)
        maximum_width = min(maximum_width, expected_grid_width * 0.72)

    candidates = []
    for label, (x, y, cell_w, cell_h, area) in enumerate(regions[1:], start=1):
        if not minimum_width <= cell_w <= maximum_width:
            continue
        if x < 3 or y < 3 or x + cell_w > width - 3 or y + cell_h > height - 3:
            continue
        if not 1.35 <= cell_w / cell_h <= 2.60:
            continue
        extent = area / (cell_w * cell_h)
        if not 0.55 <= extent <= 0.74:
            continue
        component = labels[y:y + cell_h, x:x + cell_w] == label
        overlap = _diamond_iou(component)
        if overlap < 0.72:
            continue
        candidates.append(
            WaterCell(
                tuple(map(float, centers[label])),
                (int(x), int(y), int(cell_w), int(cell_h)),
                int(area), float(extent), float(overlap),
            )
        )
    return tuple(candidates)


