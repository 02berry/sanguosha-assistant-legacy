"""识别仓库和动物提示遮挡了部分边缘的两块标定麦田。"""

from __future__ import annotations

import numpy as np


_PARTIAL_STRIP_TILES = {(600, 431), (816, 539)}


def partial_strip_empty(target, bare, scale):
    """在高亮或成熟判定之后，验证半遮挡地块中心仍然可见的裸土。"""
    if target not in _PARTIAL_STRIP_TILES or not bare.size:
        return False
    mid_y, mid_x = (size // 2 for size in bare.shape)
    core_x, core_y = max(2, round(3 * scale)), max(2, round(3 * scale))
    inner_x, inner_y = max(4, round(13 * scale)), max(3, round(6 * scale))
    if min(mid_x - inner_x, mid_y - inner_y) < 0:
        return False
    core = bare[mid_y - core_y:mid_y + core_y + 1, mid_x - core_x:mid_x + core_x + 1]
    interior = bare[mid_y - inner_y:mid_y + inner_y + 1, mid_x - inner_x:mid_x + inner_x + 1]
    # 两处田的中心完整，提示只覆盖宽窗口的一角。脚本仍可从确认的中心点选田。
    return (
        np.mean(core != 0) >= 0.97
        and np.mean(interior != 0) >= 0.86
        and np.mean(bare != 0) >= 0.72
    )
