"""为田格批量标注筛掉界面挡住、裁切或疑似被前排高秆覆盖的位置。"""

from pathlib import Path

import cv2
import numpy as np

from farm_ripe_body import ripe_body


_SCOPE = {"main": "left", "industry": "right", "left": "left",
          "right": "right", "orchard": "orchard"}


def _fully_in_view(tile, width, height):
    return (tile.get("visible_fraction", 0) >= .99 and tile.get("hud_fraction", 1) == 0
            and all(3 <= x < width - 3 and 3 <= y < height - 3 for x, y in tile["diamond"]))


def _tile_radius(tile):
    return max(abs(x - tile["x"]) for x, _ in tile["diamond"])


def _patch_ratio(mask, x, y, radius, top, bottom, width):
    left, right = round(x - width * radius), round(x + width * radius) + 1
    top, bottom = round(y + top * radius), round(y + bottom * radius) + 1
    if left < 0 or right > mask.shape[1] or top < 0 or bottom > mask.shape[0]:
        return 0.
    return float(np.mean(mask[top:bottom, left:right]))


def _tall_crop_sources(frame, tiles):
    """高秆只作为风险提示，根据前排落点预测哪些后排格应当延迟标注。"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    leaves = cv2.inRange(hsv, (39, 113, 72), (82, 255, 237)) != 0
    for tile in tiles:
        x, y = tile["x"], tile["y"]
        radius = _tile_radius(tile)
        rooted = _patch_ratio(leaves, x, y, radius, -.30, .12, .20) >= .22
        canopy = _patch_ratio(leaves, x, y, radius, -1.13, -.58, .47) >= .28
        template = (rooted and not canopy and tile["kind"] != "orchard"
                    and ripe_body(frame, (x, y), "corn", large=tile["kind"] == "golden"))
        if radius > 0 and rooted and (canopy or template):
            yield tile, radius


def _behind_tall_crop(tile, sources):
    for source, radius in sources:
        if source["field"] != tile["field"]:
            continue
        up = (source["y"] - tile["y"]) / radius
        side = abs(source["x"] - tile["x"]) / radius
        # 同列靠后一格和左右两条斜轴上的后一格都可能被前排冠层覆盖。
        if (.23 <= up <= 1.12 and side <= .35) or (.22 <= up <= .76 and .34 <= side <= 1.16):
            return True
    return False


def clean_review_plan(directory, manifest):
    """返回适合盲标的截图与田位 ID；保留原始清单，避免影响已经保存的意见。"""
    folder = Path(directory)
    plan = {}
    for sample in manifest["samples"]:
        if sample.get("view") != "map":
            continue
        target = _SCOPE.get(sample.get("scope"))
        tiles = [tile for tile in sample["tiles"] if target is None or tile["field"] == target]
        if len(tiles) < 6:
            continue
        pixels = np.fromfile(folder / sample["raw"], dtype=np.uint8)
        frame = cv2.imdecode(pixels, cv2.IMREAD_COLOR) if pixels.size else None
        if frame is None:
            continue
        height, width = frame.shape[:2]
        visible = [tile for tile in tiles if _fully_in_view(tile, width, height)]
        if len(visible) < max(6, .60 * len(tiles)):
            continue
        tall = tuple(_tall_crop_sources(frame, tiles))
        clear = [tile["tile_id"] for tile in visible if not _behind_tall_crop(tile, tall)]
        if len(clear) >= max(6, .55 * len(visible)):
            plan[sample["sample_id"]] = clear
    return plan
