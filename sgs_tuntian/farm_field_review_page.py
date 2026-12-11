"""从采样清单生成可离线逐格编辑的校对页。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from farm_field_layout import left_lattice_cells
from farm_field_review_clean import clean_review_plan


_ASSETS = Path(__file__).resolve().parent / "assets"
_WIDTH, _HEIGHT = 960, 540
_VIEWPORT = np.array(((0, 0), (_WIDTH, 0), (_WIDTH, _HEIGHT), (0, _HEIGHT)), dtype=np.float32)


def status_mark_size(tile):
    """Return the side of an inset square centered inside the projected tile."""
    x, y = tile["x"], tile["y"]
    polygon = tile["diamond"]
    limits = []
    for (ax, ay), (bx, by) in zip(polygon, polygon[1:] + polygon[:1]):
        dx, dy = bx - ax, by - ay
        if dx or dy:
            limits.append(2 * abs(dx * (y - ay) - dy * (x - ax)) / (abs(dx) + abs(dy)))
    return round(.9 * min(limits), 2) if limits else 0


def _visible_cell(polygon, x, y):
    """裁到截图边界，边缘格的标记放在实际露出的区域内。"""
    if all(0 <= px <= _WIDTH and 0 <= py <= _HEIGHT for px, py in polygon):
        return polygon, x, y
    area, points = cv2.intersectConvexConvex(np.asarray(polygon, dtype=np.float32), _VIEWPORT)
    if area <= 0 or points is None:
        return [], x, y
    hit = list(dict.fromkeys(map(tuple, points.reshape(-1, 2).tolist())))
    moments = cv2.moments(np.asarray(hit, dtype=np.float32))
    if not moments["m00"]:
        return [], x, y
    return hit, moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]


def _page_tile(tile, clear, world_to_screen):
    keys = ("tile_id", "state", "x", "y", "diamond")
    entry = {key: tile[key] for key in keys}
    if world_to_screen is not None and tile.get("field") == "left":
        cell = left_lattice_cells().get((tile.get("world_x"), tile.get("world_y")))
        if cell is not None:
            center, corners = cell
            transform, offset = world_to_screen[:, :2].T, world_to_screen[:, 2]
            entry["x"], entry["y"] = (center @ transform + offset).tolist()
            entry["diamond"] = (corners @ transform + offset).tolist()
    hit, mark_x, mark_y = _visible_cell(entry["diamond"], entry["x"], entry["y"])
    entry["visible_polygon"] = hit
    entry["mark_x"], entry["mark_y"] = mark_x, mark_y
    entry["mark_size"] = status_mark_size({"x": mark_x, "y": mark_y, "diamond": hit})
    entry["reviewable"] = tile["tile_id"] in clear
    return entry


def write_review_page(directory, manifest=None):
    folder = Path(directory)
    if manifest is None:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8-sig"))
    eligible = clean_review_plan(folder, manifest)
    samples = []
    experiment = manifest.get("experiment")
    for sample in manifest["samples"]:
        fields = ("sample_id", "raw", "focus", "digest")
        entry = {key: sample[key] for key in fields}
        clear = set(eligible.get(sample["sample_id"], ()))
        if experiment is not None:
            entry.update({key: sample.get(key) for key in ("overlay", "path", "note")})
        entry["review_list"] = experiment is not None or bool(clear)
        pose = sample.get("screen_to_world")
        world_to_screen = cv2.invertAffineTransform(np.asarray(pose, dtype=np.float64)) if pose else None
        entry["tiles"] = [_page_tile(tile, clear, world_to_screen) for tile in sample["tiles"]]
        samples.append(entry)
    if not samples:
        raise ValueError("采样清单没有截图。")
    payload = {"round_id": manifest["round_id"], "width": _WIDTH, "height": _HEIGHT, "samples": samples}
    if experiment is not None:
        payload["experiment"] = experiment
    data = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")
    template = (_ASSETS / "field_review.html").read_text(encoding="utf-8-sig")
    script = (_ASSETS / "field_review.js").read_text(encoding="utf-8-sig")
    before, after = template.split("@@REVIEW_DATA@@", 1)
    output = folder / "打开校对图.html"
    output.write_text(before + data + after.replace("@@REVIEW_SCRIPT@@", script, 1), encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="生成可交互修改的田格校对页")
    parser.add_argument("directory", type=Path)
    print(write_review_page(parser.parse_args().directory))

