"""保存左田固定麦路实验的原图、识别叠加图和实际田格轨迹。"""
from __future__ import annotations

from collections import Counter
import csv
from dataclasses import KW_ONLY, dataclass
from datetime import datetime
from hashlib import sha256
from math import hypot
import json
from pathlib import Path

import cv2
import numpy as np

from farm_field_layout import FieldAtlas, left_lattice_cells, spacing
from farm_field_review_page import _page_tile, status_mark_size, write_review_page
from farm_v23_feedback import _FramePose, _rows, _store_picture, render
from farm_v23_labels import register_round
from farm_vision import FarmVision
from farm_world_ledger import WorldLedger


_PHASES = {"sow_before": "播种前", "sow_after": "播种后",
           "harvest_before": "收割前", "harvest_after": "收割后"}
_ACTIONS = {"sow": "播种", "harvest": "收割"}
_PATH_COLORS = ((61, 218, 157), (248, 179, 47), (210, 127, 242), (83, 225, 245))
_FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass(frozen=True)
class StageEvidence:
    phase: str
    frame: np.ndarray
    pose: np.ndarray | None = None
    _: KW_ONLY
    note: str = ""
    tiles: tuple | None = None


@dataclass(frozen=True)
class RouteEvidence:
    action: str
    planned: tuple
    touched: tuple
    _: KW_ONLY
    zone: str = ""
    reason: str = ""
    confirmed: tuple = ()
    known_failed: tuple = ()
    effect_seen: tuple = ()


def _json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _pose_of(stage, atlas, view):
    if stage.pose is not None:
        pose = np.asarray(stage.pose, dtype=np.float64)
        if (pose.shape == (2, 3) and np.all(np.isfinite(pose))
                and abs(float(np.linalg.det(pose[:, :2]))) > 1e-9 and pose[0, 0] > 0):
            return pose
        return None
    if view.screen in ("map", "seed", "sickle"):
        return atlas.locate(stage.frame)
    return None


def _recognition_image(frame, rows, identifier, pose):
    transform = cv2.invertAffineTransform(pose) if pose is not None else None
    projected = []
    for row in rows:
        tile = _page_tile(row, set(), transform)
        if tile["visible_polygon"]:
            projected.append({**tile, "x": round(tile["mark_x"]), "y": round(tile["mark_y"]),
                              "diamond": tile["visible_polygon"]})
    result = render(frame, projected, identifier)
    for row in projected:
        x, y = row["x"], row["y"]
        label = row["tile_id"]
        size = status_mark_size(row)
        if size < 4:
            continue
        (text_width, _), _ = cv2.getTextSize(label, _FONT, .32, 1)
        label_at = (max(2, min(957 - text_width, x - text_width // 2)), max(12, y - round(size * .44) - 4))
        cv2.putText(result, label, label_at, _FONT, .32, (29, 37, 32), 3, cv2.LINE_AA)
        cv2.putText(result, label, label_at, _FONT, .32, (246, 255, 247), 1, cv2.LINE_AA)
    return result


def _write_table(directory, samples):
    rows = [{"sample_id": sample["sample_id"], "phase": sample["phase"],
             "view": sample["view"], "pixels_per_world": sample["pixels_per_world"], **tile}
            for sample in samples for tile in sample["tiles"]]
    with (directory / "逐格特征.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def _points(values, cells):
    return tuple(point for value in values if (point := tuple(value)) in cells)


def _route_rows(routes, cells, labels):
    records = []
    for route in routes:
        planned, touched, confirmed, failed, effects = (
            _points(values, cells) for values in
            (route.planned, route.touched, route.confirmed, route.known_failed, route.effect_seen)
        )
        reached = set(planned) & set(touched)
        encode = lambda values: [labels[point] for point in values]
        records.append({
            "action": route.action, "zone": route.zone, "reason": route.reason,
            "planned": encode(dict.fromkeys(planned)),
            "touched_in_order": encode(touched),
            "confirmed": encode(dict.fromkeys(confirmed)),
            "unreached": sorted(encode(set(planned) - reached)),
            "known_failed": encode(dict.fromkeys(failed)),
            "effect_seen": encode(dict.fromkeys(effects)),
            "outcome_unknown": sorted(encode(reached - set(confirmed) - set(failed) - set(effects))),
        })
    return records


def _route_image(cells, labels, records):
    """用世界田位映射已记录的落点，避免用单帧的旧视角假画跨屏运动。"""
    image = np.full((540, 960, 3), (32, 42, 34), dtype=np.uint8)
    outlines = np.concatenate([vertices for _, vertices in cells.values()])
    low, high = outlines.min(axis=0), outlines.max(axis=0)
    scale = min(850 / (high[0] - low[0]), 432 / (high[1] - low[1]))
    offset = np.array((480, 267)) - (low + high) * scale / 2

    def project(point):
        return tuple(map(int, np.rint(point * scale + offset)))

    centers = {labels[point]: project(center) for point, (center, _) in cells.items()}
    shapes = {labels[point]: np.asarray([project(corner) for corner in corners], dtype=np.int32)
              for point, (_, corners) in cells.items()}
    planned = {identifier for record in records for identifier in record["planned"]}
    touched = {identifier for record in records for identifier in record["touched_in_order"]}
    confirmed = {identifier for record in records for identifier in record["confirmed"]}
    for identifier, polygon in shapes.items():
        ink = ((61, 74, 160) if identifier in planned - touched else
               (63, 110, 71) if identifier in confirmed else
               (117, 91, 43) if identifier in touched else (53, 68, 56))
        cv2.fillConvexPoly(image, polygon, ink, cv2.LINE_AA)
        cv2.polylines(image, [polygon], True, (116, 134, 113), 1, cv2.LINE_AA)
    adjacent_gap = spacing() * scale * 1.55
    for index, record in enumerate(records, 1):
        route = [centers[item] for item in record["touched_in_order"]]
        color = _PATH_COLORS[(index - 1) % len(_PATH_COLORS)]
        for step, (start, end) in enumerate(zip(route, route[1:])):
            if start == end:
                continue
            gap = hypot(end[0] - start[0], end[1] - start[1])
            if gap > adjacent_gap:
                # 中间没有落点记录的跳段保留为虚线，避免误读为已经覆盖。
                for position in np.linspace(0., .92, max(2, round(gap / 9))):
                    dot = tuple(round(a + (b - a) * position) for a, b in zip(start, end))
                    cv2.circle(image, dot, 1, color, -1, cv2.LINE_AA)
            elif step % 3 == 0:
                cv2.arrowedLine(image, start, end, color, 2, cv2.LINE_AA, tipLength=.28)
            else:
                cv2.line(image, start, end, color, 2, cv2.LINE_AA)
        for point in route:
            cv2.circle(image, point, 3, color, -1, cv2.LINE_AA)
    for identifier, (x, y) in centers.items():
        cv2.putText(image, identifier, (x - 13, y + 13), _FONT, .33, (12, 18, 13), 3, cv2.LINE_AA)
        cv2.putText(image, identifier, (x - 13, y + 13), _FONT, .33, (239, 247, 229), 1, cv2.LINE_AA)
    for index, record in enumerate(records, 1):
        route = record["touched_in_order"]
        if not route:
            continue
        color = _PATH_COLORS[(index - 1) % len(_PATH_COLORS)]
        for identifier, tag, shift in ((route[0], "S", -12), (route[-1], "E", 3)):
            x, y = centers[identifier]
            cv2.circle(image, (x, y), 10, color, 2, cv2.LINE_AA)
            cv2.putText(image, f"{tag}{index}", (x + shift, y - 8), _FONT, .43,
                        (9, 17, 10), 3, cv2.LINE_AA)
            cv2.putText(image, f"{tag}{index}", (x + shift, y - 8), _FONT, .43,
                        (249, 255, 239), 1, cv2.LINE_AA)
    cv2.putText(image, f"PLAN {len(planned):02}  REACHED {len(touched & planned):02}"
                f"  MISSED {len(planned - touched):02}  CONFIRMED {len(confirmed):02}",
                (24, 32), _FONT, .65, (225, 242, 227), 1, cv2.LINE_AA)
    return image


def write_round_review(directory, stages, *, routes=(), metrics=None, database=None):
    """保存给定阶段；没有可靠坐标的截图只留证据，禁止制造田格或人工标签。"""
    directory = Path(directory)
    if (directory / "manifest.json").exists():
        raise FileExistsError(f"该轮审阅已存在，请使用新编号 {directory}")
    for folder in ("原图", "识别", "路径"):
        (directory / folder).mkdir(parents=True, exist_ok=True)
    vision, atlas, ledger = FarmVision(), FieldAtlas(), WorldLedger()
    layout = left_lattice_cells()
    labels = {info.world: info.id for info in ledger.geometry.values() if info.field == "left"}
    route_records = _route_rows(routes, layout, labels)
    paths = {}
    for action in _ACTIONS:
        records = [record for record in route_records if record["action"] == action]
        if records:
            paths[action] = f"路径/{directory.name}_{action}_路径.png"
            _store_picture(directory / paths[action], _route_image(layout, labels, records))
    samples = []
    counts = Counter()
    for stage in stages:
        if stage.phase not in _PHASES or stage.frame.shape != (540, 960, 3):
            raise ValueError(f"未知实验阶段或图幅不是960×540 {stage.phase}")
        counts[stage.phase] += 1
        identifier = f"{stage.phase.upper()}_{counts[stage.phase]:02}"
        filename = f"{directory.name}_{identifier}.png"
        raw, overlay = f"原图/{filename}", f"识别/{filename}"
        view = vision.inspect(stage.frame)
        pose = _pose_of(stage, atlas, view)
        if stage.tiles is not None:
            rows = [row for row in stage.tiles if row["field"] == "left"]
        elif pose is not None and view.screen in ("map", "seed", "sickle"):
            rows = [row for row in _rows(stage.frame, _FramePose(pose), view, {})
                    if row["field"] == "left"]
        else:
            rows = []
        _store_picture(directory / raw, stage.frame)
        _store_picture(directory / overlay, _recognition_image(stage.frame, rows, identifier[:8], pose))
        focus = _PHASES[stage.phase]
        if counts[stage.phase] > 1:
            focus += f" · 视角{counts[stage.phase]}"
        samples.append({
            "sample_id": identifier, "focus": focus, "phase": stage.phase,
            "scope": "left", "view": view.screen, "raw": raw, "overlay": overlay,
            "path": paths.get(stage.phase.split("_")[0]),
            "note": stage.note or ("未取得可靠田位配准，仅供查看。" if not rows else ""),
            "screen_to_world": pose.tolist() if pose is not None else None,
            "pixels_per_world": round(1 / pose[0, 0], 4) if pose is not None else None,
            "digest": sha256(stage.frame.tobytes()).hexdigest(), "tiles": rows,
            "counts": dict(Counter(row["state"] for row in rows)),
        })
    if not samples:
        raise ValueError("没有获得实验截图。")
    _write_table(directory, samples)
    missing = [label for phase, label in _PHASES.items() if not counts[phase]]
    experiment = {
        "statistics": "本轮统计.json", "missing_stages": missing,
        "path_legend": "S / E 表示已记录的起点和终点，后缀是手势序号。箭头连接实际抵达的田格。"
                       "虚线只连接间断的落点记录。红底是计划内未触达，青底是触达，绿底是确认。",
    }
    payload = {"round_id": directory.name, "layout_id": ledger.layout_id,
               "created_at": datetime.now().astimezone().isoformat(),
               "human_review": "pending", "samples": samples, "experiment": experiment}
    _json(directory / "manifest.json", payload)
    _json(directory / experiment["statistics"], {
        "round_id": directory.name, "metrics": metrics if metrics is not None else {},
        "missing_stages": missing,
        "observation_counts": {sample["sample_id"]: sample["counts"] for sample in samples},
        "routes": route_records,
    })
    if database is not None:
        annotated = [sample for sample in samples if sample["tiles"]]
        if annotated:
            registration = directory / "可标注样本.json"
            _json(registration, {**payload, "samples": annotated})
            register_round(database, registration)
    return write_review_page(directory, payload)

