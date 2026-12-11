
"""用人工校对原图训练空地候选模型，只做离线回放。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from farm_field_layout import regions, spacing
from farm_round_scan import _diamonds, _evidence, scan_patch
from farm_v23_feedback import _FramePose
from farm_v23_labels import dataset_rows
from farm_vision import FarmVision


_FEATURES = ("soil_fraction", "center_soil_fraction", "edge_overlay_fraction", "plants", "lower_overlap")
_STATES = ("empty", "growing", "ripe")
_REGIONS = {"left": 0, "right": 1}


@dataclass(frozen=True)
class Observation:
    sample: str
    tile: str
    field: str
    truth: str
    archived: str
    current: str
    features: tuple | None
    promotable: bool


def observations(database):
    photos = defaultdict(list)
    for row in dataset_rows(database):
        if row["basis"] == "confirmed_correction" and row["human_state"] in _STATES:
            photos[row["round_id"], row["sample_id"]].append(row)

    vision = FarmVision()
    configured = regions()
    world_spacing = spacing()
    skipped = Counter()
    rows = []
    for (round_id, sample_id), snapshot in photos.items():
        first = snapshot[0]
        meta = json.loads(first["metadata_json"])
        if meta["view"] != "map":
            skipped["非地图界面"] += len(snapshot)
            continue
        contents = (Path(database).parent / first["raw_path"]).read_bytes()
        if sha256(contents).hexdigest() != first["raw_sha256"]:
            raise ValueError(f"截图指纹变化 {round_id}/{sample_id}")
        frame = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
        view = vision.inspect(frame)
        if view.screen != "map":
            skipped["回放未确认地图"] += len(snapshot)
            continue
        map_pose = _FramePose(np.asarray(meta["screen_to_world"], dtype=float))
        scale = 1 / map_pose.transform[0, 0]
        half_x, half_y = round(world_spacing * .76 * scale), round(world_spacing * .37 * scale)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        scans = {
            field: scan_patch(map_pose, frame, view, configured[index].plots,
                              spacing=world_spacing, large_plots=configured[index].large_plots)
            for field, index in _REGIONS.items()
        }
        for row in snapshot:
            tile = json.loads(row["features_json"])
            field = tile["field"]
            if field not in _REGIONS or tile["kind"] == "golden":
                skipped["果园或黄金田"] += 1
                continue
            scan = scans[field]
            world = (tile["world_x"], tile["world_y"])
            point = scan.sites.get(world)
            growing = world in scan.growing_sites
            ripe = world in scan.ready_sites
            empty = world in scan.empty
            current = ("ripe" if ripe else "empty" if empty else "growing" if growing
                       else "unknown" if point is not None else "occluded")
            evidence = (_evidence(hsv, *point, scale, (half_x, half_y, *_diamonds(half_x, half_y)))
                        if point is not None else None)
            rows.append(Observation(f"{round_id}/{sample_id}", row["tile_id"], field, row["human_state"],
                                    row["prediction"], current, tuple(map(float, evidence)) if evidence is not None else None,
                                    not (ripe or empty or scan.growing_sites.get(world) == "wheat")))
    return rows, skipped


def _sigmoid(scores):
    return 1 / (1 + np.exp(-np.clip(scores, -40, 40)))


class EmptyCandidate:
    def __init__(self, training):
        usable = [row for row in training if row.features is not None]
        x = np.asarray([row.features for row in usable], dtype=float)
        y = np.asarray([row.truth == "empty" for row in usable], dtype=float)
        if len(set(y)) != 2:
            raise ValueError("训练集需要同时有人工空地和有作物样本。")
        self.mean = x.mean(axis=0)
        self.scale = np.maximum(x.std(axis=0), .06)
        design = np.column_stack((np.ones(len(x)), (x - self.mean) / self.scale))
        weights = np.zeros(design.shape[1])
        # 固定的小幅 L2 正则，避免根据同一批验证图再调参。
        penalty = np.diag([0] + [.04] * (len(weights) - 1))
        for _ in range(24):
            probabilities = _sigmoid(design @ weights)
            gradient = design.T @ (probabilities - y) / len(y) + penalty @ weights
            curvature = design.T @ (design * (probabilities * (1 - probabilities))[:, None]) / len(y) + penalty
            step = np.linalg.solve(curvature, gradient)
            weights -= step
            if np.linalg.norm(step) < 1e-7:
                break
        self.weights = weights
        # 筛选分数使用训练集，而不是保留田区上的标签。
        false_scores = [self.score(row) for row in usable if row.promotable and row.truth != "empty"]
        self.threshold = max(.70, np.nextafter(max(false_scores, default=0.), 1.))
        self.training_count = len(usable)

    def score(self, row):
        normalized = (np.asarray(row.features, dtype=float) - self.mean) / self.scale
        return float(_sigmoid(self.weights[0] + normalized @ self.weights[1:]))

    def predict(self, row):
        if row.promotable and row.features is not None and self.score(row) >= self.threshold:
            return "empty"
        return row.current

    def parameters(self):
        return {"features": _FEATURES, "mean": self.mean.tolist(), "scale": self.scale.tolist(),
                "weights": self.weights.tolist(), "threshold": self.threshold,
                "training_observations": self.training_count}


def statistics(rows, predictions):
    outcomes = Counter((row.truth, pred) for row, pred in zip(rows, predictions, strict=True))
    empty = outcomes["empty", "empty"]
    false_empty = outcomes["growing", "empty"] + outcomes["ripe", "empty"]
    total_empty = sum(row.truth == "empty" for row in rows)
    return {
        "observations": len(rows), "actual_empty": total_empty, "correct_empty": empty,
        "false_empty": false_empty,
        "empty_recall": empty / total_empty if total_empty else None,
        "empty_precision": empty / (empty + false_empty) if empty + false_empty else None,
        "confusion": {truth: {pred: outcomes[truth, pred]
                              for pred in (*_STATES, "unknown", "occluded")} for truth in _STATES},
    }


def calibrate(database):
    rows, skipped = observations(database)
    folds = {}
    predictions = {}
    detail = []
    for field in _REGIONS:
        training = [row for row in rows if row.field != field]
        testing = [row for row in rows if row.field == field]
        model = EmptyCandidate(training)
        predicted = [model.predict(row) for row in testing]
        predictions.update(zip(testing, predicted))
        folds[field] = {"training": model.parameters(),
                        "archived": statistics(testing, [row.archived for row in testing]),
                        "current": statistics(testing, [row.current for row in testing]),
                        "candidate": statistics(testing, predicted)}
        detail.extend({"sample": row.sample, "tile": row.tile, "truth": row.truth,
                       "archived": row.archived, "current": row.current, "candidate": pred,
                       "features": row.features, "promotable": row.promotable,
                       "score": model.score(row) if row.features is not None else None}
                      for row, pred in zip(testing, predicted))
    return {
        "validation": "按左右田区分组留出，同一次实机采样内验证",
        "deployment": "offline_only",
        "labels": dict(Counter(row.truth for row in rows)), "excluded": dict(skipped),
        "projection_unavailable": sum(row.features is None for row in rows),
        "archived": statistics(rows, [row.archived for row in rows]),
        "current": statistics(rows, [row.current for row in rows]),
        "candidate_cross_field": statistics(rows, [predictions[row] for row in rows]),
        "folds": folds, "fitted_parameters": EmptyCandidate(rows).parameters(), "out_of_fold_rows": detail,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("database", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    report = calibrate(args.database)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    compact = {key: report[key] for key in ("labels", "excluded", "projection_unavailable",
                                            "archived", "current", "candidate_cross_field")}
    print(json.dumps(compact, ensure_ascii=False, indent=2))

