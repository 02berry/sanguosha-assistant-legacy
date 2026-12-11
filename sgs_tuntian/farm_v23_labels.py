"""保存人工田格反馈与原始样本，按人工标签评估当前或回放识别结果。"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import csv
from datetime import datetime
from hashlib import file_digest
import json
from pathlib import Path
import re
import shutil
import sqlite3


_STATES = ("empty", "growing", "ripe", "unknown", "occluded")
_DEFINITE_STATES = _STATES[:3]
_HUMAN_STATES = {
    **{state: state for state in _STATES},
    "空地": "empty",
    "生长中": "growing",
    "幼苗": "growing",
    "刚播种": "growing",
    "成熟": "ripe",
    "无法确定": "unknown",
    "未知": "unknown",
    "遮挡": "occluded",
    "遮挡严重": "occluded",
    "无法安全操作": "occluded",
}
_SCHEMA = """
CREATE TABLE IF NOT EXISTS sample (
    round_id TEXT NOT NULL,
    sample_id TEXT NOT NULL,
    raw_path TEXT NOT NULL,
    raw_sha256 TEXT NOT NULL,
    overlay_path TEXT NOT NULL,
    overlay_sha256 TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    PRIMARY KEY (round_id, sample_id)
);
CREATE TABLE IF NOT EXISTS prediction (
    round_id TEXT NOT NULL,
    sample_id TEXT NOT NULL,
    tile_id TEXT NOT NULL,
    state TEXT NOT NULL,
    features_json TEXT NOT NULL,
    PRIMARY KEY (round_id, sample_id, tile_id),
    FOREIGN KEY (round_id, sample_id) REFERENCES sample(round_id, sample_id)
);
CREATE TABLE IF NOT EXISTS additional_prediction (
    round_id TEXT NOT NULL,
    sample_id TEXT NOT NULL,
    tile_id TEXT NOT NULL,
    PRIMARY KEY (round_id, sample_id, tile_id),
    FOREIGN KEY (round_id, sample_id, tile_id) REFERENCES prediction(round_id, sample_id, tile_id)
);
CREATE TABLE IF NOT EXISTS review (
    id INTEGER PRIMARY KEY,
    round_id TEXT NOT NULL,
    source TEXT NOT NULL,
    at TEXT NOT NULL,
    feedback_json TEXT NOT NULL,
    UNIQUE (round_id, source, feedback_json)
);
CREATE TABLE IF NOT EXISTS human_label (
    review_id INTEGER NOT NULL REFERENCES review(id),
    round_id TEXT NOT NULL,
    sample_id TEXT NOT NULL,
    tile_id TEXT NOT NULL,
    state TEXT NOT NULL,
    basis TEXT NOT NULL,
    PRIMARY KEY (review_id, round_id, sample_id, tile_id),
    FOREIGN KEY (round_id, sample_id, tile_id) REFERENCES prediction(round_id, sample_id, tile_id)
);
CREATE INDEX IF NOT EXISTS human_label_latest ON human_label(round_id, sample_id, tile_id, review_id);
"""
_ROWS = """
WITH recent AS (
    SELECT round_id,sample_id,tile_id,MAX(review_id) AS review_id
    FROM human_label GROUP BY round_id,sample_id,tile_id
)
SELECT p.round_id,p.sample_id,p.tile_id,p.state AS prediction,p.features_json,
       s.raw_path,s.raw_sha256,s.overlay_path,s.overlay_sha256,s.metadata_json,
       h.state AS human_state,h.basis,r.source,r.at
FROM prediction AS p
JOIN sample AS s USING(round_id,sample_id)
LEFT JOIN recent AS latest USING(round_id,sample_id,tile_id)
LEFT JOIN human_label AS h
    ON h.review_id=latest.review_id AND h.round_id=p.round_id
    AND h.sample_id=p.sample_id AND h.tile_id=p.tile_id
LEFT JOIN review AS r ON r.id=h.review_id
"""


def _encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def _identifier(value):
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", value) is None:
        raise ValueError(f"无效的轮次、截图或田格编号 {value!r}")
    return value


def _state(value, accepted):
    if not isinstance(value, str) or value not in accepted:
        raise ValueError(f"无效的田格状态 {value!r}")
    return accepted[value] if isinstance(accepted, dict) else value


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _sha(path):
    with path.open("rb") as image:
        return file_digest(image, "sha256").hexdigest()


def _connect(path):
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=3)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    connection.executescript(_SCHEMA)
    return connection


def _source_image(root, value):
    path = (root / value).resolve()
    if not path.is_relative_to(root) or not path.is_file() or path.suffix.lower() not in (".png", ".jpg", ".jpeg"):
        raise ValueError(f"截图路径无效或不在采样目录里 {value!r}")
    return path


def _keep_image(source, root, path, digest):
    destination = root / path
    if destination.is_file() and _sha(destination) != digest:
        raise ValueError(f"已存截图哈希不同，保留原文件 {destination}")
    if not destination.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    if _sha(destination) != digest:
        raise ValueError(f"截图在采样后发生变化 {source}")


def register_round(database, manifest, *, allow_additional_plots=False):
    """登记预测和图像指纹。显式迁移只允许追加新田位行。"""
    manifest = Path(manifest).resolve()
    document = _read(manifest)
    round_id = _identifier(document["round_id"])
    images = Path(database).resolve().parent
    image_folder = f"{Path(database).stem}_images"
    samples = set()
    with closing(_connect(database)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        for sample in document["samples"]:
            sample_id = _identifier(sample["sample_id"])
            if sample_id in samples:
                raise ValueError(f"截图 {sample_id} 被登记两次")
            samples.add(sample_id)
            metadata = _encode({key: value for key, value in sample.items()
                                if key not in ("sample_id", "raw", "overlay", "tiles")})
            pair = []
            for kind in ("raw", "overlay"):
                original = _source_image(manifest.parent, sample[kind])
                name = Path(image_folder, round_id, sample_id, f"{kind}{original.suffix.lower()}")
                pair.append((original, name, _sha(original)))
            sample_row = (round_id, sample_id, pair[0][1].as_posix(), pair[0][2],
                          pair[1][1].as_posix(), pair[1][2], metadata)
            predictions = {}
            for tile in sample["tiles"]:
                tile_id = _identifier(tile["tile_id"])
                if tile_id in predictions:
                    raise ValueError(f"截图 {sample_id} 的 {tile_id} 被登记两次")
                state = _state(tile["state"], _STATES)
                # 完整保留原识别元数据和特征，独立于以后可能更改的人工状态。
                predictions[tile_id] = (state, _encode(tile))
            if not predictions:
                raise ValueError(f"截图 {sample_id} 没有已登记并入画的地块")
            existing = connection.execute("SELECT * FROM sample WHERE round_id=? AND sample_id=?",
                                          (round_id, sample_id)).fetchone()
            if existing is not None:
                previous = {row["tile_id"]: (row["state"], row["features_json"]) for row in connection.execute(
                    "SELECT * FROM prediction WHERE round_id=? AND sample_id=?", (round_id, sample_id))}
                originals_match = all(predictions.get(tile_id) == value for tile_id, value in previous.items())
                if tuple(existing) != sample_row or not originals_match or (
                        not allow_additional_plots and previous != predictions):
                    raise ValueError(f"截图 {round_id}/{sample_id} 与历史内容不同，请用新轮次或新编号")
                additions = predictions.keys() - previous.keys()
            else:
                connection.execute("INSERT INTO sample VALUES (?,?,?,?,?,?,?)", sample_row)
                additions = predictions.keys()
            connection.executemany("INSERT INTO prediction VALUES (?,?,?,?,?)",
                                   ((round_id, sample_id, tile_id, *predictions[tile_id])
                                    for tile_id in sorted(additions)))
            if existing is not None and additions:
                connection.executemany("INSERT INTO additional_prediction VALUES (?,?,?)",
                                       ((round_id, sample_id, tile_id) for tile_id in sorted(additions)))
            for original, path, digest in pair:
                _keep_image(original, images, path, digest)
        if not samples:
            raise ValueError("采样清单中没有截图")
    return round_id, len(samples)


def apply_feedback(database, round_id, feedback, *, source):
    """只有用户明确改正或确认的格才写入标签，确认其余时保留已改过的标签。"""
    round_id = _identifier(round_id)
    source = source.strip()
    if not source or not isinstance(feedback, list) or not feedback:
        raise ValueError("需要提供用户反馈来源和至少一张已经校对的截图")
    saved = []
    checked = set()
    with closing(_connect(database)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        for item in feedback:
            sample_id = _identifier(item["sample_id"])
            if sample_id in checked:
                raise ValueError(f"同批反馈重复校对截图 {sample_id}")
            checked.add(sample_id)
            remaining = item.get("confirm_remaining", False)
            corrections = item.get("corrections", {})
            notes = item.get("notes", {})
            sample_note = item.get("sample_note", "")
            if item.get("round_id", round_id) != round_id:
                raise ValueError(f"截图 {sample_id} 的意见属于其他轮次")
            if type(remaining) is not bool or not isinstance(corrections, dict):
                raise ValueError(f"截图 {sample_id} 的确认标志或纠错列表无效")
            if (not isinstance(notes, dict) or not isinstance(sample_note, str)
                    or any(not isinstance(note, str) for note in notes.values())):
                raise ValueError(f"截图 {sample_id} 的备注无效")
            if not (corrections or remaining or sample_note.strip() or any(note.strip() for note in notes.values())):
                raise ValueError(f"截图 {sample_id} 没有可保存的意见")
            rows = connection.execute(
                _ROWS + " WHERE p.round_id=? AND p.sample_id=? ORDER BY p.tile_id",
                (round_id, sample_id),
            ).fetchall()
            if not rows:
                raise ValueError(f"没有采样登记 {round_id}/{sample_id}")
            supplied_digest = item.get("sample_digest")
            if supplied_digest is not None and supplied_digest != json.loads(rows[0]["metadata_json"]).get("digest"):
                raise ValueError(f"截图 {sample_id} 的意见对应其他原图版本")
            absent = (corrections.keys() | notes.keys()) - {row["tile_id"] for row in rows}
            if absent:
                raise ValueError(f"截图 {sample_id} 没有以下田格 {', '.join(sorted(absent))}")
            # 整图确认来自旧版校对页，不能替用户确认后来增加的田位。
            added = {row["tile_id"] for row in connection.execute(
                "SELECT tile_id FROM additional_prediction WHERE round_id=? AND sample_id=?",
                (round_id, sample_id),
            )} if remaining else set()
            for row in rows:
                tile_id = row["tile_id"]
                if tile_id in corrections:
                    label = _state(corrections[tile_id], _HUMAN_STATES)
                    saved.append((round_id, sample_id, tile_id, label, "confirmed_correction"))
                elif remaining and tile_id not in added and row["human_state"] is None:
                    saved.append((round_id, sample_id, tile_id, row["prediction"], "confirmed_remaining"))
        stamp = datetime.now().astimezone().isoformat(timespec="seconds")
        review = connection.execute(
            "INSERT OR IGNORE INTO review(round_id,source,at,feedback_json) VALUES (?,?,?,?)",
            (round_id, source, stamp, _encode(feedback)),
        )
        if review.rowcount == 0:
            return 0
        connection.executemany("INSERT INTO human_label VALUES (?,?,?,?,?,?)",
                               ((review.lastrowid, *row) for row in saved))
    return len(saved)


def dataset_rows(database):
    """读取最新人工标签，保留原始识别、特征及其原图。"""
    with closing(_connect(database)) as connection:
        return [dict(row) for row in connection.execute(_ROWS + " ORDER BY p.round_id,p.sample_id,p.tile_id")]


def _replay_lookup(replay, rows):
    matches = {}
    if replay is None:
        return matches
    required = {(row["round_id"], row["sample_id"], row["tile_id"]) for row in rows
                if row["human_state"] is not None}
    originals = {(row["round_id"], row["sample_id"], row["tile_id"]): row["raw_sha256"] for row in rows}
    for row in replay:
        key = tuple(_identifier(row[field]) for field in ("round_id", "sample_id", "tile_id"))
        if key in matches or key not in originals:
            raise ValueError(f"回放有未知或重复田格 {key}")
        if row.get("raw_sha256") != originals[key]:
            raise ValueError(f"回放与人工校对的原图哈希不同 {key}")
        matches[key] = _state(row["state"], _STATES)
    untested = required - matches.keys()
    if untested:
        raise ValueError(f"回放缺少 {len(untested)} 个已标注历史田格")
    return matches


def metrics(database, *, replay=None):
    """指标只以人工标签计算。人工也无法判定的格保留，单列为歧义。"""
    rows = dataset_rows(database)
    replayed = _replay_lookup(replay, rows)
    tested = rows if replay is None else [
        row | {"prediction": replayed[key]} for row in rows
        if (key := (row["round_id"], row["sample_id"], row["tile_id"])) in replayed
    ]
    truth = Counter(row["human_state"] for row in tested if row["human_state"] is not None)
    all_predictions = Counter(row["prediction"] for row in tested)
    confusion = {state: dict.fromkeys(_STATES, 0) for state in _DEFINITE_STATES}
    for row in tested:
        if row["human_state"] in confusion:
            confusion[row["human_state"]][row["prediction"]] += 1

    def precision(state):
        total = sum(values[state] for values in confusion.values())
        return confusion[state][state] / total if total else None

    def recall(state):
        total = sum(confusion[state].values())
        return confusion[state][state] / total if total else None

    growing_recall = recall("growing")
    growing_precision = precision("growing")
    return {
        "evaluation": "historical_image_replay" if replay is not None else "original_image_predictions",
        "labeled_plots": sum(truth.values()),
        "definite_human_labels": sum(truth[state] for state in _DEFINITE_STATES),
        "unlabeled_plots": sum(row["human_state"] is None for row in tested),
        "predicted_unknown": all_predictions["unknown"],
        "predicted_occluded": all_predictions["occluded"],
        "human_unknown": truth["unknown"],
        "human_occluded": truth["occluded"],
        "empty_precision": precision("empty"),
        "empty_recall": recall("empty"),
        "growing_misclassification_rate": 1 - growing_recall if growing_recall is not None else None,
        "predicted_growing_error_rate": 1 - growing_precision if growing_precision is not None else None,
        "ripe_precision": precision("ripe"),
        "confusion_truth_by_prediction": confusion,
    }


def export_dataset(database, output):
    rows = dataset_rows(database)
    fields = ("round_id", "sample_id", "tile_id", "prediction", "human_state", "basis", "source", "at",
              "raw_path", "raw_sha256", "overlay_path", "overlay_sha256", "features_json", "metadata_json")
    with Path(output).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="屯田助手 V2.3 人工田格反馈账本")
    parser.add_argument("--db", required=True, type=Path)
    actions = parser.add_subparsers(dest="action", required=True)
    register = actions.add_parser("register", help="登记采样预测和原图，不产生人工标签")
    register.add_argument("manifest", type=Path)
    feedback = actions.add_parser("review", help="录入用户明确确认或纠正的截图")
    feedback.add_argument("round_id")
    feedback.add_argument("feedback", type=Path)
    feedback.add_argument("--source", required=True)
    score = actions.add_parser("metrics", help="按人工标签复核识别结果")
    score.add_argument("--replay", type=Path, help="回放逐格结果列表，需包含原图哈希")
    out = actions.add_parser("export", help="导出含预测、标签、特征和原图索引的CSV")
    out.add_argument("csv_path", type=Path)
    args = parser.parse_args()
    if args.action == "register":
        round_id, count = register_round(args.db, args.manifest)
        print(f"{round_id} 已登记 {count} 张截图。")
    elif args.action == "review":
        print(f"保存 {apply_feedback(args.db, args.round_id, _read(args.feedback), source=args.source)} 个人工标签。")
    elif args.action == "metrics":
        print(json.dumps(metrics(args.db, replay=_read(args.replay) if args.replay else None),
                         ensure_ascii=False, indent=2))
    else:
        export_dataset(args.db, args.csv_path)


if __name__ == "__main__":
    main()

