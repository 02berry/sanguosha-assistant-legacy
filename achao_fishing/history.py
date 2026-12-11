"""本地保存钓鱼运行和每竿结果，提供累计统计与 Excel 可打开的导出。"""

from __future__ import annotations

import csv
from hashlib import sha256
import math
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4


UNKNOWN = "未识别"
_GRADE_RANK = {name: rank for rank, name in enumerate(("神话", "传奇", "史诗", "稀有", "普通"))}
_BACKUP_HEADERS = ("记录类型", "迁移编号", "开始时间", "结束时间", "目标渔场", "客户端", "总耗时（秒）",
                   "结束原因", "第几竿", "抛竿时间", "结算时间", "结果", "耗时（秒）", "鱼名", "品质")
_LEGACY_FIELDS = {"运行编号", "第几竿", "钓获时间", "鱼名", "品质", "耗时（秒）", "目标渔场", "客户端"}
_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    ground TEXT,
    client TEXT,
    total_seconds REAL CHECK (total_seconds >= 0),
    reason TEXT,
    origin_id TEXT
);
CREATE TABLE IF NOT EXISTS casts (
    run_id INTEGER NOT NULL REFERENCES runs(id),
    ordinal INTEGER NOT NULL CHECK (ordinal > 0),
    cast_at TEXT NOT NULL,
    settled_at TEXT,
    result TEXT CHECK (result IN ('caught', 'failed')),
    duration_s REAL CHECK (duration_s >= 0),
    name TEXT,
    quality TEXT,
    PRIMARY KEY (run_id, ordinal)
) WITHOUT ROWID;
"""
_CAST_TOTALS = """
    COUNT(c.result) AS casts,
    COUNT(CASE WHEN c.ordinal IS NOT NULL AND c.result IS NULL THEN 1 END) AS pending,
    COUNT(CASE WHEN c.result = 'caught' THEN 1 END) AS caught,
    COUNT(CASE WHEN c.result = 'failed' THEN 1 END) AS failed,
    AVG(c.duration_s) AS average_seconds
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _local_time(value: str | None) -> str:
    return datetime.fromisoformat(value).astimezone().strftime("%Y-%m-%d %H:%M:%S") if value else ""


def _optional_text(value: str | None) -> str | None:
    return (value or "").strip() or None


def _seconds(value: float | None) -> float | None:
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("耗时需要是有限的非负秒数")
    return round(value, 3)


def _default_path() -> Path:
    local = os.getenv("LOCALAPPDATA")
    base = Path(local) if local else Path.home() / "AppData" / "Local"
    return base / "AchaoFishing" / "渔获历史.sqlite3"


def _csv_cell(value):
    if isinstance(value, str) and (
        value.startswith(("\t", "\r", "\n")) or value.lstrip().startswith(("=", "+", "-", "@"))
    ):
        # 名称和文本只作为表格数据，禁止 Excel 将它们当作公式执行。
        return "'" + value
    return value


def _write_csv(path: Path, headers, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        writer.writerows(tuple(_csv_cell(value) for value in row) for row in rows)


def _as_percent(value: float | None) -> str:
    return "" if value is None else f"{value:.2%}"


def _read_time(value, *, required=True):
    if not value and not required:
        return None
    try:
        return datetime.fromisoformat(value).astimezone(timezone.utc).isoformat(timespec="seconds")
    except (TypeError, ValueError) as error:
        raise ValueError("表格中的时间无效") from error


def _number_or_none(value):
    return _seconds(value) if value else None


def _table_text(value):
    value = _optional_text(value)
    if not value or value == UNKNOWN:
        return None
    if value.startswith("'") and value[1:].lstrip().startswith(("=", "+", "-", "@")):
        return value[1:]
    return value


@contextmanager
def _history_table(path):
    if path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook

        book = load_workbook(path, read_only=True, data_only=True)
        try:
            for sheet in book:
                rows = sheet.iter_rows(values_only=True)
                header = tuple(str(value).strip() if value is not None else "" for value in next(rows, ()))
                fields = set(header)
                if set(_BACKUP_HEADERS) <= fields or _LEGACY_FIELDS <= fields:
                    records = (dict(zip(header, (str(value) if value is not None else "" for value in row)))
                               for row in rows if any(value is not None for value in row))
                    yield fields, records
                    return
            raise ValueError("此工作簿无鱼获迁移或钓获明细工作表")
        finally:
            book.close()
    else:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            yield set(reader.fieldnames or ()), reader


class History:
    def __init__(self, path: str | os.PathLike | None = None):
        self.path = Path(path) if path is not None else _default_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript(_SCHEMA)
            db.execute("BEGIN IMMEDIATE")
            if "origin_id" not in {row["name"] for row in db.execute("PRAGMA table_info(runs)")}:
                db.execute("ALTER TABLE runs ADD COLUMN origin_id TEXT")
            db.execute("UPDATE runs SET origin_id=lower(hex(randomblob(16))) WHERE origin_id IS NULL")
            db.execute("CREATE UNIQUE INDEX IF NOT EXISTS fish_run_origin ON runs(origin_id)")

    @contextmanager
    def _connect(self):
        # 工作线程和界面可共用 History 对象，各自使用短连接。
        db = sqlite3.connect(self.path, timeout=2.0)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys = ON")
            with db:
                yield db
        finally:
            db.close()

    def begin_run(self, *, ground: str | None = None, client: str | None = None) -> int:
        with self._connect() as db:
            return db.execute(
                "INSERT INTO runs (started_at, ground, client, origin_id) VALUES (?, ?, ?, ?)",
                (_now(), _optional_text(ground), _optional_text(client), uuid4().hex),
            ).lastrowid

    def record_cast(self, run_id: int, attempt: int) -> bool:
        with self._connect() as db:
            cursor = db.execute(
                """
                INSERT INTO casts (run_id, ordinal, cast_at)
                SELECT id, ?, ? FROM runs WHERE id = ? AND finished_at IS NULL
                ON CONFLICT (run_id, ordinal) DO NOTHING
                """,
                (attempt, _now(), run_id),
            )
            return cursor.rowcount == 1

    def settle_cast(
        self, run_id: int, attempt: int, *, caught: bool, duration_s: float | None,
        name: str | None = None, quality: str | None = None,
    ) -> bool:
        with self._connect() as db:
            cursor = db.execute(
                """
                UPDATE casts SET result = ?, settled_at = ?, duration_s = ?, name = ?, quality = ?
                WHERE run_id = ? AND ordinal = ? AND result IS NULL
                """,
                (
                    "caught" if caught else "failed", _now(), _seconds(duration_s),
                    _optional_text(name) if caught else None, _optional_text(quality) if caught else None,
                    run_id, attempt,
                ),
            )
            return cursor.rowcount == 1

    def update_identity(
        self, run_id: int, attempt: int, *, name: str | None = None, quality: str | None = None,
    ) -> bool:
        with self._connect() as db:
            cursor = db.execute(
                """
                UPDATE casts SET name = COALESCE(name, :name), quality = COALESCE(quality, :quality)
                WHERE run_id = :run_id AND ordinal = :ordinal AND result = 'caught'
                      AND ((name IS NULL AND :name IS NOT NULL) OR (quality IS NULL AND :quality IS NOT NULL))
                """,
                {"name": _optional_text(name), "quality": _optional_text(quality), "run_id": run_id, "ordinal": attempt},
            )
            return cursor.rowcount == 1

    def finish_run(self, run_id: int, *, duration_s: float | None, reason: str | None = None) -> bool:
        with self._connect() as db:
            cursor = db.execute(
                """
                UPDATE runs SET finished_at = ?, total_seconds = ?, reason = ?
                WHERE id = ? AND finished_at IS NULL
                """,
                (_now(), _seconds(duration_s), _optional_text(reason), run_id),
            )
            return cursor.rowcount == 1

    @staticmethod
    def _summary(db, run_id):
        runs = db.execute(
            "SELECT COUNT(*) AS runs, COALESCE(SUM(total_seconds), 0.) AS total_seconds "
            "FROM runs WHERE (? IS NULL OR id = ?)", (run_id, run_id),
        ).fetchone()
        casts = db.execute(
            f"SELECT {_CAST_TOTALS} FROM casts c WHERE (? IS NULL OR run_id = ?)", (run_id, run_id),
        ).fetchone()
        fish = ({"name": row["fish_name"], "quality": row["fish_quality"], "count": row["fish_count"]} for row in db.execute(
            """
            SELECT COALESCE(name, ?) AS fish_name, COALESCE(quality, ?) AS fish_quality, COUNT(*) AS fish_count
            FROM casts WHERE result = 'caught' AND (? IS NULL OR run_id = ?)
            GROUP BY fish_name, fish_quality
            """,
            (UNKNOWN, UNKNOWN, run_id, run_id),
        ))
        fish = tuple(sorted(fish, key=lambda row: (_GRADE_RANK.get(row["quality"], len(_GRADE_RANK)),
                                                  -row["count"], row["name"])))
        qualities, species = {}, {}
        for row in fish:
            name, quality, count = row["name"], row["quality"], row["count"]
            qualities[quality] = qualities.get(quality, 0) + count
            species[name] = species.get(name, 0) + count
        settled = casts["caught"] + casts["failed"]
        return {
            **dict(runs), **dict(casts), "settled": settled,
            "success_rate": casts["caught"] / casts["casts"] if casts["casts"] else None,
            "qualities": qualities, "species": species, "fish": fish,
        }

    def summary(self, run_id: int | None = None) -> dict:
        with self._connect() as db:
            db.execute("BEGIN")
            return self._summary(db, run_id)

    def export_csv(self, directory: str | os.PathLike) -> tuple[Path, ...]:
        base = Path(directory)
        base.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = base / f"渔获统计_{stamp}_{uuid4().hex[:8]}"
        file_names = ("运行记录.csv", "渔获记录.csv", "渔获汇总.csv", "鱼获迁移.csv")
        with TemporaryDirectory(prefix=".渔获导出_", dir=base) as temporary:
            staging = Path(temporary) / "files"
            staging.mkdir()
            self._write_export(staging, file_names)
            staging.rename(output)
        return tuple(output / name for name in file_names)

    def _write_export(self, directory: Path, file_names):
        with self._connect() as db:
            db.execute("BEGIN")
            runs = db.execute(
                f"""
                SELECT r.*, {_CAST_TOTALS}
                FROM runs r LEFT JOIN casts c ON c.run_id = r.id
                GROUP BY r.id ORDER BY r.id
                """
            )
            _write_csv(directory / file_names[0], (
                "运行编号", "开始时间", "结束时间", "目标渔场", "客户端", "抛竿", "钓获",
                "成功率", "总耗时（秒）", "平均每竿（秒）", "结束原因",
            ), (
                (r["id"], _local_time(r["started_at"]), _local_time(r["finished_at"]), r["ground"], r["client"],
                 r["casts"], r["caught"], _as_percent(r["caught"] / r["casts"] if r["casts"] else None),
                 r["total_seconds"], _seconds(r["average_seconds"]), r["reason"]) for r in runs
            ))
            catches = db.execute(
                """
                SELECT c.*, r.ground, r.client FROM casts c JOIN runs r ON r.id = c.run_id
                WHERE c.result = 'caught' ORDER BY c.run_id, c.ordinal
                """
            )
            _write_csv(directory / file_names[1], ("运行编号", "第几竿", "钓获时间", "鱼名", "品质", "耗时（秒）", "目标渔场", "客户端"), (
                (c["run_id"], c["ordinal"], _local_time(c["settled_at"]), c["name"] or UNKNOWN, c["quality"] or UNKNOWN,
                 c["duration_s"], c["ground"], c["client"]) for c in catches
            ))
            summary = self._summary(db, None)
            lifetime = (
                ("运行次数", summary["runs"]), ("总抛竿", summary["casts"]), ("总钓获", summary["caught"]),
                ("成功率", _as_percent(summary["success_rate"])), ("总耗时（秒）", _seconds(summary["total_seconds"])),
                ("平均每竿（秒）", _seconds(summary["average_seconds"])),
            )
            _write_csv(directory / file_names[2], ("分类", "指标或鱼名", "品质", "数值"), [
                *(("累计", label, "", value) for label, value in lifetime),
                *(("按品质", "", label, count) for label, count in summary["qualities"].items()),
                *(("按鱼名", fish["name"], fish["quality"], fish["count"]) for fish in summary["fish"]),
            ])
            self._write_backup(db, directory / file_names[3])

    @staticmethod
    def _write_backup(db, path):
        def rows():
            for r in db.execute("SELECT * FROM runs ORDER BY id"):
                yield ("运行", r["origin_id"], r["started_at"], r["finished_at"], r["ground"], r["client"],
                       r["total_seconds"], r["reason"], "", "", "", "", "", "", "")
                for c in db.execute("SELECT * FROM casts WHERE run_id=? AND result IS NOT NULL ORDER BY ordinal", (r["id"],)):
                    yield ("结算", r["origin_id"], "", "", "", "", "", "", c["ordinal"], c["cast_at"], c["settled_at"],
                           c["result"], c["duration_s"], c["name"], c["quality"])

        _write_csv(path, _BACKUP_HEADERS, rows())

    def clear(self):
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM casts")
            db.execute("DELETE FROM runs")

    def import_csv(self, path: str | os.PathLike) -> int:
        """可读回新版迁移表，也兼容旧版逐条钓获明细。支持 CSV 和 Excel 工作簿。"""
        with _history_table(Path(path)) as (fields, reader), self._connect() as db:
            backup = set(_BACKUP_HEADERS) <= fields
            legacy = _LEGACY_FIELDS <= fields
            if not backup and not legacy:
                raise ValueError("请选择新版鱼获迁移表或旧版渔获明细")
            db.execute("BEGIN IMMEDIATE")
            inserted = 0
            imported_runs = {}
            for row in reader:
                if backup:
                    key = row["迁移编号"]
                    if not key or len(key) > 80:
                        raise ValueError("缺少有效的迁移编号")
                    if row["记录类型"] == "运行":
                        started = _read_time(row["开始时间"])
                        finished = _read_time(row["结束时间"], required=False) or started
                        run_id = self._import_run(db, key, started, finished, _table_text(row["目标渔场"]),
                                                  _table_text(row["客户端"]), _number_or_none(row["总耗时（秒）"]),
                                                  _table_text(row["结束原因"]))
                        imported_runs[key] = run_id
                        continue
                    if row["记录类型"] != "结算" or key not in imported_runs or row["结果"] not in ("caught", "failed"):
                        raise ValueError("迁移表里的结算记录缺少运行或结果")
                    run_id = imported_runs[key]
                    cast_at, settled = _read_time(row["抛竿时间"]), _read_time(row["结算时间"])
                    result = row["结果"]
                else:
                    settled = cast_at = _read_time(row["钓获时间"])
                    ground, client = _table_text(row["目标渔场"]), _table_text(row["客户端"])
                    group = (row["运行编号"], ground, client)
                    if group not in imported_runs:
                        key = sha256(repr(("legacy", group, settled)).encode("utf-8")).hexdigest()
                        imported_runs[group] = self._import_run(db, key, settled, settled, ground, client, None,
                                                                 "旧版鱼获明细导入")
                    run_id, result = imported_runs[group], "caught"
                cursor = db.execute(
                    """INSERT INTO casts (run_id, ordinal, cast_at, settled_at, result, duration_s, name, quality)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (run_id, ordinal) DO NOTHING""",
                    (run_id, int(row["第几竿"]), cast_at, settled, result, _number_or_none(row["耗时（秒）"]),
                     _table_text(row["鱼名"]), _table_text(row["品质"])),
                )
                inserted += cursor.rowcount
            return inserted

    @staticmethod
    def _import_run(db, key, start, finish, ground, client, duration, reason):
        db.execute(
            """INSERT INTO runs (origin_id, started_at, finished_at, ground, client, total_seconds, reason)
               VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT (origin_id) DO NOTHING""",
            (key, start, finish, ground, client, duration, reason),
        )
        return db.execute("SELECT id FROM runs WHERE origin_id=?", (key,)).fetchone()["id"]
