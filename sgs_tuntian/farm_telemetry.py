"""用已捕获的游戏画面和已核实回执记账，可导出当日收益及布告记录。"""
from __future__ import annotations

from contextlib import closing
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import json
from numbers import Integral, Real
import os
from pathlib import Path
import sqlite3
from time import monotonic
from uuid import uuid4

import cv2

from farm_yield_meter import ExperienceRead


_GAME_TIME = timezone(timedelta(hours=8))
_CROPS = {
    "wheat": "小麦", "rice": "水稻", "soy": "大豆", "cane": "甘蔗", "corn": "玉米", "pumpkin": "南瓜",
    "moon": "月光宝盒", "peach": "桃子", "dragon": "火龙果",
}
_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    event_key TEXT NOT NULL UNIQUE,
    account TEXT NOT NULL,
    source TEXT NOT NULL,
    occurred_at TEXT NOT NULL,
    local_day TEXT NOT NULL,
    session_id TEXT,
    active_elapsed_s REAL,
    action TEXT NOT NULL,
    item TEXT,
    land_type TEXT,
    quantity INTEGER,
    unit TEXT,
    stock_before INTEGER,
    stock_after INTEGER,
    stock_delta INTEGER,
    stock_before_json TEXT,
    stock_after_json TEXT,
    coin_before INTEGER,
    coin_after INTEGER,
    coin_hud_delta INTEGER,
    coin_delta INTEGER,
    xp_delta INTEGER,
    xp_pixels REAL,
    xp_hud_gain_before INTEGER,
    xp_hud_gain_after INTEGER,
    level_before INTEGER,
    level_after INTEGER,
    ingots_before INTEGER,
    ingots_after INTEGER,
    ingots_hud_delta INTEGER,
    ingots_delta INTEGER,
    attribution TEXT NOT NULL,
    confidence TEXT NOT NULL,
    evidence_json TEXT,
    extra_json TEXT
);
CREATE INDEX IF NOT EXISTS events_lookup ON events(account, local_day, action, occurred_at);
CREATE TABLE IF NOT EXISTS board_tasks (
    id INTEGER PRIMARY KEY,
    account TEXT NOT NULL,
    source TEXT NOT NULL,
    slot INTEGER NOT NULL,
    kind TEXT NOT NULL,
    role TEXT,
    materials_json TEXT,
    reward_coin INTEGER,
    reward_xp INTEGER,
    reward_extra_json TEXT,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    closed_at TEXT,
    closed_by TEXT,
    state TEXT,
    provenance_json TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS board_current ON board_tasks(account, source, slot)
    WHERE closed_at IS NULL;
CREATE TABLE IF NOT EXISTS board_transitions (
    id INTEGER PRIMARY KEY,
    task_id INTEGER NOT NULL REFERENCES board_tasks(id),
    phase TEXT NOT NULL,
    occurred_at TEXT NOT NULL,
    next_task_id INTEGER REFERENCES board_tasks(id),
    details_json TEXT,
    UNIQUE(task_id, phase)
);
"""
_EVENT_COLUMNS = (
    "event_key", "account", "source", "occurred_at", "local_day", "session_id", "active_elapsed_s",
    "action", "item", "land_type",
    "quantity", "unit", "stock_before", "stock_after", "stock_delta", "stock_before_json", "stock_after_json",
    "coin_before", "coin_after", "coin_hud_delta", "coin_delta", "xp_delta", "xp_pixels",
    "xp_hud_gain_before", "xp_hud_gain_after",
    "level_before", "level_after", "ingots_before", "ingots_after", "ingots_hud_delta", "ingots_delta",
    "attribution", "confidence", "evidence_json", "extra_json",
)
_INSERT_EVENT = (
    f"INSERT OR IGNORE INTO events ({','.join(_EVENT_COLUMNS)}) "
    f"VALUES ({','.join(':'+key for key in _EVENT_COLUMNS)})"
)
_SCOPED_LAND = ("ordinary", "golden", "orchard", "mixed")
_KNOWN_TASKS = ("ordinary", "journey", "midautumn", "scholar")


@dataclass(frozen=True)
class Snapshot:
    coins: int | None = None
    experience: ExperienceRead | None = None
    ingots: int | None = None


def default_database():
    from farm_target_profile import scoped_path
    override = os.environ.get("FARM_TELEMETRY_DB")
    if override:
        return scoped_path(override)
    local = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    return scoped_path(local / "SanguoshaTuntian" / "economy_v21.sqlite3")


def _integer(value):
    return int(value) if isinstance(value, Integral) and not isinstance(value, bool) else None


def _encode(value):
    if value is None:
        return None

    def custom(item):
        if isinstance(item, Integral):
            return int(item)
        if isinstance(item, Real):
            return float(item)
        if isinstance(item, Path):
            return str(item)
        return asdict(item)

    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=custom, allow_nan=False)


def _value(record, key, default=None):
    return record.get(key, default) if isinstance(record, dict) else getattr(record, key, default)


def snapshot(frame, *, coins=True, experience=True, ingots=True):
    """读取现有画面，不操作模拟器。无可靠读数时使用空值。"""
    if frame is None:
        return Snapshot()
    if isinstance(frame, Snapshot):
        return frame
    if isinstance(frame, dict) or not hasattr(frame, "shape"):
        xp = _value(frame, "experience")
        if isinstance(xp, dict):
            xp = ExperienceRead(
                _integer(xp.get("level")), xp.get("edge"),
                bool(xp.get("gain_flash")), bool(xp.get("saturated")), _integer(xp.get("observed_gain")),
            )
        return Snapshot(_integer(_value(frame, "coins")), xp, _integer(_value(frame, "ingots")))
    from farm_orchard_shop import read_ingots
    from farm_yield_meter import read_experience, read_tuntian_coins

    def read(reader, enabled):
        if not enabled:
            return None
        try:
            return reader(frame)
        except (cv2.error, IndexError, OSError, RuntimeError, TypeError, ValueError):
            # 单项识别失败不影响操作和其它已有读数。
            return None

    return Snapshot(read(read_tuntian_coins, coins), read(read_experience, experience), read(read_ingots, ingots))


def _cached_snapshot(session, frame):
    if frame is None or not hasattr(frame, "shape") or frame.flags.writeable:
        return snapshot(frame)
    cached = getattr(session, "_telemetry_snapshots", ())
    for source, measurement in cached:
        if source is frame:
            return measurement
    measurement = snapshot(frame)
    session._telemetry_snapshots = ((frame, measurement), *cached[:2])
    return measurement


def sample_action(session, before, after):
    """同一批次的统计和日记可复用同一次HUD识别。"""
    return _cached_snapshot(session, before), _cached_snapshot(session, after)


def checkpoint(session, before=None):
    if before is not None:
        seed_frame, stamp = getattr(session, "_seed_telemetry_scope", (None, None))
        if before is seed_frame:
            return stamp
    return getattr(session, "_telemetry_interference", (0, None))[0]


def mark_interference(session, reason):
    session._telemetry_interference = (checkpoint(session) + 1, reason)
    action = getattr(session, "current_plot_operation", None)
    if action is not None and reason in ("farm_reward", "book_notice", "book_question", "wheat_slow_event", "level_up"):
        action.popup_interruption = reason


def _difference(before, after):
    left, right = _integer(before), _integer(after)
    return right - left if left is not None and right is not None else None


def _wallet_status(before, after, *, reason, confidence):
    old, new = before.experience, after.experience
    old_level, new_level = _value(old, "level"), _value(new, "level")
    if reason:
        return str(reason)
    if old_level is not None and new_level is not None and old_level != new_level:
        return "level_transition"
    if _value(old, "gain_flash", False) or _value(new, "gain_flash", False):
        return "reward_animation"
    if confidence not in ("verified", "receipt", "confirmed"):
        return "unresolved"
    return "clean"


def _experience_pixels(before, after):
    first, last = before.experience, after.experience
    if (first is None or last is None or first.level is None or first.level != last.level
            or first.gain_flash or last.gain_flash or first.saturated or last.saturated
            or first.edge is None or last.edge is None):
        return None
    return round(last.edge - first.edge, 3)


def _timestamp(value):
    if value is None:
        value = datetime.now(_GAME_TIME)
    elif isinstance(value, (float, int)):
        value = datetime.fromtimestamp(value, _GAME_TIME)
    elif isinstance(value, str):
        value = datetime.fromisoformat(value)
    if value.tzinfo is None:
        value = value.replace(tzinfo=_GAME_TIME)
    value = value.astimezone(_GAME_TIME)
    return value.isoformat(timespec="milliseconds"), value.date().isoformat()


def _build_event(session, action, *, item=None, quantity=None, land_type=None, before=None, after=None,
                 stock_before=None, stock_after=None, xp=None, extra=None, confidence=None, evidence=None,
                 dedup_key=None, since=None, reason=None, unit=None, occurred_at=None, source=None):
    first, last = sample_action(session, before, after)
    live_time = occurred_at is None
    occurred_at, local_day = _timestamp(occurred_at)
    quantity = _integer(quantity)
    confidence = confidence or ("verified" if quantity is not None and quantity > 0 else "pending")
    if since is not None and checkpoint(session) != since:
        reason = "interference"
        evidence = {"details": evidence, "interference": getattr(session, "_telemetry_interference")[1]}
    if item == "mixed":
        reason = "mixed_items"
    status = _wallet_status(first, last, reason=reason, confidence=confidence)
    safe = status == "clean"
    coin_delta = _difference(first.coins, last.coins)
    ingots_delta = _difference(first.ingots, last.ingots)
    if safe and coin_delta is not None:
        if action in ("harvest", "orchard_harvest", "sale") and coin_delta < 0:
            status, safe = "unexpected_wallet_decrease", False
        elif action in ("sow", "orchard_sow") and coin_delta > 0:
            status, safe = "unexpected_wallet_increase", False
    product = _CROPS.get(item, item)

    def item_stock(value):
        return _integer(value.get(product, value.get(item))) if isinstance(value, dict) else _integer(value)

    stock_first, stock_last = item_stock(stock_before), item_stock(stock_after)
    if not hasattr(session, "_telemetry_session_id"):
        session._telemetry_session_id = uuid4().hex
    start = getattr(session, "telemetry_started", None)
    elapsed = round(max(0.0, monotonic() - start), 3) if isinstance(start, (float, int)) and live_time else None
    return {
        "event_key": str(dedup_key or uuid4().hex), "account": str(getattr(session, "telemetry_account", "local")),
        "source": str(source or getattr(session, "telemetry_source", "live")),
        "occurred_at": occurred_at, "local_day": local_day,
        "session_id": session._telemetry_session_id, "active_elapsed_s": elapsed,
        "action": action, "item": product,
        "land_type": land_type, "quantity": quantity,
        "unit": unit or ("plots" if land_type in _SCOPED_LAND and action in ("sow", "harvest", "orchard_harvest", "orchard_sow") else "items"),
        "stock_before": stock_first, "stock_after": stock_last, "stock_delta": _difference(stock_first, stock_last),
        "stock_before_json": _encode(stock_before) if isinstance(stock_before, dict) else None,
        "stock_after_json": _encode(stock_after) if isinstance(stock_after, dict) else None,
        "coin_before": first.coins, "coin_after": last.coins,
        "coin_hud_delta": coin_delta, "coin_delta": coin_delta if safe else None,
        # xp 是可读数字或已交付任务的明确奖励，经验条位置始终另存。
        "xp_delta": _integer(xp), "xp_pixels": _experience_pixels(first, last) if safe else None,
        "xp_hud_gain_before": _integer(_value(first.experience, "observed_gain")),
        "xp_hud_gain_after": _integer(_value(last.experience, "observed_gain")),
        "level_before": _value(first.experience, "level"), "level_after": _value(last.experience, "level"),
        "ingots_before": first.ingots, "ingots_after": last.ingots,
        "ingots_hud_delta": ingots_delta, "ingots_delta": ingots_delta if safe else None,
        "attribution": status, "confidence": confidence, "evidence_json": _encode(evidence), "extra_json": _encode(extra),
    }


class Telemetry:
    def __init__(self, database=None):
        self.database = Path(database) if database is not None else default_database()
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connection()) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(_SCHEMA)
            connection.execute("BEGIN IMMEDIATE")
            fields = {row["name"] for row in connection.execute("PRAGMA table_info(events)")}
            for name, sql_type in (("session_id", "TEXT"), ("active_elapsed_s", "REAL"),
                                   ("xp_hud_gain_before", "INTEGER"), ("xp_hud_gain_after", "INTEGER")):
                if name not in fields:
                    connection.execute(f"ALTER TABLE events ADD COLUMN {name} {sql_type}")
            connection.commit()

    def _connection(self):
        connection = sqlite3.connect(self.database, timeout=2)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def record(self, event):
        with closing(self._connection()) as connection, connection:
            written = connection.execute(_INSERT_EVENT, event)
            return written.lastrowid if written.rowcount else None

    def board(self, session, task, *, phase, before=None, after=None, prior=None, evidence=None):
        stage = {"refresh": "refreshed", "deliver": "delivered", "observe": "observed"}.get(phase, phase)
        if stage not in ("observed", "refreshed", "delivered", "refresh_pending", "valuation"):
            raise ValueError(f"Unknown board phase {phase!r}")
        source = str(getattr(session, "telemetry_source", "live"))
        account = str(getattr(session, "telemetry_account", "local"))
        stamp, _ = _timestamp(None)
        group = _task_row(task)
        if group is None:
            return None
        before_sample, after_sample = sample_action(session, before, after) if stage == "delivered" else (None, None)
        with closing(self._connection()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            if stage == "observed":
                return _store_task(connection, group, account, source, stamp, evidence)
            if stage == "valuation":
                task_id = _store_task(connection, group, account, source, stamp, None)
                if task_id is not None:
                    connection.execute(
                        "INSERT INTO board_transitions (task_id,phase,occurred_at,details_json) VALUES (?,?,?,?) "
                        "ON CONFLICT(task_id,phase) DO UPDATE SET occurred_at=excluded.occurred_at,"
                        "details_json=excluded.details_json", (task_id, stage, stamp, _encode(evidence)))
                return task_id
            row = _current_task(connection, account, source, group["slot"])
            if row is None:
                old = connection.execute(
                    "SELECT * FROM board_tasks WHERE account=? AND source=? AND slot=? ORDER BY id DESC LIMIT 1",
                    (account, source, group["slot"]),
                ).fetchone()
                if old is not None and old["closed_by"] == stage and not _task_conflicts(old, group):
                    return old["id"]
            task_id = _store_task(connection, group, account, source, stamp, evidence)
            if task_id is None:
                return None
            if stage != "refresh_pending":
                connection.execute(
                    "UPDATE board_tasks SET closed_at=?, closed_by=?, last_seen=? WHERE id=?",
                    (stamp, stage, stamp, task_id),
                )
            next_id = None
            replacement = _task_row(prior) if prior is not None else None
            if replacement is not None and stage != "refresh_pending":
                next_id = _store_task(connection, replacement, account, source, stamp, "transition")
            transition = connection.execute(
                "INSERT OR IGNORE INTO board_transitions (task_id,phase,occurred_at,next_task_id,details_json) "
                "VALUES (?,?,?,?,?)", (task_id, stage, stamp, next_id, _encode(evidence)),
            )
            if stage == "delivered" and transition.rowcount:
                required = {row["name"]: row["required"] for row in group["materials"]
                            if row["name"] is not None and row["required"] is not None}
                held = {row["name"]: row["held"] for row in group["materials"]
                        if row["name"] is not None and row["held"] is not None}
                after_stock = {row["name"]: row["held"] for row in (replacement or {}).get("materials", ())
                               if row["name"] in required and row["held"] is not None}
                actual_coin = _difference(before_sample.coins, after_sample.coins)
                reason = (None if actual_coin is not None and actual_coin == group["coins"]
                          else "unverified_wallet_receipt")
                event = _build_event(
                    session, "bulletin_deliver", item=group["role"], quantity=1, unit="orders",
                    before=before_sample, after=after_sample, stock_before=held or None,
                    stock_after=after_stock or None, xp=group["xp"],
                    confidence="receipt", evidence=evidence, dedup_key=f"board-delivery-{task_id}",
                    extra={"task_id": task_id, "kind": group["kind"], "materials": required,
                           "quoted_coins": group["coins"], "bonus": group["bonus"]},
                    occurred_at=stamp, source=source, reason=reason,
                )
                connection.execute(_INSERT_EVENT, event)
            return task_id


def _task_row(task):
    slot = _integer(_value(task, "slot"))
    kind = _value(task, "kind")
    if slot is None or not 0 <= slot < 10 or kind not in _KNOWN_TASKS:
        return None
    materials = [{
        "name": _value(entry, "name"), "required": _integer(_value(entry, "required")),
        "held": _integer(_value(entry, "held")), "sufficient": _value(entry, "sufficient"),
    } for entry in _value(task, "requirements", ()) or ()]
    return {
        "slot": slot, "kind": kind, "state": _value(task, "state"),
        "role": _value(task, "title"), "materials": materials,
        "coins": _integer(_value(task, "coins")), "xp": _integer(_value(task, "experience")),
        "bonus": _value(task, "bonus"),
    }


def _task_conflicts(existing, current):
    if existing["kind"] != current["kind"]:
        return True
    fields = ("role", "coins", "xp", "bonus")
    old = (existing["role"], existing["reward_coin"], existing["reward_xp"],
           json.loads(existing["reward_extra_json"]) if existing["reward_extra_json"] else None)
    if any(current[key] is not None and value is not None and value != current[key] for key, value in zip(fields, old)):
        return True
    before = json.loads(existing["materials_json"] or "[]")
    after = current["materials"]
    return bool(before and after and (len(before) != len(after) or any(
        left[key] is not None and right[key] is not None and left[key] != right[key]
        for left, right in zip(before, after) for key in ("name", "required")
    )))


def _current_task(connection, account, source, slot):
    return connection.execute(
        "SELECT * FROM board_tasks WHERE account=? AND source=? AND slot=? AND closed_at IS NULL",
        (account, source, slot),
    ).fetchone()


def _store_task(connection, task, account, source, stamp, evidence):
    existing = _current_task(connection, account, source, task["slot"])
    if existing is not None and _task_conflicts(existing, task):
        if not task["materials"] and task["state"] != "waiting":
            return None
        connection.execute("UPDATE board_tasks SET closed_at=?,closed_by='changed' WHERE id=?",
                           (stamp, existing["id"]))
        existing = None
    if task["state"] == "waiting" and not task["materials"]:
        return existing["id"] if existing is not None else None
    material = task["materials"]
    if existing is not None:
        old = json.loads(existing["materials_json"] or "[]")
        if old and material and len(old) == len(material):
            material = [{key: right.get(key) if right.get(key) is not None else val
                         for key, val in left.items()} for left, right in zip(old, material)]
        connection.execute(
            "UPDATE board_tasks SET last_seen=?,state=?,role=COALESCE(?,role),"
            "materials_json=COALESCE(?,materials_json),reward_coin=COALESCE(?,reward_coin),"
            "reward_xp=COALESCE(?,reward_xp),reward_extra_json=COALESCE(?,reward_extra_json),"
            "provenance_json=COALESCE(?,provenance_json) WHERE id=?",
            (stamp, task["state"], task["role"], _encode(material or None), task["coins"],
             task["xp"], _encode(task["bonus"]), _encode(evidence), existing["id"]),
        )
        return existing["id"]
    if not material:
        return None
    return connection.execute(
        "INSERT INTO board_tasks (account,source,slot,kind,role,materials_json,reward_coin,reward_xp,"
        "reward_extra_json,first_seen,last_seen,state,provenance_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (account, source, task["slot"], task["kind"], task["role"], _encode(material), task["coins"],
         task["xp"], _encode(task["bonus"]), stamp, stamp, task["state"], _encode(evidence)),
    ).lastrowid


@lru_cache(maxsize=4)
def _ledger(database):
    return Telemetry(database)


def _for_session(session):
    if getattr(session, "telemetry_enabled", True) is False:
        return None
    override = getattr(session, "telemetry", None)
    if override is not None:
        return override
    return _ledger(default_database().resolve())


def _report_error(session, error):
    if not getattr(session, "_telemetry_error_reported", False):
        session._telemetry_error_reported = True
        logger = getattr(session, "log", None)
        if callable(logger):
            logger(f"经营记录暂未写入，保留当前游戏进度。{error}")


def record_action(session, action, **details):
    """记录一次已发生或待复核的动作。失败的数据库写入不重放游戏操作。"""
    try:
        journal = _for_session(session)
        if journal is None:
            return None
        event = _build_event(session, action, **details)
        session.last_telemetry_event = event
        row = journal.record(event)
        if getattr(session, "world_ledger", None) is not None and action in ("sow", "harvest", "orchard_sow", "orchard_harvest"):
            from farm_capacity import observe_field_state

            observe_field_state(session, details.get("after"))
        return row
    except (OSError, sqlite3.Error, TypeError, ValueError) as error:
        _report_error(session, error)
        return None


def observe_board(session, task, *, phase="observed", before=None, after=None, prior=None, evidence=None):
    try:
        journal = _for_session(session)
        return journal.board(session, task, phase=phase, before=before, after=after, prior=prior,
                             evidence=evidence) if journal else None
    except (OSError, sqlite3.Error, TypeError, ValueError) as error:
        _report_error(session, error)
        return None


def _csv(target, connection, sql, values=()):
    rows = connection.execute(sql, values)
    with target.open("w", encoding="utf-8-sig", newline="") as stream:
        output = csv.writer(stream)
        output.writerow([column[0] for column in rows.description])
        output.writerows(rows)


def export_csv(directory, database=None):
    """导出原始事件、逐日汇总、收割累计观测及去重后的布告频率。"""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    journal = Telemetry(database) if database is not None else _ledger(default_database().resolve())
    with closing(journal._connection()) as connection:
        connection.execute("BEGIN")
        queries = {
            "经营事件.csv": "SELECT * FROM events ORDER BY occurred_at,id",
            "每日收益汇总.csv": """
                SELECT account,local_day,action,item,land_type,COUNT(*) AS events,
                    SUM(quantity) AS quantity, SUM(coin_delta) AS coin_observed,
                    COUNT(coin_delta) AS coin_samples, SUM(xp_delta) AS xp_observed,
                    COUNT(xp_delta) AS xp_samples, SUM(ingots_delta) AS ingots_observed,
                    COUNT(ingots_delta) AS ingot_samples
                FROM events WHERE source IN ('live','live_diagnostic')
                GROUP BY account,local_day,action,item,land_type ORDER BY local_day,action,item""",
            "累计收割与收益观测.csv": """
                SELECT id,account,local_day,occurred_at,item,land_type,quantity,
                    SUM(quantity) OVER by_day AS cumulative_confirmed_plots,
                    ROUND((julianday(occurred_at) - julianday(FIRST_VALUE(occurred_at) OVER by_day))*1440,3)
                        AS minutes_since_first_observation,
                    session_id, active_elapsed_s, coin_delta, xp_delta,xp_pixels,xp_hud_gain_before,xp_hud_gain_after,
                    level_before,level_after,attribution,
                    ROUND(1.0*coin_delta/NULLIF(quantity,0),4) AS coin_per_confirmed_plot,
                    ROUND(1.0*xp_delta/NULLIF(quantity,0),4) AS xp_per_confirmed_plot
                FROM events WHERE action='harvest' AND unit='plots' AND item IS NOT NULL AND item<>'mixed'
                    AND quantity>0 AND source IN ('live','live_diagnostic')
                WINDOW by_day AS (PARTITION BY account,local_day,item,land_type ORDER BY occurred_at,id)
                ORDER BY occurred_at,id""",
            "布告任务.csv": "SELECT * FROM board_tasks ORDER BY first_seen,id",
            "布告变更.csv": "SELECT * FROM board_transitions ORDER BY occurred_at,id",
            "布告刷新次数与冷却.csv": """
                SELECT b.source,b.account,b.slot+1 AS slot,t.occurred_at,
                    COUNT(*) OVER (PARTITION BY b.source,b.account,substr(t.occurred_at,1,10)
                                   ORDER BY t.occurred_at,t.id) AS refresh_count_day,
                    json_extract(t.details_json,'$.cooldown_seconds') AS cooldown_seconds,
                    json_extract(t.details_json,'$.replacement_kind') AS replacement_kind,
                    json_extract(t.details_json,'$.same_ingot_balance') AS stable_ingot_balance
                FROM board_transitions t JOIN board_tasks b ON b.id=t.task_id
                WHERE t.phase='refreshed' ORDER BY t.occurred_at,t.id""",
            "布告出现频率.csv": """
                SELECT account,substr(first_seen,1,10) AS observed_day,kind,role,COUNT(*) AS appearances,
                    SUM(CASE WHEN closed_by='delivered' THEN 1 ELSE 0 END) AS delivered,
                    SUM(CASE WHEN closed_by='refreshed' THEN 1 ELSE 0 END) AS refreshed
                FROM board_tasks WHERE source IN ('live','live_diagnostic')
                GROUP BY account,observed_day,kind,role ORDER BY observed_day,kind,role""",
        }
        for filename, statement in queries.items():
            _csv(folder / filename, connection, statement)
    from farm_yield_chart import export_yield_chart

    export_yield_chart(folder / "累计收割与收益观测.csv", folder / "收益曲线.html")
    return folder



def backup_database(target, database=None):
    """从包含WAL的活动账本复制一致快照，供本地包复核。"""
    output = Path(target)
    journal = Telemetry(database) if database is not None else _ledger(default_database().resolve())
    if output.resolve() == journal.database.resolve():
        raise ValueError("备份位置不能指向正在使用的账本。")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(f".{output.name}.{uuid4().hex}.tmp")
    try:
        with closing(journal._connection()) as connection, closing(sqlite3.connect(temp)) as copy:
            connection.backup(copy)
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    return output
