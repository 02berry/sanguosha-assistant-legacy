"""采集同一账号的当前产能，保留原图哈希和独立的历史观察。"""
from __future__ import annotations

from contextlib import closing
from datetime import datetime
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
from time import monotonic

import cv2
import numpy as np


_SCHEMA = """
CREATE TABLE IF NOT EXISTS capacity_observations (
    id INTEGER PRIMARY KEY,
    account TEXT NOT NULL,
    section TEXT NOT NULL,
    entity TEXT NOT NULL,
    observed_at TEXT NOT NULL,
    source TEXT NOT NULL,
    confidence TEXT NOT NULL,
    values_json TEXT NOT NULL,
    evidence TEXT,
    evidence_sha256 TEXT
);
CREATE INDEX IF NOT EXISTS capacity_entity ON capacity_observations(account, section, entity, observed_at);
"""


def default_database():
    """与经营账本并列，诊断可注入单独的文件。"""
    if override := os.environ.get("FARM_CAPACITY_DB"):
        from farm_target_profile import scoped_path
        return scoped_path(override)
    from farm_telemetry import default_database as economy_database

    return economy_database().with_name("account_capacity_v22.sqlite3")


def _encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


@lru_cache(maxsize=8)
def _initialize(database):
    database.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database, timeout=2)) as connection:
        connection.executescript(_SCHEMA)


def write_observation(database, account, section, key, values, *, source, confidence,
                      observed_at=None, evidence=None, evidence_sha256=None):
    """观察时刻使用 ISO 8601，原先未知的字段允许以后补读。"""
    database = Path(database)
    _initialize(database)
    observed_at = observed_at or datetime.now().astimezone().isoformat(timespec="milliseconds")
    with closing(sqlite3.connect(database, timeout=2)) as connection, connection:
        connection.execute(
            "INSERT INTO capacity_observations(account, section, entity, observed_at, source, confidence, "
            "values_json, evidence, evidence_sha256) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (account, section, key, observed_at, source, confidence, _encoded(values), evidence, evidence_sha256),
        )


def read_capacity(database=None, account="local"):
    """返回供经营计划使用的各设施最新观察，保留报告中的证据链。"""
    database = Path(database) if database is not None else default_database()
    snapshot = {"schema_version": 1, "account": account, "sections": {}}
    if not database.is_file():
        return snapshot
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro" if database.is_absolute()
                                 else database.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)) as connection:
        connection.row_factory = sqlite3.Row
        if not connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='capacity_observations'").fetchone():
            return snapshot
        rows = connection.execute("""
            SELECT * FROM (
                SELECT *, ROW_NUMBER() OVER (
                    PARTITION BY section, entity ORDER BY observed_at DESC, id DESC
                ) AS priority
                FROM capacity_observations WHERE account=?
            ) WHERE priority=1 ORDER BY section, entity
        """, (account,))
        for row in rows:
            entity = json.loads(row["values_json"])
            for key in ("observed_at", "source", "confidence", "evidence", "evidence_sha256"):
                entity[key] = row[key]
            snapshot["sections"].setdefault(row["section"], {})[row["entity"]] = entity
    for section, prefix in (("workshop", "workshop"), ("livestock", "pen")):
        groups = snapshot["sections"]
        scan = groups.get("scans", {}).get(section, {})
        refs = groups.get(section, {})
        if scan.get("cycle_closed") and scan.get("panels") and all(
            scan["observed_at"] >= old["observed_at"] for old in refs.values()
        ):
            meta = {key: scan[key] for key in ("observed_at", "source", "confidence", "evidence", "evidence_sha256")}
            groups[section] = {f"{prefix}:{index:02}": {**meta, **panel}
                               for index, panel in enumerate(scan["panels"], 1)}
    return snapshot


def observe_section(session, section, key, values, frame=None, *, source=None, confidence="verified",
                    min_interval=300):
    """复用已经捕获的面板。每个设施限频，不额外截图或发送输入。"""
    database = Path(getattr(session, "capacity_database", None) or default_database())
    # 综合经营在创建会话后绑定 telemetry_account，盘点时则显式指定。
    account = str(getattr(session, "telemetry_account", "local"))
    stamp = monotonic()
    seen = getattr(session, "_capacity_observed", {})
    session._capacity_observed = seen
    identity = (section, key)
    if stamp - seen.get(identity, float("-inf")) < min_interval:
        return False
    try:
        name = None
        fingerprint = None
        if frame is not None:
            # 原图在本轮取证目录保留。正常经营只留高优先级盘点的整图，防止长期占用磁盘。
            fingerprint = sha256(frame.tobytes()).hexdigest()
            if root := getattr(session, "capacity_evidence_dir", None):
                root = Path(root)
                root.mkdir(parents=True, exist_ok=True)
                slug = re.sub(r"[^\w.-]", "_", f"{section}_{key}")
                path = root / f"{slug}_{fingerprint[:12]}.png"
                if not path.exists():
                    ok, data = cv2.imencode(".png", frame)
                    if ok:
                        data.tofile(path)
                name = path.name if path.exists() else None
        write_observation(database, account, section, key, values, source=source or "live_passive",
                          confidence=confidence, evidence=name, evidence_sha256=fingerprint)
    except (OSError, ValueError, sqlite3.Error, cv2.error) as error:
        if stamp - seen.get(("error", ""), float("-inf")) >= 60:
            session.log(f"产能盘点未写入：{error}")
            seen[("error", "")] = stamp
        return False
    seen[identity] = stamp
    return True


def land_capacity():
    from farm_field_layout import regions
    from farm_orchard_grid import plots

    values = {}
    for region in regions():
        key = "left" if region.key == "main" else "right"
        values[key] = {"total": len(region.plots), "normal": len(region.plots) - len(region.large_plots),
                       "golden": len(region.large_plots), "fruit": 0, "world_key": region.key}
    # 果园地块是5×5固定棋盘，不能用当时可见的宝盒数量代替。
    values["orchard"] = {"total": 25, "normal": 0, "golden": 0, "fruit": 25}
    if len(plots((0, 0, 1))) != 25:
        raise ValueError("果园登记与产能基准不一致。")
    return values


def warehouse_values(frame):
    from farm_crop_sale import capacity_numbers, stocks

    names = {"wheat": "小麦", "rice": "水稻", "soy": "大豆", "cane": "甘蔗", "corn": "玉米", "pumpkin": "南瓜"}
    current = {names[key]: row.count for key, row in stocks(frame).items() if row.count is not None}
    numbers = capacity_numbers(frame)
    if numbers is None and not current:
        return None
    return {"used": numbers[0] if numbers else None, "capacity": numbers[1] if numbers else None,
            "stock": current, "stock_complete": False}


def observe_warehouse(session, frame, view=None):
    previous = getattr(session, "_capacity_observed", {}).get(("warehouse", "main"), float("-inf"))
    if monotonic() - previous < 300:
        return
    if values := warehouse_values(frame):
        # 被动读取只有第一排作物，保留完整人工盘点以回溯，但模型仅使用最新现场库存。
        observe_section(session, "warehouse", "main", values, frame,
                        confidence="verified_partial", min_interval=300)


def station_countdown(frame, offset):
    """只采信两次原生 OCR 一致的行程剩余时间和地点。"""
    from farm_bulletin import _ocr

    text = _ocr(frame[121 + offset:158 + offset, 254:563])
    reading = re.fullmatch(r"([\u4e00-\u9fff]{1,6}?)(?:(\d{1,2})时)?(?:(\d{1,2})分)?(?:(\d{1,2})秒)?后返回", text)
    if not reading or not any(reading.groups()[1:]):
        return None
    destination = reading[1]
    hours, minutes, seconds = (int(value or 0) for value in reading.groups()[1:])
    if hours > 24 or minutes >= 60 or seconds >= 60:
        return None
    return destination, hours * 3600 + minutes * 60 + seconds


def observe_station(session, frame, status, demand=None):
    from farm_station import _matches, _ROWS, _return_rows

    cargo = {row.row_offset: row for row in demand.vehicles} if demand else {}
    arrived = set(_return_rows(frame))
    for offset in _ROWS:
        key = f"row:{1 + offset // 150}"
        last = getattr(session, "_capacity_observed", {}).get(("station", key), float("-inf"))
        row = cargo.get(offset)
        state = "arrived" if offset in arrived else "loading" if row else None
        destination = remaining = None
        # 已经出发和立即到站由不同状态写入，即使同一车在同一秒内接连状态变化。
        previous = getattr(session, "_capacity_station_states", {})
        session._capacity_station_states = previous
        if state is None and (monotonic() - last >= 20 or previous.get(key) != "travelling"):
            if countdown := station_countdown(frame, offset):
                destination, remaining = countdown
                state = "travelling"
            elif _matches(frame, "clock", offset=offset):
                state = "travelling"
        if state:
            changed = previous.get(key) != state
            values = {"state": state, "remaining_seconds": remaining, "transport_seconds": None,
                      "destination": destination, "items": row.requested if row else None,
                      "recognized_slots": row.recognized_slots if row else None,
                      "total_slots": row.total_slots if row else None, "panel_status": status}
            if observe_section(session, "station", key, values, frame,
                               confidence="verified_partial", min_interval=0 if changed else 20):
                previous[key] = state


def observe_bulletin(session, frame, board):
    if monotonic() - getattr(session, "_capacity_observed", {}).get(("bulletin", "main"), float("-inf")) < 300:
        return
    values = {"total": len(board.tasks), "refresh_seconds": {
        str(task.slot + 1): task.refresh_seconds for task in board.tasks if task.refresh_seconds is not None}}
    observe_section(session, "bulletin", "main", values, frame,
                    confidence="verified", min_interval=300)

@lru_cache(maxsize=2)
def _capacity_template(name):
    path = Path(__file__).with_name("assets") / "vision" / f"{name}.png"
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def _panel_due(session, group):
    last = getattr(session, "_capacity_observed", {}).get(("scans", group), float("-inf"))
    return monotonic() - last >= 300


def workshop_values(frame, panel):
    """排队盒底轮廓比分辨小配方图更稳定，运行栏单独核实。"""
    from collections import Counter
    from farm_recipe_catalog import load_catalog
    from farm_workshop import _matches
    from farm_workshop_supply import _icon, _recipe_name

    occupied = _matches(frame, "occupied_box", (282, 303, 840, 324), .95, multiple=True)
    running = bool(_matches(frame, "running_capacity", (126, 202, 346, 251), .94))
    wait_x = sorted([point[0] for point in panel.boxes] + [point[0] for _, point in occupied])
    if not wait_x and not running or len(wait_x) + running > 6:
        return None
    if any(not 91 <= right-left <= 97 for left, right in zip(wait_x, wait_x[1:])):
        return None
    catalog = load_catalog()
    names = [name for point in panel.recipes if (name := _recipe_name(_icon(frame, point))) in catalog]
    facilities = Counter(catalog[name].station for name in names)
    if not facilities or len(facilities) > 1:
        return None
    return {"facility": next(iter(facilities)), "unlocked_total_slots": len(wait_x) + int(running),
            "queue_slots": max(0, len(wait_x) + int(running) - 1), "visible_queue_slots": len(wait_x),
            "occupied_queue_slots": len(occupied), "parallel_slots": 1,
            "parallel_lower_bound": 1 if running else None, "running": running, "collect_slots": 6,
            "parallel_model_basis": "单一生产栏及倒计时，后续格为排队"}


def livestock_values(frame, pen):
    from farm_livestock import _BARN_NAMES, _FEEDS, _PRODUCTS
    from farm_recipe_catalog import load_catalog

    kind = pen.key[0]
    model = _capacity_template("capacity_pen_plus")
    _, score, _, (left, _) = cv2.minMaxLoc(cv2.matchTemplate(frame[207:322, 490:813], model,
                                                         cv2.TM_CCOEFF_NORMED))
    x = int(left) + 490 + model.shape[1] // 2
    count = round((x - 480) / 54)
    if score < .93 or not 1 <= count <= 5 or abs((x - 480) - count * 54) > 9:
        # 满栏没有扩位加号；鸡冠固定色与间距可以单独验证满栏。
        count = None
        if kind == "chicken":
            b, g, r = np.moveaxis(frame[215:254].astype(np.int16), 2, 0)
            crest = (r > 175) & (r-g > 85) & (g-b > 28)
            if all(np.count_nonzero(crest[:, center-14:center+15]) >= 72
                   for center in (210, 318, 426, 534, 642, 750)):
                count = 6
    positions = sorted(point[0] for point in (*pen.ready, *pen.bowls))
    lower_bound = len([x for i, x in enumerate(positions) if i == 0 or x - positions[i-1] > 34])
    product, feed = _PRODUCTS[kind], _FEEDS[kind]
    spec = load_catalog()[product]
    if count is not None and count < lower_bound:
        count = None
    return {"facility": _BARN_NAMES[kind], "animals": count,
            "animals_lower_bound": count if count is not None else lower_bound,
            "product": product, "feed_item": feed, "period_seconds": spec.seconds,
            "period_source": "previous_live_and_local_config", "yield_per_animal": spec.output,
            "feed_per_animal": (spec.inputs or {}).get(feed), "ready_detected": len(pen.ready),
            "hungry_detected": len(pen.bowls), "feed_stock": pen.stock}


def capture_panel(session, group, panel, capture):
    """探测正在巡回的一个面板，只在完整回到原面板时更新正式产能。"""
    if not _panel_due(session, group):
        return
    frame = session.last_frame
    try:
        values = capture(frame, panel)
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        session.log(f"{group}产能识别待复核：{error}")
        values = None
    entries = getattr(session, f"_capacity_{group}_cycle", None)
    if entries is None:
        entries = []
        setattr(session, f"_capacity_{group}_cycle", entries)
    entries.append((values, frame))


def finish_cycle(session, group):
    entries = getattr(session, f"_capacity_{group}_cycle", None)
    if entries is None:
        return
    setattr(session, f"_capacity_{group}_cycle", None)
    if not entries or any(row is None for row, _ in entries):
        return
    if group == "livestock" and any(row["animals"] is None for row, _ in entries):
        # 不用一个未读出的满栏覆盖已有明确的盘点记录。
        return
    values = {"total": len(entries), "cycle_closed": True, "panels": []}
    for row, photo in entries:
        values["panels"].append({**row, "frame_sha256": sha256(photo.tobytes()).hexdigest()})
    # 一条事务替换整个巡回。运行中入口变更不会重复计入工坊或圈栏。
    observe_section(session, "scans", group, values, session.last_frame, min_interval=300)


def clear_cycle(session, group):
    setattr(session, f"_capacity_{group}_cycle", None)


def field_state_values(ledger, *, now=None):
    """按地逐项记录已见田、未定田和已有成熟估时。"""
    from collections import Counter
    from time import time

    now = time() if now is None else now
    result = {}
    for field, base in land_capacity().items():
        entries = [(key, ledger.history[key]) for key, value in ledger.geometry.items() if value.field == field]
        state = Counter(row.state for _, row in entries)
        planted = {}
        for key, row in entries:
            if row.state in ("growing", "ripe"):
                planted[key] = {"crop": row.crop, "state": row.state, "observed_timestamp": row.read_at,
                                "remaining_seconds_estimate": max(0, round(row.ready_at - now))
                                if row.ready_at is not None else None}
        result[field] = {**base, "state_counts": dict(state), "known_planted": planted,
                         "ready_at_basis": "field_ledger; timing estimates are not harvested receipts"}
    return result


def observe_field_state(session, frame=None):
    ledger = getattr(session, "world_ledger", None)
    if ledger is None or not _panel_due(session, "land"):
        return
    # 固定田格即使离屏也在盘点中保留，未识别状态不当空地。
    observe_section(session, "scans", "land", {"fields": field_state_values(ledger)}, frame,
                    confidence="ledger_mixed", min_interval=300)
