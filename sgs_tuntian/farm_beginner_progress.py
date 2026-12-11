"""按已核实的账号记录升级与任务，提供留档配置支持的升级候选。"""
from __future__ import annotations

from contextlib import closing, contextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from hashlib import sha256
import asyncio
import json
import os
from pathlib import Path
import re
import sqlite3

import cv2
import numpy as np


_ASSETS = Path(__file__).with_name("assets")
_CATALOG_SOURCE = "archived_client_candidate"
_GAME_SIZE = (540, 960, 3)
_SITE_FIELDS = {"building": "buildings", "map_expansion": "map_expansions", "orchard_plot": "orchard_plots"}
_ACTIONS = {1: "inspect_build", 2: "inspect_place_field", 4: "inspect_build", 5: "sow",
            7: "harvest", 8: "produce", 11: "bulletin", 12: "station", 15: "inspect_map_expansion",
            16: "inspect_edit", 20: "gain_experience", 21: "inspect_acceleration", 23: "inspect_warehouse",
            25: "inspect_build_upgrade", 27: "inspect_visit", 31: "inspect_shop_refresh", 32: "inspect_shop_buy",
            35: "inspect_shop_capacity", 37: "inspect_animal_capacity", 40: "inspect_orchard"}
_SCHEMA = """
CREATE TABLE IF NOT EXISTS farm_progress (
    id INTEGER PRIMARY KEY,
    account TEXT NOT NULL,
    observed_at TEXT NOT NULL,
    kind TEXT NOT NULL,
    entity TEXT NOT NULL,
    observation TEXT NOT NULL,
    source TEXT NOT NULL,
    evidence TEXT
);
CREATE INDEX IF NOT EXISTS farm_progress_entity ON farm_progress(account, kind, entity, id);
"""


@lru_cache(maxsize=1)
def _config():
    return json.loads((_ASSETS / "beginner_progress_config.json").read_text(encoding="utf-8"))


def catalog_source():
    return {**_config()["source"], "sha256": dict(_config()["source"]["sha256"])}


def _candidate(group, key):
    row = _config()[group].get(str(key))
    # 配方和规划会被并行设施读取，不让调用方改变缓存中的参数。
    return {**deepcopy(row), "source": _CATALOG_SOURCE} if row is not None else None


def level_requirement(level):
    return _candidate("levels", level)


def task_requirement(task_id):
    return _candidate("tasks", task_id)


def unlock_requirement(kind, key=None):
    """普通田、扩建地图与果园格是不同目标，报价须按画面再核对。"""
    if kind == "field_placement":
        return _candidate("buildings", 1001)
    if kind not in _SITE_FIELDS:
        raise ValueError(f"未知的解锁类型：{kind}")
    return _candidate(_SITE_FIELDS[kind], key)


def upcoming_unlocks(level):
    """列出等级升到指定值时的候选。拥有数量和可建设性由当前账号确认。"""
    return {key: tuple(int(i) for i, row in _config()[key].items() if row["min_level"] == level)
            for key in ("buildings", "crops", "recipes", "orchard_plots")}


def recipe_candidates(item_id):
    """按产物查询各配方及对应设施，等级解锁与已经拥有设施分别核对。"""
    cfg = _config()
    result = []
    for identity, row in cfg["recipes"].items():
        if row["output"][0] != item_id:
            continue
        facility = [int(build) for build, entry in cfg["facilities"].items() if int(identity) in entry["recipe_ids"]]
        result.append({**_candidate("recipes", identity), "recipe_id": int(identity), "facility_ids": facility,
                       "output_name": cfg["items"].get(str(item_id), str(item_id))})
    return tuple(result)


def chapter_tasks(chapter):
    entry = _config()["chapters"].get(str(chapter))
    return tuple(entry["tasks"]) if entry is not None else ()


def identify_task(description, *, level=None, chapter=None):
    """只从已读出的完整任务正文指认唯一任务。重复、简写和未识别正文留空。"""
    def normalized(text):
        return "".join(text.split()).replace("－", "-").replace("—", "-")

    if not isinstance(description, str) or not description.strip():
        return None
    reference = normalized(description)
    matches = [int(task) for task, row in _config()["tasks"].items()
               if normalized(row["description"]) == reference
               and (chapter is None or row["chapter"] == chapter)
               and (level is None or row["min_level"] <= level <= row["max_level"])]
    return matches[0] if len(matches) == 1 else None


@dataclass(frozen=True)
class BeginnerPlan:
    action: str
    level: int | None
    next_level_xp: int | None = None
    task_id: int | None = None
    description: str | None = None
    item_id: int | None = None
    quantity: int | None = None
    min_level: int | None = None
    source: str | None = None
    target_count: int | None = None
    condition_id: int | None = None


def beginner_plan(level, *, task_id=None, current=None, completed_task_ids=(), chapter=None, tutorial_active=False):
    """先做已核对的任务，缺任务或等级门槛时仍以增加经验为目标。"""
    xp = (level_requirement(level) or {}).get("next_level_exp")
    if level is None:
        return BeginnerPlan("inspect_level", level)
    if tutorial_active:
        return BeginnerPlan("follow_tutorial", level, xp)
    done = set(completed_task_ids)
    pending = (task_id,) if task_id is not None else chapter_tasks(chapter)
    blocked = None
    for key in pending:
        task = task_requirement(key)
        if key in done or task is None or not task["min_level"] <= level <= task["max_level"]:
            continue
        if task["previous_task"] and task["previous_task"] not in done:
            continue
        condition, *other = task["conditions_all"] or (None,)
        if condition is None or other or task["conditions_any"]:
            return BeginnerPlan("inspect_task", level, xp, key, task["description"], source=_CATALOG_SOURCE)
        kind, count, target = condition["type"], condition["count"], condition["param1"]
        item_id = int(target) if target.isascii() and target.isdecimal() else None
        action = _ACTIONS.get(kind, "inspect_task")
        prerequisites = None
        if action == "sow":
            prerequisites = (_candidate("crops", item_id) or {}).get("min_level")
        elif action == "produce":
            prerequisites = min((row["min_level"] for row in recipe_candidates(item_id)), default=None)
        elif action == "inspect_build" and kind == 1:
            prerequisites = (unlock_requirement("building", item_id) or {}).get("min_level")
        elif action == "inspect_place_field":
            prerequisites = unlock_requirement("field_placement")["min_level"]
        remaining = max(0, count - current) if key == task_id and type(current) is int and current >= 0 else None
        if remaining == 0 or kind == 20 and level >= count:
            action = "inspect_claim"
        elif prerequisites is not None and level < prerequisites:
            blocked = blocked or BeginnerPlan("gain_experience", level, xp, key, task["description"],
                                               item_id, remaining, prerequisites, _CATALOG_SOURCE,
                                               count, condition["id"])
            continue
        return BeginnerPlan(action, level, xp, key, task["description"], item_id, remaining, prerequisites,
                            _CATALOG_SOURCE, count, condition["id"])
    return blocked or BeginnerPlan("gain_experience", level, xp, source=_CATALOG_SOURCE if xp is not None else None)


def default_database():
    from farm_telemetry import default_database as economy_database

    override = os.environ.get("FARM_PROGRESS_DB")
    from farm_target_profile import scoped_path
    return scoped_path(override) if override else economy_database().with_name("account_progress.sqlite3")


class BeginnerProgress:
    """账号关联的增量记录。调用方仅提交有本次界面证据的值。"""

    def __init__(self, database, account):
        if not isinstance(account, str) or not account.strip() or account == "local":
            raise ValueError("需要已经核实的独立屯田账号标识。")
        self.database = Path(database) if database is not None else default_database()
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self.account = account
        self._level_frame = None
        self._candidate_level = self._settled_level = None
        with closing(sqlite3.connect(self.database, timeout=2)) as conn:
            conn.executescript(_SCHEMA)

    @contextmanager
    def _connection(self):
        with closing(sqlite3.connect(self.database, timeout=2)) as conn, conn:
            conn.row_factory = sqlite3.Row
            yield conn

    def _write(self, kind, entity, data, *, evidence, observed_at, source):
        payload = json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False)
        stamp = observed_at or datetime.now().astimezone().isoformat(timespec="milliseconds")
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            prior = conn.execute(
                "SELECT observation FROM farm_progress WHERE account=? AND kind=? AND entity=? ORDER BY id DESC LIMIT 1",
                (self.account, kind, entity),
            ).fetchone()
            last = json.loads(prior[0]) if prior is not None else None
            if kind == "level":
                level = data["level"]
                if last is not None and level <= last["level"]:
                    return None
                previous = last["level"] if last is not None else None
                data = {**data, "previous_level": previous, "promoted": previous is not None,
                        "new_unlock_candidates": upcoming_unlocks(level),
                        "config_next_level_xp": (level_requirement(level) or {}).get("next_level_exp")}
                payload = json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False)
            elif last == data or kind == "task" and last is not None and last["state"] == "claimed":
                return None
            conn.execute("INSERT INTO farm_progress(account, observed_at, kind, entity, observation, source, evidence) "
                         "VALUES (?, ?, ?, ?, ?, ?, ?)", (self.account, stamp, kind, entity, payload, source, evidence))
        return data

    def observe_level(self, level, *, evidence=None, observed_at=None, source="verified_hud"):
        if type(level) is not int or not 1 <= level <= 999:
            return None
        return self._write("level", "home", {"level": level}, evidence=evidence, observed_at=observed_at, source=source)

    def observe_task(self, task_id, state, *, current=None, target=None, evidence=None, observed_at=None):
        if type(task_id) is not int or task_id <= 0 or state not in ("seen", "blocked", "ready", "claimed"):
            raise ValueError("任务编号或实际状态无效。")
        if any(value is not None and (type(value) is not int or value < 0) for value in (current, target)):
            raise ValueError("任务进度无效。")
        return self._write("task", str(task_id), {"state": state, "current": current, "target": target},
                           evidence=evidence, observed_at=observed_at, source="verified_task_panel")

    def observe_unlock(self, kind, key, state, *, costs=None, evidence=None, observed_at=None):
        if state not in ("available", "locked", "submitted", "unlocked", "placed"):
            raise ValueError("解锁状态无效。")
        return self._write("unlock", f"{kind}:{key}", {"state": state, "costs": costs}, evidence=evidence,
                           observed_at=observed_at, source="verified_unlock_panel")

    def latest_unlock(self, kind, key):
        with self._connection() as conn:
            last = conn.execute("SELECT observation FROM farm_progress WHERE account=? AND kind='unlock' "
                                "AND entity=? ORDER BY id DESC LIMIT 1", (self.account, f"{kind}:{key}")).fetchone()
        return json.loads(last[0]) if last is not None else None

    def latest_level(self):
        with self._connection() as conn:
            last = conn.execute("SELECT observation FROM farm_progress WHERE account=? AND kind='level' ORDER BY id DESC LIMIT 1",
                                (self.account,)).fetchone()
        return json.loads(last[0])["level"] if last is not None else None


@lru_cache(maxsize=4)
def _level_ink(level):
    name = {1: "one", 2: "two", 3: "three", 4: "four"}[level]
    path = _ASSETS / "vision" / f"beginner_level_{name}.png"
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE) != 0 if path.is_file() else None


def _digits_after_level_prefix(mask):
    from farm_inventory import _tight

    columns = np.flatnonzero((mask > .40).any(axis=0))
    spans = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1) if len(columns) else ()
    shapes = [(span, _tight(mask[:, span[0]:span[-1]+1], .40)) for span in spans]
    candidates = []
    for index in range(2, len(shapes)-1):
        dot, point = shapes[index]
        glyphs = shapes[index+1:]
        if not (1 <= point.shape[0] <= 4 and 1 <= point.shape[1] <= 4 and 1 <= len(glyphs) <= 3):
            continue
        first, lead = shapes[0]
        middle = shapes[1:index]
        if not (8 <= lead.shape[0] <= 14 and 1 <= lead.shape[1] <= 3 and 11 <= dot[0]-first[0] <= 19
                and len(middle) <= 3 and max(glyph.shape[0] for _, glyph in middle) >= 6):
            continue
        if not (2 <= glyphs[0][0][0]-dot[-1] <= 6 and all(9 <= gl.shape[0] <= 14 and 3 <= gl.shape[1] <= 13
                                                       for _, gl in glyphs)):
            continue
        last = glyphs[-1][0][-1]
        if not 24 <= (first[0]+last)/2 <= 32 or any(
            not 2 <= right[0]-left[-1] <= 6 for (left, _), (right, _) in zip(glyphs, glyphs[1:])
        ):
            continue
        candidates.append((tuple(gl for _, gl in glyphs), int(first[0]), int(last)))
    return candidates[0] if len(candidates) == 1 else None


def _match_level_digits(shapes):
    from farm_inventory import _compare_shape, _glyphs
    from farm_yield_meter import _wallet_glyphs

    styles = (enumerate(_wallet_glyphs()), _glyphs("recipe").items(), _glyphs("ingots").items())
    templates = tuple(tuple(style) for style in styles)
    result = []
    secure = True
    for shape in shapes:
        votes = []
        strong = 0
        for bank in templates:
            scores = sorted((min(_compare_shape(shape, glyph) for glyph in models), n) for n, models in bank if models)
            margin = scores[1][0] - scores[0][0]
            if scores[0][0] <= .105 and margin >= .025:
                votes.append(scores[0][1])
                strong += scores[0][0] <= .060 and margin >= .055
        if len(votes) < 2 or len(set(votes)) != 1:
            return None
        secure &= strong >= 2
        result.append(str(votes[0]))
    return (int("".join(result)), secure) if result[0] != "0" else None


@lru_cache(maxsize=32)
def _generic_level(pixels):
    blue = np.frombuffer(pixels, np.uint8).reshape(15, 64).astype(np.float32)
    numbers, intact = set(), []
    strong = 0
    for floor in (92, 102, 112, 122, 132, 142):
        alpha = np.clip((blue-floor)/(225-floor), 0, 1)
        found = _digits_after_level_prefix(alpha)
        if found is None:
            continue
        parts, first, last = found
        reading = _match_level_digits(parts)
        if reading is not None and 1 <= reading[0] <= 100:
            numbers.add(reading[0])
            intact.append((alpha[:, first:last+1], len(parts)))
            strong += reading[1]
    if len(numbers) != 1 or len(intact) < 2:
        return None
    expected, = numbers
    if strong >= 3:
        return expected
    from farm_native_ocr import OcrEngine

    if OcrEngine is None:
        return None
    from farm_native_ocr import Language, _recognize

    async def read():
        engine = OcrEngine.try_create_from_language(Language("en-US"))
        if not engine:
            return False
        confirmed = 0
        scanner = re.compile(r"[lLItT\[]\s*[vV][.,．·，]([0-9]{1,3})")
        for alpha, count in intact[:3]:
            if count != len(str(expected)):
                continue
            ink = np.uint8(255 - 255*np.clip((alpha-.25)*2.0, 0, 1))
            ui = cv2.resize(ink, None, fx=6., fy=6., interpolation=cv2.INTER_CUBIC)
            gap = np.full((ui.shape[0], 40), 255, dtype=np.uint8)
            repeated = np.hstack((ui, gap, ui, gap, ui))
            bordered = cv2.copyMakeBorder(repeated, 17, 17, 24, 24, cv2.BORDER_CONSTANT, value=255)
            text = await _recognize(engine, bordered)
            groups = scanner.findall(text)
            if len(groups) == 3 and all(value == str(expected) for value in groups):
                confirmed += 1
            elif any(value != str(expected) for value in groups):
                return False
        return confirmed >= 2

    try:
        return expected if asyncio.run(read()) else None
    except (OSError, RuntimeError, ValueError):
        return None


def read_beginner_level(frame, vision):
    """补读已有真图的短等级。通用读取继续负责原来能核对的等级。"""
    from farm_yield_meter import _correlate, read_experience

    if frame is None or frame.shape != _GAME_SIZE or _correlate(frame, "tower", (91, 38, 124, 77)) < .85:
        return None
    general = read_experience(frame)
    if general is not None and general.level is not None:
        return general.level
    if vision._find(frame, "map_back", (883, 0, 950, 60), .88) is None:
        return None
    if value := _generic_level(np.ascontiguousarray(frame[53:68, 163:227, 0]).tobytes()):
        return value
    b, g, r = np.moveaxis(frame[53:68, 167:228], 2, 0)
    ink = (b > 175) & (g > 195) & (r > 218)
    scores = sorted((np.count_nonzero(ink ^ model), level) for level in range(1, 5)
                    if (model := _level_ink(level)) is not None)
    return scores[0][1] if len(scores) >= 2 and scores[0][0] <= 4 and scores[1][0] - scores[0][0] >= 12 else None


def observe_beginner_map(session, view, progress):
    """被动接收现有截图，两幅独立画面一致后写入和记录升级，无额外截图。"""
    if view.screen not in ("map", "unknown") or session.last_frame is progress._level_frame:
        return None
    frame = session.last_frame
    progress._level_frame = frame
    level = read_beginner_level(frame, session.vision)
    previous, progress._candidate_level = progress._candidate_level, level
    if level is None or level != previous or level == progress._settled_level:
        return None
    result = progress.observe_level(level, evidence=f"frame-sha256:{sha256(frame.tobytes()).hexdigest()}")
    progress._settled_level = level
    if result is not None:
        old = result["previous_level"]
        fact = f"屯田等级已核实，从{old}级升到{level}级。" if old is not None else f"屯田等级已核实为{level}级。"
        threshold = result["config_next_level_xp"]
        session.log(f"{fact}留档中下一级需要{threshold}经验，当前余量待界面核对。" if threshold else fact)
    return result
