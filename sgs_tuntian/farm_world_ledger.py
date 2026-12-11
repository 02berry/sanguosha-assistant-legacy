"""登记固定田格、跨进程保留作物记录及逐格操作回执。"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from time import monotonic, time

import cv2
import numpy as np

from farm_field_layout import regions, spacing
from farm_orchard_grid import FIELD_WORLD_CENTER, _FIELD_WORLD_ZOOM, _safe as orchard_visible, plots


_SCHEMA = 2
_STATES = ("unknown", "empty", "growing", "ripe")
_VISIBILITY = ("visible", "occluded", "offscreen", "unregistered", "projected")
_OUTCOMES = ("not_swept", "swept_failed", "swept_pending", "effect_pending", "confirmed", "late_verified")
_ORCHARD_STATES = {"空地": "empty", "再生": "growing", "成熟": "ripe"}


@dataclass(frozen=True)
class PlotGeometry:
    id: str
    field: str
    world: tuple[int, int]
    kind: str
    orchard_key: tuple[int, int] | None = None


@dataclass
class PlotHistory:
    state: str = "unknown"
    crop: str | None = None
    read_at: float | None = None
    planted_at: float | None = None
    ready_at: float | None = None
    action: str | None = None
    outcome: str | None = None
    action_at: float | None = None
    action_before: str | None = None
    action_crop: str | None = None
    verified_later_at: float | None = None


@dataclass(frozen=True)
class PlotView:
    screen: tuple[int, int] | None = None
    visibility: str = "unregistered"
    evidence: str = "unknown"
    half_size: tuple[int, int] = (0, 0)
    at: float | None = None


def _layout(field_regions=None):
    registered = []
    if field_regions is None:
        fields = zip(("left", "right"), ("L", "R"), regions())
    else:
        fields = ((region.key, f"F{index}-", region) for index, region in enumerate(field_regions, 1))
    for field, prefix, region in fields:
        for index, point in enumerate(region.plots, 1):
            kind = "golden" if point in region.large_plots else "ordinary"
            registered.append(PlotGeometry(f"{prefix}{index:03}", field, point, kind))
    for index, (key, point) in enumerate(plots((*FIELD_WORLD_CENTER, _FIELD_WORLD_ZOOM)).items(), 1):
        registered.append(PlotGeometry(f"O{index:02}", "orchard", point, "orchard", key))
    return tuple(registered)


def _json_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def _number(value):
    return value if type(value) in (float, int) and isfinite(value) else None


def _on_frame(point):
    return 0 <= point[0] < 960 and 0 <= point[1] < 540


class WorldLedger:
    """屏幕投影只属于当前画面，历史时间和播收回执可跨重启复查。"""

    def __init__(self, path=None, log=None, *, field_regions=None):
        self.path = Path(path) if path is not None else None
        self.log = log or (lambda message: None)
        self.geometry = {item.id: item for item in _layout(field_regions)}
        self.layout_id = sha256(json.dumps([asdict(p) for p in self.geometry.values()]).encode()).hexdigest()[:16]
        self.by_world = {item.world: item.id for item in self.geometry.values() if item.field != "orchard"}
        self.by_orchard = {item.orchard_key: item.id for item in self.geometry.values() if item.field == "orchard"}
        self.history = {key: PlotHistory() for key in self.geometry}
        self.views = {key: PlotView() for key in self.geometry}
        self.field_crops = {}
        self.last_batch = None
        self._seen_post_action = {}
        self._next_save = 0.0
        self._store_warning = False
        self._load()

    def _load(self):
        if self.path is None:
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data.get("schema") != _SCHEMA or data.get("layout_id") != self.layout_id:
                self.log("田格登记与旧档坐标不同，作物历史从本次截图重新核对。")
                return
            fields = {entry.field for entry in self.geometry.values() if entry.field != "orchard"}
            for field, record in (data.get("field_crops") or {}).items():
                if field in fields and isinstance(record, dict) and isinstance(record.get("crop"), str):
                    self.field_crops[field] = record["crop"], record.get("started") is True
            for key, row in data["history"].items():
                if key not in self.history or not isinstance(row, dict):
                    continue
                self.history[key] = PlotHistory(
                    state=row["state"] if row.get("state") in _STATES else "unknown",
                    crop=row["crop"] if isinstance(row.get("crop"), str) else None,
                    read_at=_number(row.get("read_at")), planted_at=_number(row.get("planted_at")),
                    ready_at=_number(row.get("ready_at")),
                    action=row["action"] if row.get("action") in ("harvest", "sow") else None,
                    outcome=row["outcome"] if row.get("outcome") in _OUTCOMES else None,
                    action_at=_number(row.get("action_at")),
                    action_before=row.get("action_before"),
                    action_crop=row.get("action_crop"),
                    verified_later_at=_number(row.get("verified_later_at")),
                )
        except FileNotFoundError:
            pass
        except (OSError, ValueError, AttributeError, KeyError):
            self.log("田格历史读取失败，本次用已登记坐标从画面重新核对。")

    def save(self, *, force=False):
        if self.path is None or (not force and monotonic() < self._next_save):
            return
        self._next_save = monotonic() + 12
        try:
            _json_write(self.path, {
                "schema": _SCHEMA, "layout_id": self.layout_id,
                "geometry": {key: asdict(item) for key, item in self.geometry.items()},
                "history": {key: asdict(item) for key, item in self.history.items()},
                "field_crops": {key: {"crop": crop, "started": started}
                                for key, (crop, started) in self.field_crops.items()},
            })
        except OSError as error:
            if not self._store_warning:
                self._store_warning = True
                self.log(f"田格历史暂不能保存，继续使用本次内存记录。{error}")

    def set_field_crop(self, field, crop, *, started=False):
        value = (crop, started)
        if self.field_crops.get(field) != value:
            self.field_crops[field] = value
            self.save(force=True)

    def _confirm_later(self, key, item, view, crop, at, frame_token):
        if (frame_token is None or item.outcome not in ("swept_pending", "effect_pending")
                or item.action_at is None or not 0 <= at - item.action_at <= 100):
            return
        cleared = item.action == "harvest" and item.action_before == "ripe" and view.evidence == "empty"
        planted = (item.action == "sow" and item.action_before == "empty" and view.evidence == "growing"
                   and crop is not None and crop == item.action_crop)
        if not (cleared or planted):
            self._seen_post_action.pop(key, None)
            return
        previous = self._seen_post_action.setdefault(key, (frame_token, at))
        if previous[0] != frame_token and at - previous[1] >= .18:
            item.outcome = "late_verified"
            item.verified_later_at = at
            self._seen_post_action.pop(key, None)

    def _observe(self, key, view, *, crop=None, at, frame_token=None):
        self.views[key] = view
        if view.evidence == "unknown":
            return
        item = self.history[key]
        self._confirm_later(key, item, view, crop, at, frame_token)
        item.state, item.read_at = view.evidence, at
        if view.evidence == "empty":
            item.crop = item.planted_at = item.ready_at = None
        elif crop is not None:
            item.crop = crop

    def observe_field(self, region, atlas, scan, *, secondary_ready=None, projection_only=False, frame=None):
        """接收已完成的田区扫描。没有定位或证据不足时仍保留格号和历史。"""
        if atlas.transform is None:
            for world in region.plots:
                key = self.by_world.get(world)
                if key:
                    self.views[key] = PlotView()
            return self.summary_for(region.plots)
        stamp = time()
        frame_token = id(frame) if frame is not None and not projection_only else None
        scale = 1.0 / float(atlas.transform[0, 0])
        secondary_ready = secondary_ready or {}
        for world, projected in zip(region.plots, atlas.to_screen(region.plots)):
            key = self.by_world.get(world)
            if key is None:
                continue
            point = tuple(map(round, projected))
            if world in secondary_ready:
                state, crop = "ripe", secondary_ready[world]
            elif world in scan.ready_sites:
                state, crop = "ripe", "wheat"
            elif world in scan.empty:
                state, crop = "empty", None
            elif world in scan.growing_sites:
                state, crop = "growing", scan.growing_sites[world]
            else:
                state, crop = "unknown", None
            visibility = ("offscreen" if not _on_frame(point) else "projected" if projection_only else
                          "visible" if world in scan.sites and state != "unknown" else "occluded")
            if visibility != "visible":
                state, crop = "unknown", None
            size = spacing() * (.84 if self.geometry[key].kind == "ordinary" else 1.68) * scale
            view = PlotView(point, visibility, state, (round(size), round(size / 2)), stamp)
            self._observe(key, view, crop=crop, at=stamp, frame_token=frame_token)
        self.save()
        return self.summary_for(region.plots)

    def observe_orchard(self, camera, cells, states, *, crops=None):
        stamp = time()
        crops = crops or {}
        for row_col, key in self.by_orchard.items():
            point = cells.get(row_col)
            if camera is None or point is None:
                self.views[key] = PlotView()
                continue
            state = _ORCHARD_STATES.get(states.get(row_col), states.get(row_col, "unknown"))
            if state not in _STATES:
                state = "unknown"
            visibility = ("offscreen" if not _on_frame(point) else
                          "visible" if orchard_visible(*point) and state != "unknown" else "occluded")
            if visibility != "visible":
                state = "unknown"
            size = 75 * camera[2]
            crop = crops.get(row_col) if state in ("growing", "ripe") else None
            self._observe(key, PlotView(point, visibility, state, (round(size), round(size / 2)), stamp),
                          crop=crop, at=stamp)
        self.save()
        return self.summary("orchard")

    def _ids(self, values, field=None):
        lookup = self.by_orchard if field == "orchard" else self.by_world
        keys = (value if isinstance(value, str) else lookup.get(tuple(value)) for value in values)
        return {key for key in keys if key in self.geometry and (field is None or self.geometry[key].field == field)}

    def record_operation(self, action, planned, touched, confirmed, *, crop=None, ready_at=None,
                         known_failed=(), effect_seen=(), elapsed=None, field=None):
        """只有动作回执确立才改格状态，已触无回执仍留待核对。时间戳用 Unix 秒。"""
        if action not in ("harvest", "sow"):
            raise ValueError("田格动作仅接受 harvest 或 sow。")
        planned = self._ids(planned, field)
        touched = self._ids(touched, field)
        confirmed = self._ids(confirmed, field) & touched
        known_failed = self._ids(known_failed, field) & touched
        effect_seen = self._ids(effect_seen, field) & touched
        stamp = time()
        outcomes = {key: [] for key in _OUTCOMES}
        for key in sorted(planned | touched):
            item = self.history[key]
            if key not in touched and item.outcome in ("swept_pending", "effect_pending"):
                outcomes["not_swept"].append(key)
                continue
            self._seen_post_action.pop(key, None)
            item.action_before = item.state if key in planned and key in touched else None
            item.action_crop = crop
            item.verified_later_at = None
            if key in confirmed:
                outcome = "confirmed"
                if action == "sow":
                    item.state, item.crop = "growing", crop
                    item.planted_at, item.ready_at = stamp, _number(ready_at)
                elif self.geometry[key].kind != "orchard":
                    item.state = "empty"
                    item.crop = item.planted_at = item.ready_at = None
                else:
                    item.ready_at = _number(ready_at)
            elif key in effect_seen:
                outcome = "effect_pending"
            elif key in known_failed:
                outcome = "swept_failed"
            else:
                outcome = "swept_pending" if key in touched else "not_swept"
            item.action, item.outcome, item.action_at = action, outcome, stamp
            outcomes[outcome].append(key)
        self.last_batch = {"action": action, "crop": crop, "at": stamp, "elapsed_s": _number(elapsed),
                           "planned": sorted(planned), "touched": sorted(touched),
                           "outside_plan": sorted(touched - planned), "outcomes": outcomes}
        self.save(force=True)
        return self.last_batch

    def _summary(self, keys):
        entries = [self.views[key] for key in keys]
        vis = Counter(item.visibility for item in entries)
        evidence = Counter(item.evidence for item in entries)
        return {"registered": len(entries), "on_frame": vis["visible"] + vis["occluded"] + vis["projected"],
                **{name: vis[name] for name in _VISIBILITY},
                **{name: evidence[name] for name in _STATES}}

    def summary_for(self, sites):
        return self._summary(self._ids(sites))

    def summary(self, field=None):
        return self._summary([key for key, item in self.geometry.items() if field is None or item.field == field])

    def report(self, field=None):
        stamp = time()
        return {
            "schema": _SCHEMA, "layout_id": self.layout_id, "at": stamp, "summary": self.summary(field),
            "tiles": [
                {**asdict(plot), "view": asdict(self.views[key]), "history": asdict(self.history[key]),
                 "historical_due": bool(self.history[key].ready_at and stamp >= self.history[key].ready_at)}
                for key, plot in self.geometry.items() if field is None or plot.field == field
            ],
            "last_batch": self.last_batch,
        }

    def overlay(self, frame, field=None):
        """田格编号和屏幕投影用调试色绘制，识别不到的格保留在配套统计。"""
        colors = {"empty": (225, 204, 65), "growing": (74, 255, 123),
                  "ripe": (62, 88, 255), "unknown": (30, 181, 245)}
        result = frame.copy()
        for key, plot in self.geometry.items():
            item = self.views[key]
            if (field is not None and plot.field != field) or item.screen is None or not _on_frame(item.screen):
                continue
            x, y = item.screen
            dx, dy = item.half_size
            color = colors[item.evidence]
            edges = np.array(((x - dx, y), (x, y - dy), (x + dx, y), (x, y + dy)), np.int32)
            cv2.polylines(result, [edges], True, color, 2 if plot.kind == "golden" else 1, cv2.LINE_AA)
            cv2.circle(result, (x, y), 2, color, -1)
            label = key if plot.kind != "golden" else key + "*"
            anchor = max(2, x - 15), max(11, y - 5)
            cv2.putText(result, label, anchor, cv2.FONT_HERSHEY_SIMPLEX, .35, (25, 29, 30), 3, cv2.LINE_AA)
            cv2.putText(result, label, anchor, cv2.FONT_HERSHEY_SIMPLEX, .35, color, 1, cv2.LINE_AA)
        summary = self.summary(field)
        caption = ("{registered} registered | {visible} visible | {ripe} ripe | {empty} empty | {growing} growing | "
                   "{occluded} occluded | {offscreen} offscreen | {unregistered} no pose | {projected} projected").format(**summary)
        cv2.rectangle(result, (0, 511), (959, 539), (22, 29, 31), -1)
        cv2.putText(result, caption, (9, 530), cv2.FONT_HERSHEY_SIMPLEX, .43, (233, 244, 246), 1, cv2.LINE_AA)
        return result


def for_session(session):
    ledger = getattr(session, "world_ledger", None)
    field_regions = getattr(session, "field_regions", None)
    name = "world_tiles_four_fields.json" if field_regions is not None else "world_tiles_v2.json"
    if ledger is None or (ledger.path is not None and ledger.path.name != name):
        local = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        from farm_target_profile import scoped_path
        ledger = WorldLedger(scoped_path(local / "SanguoshaTuntian" / name), session.log, field_regions=field_regions)
        session.world_ledger = ledger
    return ledger
