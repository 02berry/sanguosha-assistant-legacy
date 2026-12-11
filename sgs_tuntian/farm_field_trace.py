"""保存田间路径、逐格失败和镜头移动结果，供正常运行复核。"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from time import monotonic
from uuid import uuid4


def trace(session, event, **row):
    path = getattr(session, "v22_field_trace", None)
    if not path:
        return
    if not hasattr(session, "field_trace_run"):
        session.field_trace_run = uuid4().hex[:10]
    payload = {"at": datetime.now(timezone.utc).isoformat(), "run": session.field_trace_run,
               "type": event, **row}
    try:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
    except OSError as exc:
        if not getattr(session, "field_trace_error", False):
            session.field_trace_error = True
            session.log(f"田间操作记录写入失败。{exc}")


def start_trace(session):
    if not hasattr(session, "v22_field_trace"):
        local = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        session.v22_field_trace = local / "SanguoshaTuntian" / "field_trace_v22.jsonl"


def save_evidence(session, name, frame):
    folder = getattr(session, "v22_field_evidence_dir", None)
    if folder is None or frame is None:
        return
    import cv2

    try:
        path = Path(folder)
        path.mkdir(parents=True, exist_ok=True)
        cv2.imencode(".png", frame)[1].tofile(path / f"{name}.png")
    except OSError as exc:
        session.log(f"田间验收截图保存失败。{exc}")


@dataclass
class TileRetry:
    counts: dict = field(default_factory=dict)
    until: dict = field(default_factory=dict)
    causes: dict = field(default_factory=dict)

    def ready(self, action, site, now):
        return self.until.get((action, site), 0) <= now

    def clear(self, action, site):
        key = action, site
        for state in (self.counts, self.until, self.causes):
            state.pop(key, None)

    def failed(self, action, sites, cause):
        now = monotonic()
        for site in sites:
            key = action, site
            count = self.counts.get(key, 0) + 1
            self.counts[key] = count
            self.causes[key] = cause
            self.until[key] = now + min(90, 12 * 2 ** min(count - 1, 3))

    def record(self, action, target, attempt, previous, *, error=None, confirmed=()):
        confirmed = set(confirmed)
        if attempt is not None and attempt is not previous:
            confirmed.update(attempt.confirmed)
            touched = set(attempt.touched) & set(attempt.planned)
            known_failed = set(attempt.known_failed) - confirmed
            if (not getattr(attempt, "popup_interruption", None)
                    and (action != "ripe" or "仓满" not in getattr(attempt, "reason", ""))):
                self.failed(action, known_failed, "action_failed")
                self.failed(action, touched - confirmed - known_failed, "receipt_unconfirmed")
                if target is not None and target not in touched and target not in confirmed:
                    self.failed(action, (target,), "coordinate_or_tool" if not touched else "path_unreached")
        elif error and target is not None:
            self.failed(action, (target,), "coordinate_or_tool")
        for site in confirmed:
            self.clear(action, site)
