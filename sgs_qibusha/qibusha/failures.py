"""从实机报告汇总每关最后一次异常和后续通关证据。"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timedelta
from pathlib import Path


_TIMEOUT = re.compile(r"等待超时\s*[（(](.+)[）)]")
_INTERRUPTION = re.compile(r"提交内存|内存压力|登录中断|登录过期|会话中断|会话超时|会话过期")
_INTERRUPTION_KINDS = {
    "interrupted", "host_memory_pressure", "memory_pressure", "session_expired", "session_interrupted",
}


def _rows(value):
    return (row for row in value if isinstance(row, dict)) if isinstance(value, list) else ()


def _seconds(value):
    if type(value) is int:
        return value if value >= 0 else None
    return value if isinstance(value, float) and math.isfinite(value) and value >= 0 else None


def _datetime(value):
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value).astimezone()
        except (ValueError, OSError, OverflowError):
            pass
    return None


def _modified(path):
    try:
        return datetime.fromtimestamp(path.stat().st_mtime).astimezone()
    except (OSError, ValueError, OverflowError):
        return None


def _run_started(report, report_path):
    if parsed := _datetime(report.get("started_at")):
        return parsed
    try:
        return datetime.strptime(report_path.parent.name[:15], "%Y%m%d_%H%M%S").astimezone()
    except (ValueError, OSError, OverflowError):
        return None


def _action_details(attempt, detail):
    timing = attempt.get("battle_timing")
    actions = list(_rows(timing.get("actions"))) if isinstance(timing, dict) else []
    label = match.group(1) if (match := _TIMEOUT.search(detail)) else None
    # 有名字的超时应与同名动作对齐。入口或结算超时可能在最后一个战斗动作之后。
    action = next((row for row in reversed(actions) if label in (row.get("label"), row.get("capture"))), {}) if label else {}
    if not action and actions and actions[-1].get("blocking_conditions"):
        action = actions[-1]
    missing = action.get("blocking_conditions", attempt.get("missing"))
    if isinstance(missing, str):
        missing = [missing]
    if not isinstance(missing, (list, tuple)):
        missing = ()
    return (
        action.get("label") or label or attempt.get("action"),
        action.get("capture"),
        list(dict.fromkeys(value for value in missing if isinstance(value, str) and value)),
    )


def _classification(attempt, seconds):
    status = attempt.get("status")
    if status in ("cleared", "no_recipe"):
        return status
    kind = attempt.get("failure_kind")
    detail = attempt.get("detail")
    detail = detail if isinstance(detail, str) else ""
    if (status == "interrupted" or attempt.get("retry_after_recovery") is True
            or (isinstance(kind, str) and kind in _INTERRUPTION_KINDS) or _INTERRUPTION.search(detail)):
        return "interrupted"
    if status == "failed":
        return "failed"
    if status == "deferred" and (seconds is not None or kind or attempt.get("battle_timing")):
        return "failed"
    if (status is None or status == "unconfirmed") and (kind or _TIMEOUT.search(detail)):
        return "failed"
    return None


def _screenshot(report, report_path, stage, attempt):
    names = [attempt.get(key) for key in ("screenshot_path", "failure_screenshot", "screenshot")]
    if report.get("held_stage") == stage:
        names.append(report.get("held_screenshot"))
    names.append(f"stage_{stage:03d}_last.png")
    for name in names:
        if not isinstance(name, str) or not name:
            continue
        candidate = report_path.parent / name
        try:
            if candidate.is_file():
                return candidate
        except (OSError, ValueError):
            continue
    return None


def _event_time(attempt, started, elapsed, screenshot, single_outcome):
    for field in ("failed_at", "timestamp", "finished_at", "ended_at"):
        if moment := _datetime(attempt.get(field)):
            return moment, "attempt"
    if screenshot is not None and (modified := _modified(screenshot)):
        # 复制运行目录会改变文件时间。截图落盘时间仅在对应运行区间内使用。
        if started is None or (modified >= started and (elapsed is None or (modified - started).total_seconds() <= elapsed + 10)):
            return modified, "screenshot"
    if started is not None and single_outcome and elapsed is not None:
        try:
            return started + timedelta(seconds=elapsed), "run_elapsed"
        except OverflowError:
            pass
    return started, "run_started" if started is not None else None


def _later(candidate, previous):
    if previous is None:
        return True
    if candidate[1] == previous[1]:
        return candidate[2] > previous[2]
    return candidate > previous


def load_failures(runs_dir):
    """返回最近异常在前的逐关记录，时间来源和链接均指向原报告。"""
    latest = {}
    cleared = {}
    failures = {}
    interruptions = {}
    for report_path in Path(runs_dir).absolute().glob("*/report.json"):
        try:
            report = json.loads(report_path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeError, ValueError, RecursionError):
            continue
        if not isinstance(report, dict):
            continue
        started = _run_started(report, report_path)
        elapsed = _seconds(report.get("elapsed_seconds"))
        events = []
        for row in _rows(report.get("stages")):
            stage = row.get("stage")
            if type(stage) is not int or stage <= 0:
                continue
            # 旧报告恢复后的 seconds 是各次用时之和，最后一次请用 attempt_seconds。
            for attempt in [*_rows(row.get("previous_attempts")), row]:
                seconds = _seconds(attempt.get("attempt_seconds", attempt.get("seconds")))
                if kind := _classification(attempt, seconds):
                    if kind != "no_recipe":
                        events.append((row, attempt, kind, seconds))
        for index, (row, attempt, kind, seconds) in enumerate(events):
            stage = row["stage"]
            screenshot = _screenshot(report, report_path, stage, attempt) if kind != "cleared" else None
            moment, source = _event_time(attempt, started, elapsed, screenshot, len(events) == 1)
            order = (moment.timestamp() if moment is not None else float("-inf"), str(report_path), index)
            if kind == "cleared":
                if _later(order, cleared.get(stage)):
                    cleared[stage] = order
                continue
            counts = interruptions if kind == "interrupted" else failures
            counts[stage] = counts.get(stage, 0) + 1
            previous = latest.get(stage)
            if previous is not None and not _later(order, previous[0]):
                continue
            detail = attempt.get("detail")
            detail = detail if isinstance(detail, str) else ""
            label, capture, missing = _action_details(attempt, detail)
            latest[stage] = (order, {
                "stage": stage,
                "title": row.get("title") or "",
                "status": "中断" if kind == "interrupted" else "待复核",
                "last_attempt": kind,
                "detail": detail,
                "failure_kind": attempt.get("failure_kind"),
                "action": label,
                "capture": capture,
                "missing": missing,
                "seconds": seconds,
                "timestamp": moment.isoformat(timespec="seconds") if moment is not None else None,
                "timestamp_source": source,
                "report_path": str(report_path),
                "screenshot_path": str(screenshot) if screenshot is not None else None,
            })
    results = []
    for order, row in sorted(latest.values(), key=lambda item: item[0], reverse=True):
        stage = row["stage"]
        cleared_order = cleared.get(stage)
        if cleared_order is not None and _later(cleared_order, order):
            row["status"] = "后续已通过"
            row["cleared_report_path"] = cleared_order[1]
        else:
            row["cleared_report_path"] = None
        row["count"] = failures.get(stage, 0)
        row["interruption_count"] = interruptions.get(stage, 0)
        results.append(row)
    return results
