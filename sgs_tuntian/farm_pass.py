"""按当前地图账号同步屯田卡，并核对实际显示的一键工具。"""
from __future__ import annotations

import asyncio
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from functools import lru_cache
import os
from pathlib import Path
import re
import sqlite3
import time
from unicodedata import normalize

import cv2
import numpy as np

from farm_daily_chests import _GAME_TIME, map_account


_CARDS = ("week", "month")
_LABEL = {"week": "周卡", "month": "月卡"}
_TABS = {"week": (115, 192), "month": (125, 281)}
_ASSETS = Path(__file__).resolve().parent / "assets" / "farm_pass"
_DURATION = re.compile(r"(\d{1,3})(小时|分钟|天|时|分|秒)")
_UNITS = {"天": 86400, "小时": 3600, "时": 3600, "分钟": 60, "分": 60, "秒": 1}


@dataclass(frozen=True)
class CardState:
    status: str
    remaining: str = ""
    safe_until: float = 0.0
    checked_at: float = 0.0
    claimed_on: str = ""
    attempted_on: str = ""


@lru_cache(maxsize=None)
def _template(name):
    try:
        return cv2.imdecode(np.fromfile(_ASSETS / (name + ".png"), np.uint8), cv2.IMREAD_COLOR)
    except OSError:
        return None


def _match(frame, name, rect, minimum=.86):
    pattern = _template(name)
    x, y, r, b = rect
    patch = frame[y:b, x:r]
    if pattern is None or patch.shape[0] < pattern.shape[0] or patch.shape[1] < pattern.shape[1]:
        return None
    _, value, _, (i, j) = cv2.minMaxLoc(cv2.matchTemplate(patch, pattern, cv2.TM_CCOEFF_NORMED))
    return (x+i+pattern.shape[1]//2, y+j+pattern.shape[0]//2) if value >= minimum else None


def pass_entry(frame):
    return _match(frame, "entry", (862, 82, 950, 157))


def pass_badge(frame):
    patch = cv2.cvtColor(frame[79:111, 922:950], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(patch, (0, 185, 173), (6, 255, 255))
    mask |= cv2.inRange(patch, (172, 185, 173), (179, 255, 255))
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    return any(10 <= w*h <= 400 and .62 <= w/h <= 1.6 and pixels >= .50*w*h
               for _, _, w, h, pixels in stats[1:count])


def panel_kind(frame):
    return next((kind for kind in _CARDS if _match(frame, kind, (423, 50, 708, 123), .9)), None)


async def _read_variants(patch):
    from farm_native_ocr import Language, OcrEngine, _recognize

    engine = OcrEngine.try_create_from_language(Language("zh-Hans-CN"))
    if engine is None:
        return ()
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    results = []
    for variant in (patch, gray, cv2.equalizeHist(gray)):
        image = cv2.resize(variant, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
        words = await _recognize(engine, image)
        results.append(normalize("NFKC", words))
    return tuple(results)


def _texts(frame, roi):
    from farm_native_ocr import available

    if not available():
        return ()
    x, y, r, b = roi
    try:
        return asyncio.run(_read_variants(frame[y:b, x:r]))
    except (OSError, RuntimeError, ValueError):
        return ()


def unread_seed_stocks(frame, stocks):
    from crop_vision import seed_stock_digit_regions

    result = {}
    for crop, box in seed_stock_digit_regions(frame, {crop for crop, count in stocks.items() if count is None}):
        digits = [int(text) for text in _texts(frame, box) if re.fullmatch(r"[0-9]{1,4}", text)]
        if len(digits) >= 2 and len(set(digits)) == 1:
            result[crop] = digits[0]
    return result


def parse_remaining(text):
    found = re.search(r"有效期[:：]?((?:\d{1,3}(?:小时|分钟|天|时|分|秒)){1,4})", text)
    if not found:
        return None
    display = found[1]
    terms = [(int(amount), _UNITS[unit]) for amount, unit in _DURATION.findall(display)]
    if any(a[1] <= b[1] for a, b in zip(terms, terms[1:])):
        return None
    duration = sum(amount * unit for amount, unit in terms)
    if not 0 < duration <= 366 * 86400:
        return None
    # 面板只显示到某一单位。下界比可能四舍五入的读数少一个末尾单位。
    return display, max(0, duration - terms[-1][1])


def _panel_state(frame, now):
    for text in _texts(frame, (445, 487, 620, 513)):
        if reading := parse_remaining(text):
            label, seconds = reading
            return CardState("active", label, now + seconds, now)
    if any("购买立得" in text for text in _texts(frame, (245, 245, 455, 273))):
        return CardState("inactive", checked_at=now)
    return None


def _button_state(frame):
    if _match(frame, "claimed", (436, 393, 613, 457), .90):
        return "claimed"
    if _match(frame, "claim_week", (471, 398, 568, 450), .94):
        return "claim"
    text = _texts(frame, (442, 402, 602, 449))
    labels = {line for line in text if line}
    if labels and labels <= {"领取", "领取奖励", "立即领取"} and len([line for line in text if line]) >= 2:
        return "claim"
    return "unknown"

def _wallet_balance(frame):
    from farm_orchard_shop import read_ingots

    amount = read_ingots(frame)
    if amount is not None:
        return amount
    if not _match(frame, "claim_wallet_icon", (682, 16, 744, 51), .88):
        return None
    readings = [int(text) for text in _texts(frame, (744, 21, 809, 44))
                if re.fullmatch(r"[0-9]{1,7}", text)]
    return readings[0] if len(readings) >= 2 and len(set(readings)) == 1 else None


def _state_file():
    local = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    return Path(os.environ.get("FARM_PASS_DB") or local / "SanguoshaTuntian" / "farm_passes.sqlite3")


def _connect(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=1)
    db.execute("""CREATE TABLE IF NOT EXISTS farm_pass (
        account TEXT, kind TEXT, status TEXT, remaining TEXT, safe_until REAL, checked_at REAL,
        claimed_on TEXT, attempted_on TEXT, PRIMARY KEY(account, kind))""")
    return db


def _load(path, account):
    with closing(_connect(path)) as conn:
        return {kind: CardState(*row) for kind, *row in conn.execute(
            "SELECT kind,status,remaining,safe_until,checked_at,claimed_on,attempted_on FROM farm_pass WHERE account=?", (account,))}


def _save(path, account, kind, state):
    with closing(_connect(path)) as conn, conn:
        conn.execute("""INSERT INTO farm_pass VALUES (?,?,?,?,?,?,?,?)
            ON CONFLICT(account,kind) DO UPDATE SET status=excluded.status, remaining=excluded.remaining,
            safe_until=excluded.safe_until, checked_at=excluded.checked_at, claimed_on=excluded.claimed_on,
            attempted_on=excluded.attempted_on""",
            (account, kind, state.status, state.remaining, state.safe_until, state.checked_at,
             state.claimed_on, state.attempted_on))


def _day(timestamp):
    return datetime.fromtimestamp(timestamp, _GAME_TIME).date().isoformat()


def _needs_check(rows, now, badge):
    if any(kind not in rows for kind in _CARDS):
        return True
    today = _day(now)
    return any(_day(row.checked_at) != today
               or (row.status == "active" and row.safe_until <= now and now-row.checked_at >= 900)
               or (badge and row.status == "active" and not row.claimed_on == today
                   and row.attempted_on != today and now-row.checked_at >= 180)
               for row in rows.values())


def _display(rows):
    labels = []
    for kind in _CARDS:
        row = rows.get(kind)
        if row is None:
            text = "待核对"
        elif row.status == "active":
            checked = datetime.fromtimestamp(row.checked_at, _GAME_TIME)
            text = f"{row.remaining}（{checked:%m-%d %H:%M}实读）"
        else:
            text = "未开通"
        labels.append(f"{_LABEL[kind]}：{text}")
    return "，".join(labels)


def _announce(session, prefix, rows):
    session.pass_entitlement_seen = any(row.status == "active" for row in rows.values())
    message = _display(rows)
    callback = getattr(session.emulator, "on_pass_status", None)
    if callback is not None:
        callback(message)
    states = getattr(session.emulator, "on_pass_states", None)
    if states is not None:
        states({kind: asdict(row) for kind, row in rows.items()})
    session.log(prefix + message)


def _claim_daily(session, kind, row, previous, path, account, today):
    state = _button_state(session.last_frame)
    if state == "claimed":
        session.log(f"{_LABEL[kind]}今日奖励已领取，已跳过。")
        return replace(row, claimed_on=today)
    if previous and (previous.claimed_on == today or previous.attempted_on == today):
        return replace(row, claimed_on=previous.claimed_on, attempted_on=previous.attempted_on)
    if state != "claim":
        session.log(f"{_LABEL[kind]}领取按钮未核清，暂缓今日领取。")
        return row
    balance = None

    def wallet_stable(_):
        nonlocal balance
        frame = session.last_frame
        current = _wallet_balance(frame) if panel_kind(frame) == kind and _button_state(frame) == "claim" else None
        stable = current is not None and current == balance
        balance = current
        return stable

    try:
        session.expect(wallet_stable, f"{_LABEL[kind]}的领取按钮和元宝余额未连续确认，稍后重试。", timeout=4)
    except RuntimeError as error:
        session.log(str(error))
        return row
    attempted = replace(row, attempted_on=today)
    _save(path, account, kind, attempted)
    session.tap((518, 425))
    try:
        session.expect(lambda _: panel_kind(session.last_frame) == kind and _button_state(session.last_frame) == "claimed"
                       and _wallet_balance(session.last_frame) == balance, "领取后尚未核对已领取状态及元宝余额。", timeout=5)
    except RuntimeError as error:
        session.log(f"{_LABEL[kind]}已尝试一次，保留待核回执。{error}")
        return attempted
    session.log(f"{_LABEL[kind]}今日奖励已领取，元宝余额未变。")
    return replace(attempted, claimed_on=today)


def sync_passes(session, view, *, claim=True, force_check=False):
    """每天按左上角身份绑定，只有周/月卡实读面板可发放领取动作。"""
    session.pass_bulk_enabled = True
    if view.screen != "map" or not pass_entry(session.last_frame):
        return view
    package = getattr(session.emulator, "_package", "")
    account = None
    previous = map_account(session.last_frame, package)
    for delay in (.14, .26, .40):
        session.wait(delay)
        view = session.inspect()
        point = pass_entry(session.last_frame) if view.screen == "map" else None
        if not point:
            return view
        reading = map_account(session.last_frame, package)
        if reading and reading == previous:
            account = reading
            break
        previous = reading
    path, now = _state_file(), time.time()
    rows = {}
    if account:
        try:
            rows = _load(path, account)
            if not force_check and not _needs_check(rows, now, pass_badge(session.last_frame)):
                _announce(session, "周卡月卡使用该账号本地记录。", rows)
                return view
        except (OSError, sqlite3.Error) as error:
            account = None
            session.log(f"周卡月卡本地记录暂不可用。{error}")
    else:
        session.log("左上角账号读数未稳定，直接查看卡权益用于本轮，暂缓写档和领取。")

    session.tap(point)
    today = _day(now)
    try:
        session.expect(lambda _: panel_kind(session.last_frame) is not None, "未确认周卡月卡面板。", timeout=4)
        for kind in _CARDS:
            if panel_kind(session.last_frame) != kind:
                session.tap(_TABS[kind])
                session.expect(lambda _: panel_kind(session.last_frame) == kind, f"未确认已切到{_LABEL[kind]}标签。", timeout=4)
            state = _panel_state(session.last_frame, now)
            if state is None:
                session.log(f"{_LABEL[kind]}有效状态未读清，保留上次记录。")
                continue
            if state.status == "active" and claim and account:
                state = _claim_daily(session, kind, state, rows.get(kind), path, account, today)
            elif state.status == "active" and _button_state(session.last_frame) == "claimed":
                state = replace(state, claimed_on=today)
            if account:
                _save(path, account, kind, state)
            rows[kind] = state
        _announce(session, "周卡月卡已按左上角身份同步。" if account else "已核实本轮周卡月卡权益。", rows)
    except (OSError, RuntimeError, sqlite3.Error) as error:
        session.log(f"周卡月卡本轮核对未完成。{error}")
    if panel_kind(session.last_frame) is not None:
        session.tap((860, 94))
        return session.expect(lambda current: current.screen == "map", "周卡月卡关闭后未核实返回地图。", timeout=4)
    return session.inspect()


def harvest_button(frame):
    return _match(frame, "sickle", (586, 435, 686, 529), .87)


def seed_switch(frame):
    label = _match(frame, "seed_label", (658, 360, 768, 402), .86)
    if label is None:
        return None
    if _match(frame, "seed_check", (635, 359, 675, 398), .88) is not None:
        return (657, 380), True
    if _match(frame, "seed_dot", (635, 359, 675, 398), .90) is not None:
        return (657, 380), False
    return None


def set_seed_switch(session, view, enabled):
    switch = seed_switch(session.last_frame) if view.screen == "seed" else None
    if switch is None or switch[1] == enabled:
        return view
    selected = view.controls.get("selected_empty")
    session.tap(switch[0])
    return session.expect(lambda current: current.screen == "seed"
                          and current.controls.get("selected_empty") == selected
                          and (seed_switch(session.last_frame) or (None, not enabled))[1] == enabled,
                          "一键种植开关切换未确认。", timeout=2.4)


def harvest_visible(session, view):
    """从当前镜头打开普通农具。原生一键收获无需先定位世界田格。"""
    from farm_camera import dismiss_field_tool
    from farm_plot_motion import PlotAttempt

    points = session.vision._find(session.last_frame, "ripe_sickle", (28, 130, 933, 422),
                                  .88, scales=(.72, .84, 1., 1.15, 1.30, 1.5, 1.72), multiple=True)
    points = [(x, y) for x, y in points if x > 340 or not 144 <= y <= 202]
    if not points:
        return view, False
    point = min(points, key=lambda p: (p[0] - 480) ** 2 + (p[1] - 270) ** 2)
    session.tap(point)
    try:
        view = session.expect(lambda current: current.screen in ("sickle", "full"),
                              "当前成熟图标未打开收获工具。", timeout=2.1, delay=.16)
    except RuntimeError:
        return session.inspect(), False
    if view.screen == "full":
        return view, False
    attempt = PlotAttempt("harvest", "mixed")
    result = try_batch(session, view, attempt, None, ())
    return (dismiss_field_tool(session, view), False) if result is None else (result[0], True)


def try_batch(session, view, attempt, origin, planned):
    """金色/打勾工具是即时权益证据，即使缓存过期也以当前面板为准。"""
    action = attempt.action
    if not getattr(session, "pass_bulk_enabled", False) or getattr(session, f"_pass_{action}_uncertain", False):
        return None
    if action == "harvest":
        point = harvest_button(session.last_frame) if view.screen == "sickle" else None
        if not point:
            return None
        session.pass_entitlement_seen = True
    else:
        if getattr(session, "pass_harvest_needs_retry", False) or not getattr(session, "pass_seed_bulk", False):
            return None
        switch = seed_switch(session.last_frame) if view.screen == "seed" else None
        if switch is None:
            return None
        if not switch[1]:
            set_seed_switch(session, view, True)
            from crop_vision import seed_controls

            point = seed_controls(session.last_frame).get(attempt.crop)
            if point is None:
                return None
        else:
            point = origin
    session.log("周卡/月卡一键收获。" if action == "harvest" else f"周卡/月卡一键播种 {attempt.crop}，同批空田使用同一作物。")
    attempt.telemetry_reason = "membership_global_batch"
    attempt.tempo = "一键"
    attempt.touched = tuple(sorted(planned))
    session.tap(point)
    session.wait(.65)
    try:
        current = session.expect(lambda each: each.screen in ("map", "full"), "一键动作后尚未确认返回地图。", timeout=14, delay=.18)
        if action == "harvest" and current.screen == "map":
            session.wait(.25)
            current = session.expect(lambda each: each.screen in ("map", "full"),
                                     "一键收获回执仍在显示。", timeout=8, delay=.16)
    except RuntimeError as error:
        session.log(str(error))
        current = session.inspect()
    if action == "harvest":
        session.pass_harvest_needs_retry = current.screen != "map"
        if session.pass_harvest_needs_retry:
            session.pass_harvest_checked = set()
            if current.screen == "full":
                session.log("一键收获遇到仓满，腾仓后继续收获，暂缓播种。")
    return current, set(planned)
