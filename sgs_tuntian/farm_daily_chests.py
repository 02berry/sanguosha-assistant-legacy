"""同日逐档核实目标宝箱，持久保存已领绿勾和无新增进度的检查。"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import blake2b
import os
from pathlib import Path
import sqlite3
from time import monotonic

import numpy as np

# 活动未提供可读的重置时刻，按游戏所在的中国标准时间零点划分日期。
_GAME_TIME = timezone(timedelta(hours=8))
_HOSTS = ("bulletin", "station", "shop")
_TABLE = """
CREATE TABLE IF NOT EXISTS daily_chest (
    account TEXT NOT NULL, day TEXT NOT NULL, facility TEXT NOT NULL,
    claimed INTEGER NOT NULL, checked_without_progress INTEGER NOT NULL,
    PRIMARY KEY (account, day, facility)
)
"""


def map_account(frame, package=""):
    """从地图稳定的头像与昵称轮廓派生本地账号键，避开进程号及地图坐标。"""
    if frame is None or frame.shape != (540, 960, 3):
        return None
    avatar = frame[24:73, 29:79]
    name = frame[23:39, 97:167].astype(np.int16)
    dark = name.min(axis=2)
    neutral = name.max(axis=2) - dark <= 28
    leading = ((dark >= 188) & neutral)[:, :37]
    core = (dark >= 209) & neutral
    # 昵称HUD半透明。只用靠前字的实色轮廓和后段最亮笔画，避开地景透出的浅色。
    if not (18 <= np.count_nonzero(leading) <= 168 and 3 <= np.count_nonzero(core) <= 105
            and float(avatar.std()) >= 11):
        return None
    fingerprint = blake2b(digest_size=16)
    fingerprint.update(str(package).encode())
    fingerprint.update(avatar.tobytes())
    fingerprint.update(np.packbits(leading).tobytes())
    fingerprint.update(np.packbits(core).tobytes())
    return fingerprint.hexdigest()


def _database():
    from farm_target_profile import scoped_path
    local = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    if override := os.environ.get("FARM_DAILY_CHESTS_DB"):
        return scoped_path(override)
    return scoped_path(local / "SanguoshaTuntian" / "daily_chests_v23.sqlite3")


def first_farm_start(log, *, now=None):
    """按系统日期持久记录第一次实际启动综合经营。"""
    day = (now or datetime.now().astimezone()).date().isoformat()
    path = _database()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path, timeout=1)) as conn, conn:
            conn.execute("CREATE TABLE IF NOT EXISTS daily_farm_start (day TEXT PRIMARY KEY)")
            changed = conn.execute("INSERT OR IGNORE INTO daily_farm_start (day) VALUES (?)", (day,)).rowcount
        return bool(changed)
    except (OSError, sqlite3.Error) as error:
        log(f"今日启动记录暂不可用，按可见驿站角标处理。{error}")
        return False


@dataclass
class ChestDay:
    account: str | None
    day: str
    facility: str
    log: object
    path: Path
    claimed: int = 0
    checked: bool = False
    retry_at: float = 0.0
    warned: bool = False

    def _connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=1)
        conn.execute(_TABLE)
        return conn

    def _key(self):
        return self.account, self.day, self.facility

    def _warn(self, error):
        if not self.warned:
            self.log(f"目标宝箱日期记录暂不可用，本次使用当前连接的记录。{error}")
            self.warned = True

    def restore(self):
        if self.account is None:
            return
        try:
            with closing(self._connect()) as conn:
                row = conn.execute(
                    "SELECT claimed,checked_without_progress FROM daily_chest WHERE account=? AND day=? AND facility=?",
                    self._key(),
                ).fetchone()
            if row is not None:
                self.claimed, self.checked = row
        except (OSError, sqlite3.Error) as error:
            self._warn(error)

    def _save(self):
        if self.account is None:
            return
        try:
            with closing(self._connect()) as conn, conn:
                conn.execute("""
                    INSERT INTO daily_chest VALUES (?,?,?,?,?)
                    ON CONFLICT(account, day, facility) DO UPDATE SET
                      claimed=daily_chest.claimed | excluded.claimed,
                      checked_without_progress=excluded.checked_without_progress
                """, (*self._key(), self.claimed, int(self.checked)))
        except (OSError, sqlite3.Error) as error:
            self._warn(error)

    def should_check(self):
        return self.claimed != 3 and not self.checked and monotonic() >= self.retry_at

    def claimed_row(self, index):
        return bool(self.claimed & (1 << index))

    def confirm_row(self, index):
        claimed = self.claimed | (1 << index)
        if claimed != self.claimed:
            self.claimed = claimed
            self._save()

    def observe_rows(self, states):
        """只记经过模板核实的每行绿勾。进度读不清时允许稍后复查。"""
        verified = self.claimed
        for index, state in enumerate(states):
            if state == "claimed":
                verified |= 1 << index
        self.claimed = verified
        self.checked = all(self.claimed_row(index) or state == "unavailable"
                           for index, state in enumerate(states))
        self.retry_at = 0.0 if self.checked else monotonic() + 180
        self._save()

    def progress(self):
        if self.claimed != 3 and (self.checked or self.retry_at):
            self.checked = False
            self.retry_at = 0.0
            self._save()


def bind_chests(session, facility, *, map_visible):
    """必须在地图上重新绑定，未知账号只使用同一连接里的临时记录。"""
    if facility not in _HOSTS:
        raise ValueError(facility)
    existing = getattr(session, "_daily_chest_records", {})
    session._daily_chest_records = existing
    day = datetime.now(_GAME_TIME).date().isoformat()
    current = existing.get(facility)
    if map_visible:
        profile = getattr(session.emulator, "account_profile", None)
        wanted = (profile.account if getattr(profile, "registered", False) is True
                  else map_account(session.last_frame, getattr(session.emulator, "_package", "")))
    else:
        wanted = current.account if current else None
    if current is None or current.day != day or current.account != wanted:
        current = ChestDay(wanted, day, facility, session.log, _database())
        current.restore()
        existing[facility] = current
    return current


def note_progress(session, facility):
    current = getattr(session, "_daily_chest_records", {}).get(facility)
    if current is not None:
        current.progress()

