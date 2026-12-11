"""核对地图的作物减益、实际成熟时间和单位时间净收益。"""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from math import ceil
from pathlib import Path
import re
from time import monotonic

import cv2
import numpy as np

from farm_recipe_catalog import load_catalog
from farm_v2_economics import CROP_KEYS, MARKET_PRICES, SEED_COSTS


_ASSETS = Path(__file__).resolve().parent / "assets" / "vision"
_WHEAT = "小麦"
_CYCLE_PROBE_SECONDS = 3 * 60
_READ_RETRY_SECONDS = 20
_BADGE_ABSENCE_SECONDS = .6
_CHINA = timezone(timedelta(hours=8))
_DEBUFF_HISTORY_KEY = "crop_debuff_watch"
_MULTIPLIER = re.compile(r"\+([1-9]\d{0,4})[%％]")
_CLOCK = re.compile(r"(?<!\d)(?:(\d{1,3})(?:小时|时))?(?:(\d{1,2})(?:分钟|分))?(?:(\d{1,2})(?:秒钟|秒))?$")
_GROWTH_LABEL = re.compile(r"(" + "|".join(CROP_KEYS) + r")(?:成熟|生长)时间")
_CROP_NAMES = {key: name for name, key in CROP_KEYS.items()}
# 11月29日现行版本用户报时15分钟。播种后15分钟是实验预估，保留待核口径。


@dataclass(frozen=True)
class WheatDebuff:
    percent: int
    expires_at: float


@dataclass(frozen=True)
class CropSwitch:
    crop: str
    name: str
    cost: int
    net_hour: float
    wheat_net_hour: float


@dataclass(frozen=True)
class CropCycle:
    seconds: int
    observed_at: float
    effect_percent: int | None = None


@dataclass
class _DebuffWatch:
    day: date
    effects: dict[str, WheatDebuff] = field(default_factory=dict)
    cycles: dict[str, CropCycle] = field(default_factory=dict)
    badge_seen: bool = False
    badge_missing_since: float | None = None
    last_event: float = -1.0
    attempts_left: int = 0
    retry_at: float = 0.0


@lru_cache(maxsize=3)
def _template(name):
    path = _ASSETS / f"wheat_debuff_{name}.png"
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR) if path.is_file() else None


def _anchor(frame, name, rect, threshold):
    if frame is None or frame.shape[:2] != (540, 960):
        return None
    x, y, right, bottom = rect
    search = frame[y:bottom, x:right]
    pattern = _template(name)
    if pattern is None or any(n > m for n, m in zip(pattern.shape[:2], search.shape[:2])):
        return None
    scores = cv2.matchTemplate(search, pattern, cv2.TM_CCOEFF_NORMED)
    _, quality, _, (dx, dy) = cv2.minMaxLoc(scores)
    return (x + dx, y + dy, *pattern.shape[:2]) if quality >= threshold else None


def _badge(frame):
    spot = _anchor(frame, "badge", (203, 84, 254, 132), .91)
    if spot is None:
        return None
    x, y, height, width = spot
    glyph = frame[y + height // 4:y + 3 * height // 4, x + width // 4:x + 3 * width // 4]
    orange = cv2.inRange(cv2.cvtColor(glyph, cv2.COLOR_BGR2HSV), (1, 125, 218), (22, 255, 255))
    if cv2.countNonZero(orange) < .48 * orange.size:
        return None
    return x + width // 2, y + height // 2


def _panel_heading(frame):
    return _anchor(frame, "heading", (80, 139, 231, 184), .92)


def debuff_panel_visible(frame):
    return _panel_heading(frame) is not None


def _remaining_seconds(text):
    match = _CLOCK.search(text)
    if not match or not any(match.groups()):
        return None
    hours, minutes, seconds = (int(part or 0) for part in match.groups())
    if (hours and minutes >= 60) or seconds >= 60:
        return None
    return 3600 * hours + 60 * minutes + seconds or None


def _agreed(values):
    reads = Counter(value for value in values if value is not None)
    ranked = reads.most_common(2)
    if not ranked or ranked[0][1] < 2 or (len(ranked) > 1 and ranked[1][1] == ranked[0][1]):
        return None
    return ranked[0][0]


def _effect_rows(frame, heading):
    _, top, height, _ = heading
    top += height + 2
    # 两列之间无遮挡的条带用于定位每行底色，以及面板下边缘。
    strip = frame[top:460, 232:256].astype(np.int16)
    row_delta = np.abs(strip - (206, 231, 247)).max(axis=2)
    panel_delta = np.abs(strip - (222, 243, 255)).max(axis=2)
    row_background = (row_delta <= 5).mean(axis=1) >= .75
    boundary = np.flatnonzero((np.minimum(row_delta, panel_delta) > 8).mean(axis=1) > .25)
    if boundary.size:
        row_background = row_background[:boundary[0]]
    edges = np.flatnonzero(np.diff(np.r_[False, row_background, False])) + top
    return tuple((start, end) for start, end in zip(edges[::2], edges[1::2]) if 24 <= end - start <= 44)


def _orange_digits(patch):
    _, green, red = cv2.split(patch.astype(np.float32))
    # 灰色点击圈不进入橙红色数字的识别区域。
    ink = np.clip((red - green - 38) / 85, 0, 1) * (red > 225) * (green < 190)
    return ((1 - ink) * 255).astype(np.uint8)


async def _read_rows(frame, heading, rows):
    from farm_native_ocr import Language, OcrEngine, _recognize

    engine = OcrEngine.try_create_from_language(Language("zh-Hans-CN"))
    if not engine:
        return {}

    async def read(patch, zoom):
        scaled = cv2.resize(patch, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
        padded = cv2.copyMakeBorder(scaled, 20, 20, 25, 25, cv2.BORDER_CONSTANT, value=255)
        return await _recognize(engine, padded)

    x, y, height, width = heading
    clock = cv2.cvtColor(frame[y - 8:y + height + 5, x + width + 1:372], cv2.COLOR_BGR2GRAY)
    seconds = _agreed([_remaining_seconds(await read(clock, zoom)) for zoom in (2, 4, 6)])
    if seconds is None:
        return {}

    effects = {}
    conflicts = set()
    for top, bottom in rows:
        wheat = _anchor(frame, "wheat", (92, top, 237, bottom), .92)
        if wheat is not None:
            _, y, height, _ = wheat
            label, number_top, number_bottom = _WHEAT, y - 7, y + height + 7
        else:
            text = cv2.cvtColor(frame[top + 2:bottom - 2, 100:230], cv2.COLOR_BGR2GRAY)
            labels = [_GROWTH_LABEL.fullmatch(await read(text, zoom)) for zoom in (2, 3, 5)]
            label = _agreed([match[1] if match else None for match in labels])
            number_top, number_bottom = top, bottom
        if label is None:
            continue
        digits = _orange_digits(frame[number_top:number_bottom, 260:364])
        reads = [_MULTIPLIER.fullmatch(await read(digits, zoom)) for zoom in (2, 4, 6)]
        percent = _agreed([int(match[1]) if match else None for match in reads])
        if percent is not None:
            key = CROP_KEYS[label]
            if key in effects and effects[key][0] != percent:
                conflicts.add(key)
            effects[key] = percent, seconds
    return {key: value for key, value in effects.items() if key not in conflicts}


def read_growth_debuffs(frame):
    """按确认的行读取作物、成熟时间倍率和面板显示的剩余时间。"""
    from farm_native_ocr import available

    heading = _panel_heading(frame)
    if heading is None or not available():
        return {}
    rows = _effect_rows(frame, heading)
    if not rows:
        # 面板样式变化时，仍允许核对已确认的小麦文字模板。
        if _anchor(frame, "wheat", (92, 177, 237, 222), .92) is None:
            return {}
        rows = ((177, 222),)
    try:
        return asyncio.run(_read_rows(frame, heading, rows))
    except (OSError, RuntimeError, ValueError):
        return {}


def read_wheat_debuff(frame):
    return read_growth_debuffs(frame).get("wheat")


def close_debuff_panel(session, view):
    """只在确认事件减益面板后使用已定位的减益图标关闭。"""
    if view.screen != "map" or not debuff_panel_visible(session.last_frame):
        return view
    control = _badge(session.last_frame)
    if control is None:
        raise RuntimeError("已识别事件减益面板，未确认关闭图标。")
    session.tap(control)

    def closed(current):
        return current.screen == "map" and not debuff_panel_visible(session.last_frame)

    try:
        return session.expect(closed, "减益面板未随图标点击关闭。", timeout=1.8, delay=.15)
    except RuntimeError:
        if not debuff_panel_visible(session.last_frame):
            raise
        from farm_camera import field_tool_exit_point

        point = field_tool_exit_point(session.last_frame)
        if point is None or (point[0] <= 402 and 110 <= point[1] <= 255):
            raise
        session.tap(point)
        return session.expect(closed, "未复核到减益面板关闭。", timeout=2.5, delay=.15)


def _debuff_watch(session):
    day = datetime.now(_CHINA).date()
    watch = getattr(session, "_crop_debuff_watch", None)
    if watch is None:
        watch = _DebuffWatch(day, getattr(session, "crop_debuffs", {}),
                            getattr(session, "economic_crop_cycles", {}))
    elif watch.day != day:
        watch = _DebuffWatch(day, last_event=watch.last_event)
        session.wheat_debuff = None
    history = getattr(session, "service_history", None)
    key = getattr(session, "_crop_debuff_history_key", None)
    if history is not None and (key is None or key[1] != day):
        from farm_services import _account_key

        identity = _account_key(session)
        if identity is not None:
            key = (_DEBUFF_HISTORY_KEY, day, identity)
            # 本连接已经从箭头或事件得到判断时，以最新现场为准。
            if watch.badge_seen or watch.attempts_left:
                history[key] = watch
            else:
                watch = history.setdefault(key, watch)
            session._crop_debuff_history_key = key
    session._crop_debuff_watch = watch
    session.crop_debuffs = watch.effects
    session.economic_crop_cycles = watch.cycles
    return watch


def refresh_wheat_debuff(session, view):
    """新出现的箭头或事件弹窗才触发复核，操作过面板时通知调用者重扫。"""
    if view.screen != "map":
        return view, False
    now = monotonic()
    watch = _debuff_watch(session)
    popup = debuff_panel_visible(session.last_frame)
    control = _badge(session.last_frame)
    last_event = getattr(getattr(session, "recovery_actions", None), "last_crop_slow_event", None)
    new_event = last_event is not None and last_event > watch.last_event
    if new_event:
        watch.last_event = last_event
    if new_event or (control is not None and not watch.badge_seen):
        watch.attempts_left, watch.retry_at = 2, 0.0
    if control is not None:
        watch.badge_seen, watch.badge_missing_since = True, None
    elif not popup:
        if watch.badge_missing_since is None:
            watch.badge_missing_since = now
        elif now - watch.badge_missing_since >= _BADGE_ABSENCE_SECONDS:
            watch.badge_seen = False
    if not popup:
        if control is None or not watch.attempts_left or now < watch.retry_at:
            return view, False
    if watch.attempts_left:
        watch.attempts_left -= 1
        watch.retry_at = now + _READ_RETRY_SECONDS
    if not popup:
        session.tap(control)
        try:
            view = session.expect(lambda current: current.screen == "map" and
                                  debuff_panel_visible(session.last_frame),
                                  "未在减益图标后确认事件面板。", timeout=2.5, delay=.15)
        except RuntimeError:
            return session.inspect(), True
    first = read_growth_debuffs(session.last_frame)
    if first:
        session.wait(.14)
        view = session.inspect()
        second = read_growth_debuffs(session.last_frame)
        confirmed = set()
        read_at = monotonic()
        for crop, (percent, seconds) in second.items():
            other = first.get(crop)
            if other is None or percent != other[0] or abs(seconds - other[1]) > 60:
                continue
            previous = active_crop_debuff(session, crop, now=read_at)
            effect = watch.effects[crop] = WheatDebuff(percent, read_at + seconds)
            confirmed.add(crop)
            if crop == "wheat":
                session.wheat_debuff = effect
            if previous is None or previous.percent != percent:
                hours, minute = divmod(seconds // 60, 60)
                session.log(f"事件减益已复核：{_CROP_NAMES[crop]}成熟时间 +{percent}%，剩余{hours}小时{minute}分。")
        if confirmed == (first.keys() | second.keys()):
            watch.attempts_left = 0
    return close_debuff_panel(session, view), True


def active_crop_debuff(session, crop, *, now=None):
    """返回当前仍有效并已两帧核对的减益。"""
    crop = CROP_KEYS.get(crop, crop)
    effect = getattr(session, "crop_debuffs", {}).get(crop)
    if effect is None and crop == "wheat":
        effect = getattr(session, "wheat_debuff", None)
    return effect if effect is not None and effect.expires_at > (monotonic() if now is None else now) else None


def crop_base_growth_seconds(crop):
    crop = CROP_KEYS.get(crop, crop)
    return load_catalog()[_CROP_NAMES[crop]].seconds


def crop_period_source(session, crop, *, now=None):
    crop = CROP_KEYS.get(crop, crop)
    if observed_crop_cycle(session, crop, now=now) is not None:
        return "同条件播后倒计时"
    baseline = "配方目录基础周期"
    if active_crop_debuff(session, crop, now=now) is not None:
        return f"已核实减益按{baseline}推算"
    return baseline


def crop_growth_seconds(session, crop, *, now=None):
    """用已核对减益和近期同条件实测估算从现在播种的完整时长。"""
    crop = CROP_KEYS.get(crop, crop)
    now = monotonic() if now is None else now
    normal = crop_base_growth_seconds(crop)
    observed = observed_crop_cycle(session, crop, now=now)
    if observed is not None:
        return observed
    effect = active_crop_debuff(session, crop, now=now)
    if effect is None:
        return normal
    return (normal * (100 + effect.percent) + 99) // 100


def wheat_growth_seconds(session=None, *, now=None):
    """估算小麦复查时刻。活动结束后复查已种作物是否提前成熟。"""
    now = monotonic() if now is None else now
    effect = active_crop_debuff(session, "wheat", now=now)
    expected = crop_growth_seconds(session, "wheat", now=now)
    if effect is None:
        return expected
    return min(expected, ceil(effect.expires_at - now) + crop_base_growth_seconds("wheat"))


def observed_crop_cycle(session, crop, *, now=None):
    crop = CROP_KEYS.get(crop, crop)
    sample = getattr(session, "economic_crop_cycles", {}).get(crop)
    now = monotonic() if now is None else now
    effect = active_crop_debuff(session, crop, now=now)
    percent = effect.percent if effect is not None else None
    if sample is not None and sample.effect_percent == percent and now - sample.observed_at < max(30 * 60, sample.seconds):
        return sample.seconds
    return None


def cycle_probe_due(session, crop, *, now=None):
    crop = CROP_KEYS.get(crop, crop)
    sample = getattr(session, "economic_crop_cycles", {}).get(crop)
    now = monotonic() if now is None else now
    return observed_crop_cycle(session, crop, now=now) is None or now - sample.observed_at >= _CYCLE_PROBE_SECONDS


def record_crop_cycle(session, crop, remaining_seconds, sow_started, *, now=None):
    """记录刚播种的同一格倒计时。读取和手势的经过时间给出保守周期估计。"""
    crop = CROP_KEYS.get(crop, crop)
    now = monotonic() if now is None else now
    if remaining_seconds is None or remaining_seconds <= 0 or not 0 <= now - sow_started <= 45:
        return
    timings = getattr(session, "economic_crop_cycles", None)
    if timings is None:
        timings = session.economic_crop_cycles = {}
    effect = active_crop_debuff(session, crop, now=now)
    timings[crop] = CropCycle(ceil(remaining_seconds + now - sow_started), now, effect.percent if effect else None)


def net_coins_per_hour(name, cycle_seconds):
    """普通田直接出售的净额，按单格总占用时间换算。"""
    recipe = load_catalog()[name]
    return (MARKET_PRICES[name] * recipe.output - SEED_COSTS[name]) * 3600 / cycle_seconds


def choose_wheat_replacement(session, eligible):
    """仅在小麦减益已核实且净收益更低时，换成已支持收播的替代作物。"""
    recipes = load_catalog()
    wheat_seconds = crop_growth_seconds(session, "wheat")
    if wheat_seconds <= crop_base_growth_seconds("wheat"):
        return None

    wheat_rate = net_coins_per_hour(_WHEAT, wheat_seconds)
    allowed = set(eligible)
    options = [(net_coins_per_hour(name, crop_growth_seconds(session, key)), name, key)
               for name, key in CROP_KEYS.items() if name != _WHEAT and key in allowed
               and recipes[name].seconds and recipes[name].output]
    best = max(options, default=None)
    if best is None or best[0] <= wheat_rate:
        return None
    rate, name, crop = best
    return CropSwitch(crop, name, SEED_COSTS[name], rate, wheat_rate)
