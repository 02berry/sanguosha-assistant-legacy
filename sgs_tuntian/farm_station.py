"""驱动驿站收货、领取奖励、库存装车和发车复核，报价只读。"""

from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from math import hypot
import json
from pathlib import Path
import sqlite3
from time import time

import cv2
import numpy as np

from farm_station_price import read_quote

_ASSETS = Path(__file__).resolve().parent / "assets" / "vision"
_REGIONS = {
    "title": (128, 30, 211, 65),
    "close": (866, 59, 901, 93),
    "collect": (882, 461, 937, 521),
    "quick": (881, 369, 938, 434),
    "clock": (626, 121, 770, 157),
    "return_head": (714, 140, 803, 204),
}


@lru_cache(maxsize=len(_REGIONS))
def _template(name):
    path = _ASSETS / f"station_{name}.png"
    template = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if template is None:
        raise ValueError(f"驿站模板无法读取：{path.name}")
    return template


def _matches(frame, name, *, allow_dimmed=False, offset=0):
    x, y, right, bottom = _REGIONS[name]
    radius = 4
    search = frame[y + offset - radius:bottom + offset + radius, x - radius:right + radius]
    target = _template(name)
    result = cv2.matchTemplate(search, target, cv2.TM_CCOEFF_NORMED)
    _, confidence, _, (left, top) = cv2.minMaxLoc(result)
    height, width = target.shape[:2]
    patch = search[top:top + height, left:left + width]
    # 禁用或被弹窗压暗的按钮保留图案，但实际颜色会变化。
    mean_color_error = cv2.absdiff(patch, target).mean()
    return confidence >= 0.92 and (allow_dimmed or mean_color_error <= 14)


_BADGE_YY, _BADGE_XX = np.ogrid[-12:13, -12:13]
_BADGE_RADIUS = _BADGE_XX ** 2 + _BADGE_YY ** 2
_BADGE_RING = (48 <= _BADGE_RADIUS) & (_BADGE_RADIUS <= 121)
_BADGE_CORE = _BADGE_RADIUS <= 55


def station_arrival(frame):
    """核对驿站角标的绿环和内部浅色勾或数字。"""
    if frame is None or frame.shape[:2] != (540, 960):
        return False
    patch = cv2.cvtColor(frame[447:476, 823:852], cv2.COLOR_BGR2HSV)
    green = cv2.inRange(patch, (38, 110, 145), (48, 255, 255)) > 0
    stroke = (patch[:, :, 1] < 105) & (patch[:, :, 2] > 205)
    for dy in range(5):
        for dx in range(5):
            area = np.s_[dy:dy + 25, dx:dx + 25]
            if green[area][_BADGE_RING].mean() >= .94 and np.count_nonzero(stroke[area][_BADGE_CORE]) >= 8:
                return True
    return False


_CARGO_X = (312, 417, 522, 627, 732)
_ROWS = (0, 150, 300)
_QUICK_LOAD_DISABLED = object()


def _cargo_rows(frame):
    # 同一货车可能在上、中、下三行。以五个箱口一致的橙色和长度确认车列。
    for offset in _ROWS:
        found = 0
        for x in _CARGO_X:
            rgb = frame[95+offset:105+offset, x-28:x+28]
            hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
            orange = cv2.inRange(hsv, (11, 98, 106), (26, 255, 255))
            found += np.count_nonzero(orange) / orange.size >= .55
        if found == len(_CARGO_X):
            yield offset


def _cargo_glyph(frame, x, offset):
    hsv = cv2.cvtColor(frame[140+offset:160+offset, x-3:x+38], cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (35, 70, 95), (80, 255, 255))


def _inventory_sufficient(frame):
    rows = tuple(_cargo_rows(frame))
    return bool(rows) and all(np.count_nonzero(_cargo_glyph(frame, x, offset)) >= 65
                              for offset in rows for x in _CARGO_X)


def station_state(frame):
    if frame is None or frame.shape[:2] != (540, 960):
        return None
    if not (_matches(frame, "title") and _matches(frame, "close")):
        return None
    if _matches(frame, "collect"):
        return "receive"
    if _matches(frame, "quick"):
        return "load" if _inventory_sufficient(frame) else "shortage"
    if any(_cargo_rows(frame)):
        return "shortage"
    if any(_matches(frame, "clock", offset=offset) for offset in _ROWS):
        return "travelling"
    return "idle"



@dataclass(frozen=True)
class VehicleManifest:
    vehicle_id: str
    row_offset: int
    requested: dict[str, int]
    recognized_slots: int
    total_slots: int


@dataclass(frozen=True)
class StationDemand:
    requested: dict[str, int]
    recognized_slots: int
    total_slots: int = 5
    vehicles: tuple[VehicleManifest, ...] = ()


_GAME_TIME = timezone(timedelta(hours=8))
_SCHEDULE_TABLE = """
CREATE TABLE IF NOT EXISTS station_eta_state (
    account TEXT PRIMARY KEY, observed_at REAL NOT NULL,
    verified INTEGER NOT NULL, waiting INTEGER NOT NULL,
    demand_json TEXT, etas_json TEXT NOT NULL
)
"""


def station_account(session):
    """定向经营按本次会话恢复驿站状态。"""
    from farm_daily_chests import map_account

    profile = getattr(session.emulator, "account_profile", None)
    if getattr(profile, "registered", False) is True:
        return profile.account
    return map_account(session.last_frame, getattr(session.emulator, "_package", ""))


def _schedule_connection(session):
    from farm_capacity import default_database

    path = Path(getattr(session, "capacity_database", None) or default_database())
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=1)
    connection.execute(_SCHEDULE_TABLE)
    return connection


def restore_station_schedule(session, account):
    """跨连接换算已记录的返程时间，复用同账号核实过的货单。"""
    if account is None:
        return
    try:
        with closing(_schedule_connection(session)) as connection:
            row = connection.execute(
                "SELECT verified,waiting,demand_json,etas_json FROM station_eta_state WHERE account=?",
                (account,),
            ).fetchone()
        if row is None:
            return
        verified, waiting, raw_demand, raw_etas = row
        session.station_etas = {
            int(index): (name, float(at)) for index, (name, at) in json.loads(raw_etas).items()
        }
        if verified and getattr(session, "station_manifest_verified", None) is None:
            details = json.loads(raw_demand) if raw_demand is not None else None
            if details is not None:
                details["vehicles"] = tuple(VehicleManifest(**row) for row in details["vehicles"])
            session.station_demand = StationDemand(**details) if details is not None else None
            session.station_waiting = bool(waiting)
            session.station_manifest_verified = True
    except (OSError, sqlite3.Error, TypeError, ValueError, KeyError) as error:
        session.log(f"驿站以本次画面为准，旧的返程记录暂不可用。{error}")


def _record_station_schedule(session, account):
    from farm_capacity import station_countdown

    frame = session.last_frame
    old = getattr(session, "station_etas", {})
    new = {}
    observed_at = time()
    at_station = set(_return_rows(frame)) | set(_cargo_rows(frame))
    for index, offset in enumerate(_ROWS, 1):
        if offset in at_station:
            continue
        reading = station_countdown(frame, offset)
        if reading is None:
            # 同账号未过期的估计可保留。未知或过期只影响观察提示，不触发开门。
            if index in old and old[index][1] >= observed_at:
                new[index] = old[index]
            continue
        destination, seconds = reading
        new[index] = destination, observed_at + seconds
        if (index not in old or old[index][0] != destination
                or abs(old[index][1] - new[index][1]) >= 90):
            eta = datetime.fromtimestamp(new[index][1], _GAME_TIME).strftime("%H:%M:%S")
            session.log(f"驿站第{index}行将从{destination}返回，预计{eta}。到点只留意地图到站标志。")
    session.station_etas = new
    if account is None:
        return
    demand = getattr(session, "station_demand", None)
    try:
        with closing(_schedule_connection(session)) as connection, connection:
            connection.execute("""
                INSERT INTO station_eta_state VALUES (?,?,?,?,?,?)
                ON CONFLICT(account) DO UPDATE SET
                  observed_at=excluded.observed_at,verified=excluded.verified,waiting=excluded.waiting,
                  demand_json=excluded.demand_json,etas_json=excluded.etas_json
            """, (account, observed_at, int(bool(getattr(session, "station_manifest_verified", False))),
                  int(bool(getattr(session, "station_waiting", False))),
                  json.dumps(asdict(demand), ensure_ascii=False) if demand is not None else None,
                  json.dumps(new, ensure_ascii=False)))
    except (OSError, sqlite3.Error) as error:
        session.log(f"驿站返程记录暂未存盘，本次继续观察地图标志。{error}")


def watch_station_eta(session):
    """倒计时到点只改变日志状态，入口始终由地图到站标志触发。"""
    if getattr(session, "station_etas", None):
        now = time()
        reported = getattr(session, "_station_eta_reported", {})
        session._station_eta_reported = reported
        for row, (place, at) in session.station_etas.items():
            if now >= at and reported.get(row) != at:
                reported[row] = at
                session.log(f"驿站第{row}行从{place}返程的预计时间已到，继续等待地图到站标志。")


def _return_rows(frame):
    return tuple(offset for offset in _ROWS if _matches(frame, "return_head", offset=offset))


@lru_cache(maxsize=1)
def _cargo_assets():
    metadata = json.loads((_ASSETS / "station_cargo_catalog.json").read_text(encoding="utf-8"))
    def read(filename, mode):
        return cv2.imdecode(np.fromfile(_ASSETS / filename, dtype=np.uint8), mode)

    icons = read("station_cargo_catalog.png", cv2.IMREAD_COLOR)
    counts = [(n, read(name, cv2.IMREAD_GRAYSCALE)) for n, name in metadata["count_samples"]]
    return tuple(zip(metadata["names"], np.split(icons, len(metadata["names"]), axis=1))), counts


def _local_cargo_match(frame, name, x, row, rect, threshold):
    left, top, right, bottom = rect
    patch = frame[row + top - 2:row + bottom + 2, x + left - 2:x + right + 2]
    return cv2.matchTemplate(patch, _template(name), cv2.TM_CCOEFF_NORMED).max() >= threshold


def read_station_demand(frame):
    """只记已识别的货箱，未读出的箱子不能当成没有运输需求。"""
    if station_state(frame) not in ("load", "shortage"):
        return None
    icons, counts = _cargo_assets()
    rows = tuple(_cargo_rows(frame))
    vehicles = []
    for offset in rows:
        names = Counter()
        recognized = 0
        for x in _CARGO_X:
            # 已装车的绿勾不再消耗仓库。缺料的灰白字用实拍图标和数量共同核实。
            if _local_cargo_match(frame, "cargo_loaded", x, offset, (-23, 119, 23, 159), .94):
                recognized += 1
                continue
            if (_local_cargo_match(frame, "cargo_peach_wine", x, offset, (-19, 115, 14, 139), .95)
                    and _local_cargo_match(frame, "cargo_unmet_three", x, offset, (7, 142, 33, 157), .95)):
                names["蜜桃引"] += 3
                recognized += 1
                continue
            region = frame[105+offset:147+offset, x-25:x+26]
            scores = sorted((float(cv2.matchTemplate(region, icon, cv2.TM_CCOEFF_NORMED).max()), name)
                            for name, icon in icons)
            score, name = scores[-1]
            if score < .92 or score - scores[-2][0] < .09:
                continue
            mask = _cargo_glyph(frame, x, offset)
            visible = cv2.findNonZero(mask)
            if visible is None:
                continue
            left, top, width, height = cv2.boundingRect(visible)
            glyph = mask[top:top+height, left:left+width]
            ranked = {}
            for n, icon in counts:
                if abs(glyph.shape[1] - icon.shape[1]) > 2:
                    continue
                scaled = cv2.resize(glyph, (icon.shape[1], icon.shape[0]))
                ranked[n] = min(ranked.get(n, float("inf")), cv2.absdiff(scaled, icon).mean())
            matches = sorted((error, n) for n, error in ranked.items())
            if matches and matches[0][0] <= 30 and (len(matches) == 1 or matches[1][0] - matches[0][0] >= 17):
                names[name] += matches[0][1]
                recognized += 1
        vehicles.append(VehicleManifest(f"row:{offset // 150 + 1}", offset, dict(names), recognized, len(_CARGO_X)))
    aggregate = Counter()
    for row in vehicles:
        aggregate.update(row.requested)
    total = len(vehicles) * len(_CARGO_X) or len(_CARGO_X)
    return StationDemand(dict(aggregate), sum(row.recognized_slots for row in vehicles), total, tuple(vehicles))


def station_badge_value(frame):
    """数字1有实拍模板。其他绿标仍触发到站，待带数字样本确认含义。"""
    if not station_arrival(frame):
        return None
    path = _ASSETS / "station_badge_one.png"
    if not path.is_file():
        return None
    patch = frame[455:469, 832:843]
    icon = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if icon is not None and cv2.absdiff(patch, icon).mean() <= 9:
        return 1
    return None


def _expect_station(session, allowed, message):
    # FarmSession 同时处理雷电失焦、停止事件以及连续两帧确认。
    session.expect(lambda _: station_state(session.last_frame) in allowed, message)
    return station_state(session.last_frame)


def _load_result(frame):
    normal = station_state(frame)
    if normal is not None:
        return normal
    if frame is not None and frame.shape[:2] == (540, 960) and all(
        _matches(frame, name, allow_dimmed=True) for name in ("title", "close")
    ):
        return "quote"
    return None


def _expect_load_result(session, message):
    session.expect(lambda _: _load_result(session.last_frame) is not None, message)
    return _load_result(session.last_frame)


def _same_control(first, second):
    return first is not None and second is not None and hypot(first[0] - second[0], first[1] - second[1]) <= 5


def station_purchase_cancel(frame):
    """驿站可能弹出通用购买道具窗口，仅返回核实到的关闭按钮。"""
    if _load_result(frame) != "quote":
        return None
    from farm_workshop import workshop_shortage

    return workshop_shortage(frame)


def dismiss_station_purchase(session):
    first = station_purchase_cancel(session.last_frame)
    if first is None:
        return None
    session.expect(lambda _: _same_control(first, station_purchase_cancel(session.last_frame)),
                   "驿站补货窗口的关闭按钮未连续核实。", timeout=2.5)
    session.tap(first)
    status = _expect_station(session, {"shortage", "load", "travelling", "idle", "receive"},
                             "关闭购买道具提示后未确认回到驿站。")
    session.station_checked_current_shortage = status in ("shortage", "load")
    session.log("驿站缺料提示已关闭，余车留待补货。")
    return status


def _quoted_refill(session):
    if (status := dismiss_station_purchase(session)) is not None:
        return status
    first = read_quote(session.last_frame, scale=2.0)
    session.expect(lambda _: _load_result(session.last_frame) == "quote", "复核驿站报价时弹窗已变化。")
    second = read_quote(session.last_frame, scale=2.2)
    eligible = (
        first.price is not None and first.price == second.price and 1 <= first.price <= 299
        and _same_control(first.confirm, second.confirm) and _same_control(first.cancel, second.cancel)
    )
    if not _same_control(first.cancel, second.cancel):
        raise RuntimeError("驿站已经进入补单报价，但取消按钮暂时未确认。")
    session.tap(second.cancel)
    status = _expect_station(
        session, {"shortage", "load", "travelling", "idle", "receive"}, "驿站取消补单后未确认回到装车页。",
    )
    if eligible:
        session.log(f"驿站补料需{second.price}元宝，保留待装车辆，等自产物料。")
    else:
        session.log("驿站补料报价待复核，已退出报价。")
    return status


def _receive_waiting(session, status, snapshot):
    from farm_services import facility_should_yield
    from farm_telemetry import checkpoint, record_action

    for _ in _ROWS:
        if status != "receive" or facility_should_yield(session):
            break
        session.station_visit_had_receive = True
        before = session.last_frame.copy()
        waiting = set(_return_rows(before))
        marker = checkpoint(session)
        session.tap((910, 490))

        def progressed(_):
            state = station_state(session.last_frame)
            if state is None:
                return False
            if state != "receive":
                return True
            current = set(_return_rows(session.last_frame))
            return len(current) < len(waiting)

        session.expect(progressed, "一键收货后未核实车辆变化，保留余车待复查。", timeout=5)
        status = station_state(session.last_frame)
        remaining = set(_return_rows(session.last_frame))
        collected = sorted(waiting - remaining) if remaining <= waiting else None
        record_action(session, "station_receive", quantity=len(collected) if collected else None,
                      unit="vehicles", before=before, after=session.last_frame, since=marker,
                      confidence="verified" if collected else "pending",
                      evidence={"received_rows": collected, "before_rows": sorted(waiting),
                                "remaining_rows": sorted(remaining)})
        if collected:
            from farm_daily_chests import note_progress

            note_progress(session, "station")
            session.log(f"驿站一键收货已核对{len(collected)}辆，继续检查是否还有车辆。")
        else:
            session.log("驿站收货按钮状态已变化，车辆数量待核实。")
        snapshot(f"03_received_{status}")
        if waiting and not remaining and status == "receive":
            # 到站车辆行已经清空，按钮图案可能延迟变灰。先等界面更新，避免空点并重复记账。
            def settled(_):
                current = station_state(session.last_frame)
                return current is not None and (current != "receive"
                                                or bool(set(_return_rows(session.last_frame)) - waiting))

            session.expect(settled, "已收车辆行清空，收货按钮仍在刷新，稍后复查余车。", timeout=3)
            status = station_state(session.last_frame)
    return status


def _publish_station(session, status):
    session.station_panel_status = status
    previous = getattr(session, "station_demand", None)
    if status in ("shortage", "load", "receive"):
        session.station_demand = read_station_demand(session.last_frame)
        demand = session.station_demand
        # 待收车辆的下一张货单还未显露，已识别的其他车单只能作为部分保留量。
        session.station_manifest_verified = (
            status != "receive" and demand is not None and demand.recognized_slots == demand.total_slots
        )
        if demand is not None and demand != previous:
            from dataclasses import asdict
            from farm_telemetry import record_action

            record_action(session, "station_manifest", quantity=len(demand.vehicles) or None, unit="vehicles",
                          after=session.last_frame, confidence="verified" if session.station_manifest_verified else "pending",
                          extra={"vehicles": [asdict(row) for row in demand.vehicles]})
            for row in demand.vehicles:
                session.log(f"驿站第{row.row_offset // 150 + 1}行货单识别{row.recognized_slots}/{row.total_slots}箱。")
    elif status == "travelling":
        session.station_manifest_verified = True
        session.station_demand = None
    else:
        session.station_manifest_verified = False
        session.station_demand = None
    session.station_waiting = status in ("shortage", "load", "receive")
    session.station_manifest_recheck = not session.station_manifest_verified
    from farm_capacity import observe_station

    observe_station(session, session.last_frame, status, session.station_demand)


def _quick_load(session, status):
    from farm_orchard_shop import read_ingots
    from farm_telemetry import checkpoint, record_action

    history = getattr(session, "service_history", None)
    if getattr(session, "station_quick_disabled", False) or history is not None and _QUICK_LOAD_DISABLED in history:
        return status
    manifest = getattr(session, "station_demand", None)
    if status not in ("load", "shortage") or not _matches(session.last_frame, "quick"):
        session.log("驿站当前未核实可用的快速装载按钮，保留待补货车辆。")
        return status
    before = session.last_frame.copy()
    waiting = tuple(_cargo_rows(before)) or tuple(offset for offset in _ROWS
                                                   if not _matches(before, "clock", offset=offset))
    rows = {row.row_offset: row for row in manifest.vehicles} if manifest else {}
    if not waiting:
        return status
    marker = checkpoint(session)
    session.log("驿站点击快速装载，优先使用现有库存。")
    session.tap((910, 399))
    session.wait(0.55)
    status = _expect_load_result(session, "驿站快速装载后没有确认车辆或报价界面。")
    if status == "quote":
        status = _quoted_refill(session)
    after = session.last_frame
    previous, current = read_ingots(before), read_ingots(after)
    if previous is not None and current is not None and current < previous:
        session.station_quick_disabled = True
        if history is not None:
            history[_QUICK_LOAD_DISABLED] = True
        raise RuntimeError("驿站操作后元宝余额异常减少，暂停后续自动装载。")
    travelled = tuple(offset for offset in waiting if _matches(after, "clock", offset=offset))
    if travelled:
        from farm_daily_chests import note_progress

        note_progress(session, "station")
        dispatched = Counter()
        for offset in travelled:
            if offset in rows:
                dispatched.update(rows[offset].requested)
        record_action(session, "station_dispatch", quantity=len(travelled), unit="vehicles",
                      before=before, after=after, since=marker, extra={"manifest": dict(dispatched)},
                      evidence={"vehicle_ids": [rows[offset].vehicle_id for offset in travelled if offset in rows],
                                "departed_rows": [offset // 150 + 1 for offset in travelled]})
        stock = getattr(session, "supply_stock", {})
        for offset in travelled:
            row = rows.get(offset)
            if row is None or row.recognized_slots < row.total_slots:
                stock.clear()
                break
            for item in row.requested:
                stock.pop(item, None)
        session.log(f"驿站确认{len(travelled)}辆车已用现有库存发车，重新核对补货需求。")
        # 发车改写库存，后续可确认的观测重新填入。
        session.station_stock_changed = True
        session.inventory_recheck = True
    else:
        session.log("驿站没有核对到车辆发车回执，保留待装车辆。")
    return status


def run_station(session, view, *, check_chests=False):
    """在地图上看到到站后收货，优先从现有库存装车。"""
    if view.screen != "map" or not (check_chests or station_arrival(session.last_frame) or getattr(session, "station_waiting", False)):
        return view
    session.station_checked_current_shortage = False
    from farm_daily_chests import bind_chests
    from farm_services import facility_should_yield

    account = station_account(session)
    if not hasattr(session, "station_etas"):
        restore_station_schedule(session, account)
    chests = bind_chests(session, "station", map_visible=True) if check_chests else None

    def snapshot(phase):
        trace = getattr(session, "station_trace", None)
        if trace is not None:
            trace(phase, session.last_frame)

    snapshot("01_map_before")
    point = session.vision._find(session.last_frame, "map_station_button", (775, 453, 855, 525), .87)
    if point is None:
        from farm_native_raster import find_sprite

        candidate = find_sprite(session.last_frame, "ctl_map_station", (775, 447, 859, 531),
                                (.68, .70, .71, .72, .73, .74, .76), .91, opacity=210, saturation=35)
        if candidate is None:
            raise RuntimeError("地图上未确认驿站入口。")
        point = candidate[1]
    if station_arrival(session.last_frame):
        badge = station_badge_value(session.last_frame)
        session.station_manifest_verified = False
        session.log(f"驿站已识别到站标志，计数{badge}。" if badge is not None else
                    "驿站角标无可核数字，进站核实是否有到站车辆。")
    session.tap(point)
    status = _expect_station(
        session, {"receive", "load", "shortage", "travelling", "idle"}, "未识别到驿站页面。"
    )
    snapshot(f"02_open_{status}")
    came_to_receive = status == "receive"
    status = _receive_waiting(session, status, snapshot)
    if came_to_receive and status == "idle":
        # 奖励动画结束前，收货按钮可能先消失，装载按钮稍后才出现。
        try:
            session.expect(lambda _: station_state(session.last_frame) in ("load", "shortage", "travelling"),
                           "收货后的装载栏仍在刷新。", timeout=3.5)
        except RuntimeError as error:
            if type(error) is not RuntimeError or station_state(session.last_frame) is None:
                raise
        status = station_state(session.last_frame)
    _publish_station(session, status)
    loaded = status in ("load", "shortage")
    if loaded and not facility_should_yield(session):
        status = _quick_load(session, status)
        snapshot(f"04_after_load_{status}")
    if chests is not None and not facility_should_yield(session) and chests.should_check():
        from farm_bulletin import claim_goal_chests

        view = session.inspect()
        claim_goal_chests(session, view, inspect_host=lambda frame: station_state(frame) is not None,
                          chest_points=((55, 389), (55, 467)), daily=chests, station=True)
        status = _expect_station(
            session, {"load", "shortage", "travelling", "idle", "receive"},
            "驿站领奖后未确认当前页。",
        )
    status = _receive_waiting(session, status, snapshot) if status == "receive" else status
    if not loaded and status in ("load", "shortage") and not facility_should_yield(session):
        _publish_station(session, status)
        status = _quick_load(session, status)
    snapshot(f"05_end_{status}")
    _publish_station(session, status)
    _record_station_schedule(session, account)
    session.station_resume_after_orchard = (facility_should_yield(session) and status in ("receive", "load", "shortage"))

    session.tap((883, 75))
    view = session.expect(lambda current: current.screen == "map", "退出驿站后未识别到屯田地图。")
    session.station_visit_completed_panel = True
    return view

