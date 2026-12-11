"""根据当前游戏画面从活动入口进入屯田。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import numpy as np

from capture import CaptureError
from farm_interruptions import inspect_interruption
from farm_recovery_actions import INTERRUPTION_SCREENS, for_emulator
from farm_vision import FarmVision


_ASSETS = Path(__file__).with_name("assets") / "entry"
_READY = "map"
_POLL = 0.35
_ACTIVITY_SWIPE = (772, 263, 267, 263, 490)
_ACTIVITY_BACK_SWIPE = (267, 263, 772, 263, 490)
_MAX_ACTIVITY_SWIPES = 10


@dataclass(frozen=True)
class Reference:
    name: str
    roi: tuple[int, int, int, int]
    threshold: float
    offset: tuple[int, int] = (0, 0)


@dataclass(frozen=True)
class EntryPage:
    name: str
    action: str
    anchors: tuple[Reference, ...]
    button: Reference


_START = EntryPage(
    "开始游戏", "进入已登录账号",
    (Reference("entry_offline", (869, 2, 960, 88), .88),),
    Reference("entry_start_button", (665, 217, 931, 454), .83),
)
_NOTICE = EntryPage(
    "开屏公告", "关闭已识别的活动公告",
    (Reference("entry_notice_heading", (228, 19, 735, 176), .86),),
    Reference("entry_notice_leave", (881, 0, 960, 85), .88),
)
_ROUTE = (
    EntryPage(
        "大厅", "打开活动场",
        (
            Reference("lobby_classic", (161, 384, 281, 438), 0.91),
            Reference("lobby_ranked", (416, 382, 548, 438), 0.91),
        ),
        Reference("lobby_activity_button", (585, 380, 697, 434), 0.92, (6, -1)),
    ),
    EntryPage(
        "活动场", "打开屯田",
        (
            Reference("activity_return", (890, 2, 958, 74), 0.88),
            Reference("activity_gold_ribbon", (69, 114, 893, 166), 0.90),
        ),
        Reference("activity_tuntian_button", (69, 272, 891, 391), 0.93, (41, -23)),
    ),
)
_LOBBY_NEW = EntryPage(
    "大厅", "打开活动场",
    (
        Reference("lobby_new_classic", (142, 376, 263, 431), .90),
        Reference("lobby_new_ranked", (300, 376, 420, 433), .90),
    ),
    Reference("lobby_new_activity", (699, 378, 844, 436), .90),
)


_ACTIVITY_FORWARD = EntryPage(
    "活动场", "向右翻页查找屯田",
    (Reference("activity_return", (890, 2, 958, 74), 0.92),
     Reference("activity_carousel_ribbon", (69, 114, 893, 170), 0.92)),
    Reference("activity_next", (933, 238, 960, 300), 0.93),
)
_ACTIVITY_PREVIOUS = Reference("activity_previous", (0, 238, 27, 300), .93)
_ACTIVITY_RETURN_CORE = Reference("activity_return_core", (890, 16, 958, 74), .92)
_ACTIVITY_CROWN = Reference("activity_carousel_crown", (55, 103, 917, 136), .91)
_DIRECT_FARM = EntryPage(
    "大厅", "通过屯田快捷入口进入地图",
    (Reference("lobby_farm_classic", (118, 375, 273, 433), .92),
     Reference("lobby_farm_ranked", (295, 372, 422, 436), .92)),
    Reference("lobby_farm_shortcut", (2, 288, 71, 367), .80),
)


def _carousel_forward(screen, point):
    return screen == _ACTIVITY_FORWARD.name and point is not None and point[0] >= 933


def _carousel_arrow(screen, point):
    return _carousel_forward(screen, point) or (
        screen == _ACTIVITY_FORWARD.name and point is not None and point[0] < 27)


def _activity_cards(frame):
    # 卡片条的中部排除头像、活动名称光效和右侧翻页箭头。
    return frame[169:405, 71:892].copy()


class EntryVision:
    def __init__(self):
        self.farm = FarmVision()
        self.templates = {}
        references = [reference for page in (_NOTICE, _START, *_ROUTE, _LOBBY_NEW, _ACTIVITY_FORWARD, _DIRECT_FARM)
                      for reference in (*page.anchors, page.button)]
        for reference in (*references, _ACTIVITY_CROWN):
            if reference.name not in self.templates:
                asset = _ASSETS / f"{reference.name}.png"
                image = cv2.imdecode(np.fromfile(asset, dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise RuntimeError(f"自动进入屯田模板无法读取。{reference.name}")
                self.templates[reference.name] = image
        self.templates[_ACTIVITY_PREVIOUS.name] = cv2.flip(self.templates[_ACTIVITY_FORWARD.button.name], 1)
        # 顶部跑马灯会盖到返回按钮的上沿，保留独立可见的中下部。
        self.templates[_ACTIVITY_RETURN_CORE.name] = self.templates["activity_return"][12:]

    def match(self, frame, reference):
        image = self.templates[reference.name]
        left, top, right, bottom = reference.roi
        area = frame[top:bottom, left:right]
        height, width = image.shape[:2]
        if area.shape[0] < height or area.shape[1] < width:
            return None
        responses = cv2.matchTemplate(area, image, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(responses)
        if score < reference.threshold:
            return None
        dx, dy = reference.offset
        return left + x + width // 2 + dx, top + y + height // 2 + dy

    def inspect(self, frame):
        if frame.shape[:2] != (540, 960):
            return None, None
        if (interruption := inspect_interruption(frame)) is not None:
            if interruption.kind == "build_catalog":
                from farm_growth import _guided_site
                if _guided_site(frame, self.farm):
                    return _READY, None
            return interruption.kind, interruption.point
        for page in (_NOTICE, _START, _DIRECT_FARM, _ROUTE[0], _LOBBY_NEW):
            if all(self.match(frame, anchor) for anchor in page.anchors) and (
                point := self.match(frame, page.button)
            ) is not None:
                return page.name, point
        activity = _ROUTE[-1]
        if self.match(frame, _ACTIVITY_RETURN_CORE) or self.match(frame, activity.anchors[0]):
            left = self.match(frame, _ACTIVITY_PREVIOUS)
            right = self.match(frame, _ACTIVITY_FORWARD.button)
            witness = (self.match(frame, activity.anchors[1]) or self.match(frame, _ACTIVITY_CROWN)
                       or self.match(frame, _ACTIVITY_FORWARD.anchors[1]) or (left and right))
            if witness:
                # 同时看到翻页箭头时也要先识别屯田卡片本身，避免从当前入口旁划过去。
                point = self.match(frame, activity.button) or right or left
                if point is not None:
                    return activity.name, point
        view = self.farm._inspect(frame, check_interruptions=False)
        if view.screen == _READY:
            return _READY, None
        from farm_growth import growth_scene
        if growth_scene(frame, view, self.farm):
            return _READY, None
        return None, None


def _stable_page(emulator, stop, vision, accepted, seconds, *, log, previous_cards=None):
    until = time.monotonic() + seconds
    recovery_deadline = until + 18
    actions = for_emulator(emulator)
    candidate = None
    candidate_cards = None
    while not stop.is_set() and time.monotonic() < until:
        cards = None
        try:
            frame = emulator.frame()
            current = vision.inspect(frame)
            if previous_cards is not None and current[0] == _ACTIVITY_FORWARD.name:
                cards = _activity_cards(frame)
                changed = cv2.absdiff(previous_cards, cards).max(axis=2)
                if np.mean(changed > 28) < .09:
                    current = (None, None)
        except CaptureError:
            current = (None, None)
        if current[0] in INTERRUPTION_SCREENS:
            grace = actions.confirm_interruption(
                *current, emulator, stop, log, allow_reconnect=getattr(emulator, "auto_entry", True),
            )
            if grace:
                until = max(until, min(time.monotonic() + grace, recovery_deadline))
                if current[0] == "idle_disconnect":
                    # 重连可能恢复原地，也可能回到开始页或大厅。以稳定新画面重新选路。
                    accepted = (_START.name, _NOTICE.name, *(page.name for page in _ROUTE), _READY)
            candidate = None
            candidate_cards = None
            stop.wait(_POLL)
            continue
        actions.clear_candidate()
        if current[0] in accepted:
            stationary = cards is None or (candidate_cards is not None and
                         np.mean(cv2.absdiff(candidate_cards, cards).max(axis=2) > 28) <= .025)
            if current == candidate and stationary:
                return current
            candidate, candidate_cards = current, cards
        else:
            candidate, candidate_cards = None, None
        stop.wait(_POLL)
    return None, None


def ensure_tuntian(emulator, stop, log, *, startup_timeout=15):
    """只点击当前已确认页面上通往下一页的入口。"""
    vision = EntryVision()
    order = [page.name for page in (_START, *_ROUTE)] + [_READY]
    pages = {page.name: page for page in (_NOTICE, _START, *_ROUTE)}
    screen, point = _stable_page(emulator, stop, vision, (*order, _NOTICE.name), startup_timeout, log=log)
    visits = {}
    paging_left = False
    swipes = 0
    while not stop.is_set():
        if screen == _READY:
            log("已识别屯田地图。")
            return True
        if screen is None:
            raise RuntimeError("未确认三国杀大厅、活动场或屯田地图。")
        paging = _carousel_arrow(screen, point)
        if not paging:
            visits[screen] = visits.get(screen, 0) + 1
            if visits[screen] > 2:
                raise RuntimeError(f"进入屯田时反复回到{screen}，等待页面变化。")
        page = (_ACTIVITY_FORWARD if paging else _DIRECT_FARM
                if screen == "大厅" and point[0] < 72 else pages[screen])
        previous_cards = None
        if paging:
            # 先查右侧。到右端后连续回查左侧，避免在相邻两页之间来回切换。
            if swipes >= _MAX_ACTIVITY_SWIPES:
                raise RuntimeError("活动场翻页已达核对上限，未确认屯田入口。")
            frame = emulator.frame()
            if vision.inspect(frame) != (screen, point):
                raise RuntimeError("活动场翻页箭头发生变化，等待重新识别。")
            paging_left = paging_left or not _carousel_forward(screen, point)
            if paging_left and vision.match(frame, _ACTIVITY_PREVIOUS) is None:
                raise RuntimeError("活动场已核对到左端，未找到屯田入口。")
            previous_cards = _activity_cards(frame)
        action = "向左翻页查找屯田" if paging and paging_left else page.action
        log(f"从{page.name}{action}。")
        if stop.is_set():
            return False
        if paging:
            # 侧箭头提示卡片可滚动。卡片条由实机确认使用横划翻页。
            emulator.swipe(*(_ACTIVITY_BACK_SWIPE if paging_left else _ACTIVITY_SWIPE))
            swipes += 1
        else:
            emulator.tap(*point)
        next_screens = (screen, _READY) if paging else (
            order[1:] if screen == _NOTICE.name else order[order.index(screen) + 1:])
        if screen in (_START.name, "大厅"):
            next_screens = (*next_screens, _NOTICE.name)
        screen, point = _stable_page(emulator, stop, vision, next_screens, 30 if screen == _START.name else 22,
                                     log=log, previous_cards=previous_cards)
        if screen is None and not stop.is_set():
            raise RuntimeError("点击活动入口后未确认下一页，已停止。")
    return False

def return_to_farm_entrance(session, view):
    """实机镜头离开图集时，经活动场重新进入屯田，恢复游戏默认视角。"""
    if view.screen != "map":
        raise RuntimeError("只在确认屯田主地图时重置视角。")
    if not getattr(session.emulator, "auto_entry", True):
        raise RuntimeError("自动恢复屯田已关闭，留在地图内复查镜头。")
    point = session.vision._find(session.last_frame, "map_back", (883, 11, 951, 67), 0.85)
    if point is None:
        raise RuntimeError("当前未看到屯田返回按钮，无法恢复入口视角。")
    session.wait(0)
    for_emulator(session.emulator).reserve_navigation_reentry()
    session.log("地图内定位未恢复，尝试重新进屯田找回镜头。")
    session.tap(point)
    vision = EntryVision()
    pages = {page.name for page in _ROUTE}
    screen, _ = _stable_page(session.emulator, session.stop, vision, pages, 8, log=session.log)
    if screen == _READY:
        return session.expect(lambda current: current.screen == "map", "重新连接后等待屯田地图。")
    if screen is None:
        raise RuntimeError("离开屯田后未确认活动场或大厅。")
    if not ensure_tuntian(session.emulator, session.stop, session.log):
        session.wait(0)
        raise RuntimeError("未重新进入屯田。")
    return session.expect(lambda current: current.screen == "map", "重新进场后没有确认农场画面。")
