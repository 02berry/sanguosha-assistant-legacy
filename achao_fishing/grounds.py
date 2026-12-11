"""识别钓场选择界面，并在选择目标场地时逐步导航。"""

from dataclasses import dataclass

from vision import Vision


_IDS = {
    "山间小湖": 1,
    "富春江畔": 2,
    "云梦泽": 3,
    "巨野泽": 4,
    "大陆泽": 5,
    "雷夏泽": 6,
    "孟渚泽": 7,
    "屯田钓台": 201,
}
GROUND_NAMES = tuple(_IDS)
_TAB_POINTS = {"sihai": (193, 68), "tuntian": (371, 68)}
_OPEN_MAP = (889, 306)
_BACK = (873, 52)
_BAIT_DISMISS = (697, 270)


@dataclass(frozen=True)
class GroundCard:
    name: str
    state: str
    point: tuple[int, int]


@dataclass(frozen=True)
class GroundObservation:
    kind: str
    tab: str | None = None
    current: str | None = None
    cards: tuple[GroundCard, ...] = ()


@dataclass(frozen=True)
class GroundAction:
    kind: str
    point: tuple[int, int] | None = None
    message: str = ""
    end: tuple[int, int] | None = None


class GroundVision:
    def __init__(self, vision=None):
        self.vision = vision or Vision()

    def _cards(self, names):
        v = self.vision
        region = (100, 395, 859, 438)
        matches = []
        for name in names:
            asset = f"ground_name_{_IDS[name]}"
            scales = (1.,) if _IDS[name] == 7 else (.67, .70, .73)
            best = max((v.find(asset, region, scale) for scale in scales), key=lambda match: match.score)
            if best.score >= .79:
                matches.append((best.score, name, best.point[0]))
        matches.sort(reverse=True)
        cards = []
        # 列表是可停在任意偏移量的滚动视图，地名模板直接给出每张卡片的中心。
        for score, name, x in matches:
            if any(abs(card.point[0] - x) < 85 for card in cards):
                continue
            if any(abs(other_x - x) < 85 and abs(other_score - score) < .06
                   for other_score, other_name, other_x in matches if other_name != name):
                continue
            cards.append(self._card(name, x))
        return tuple(sorted(cards, key=lambda card: card.point[0]))

    def _card(self, name, x):
        v = self.vision
        locked = v.find("ground_locked", (x - 72, 231, x + 67, 294), 1).score >= .79
        current = v.find("ground_current", (x - 54, 373, x + 55, 407), 1).score >= .65
        available = v.find("ground_available", (x - 73, 128, x + 20, 165), 1).score >= .80
        if locked:
            state = "locked"
        elif available:
            state = "current" if current else "available"
        else:
            state = "uncertain"
        return GroundCard(name, state, (x, 263))

    def observe(self, frame):
        v = self.vision
        v.inspect(frame)
        tabs = {
            "sihai": v.find("ground_tab_sihai", (114, 42, 270, 98), 1).score,
            "tuntian": v.find("ground_tab_tuntian", (293, 42, 451, 98), 1).score,
        }
        tab = max(tabs, key=tabs.get)
        if tabs[tab] >= .85:
            names = GROUND_NAMES[:-1] if tab == "sihai" else GROUND_NAMES[-1:]
            cards = self._cards(names)
            current = next((card.name for card in cards if card.state == "current"), None)
            return GroundObservation("map", tab, current, cards)

        if not v.activity():
            return GroundObservation("unknown")
        if v.bait_menu():
            return GroundObservation("bait")
        if v.retry() is not None:
            return GroundObservation("result")
        button = v.main_button(("start", "cast"))
        if button == "cast":
            return GroundObservation("cast")
        if button != "start" or v.find("ground_home_pin", (703, 282, 757, 332), 1).score < .70:
            return GroundObservation("unknown")
        scores = {
            name: v.find(f"ground_home_name_{_IDS[name]}", (750, 286, 856, 331), 1).score
            for name in GROUND_NAMES
        }
        name = max(scores, key=scores.get)
        return GroundObservation("home", current=name if scores[name] >= .87 else None)


class GroundNavigator:
    def __init__(self, target, vision=None):
        if target not in _IDS:
            raise ValueError(f"无效的钓场 {target!r}")
        self.target = target
        self.vision = GroundVision(vision)
        self.tab = "tuntian" if _IDS[target] == 201 else "sihai"
        self.started = None
        self.next_action_at = 0.
        self.attempts = {}
        self.confirmed = False

    def _gesture(self, *, key, point, now, message, end=None, delay=.70, limit=2):
        count = self.attempts.get(key, 0)
        if count >= limit:
            return GroundAction("error", message=f"无法进入{self.target}。请确认钓场已解锁并在本期开放。")
        self.attempts[key] = count + 1
        self.next_action_at = now + delay
        return GroundAction("tap" if end is None else "swipe", point, message, end)

    def _map(self, observation, now):
        if observation.tab != self.tab:
            return self._gesture(key="tab", point=_TAB_POINTS[self.tab], now=now, message="切换钓场分类")
        card = next((card for card in observation.cards if card.name == self.target), None)
        if card is not None:
            if card.state == "locked":
                return GroundAction("error", message=f"{self.target}尚未解锁。请在游戏内查看条件。")
            if card.state == "current":
                self.confirmed = True
                return self._gesture(key="close", point=_BACK, now=now, message="返回当前钓场")
            if card.state == "available":
                return self._gesture(key="select", point=card.point, now=now, message=f"前往{self.target}", delay=1.15)
            return GroundAction("wait", message=f"确认{self.target}的可用状态")

        visible = tuple(card.name for card in observation.cards)
        if len(visible) < 2 or self.tab == "tuntian":
            return GroundAction("wait", message="识别钓场列表")
        middle = sum(_IDS[name] for name in visible) / len(visible)
        direction = -1 if _IDS[self.target] < middle else 1
        start, end = ((215, 270), (750, 270)) if direction < 0 else ((750, 270), (215, 270))
        key = "page", visible, direction
        if self.attempts.get(key, 0) >= 2:
            return GroundAction("error", message=f"当前列表未显示{self.target}。请在游戏内查看本期开放钓场。")
        return self._gesture(key=key, point=start, end=end, now=now, message="翻找目标钓场", delay=1.25)

    def step(self, frame, now):
        if self.started is None:
            self.started = now
        if now - self.started >= 25.:
            return GroundAction("error", message=f"未能确认{self.target}。请回到阿超钓鱼开始界面后重试。")
        if now < self.next_action_at:
            return GroundAction("wait")
        observation = self.vision.observe(frame)
        if observation.kind == "map":
            return self._map(observation, now)
        if observation.kind == "home":
            if observation.current == self.target or (self.confirmed and observation.current is None):
                return GroundAction("done", message=f"已确认钓场 {self.target}")
            self.confirmed = False
            return self._gesture(key="open", point=_OPEN_MAP, now=now, message="打开钓场选择", limit=3)
        if observation.kind in ("cast", "result"):
            return self._gesture(key="back", point=_BACK, now=now, message="返回钓场主页")
        if observation.kind == "bait":
            return self._gesture(key="dismiss_bait", point=_BAIT_DISMISS, now=now, message="关闭鱼饵列表")
        return GroundAction("wait", message="等待阿超钓鱼主页或钓场列表")
