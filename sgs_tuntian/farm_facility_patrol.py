"""记住成熟号一次设施巡回中已经实读并处理完的面板。"""
from dataclasses import dataclass, field
from math import inf


@dataclass
class PanelReview:
    identity: object
    when: float
    basis: str


def bind_production_timers(session, clock, now):
    """逐工位回执直接归入账号时钟，断线可发生在巡回中途。"""
    from farm_livestock import _same_pen
    from farm_workshop import _same_building

    slots = getattr(session, "pen_feed_schedule", None)
    if slots is not clock.pen_feed_schedule:
        for key, readings in (slots or {}).items():
            old = next((pen for pen in clock.pen_feed_schedule if pen == key or _same_pen(pen, key)), key)
            clock.pen_feed_schedule.setdefault(old, {}).update(readings)
        session.pen_feed_schedule = clock.pen_feed_schedule

    for group, same in (("workshop", _same_building), ("livestock", _same_pen)):
        attr = f"{group}_panel_reviews"
        stored = clock.panel_reviews.setdefault(group, [])
        local = getattr(session, attr, None)
        if local is stored:
            continue
        # 本连接可能先在昵称被遮挡时巡过少部分工位，这些新回执优先。
        for row in local or ():
            stored[:] = [prior for prior in stored if not same(prior.identity, row.identity)]
            stored.append(row)
        setattr(session, attr, stored)
        if group in clock.separate_production_wakes:
            wake, published = clock.separate_production_wakes[group]
            for key, value in (("independent_wake", wake), ("published_review", published)):
                attr = f"_{group}_{key}"
                if not hasattr(session, attr):
                    setattr(session, attr, value)

        # 某次收料或投喂可能刚得到回执就断线，尚未来得及发表整组时刻。
        due = [row.when for row in stored]
        if group == "livestock":
            due.extend(at for pen in clock.pen_feed_schedule.values() for at in pen.values() if at > now)
        if due:
            wake_attr = f"{group}_next_output"
            setattr(session, wake_attr, min(min(due), getattr(session, wake_attr, inf)))


def review_for(session, group, identity, same):
    return next((row for row in getattr(session, f"{group}_panel_reviews", ())
                 if same(identity, row.identity)), None)


def remember_review(session, group, identity, same, when, basis):
    row = review_for(session, group, identity, same)
    if row is None:
        entries = getattr(session, f"{group}_panel_reviews", None)
        if entries is None:
            entries = []
            setattr(session, f"{group}_panel_reviews", entries)
        entries.append(PanelReview(identity, when, basis))
    else:
        row.when, row.basis = when, basis
    trace_panel(session, group, identity, same, "clock", next_check_monotonic=when, basis=basis)


def publish_reviews(session, group, now, *, opening=False):
    """轮首只消费当前到期提醒。未知工时抽查给田间留空档，已确认工时不延后。"""
    attr = f"{group}_next_output"
    published = f"_{group}_published_review"
    previous = getattr(session, attr, inf)
    # 其它设施仍可单独唤醒本组，如饲料入库唤起畜养。
    independent = getattr(session, f"_{group}_independent_wake", inf)
    if previous != getattr(session, published, inf):
        independent = min(independent, previous)
    if opening and independent <= now:
        independent = inf
    setattr(session, f"_{group}_independent_wake", independent)
    candidates = [independent]
    for row in getattr(session, f"{group}_panel_reviews", ()):
        if opening and row.when <= now:
            continue
        if row.basis in ("observed_start", "observed_feed"):
            candidates.append(row.when)
        else:
            candidates.append(max(row.when, now + 30) if not opening else row.when)
    earliest = min(candidates)
    setattr(session, attr, earliest)
    setattr(session, published, earliest)


def trace_panel(session, group, identity, same, phase, **state):
    """同次连接按实际面板指纹编号，保留两次观察之间的空白。"""
    if not getattr(session, "v22_field_trace", None):
        return
    from farm_field_trace import trace

    field_name = f"_{group}_trace_identities"
    identities = getattr(session, field_name, None)
    if identities is None:
        identities = []
        setattr(session, field_name, identities)
    index = next((i for i, prior in enumerate(identities) if same(identity, prior)), None)
    if index is None:
        index = len(identities)
        identities.append(identity)
    trace(session, "facility_panel", facility=group, panel=index + 1, phase=phase, **state)


@dataclass
class FacilityPatrol:
    completed: list = field(default_factory=list)
    reservations: list = field(default_factory=list)
    pending_products: int = 0
    empty_bowls: dict = field(default_factory=dict)
    identities: list = field(default_factory=list)
    neighbors: dict = field(default_factory=dict)

    def has(self, identity, same):
        return any(same(identity, prior) for prior in self.completed)

    def index(self, identity, same):
        for i, prior in enumerate(self.identities):
            if same(identity, prior):
                return i
        self.identities.append(identity)
        return len(self.identities) - 1

    def step(self, start, target, direction):
        """只有实读到不同面板才记录双向邻接；发生矛盾时由外层重新核对布局。"""
        for source, destination, way in ((start, target, direction), (target, start, -direction)):
            if source == destination or self.neighbors.get((source, way), destination) != destination:
                raise RuntimeError("设施面板顺序发生变化，需要从当前布局重新核对巡回。")
        self.neighbors[start, direction] = target
        self.neighbors[target, -direction] = start

    def closed(self):
        if not self.identities or len(self.completed) != len(self.identities):
            return False
        # 所有节点均由实际入口和移动回执连通；每个正向邻居已核才构成完整闭环。
        return all((i, 1) in self.neighbors for i in range(len(self.identities)))

    def direction(self, session, start, same):
        """果园留给设施的时间短时，从入口选到未服务面板或未核边的较短一侧。"""
        from farm_services import monotonic

        if not self.completed or getattr(session, "mature_continuous", False) is not True:
            return 1
        now = monotonic()
        next_check = getattr(session, "orchard_next_check", 0)
        if not next_check:
            return 1
        def distance(way):
            index = start
            for steps in range(1, len(self.identities) + 2):
                index = self.neighbors.get((index, way))
                if index is None or not self.has(self.identities[index], same):
                    return steps
            return float("inf")

        forward = distance(1)
        # 平常沿原方向巡查；每步须等切页确认，并给操作和退出界面各留时间。
        if now + 2 * forward + 5 < next_check:
            return 1
        return -1 if distance(-1) < forward else 1

    @classmethod
    def resume(cls, session, task):
        from farm_capacity import clear_cycle

        name = f"{task}_patrol"
        previous = getattr(session, name, None)
        setattr(session, name, None)
        if isinstance(previous, cls):
            return previous
        clear_cycle(session, task)
        return cls()
