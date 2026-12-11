"""离散滚动经营模型。用分阶段 MILP 生成给定证据情景下的可复核排产。"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from math import ceil


@dataclass(frozen=True)
class Process:
    product: str
    group: str
    kind: str
    seconds: int
    output: int
    inputs: dict[str, int]
    cost: int = 0
    regrowth_seconds: int | None = None
    # 工坊生产位在加工结束后释放，其他设施待最后一次实际收取后释放。
    auto_release_after_processing: bool = False


@dataclass(frozen=True)
class Order:
    identity: str
    category: str
    ready: int
    inputs: dict[str, int]
    coins: int = 0
    xp: int = 0
    bonus: dict[str, int] = field(default_factory=dict)
    source: str = ""


@dataclass
class PlanInput:
    opening_inventory: dict[str, int]
    floor: dict[str, int]
    targets: dict[str, int]
    warehouse_capacity: int
    opening_coins: int
    capacity: dict[str, int]
    processes: list[Process]
    orders: list[Order]
    sale_prices: dict[str, int]
    touch_seconds: dict[str, float]
    crop_xp: dict[str, int]
    xp_caps: dict[str, int] = field(default_factory=dict)
    harvested_today: dict[str, int] = field(default_factory=dict)
    crop_coins: dict[str, int] = field(default_factory=dict)
    collect_shelf: dict[str, int] = field(default_factory=dict)
    opening_reserved: dict[str, int] = field(default_factory=dict)
    station_jobs: dict[str, int] = field(default_factory=dict)
    station_upstream: dict[str, int] = field(default_factory=dict)
    occupancies: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    # 预先开始的在途产物，仅在完成时间、数量与品名均可靠时加入。
    arrivals: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    step: int = 120
    horizon: int = 4 * 3600
    operation_fraction: float = 1.0
    field_tempo_factor: float = 1.0
    strategy: str = "comprehensive"
    stagger: bool = False
    board_minimum_xp_per_sale_coin: float = 0.0


# scipy.optimize 使用稀疏矩阵。保留约束名和每阶段的求解状态供回查。
class _IntegerModel:
    def __init__(self):
        self.names, self.low, self.highs = [], [], []
        self.ordinal, self.lower, self.upper = [], [], []
        self.coefficients, self.row_index, self.column_index = [], [], []

    def variable(self, name, low=0, high=float("inf"), integer=True):
        index = len(self.names)
        self.names.append(name)
        self.low.append(low)
        self.highs.append(high)
        self.ordinal.append(int(integer))
        return index

    def constraint(self, terms, low=-float("inf"), high=float("inf")):
        for column, value in terms.items():
            if value:
                self.row_index.append(len(self.lower))
                self.column_index.append(column)
                self.coefficients.append(value)
        self.lower.append(low)
        self.upper.append(high)

    def solve(self, goals, seconds_per_goal):
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_array

        previous, stages = None, []
        constraints = Bounds(self.low, self.highs)
        for title, goal, direction in goals:
            if not goal:
                continue
            matrix = coo_array((self.coefficients, (self.row_index, self.column_index)),
                                shape=(len(self.lower), len(self.names))).tocsc()
            objective = np.zeros(len(self.names))
            for column, amount in goal.items():
                objective[column] = direction * amount
            result = milp(objective, integrality=self.ordinal, bounds=constraints,
                          constraints=LinearConstraint(matrix, self.lower, self.upper),
                          options={"time_limit": seconds_per_goal, "mip_rel_gap": .001})
            feasible = result.x is not None
            # 后续阶段只能改善该优先项或持平，超时没有新解就继续使用前一可行排程。
            if feasible:
                previous = result.x
            value = sum(previous[i] * c for i, c in goal.items()) if previous is not None else None
            stages.append({"goal": title, "value": round(value, 5) if value is not None else None,
                           "status": int(result.status), "new_incumbent": feasible,
                           "mip_gap": getattr(result, "mip_gap", None),
                           "message": str(result.message)})
            if previous is None:
                break
            maximum = round(value, 5) + .0001
            minimum = round(value, 5) - .0001
            self.constraint(goal, low=minimum if direction < 0 else -float("inf"),
                            high=maximum if direction > 0 else float("inf"))
        return previous, stages


def _add(terms, index, amount):
    if index is not None and amount:
        terms[index] = terms.get(index, 0) + amount


def _series_terms(rows, t, coefficients):
    result = {}
    for key, multiple in coefficients.items():
        _add(result, rows[key].get(t), multiple)
    return result


def _clock_delay(seconds, step):
    # 开始动作可落在当格任一秒，收获回执早至下一工作格首秒。额外留一工作格消除假成熟。
    return ceil(seconds / step) + 1


def _ordinary_ok(order, prices, minimum_ratio):
    if any(name not in prices for name in order.inputs):
        return False
    material_value = sum(prices[name] * units for name, units in order.inputs.items())
    return (order.coins >= material_value
            and order.xp >= minimum_ratio * max(1, material_value))


def _validate(plan):
    if plan.step <= 0 or plan.horizon // plan.step < 3:
        raise ValueError("滚动时域必须至少有三个工作格")
    if not 0 < plan.operation_fraction <= 1 or plan.field_tempo_factor <= 0:
        raise ValueError("操作时间须为正且不能超过墙钟")
    if any(value < 0 for value in (*plan.opening_inventory.values(), *plan.capacity.values(),
                                   *plan.floor.values(), *plan.targets.values())):
        raise ValueError("物料、土地及容量不能为负")
    if len({job.product for job in plan.processes}) != len(plan.processes):
        raise ValueError("多个同名配方需先归并为同类生产能力")
    if (plan.opening_coins < 0 or sum(plan.opening_inventory.values()) > plan.warehouse_capacity
            or any(job.output < 1 or job.seconds < 1 for job in plan.processes)):
        raise ValueError("库存、现款或工时不符合情景")


def solve_plan(plan, seconds_per_goal=6):
    """给定同一批真实或显式假设参数，返回有时间戳的可行排产与逐阶段证明状态。"""
    _validate(plan)
    m = _IntegerModel()
    T = plan.horizon // plan.step
    times = range(T)
    processes = {job.product: job for job in plan.processes if plan.capacity.get(job.group, 0)}
    items = sorted(set().union(plan.opening_inventory, plan.floor, plan.targets, plan.sale_prices,
                               plan.opening_reserved, plan.station_upstream, plan.arrivals, processes,
                               *(x.inputs for x in processes.values()),
                               *(x.inputs for x in plan.orders), *(x.bonus for x in plan.orders)))
    changes = defaultdict(dict)
    usages = defaultdict(dict)
    regular_spend = defaultdict(dict)
    sales_spend = defaultdict(dict)
    allocated_spend = defaultdict(dict)
    allocated_consumption = defaultdict(dict)
    departure_release = defaultdict(dict)
    inbound_units = defaultdict(dict)
    reward_units = defaultdict(dict)
    use_mouse = defaultdict(dict)
    money = defaultdict(dict)
    group_use = defaultdict(dict)
    shelf_use = defaultdict(dict)
    starts, receives, dispatched, states = {}, {}, {}, {}
    shortages, target_deficits, store, occupied = {}, {}, {}, {}
    goal_station_count, goal_station_delay, goal_moon, goal_xp, goal_money, goal_wheat = {}, {}, {}, {}, {}, {}
    goal_special = defaultdict(dict)
    planting_total = defaultdict(dict)
    protected_consumption = Counter(plan.station_upstream)
    operations = []
    station = [order for order in plan.orders if order.category == "station"]
    future_reserve = Counter(plan.opening_reserved)

    def action(event, item, t, count, *, touch=None):
        if touch:
            _add(use_mouse[t], count, touch)
        operations.append((t, event, item, count))

    for order in plan.orders:
        if order.category == "ordinary" and not _ordinary_ok(
                order, plan.sale_prices, plan.board_minimum_xp_per_sale_coin):
            continue
        earliest = max(0, ceil(order.ready / plan.step))
        if order.category == "station":
            future_reserve.update(order.inputs)
        chosen = {}
        for t in range(earliest, T):
            col = m.variable(("order", order.identity, t), high=1)
            chosen[t] = col
            event = "驿站发车" if order.category == "station" else "布告交付"
            action(event, order.identity, t, col,
                   touch=plan.touch_seconds["station"] if order.category == "station" else plan.touch_seconds["board"])
            for name, units in order.inputs.items():
                _add(changes[name, t], col, -units)
                if order.category != "station":
                    _add(regular_spend[name, t], col, units)
                else:
                    _add(departure_release[name, t], col, units)
            for name, units in order.bonus.items():
                _add(changes[name, t], col, units)
                _add(reward_units[t], col, units)
            _add(money[t], col, order.coins)
            _add(goal_money, col, order.coins)
            _add(goal_xp, col, order.xp)
            if order.category == "station":
                goal_station_count[col] = 1
                goal_station_delay[col] = max(0, t * plan.step - order.ready)
            elif order.category in ("journey", "midautumn", "scholar"):
                goal_special[order.category][col] = 1
        if chosen:
            m.constraint(dict.fromkeys(chosen.values(), 1), high=1)
        dispatched[order.identity] = chosen

    for name, job in processes.items():
        capacity = plan.capacity[job.group]
        delay = _clock_delay(job.seconds, plan.step)
        regrowth = _clock_delay(job.regrowth_seconds, plan.step) if job.regrowth_seconds else None
        cap = plan.xp_caps.get(name)
        cumulative_rewarded = {}
        allocated_starts = {}
        current_occupancy, ready, ready_again = {}, {}, {}
        if job.kind == "crop":
            per_slot_plant = max(1, capacity // 4) if plan.stagger else capacity
        else:
            per_slot_plant = capacity
        for t in times:
            cap_begin = per_slot_plant if t + delay < T else 0
            begin = m.variable(("start", name, t), high=cap_begin)
            get = m.variable(("harvest", name, t), high=capacity if t >= delay else 0)
            again = (m.variable(("regrow", name, t), high=capacity if t >= delay + regrowth else 0)
                     if regrowth else None)
            starts[name, t] = begin
            receives[name, t] = get
            station_start = None
            if name in plan.station_jobs and job.inputs and cap_begin:
                station_start = m.variable(("earmarked_start", name, t), high=min(cap_begin, plan.station_jobs[name]))
                allocated_starts[station_start] = 1
                m.constraint({station_start: 1, begin: -1}, high=0)

            start_kind = {"crop": "播种", "orchard": "果园播种", "livestock": "喂养", "workshop": "开工"}
            harvest_kind = {"crop": "收割", "orchard": "果园采收", "livestock": "畜养收取", "workshop": "出货"}
            tempo = plan.field_tempo_factor if job.kind == "crop" else 1
            action(start_kind[job.kind], name, t, begin, touch=plan.touch_seconds[job.kind + "_start"] / tempo)
            action(harvest_kind[job.kind], name, t, get, touch=plan.touch_seconds[job.kind + "_collect"] / tempo)
            if again is not None:
                action("果园再收", name, t, again, touch=plan.touch_seconds["orchard_collect"])
            for ingredient, units in job.inputs.items():
                _add(changes[ingredient, t], begin, -units)
                _add(regular_spend[ingredient, t], begin, units)
                if station_start is not None:
                    _add(regular_spend[ingredient, t], station_start, -units)
                    _add(allocated_spend[ingredient, t], station_start, units)
                    _add(allocated_consumption[ingredient, t], station_start, units)
            _add(changes[name, t], get, job.output)
            _add(changes[name, t], again, job.output)
            _add(inbound_units[t], get, job.output)
            _add(inbound_units[t], again, job.output)
            _add(money[t], begin, -job.cost)
            _add(goal_money, begin, -job.cost)
            if name == "月光宝盒":
                _add(goal_moon, get, job.output)
                _add(goal_moon, again, job.output)
            if name == "小麦":
                goal_wheat[get] = 1

            if cap is not None:
                credited = m.variable(("credited", name, t), high=capacity)
                m.constraint({credited: 1, get: -1}, high=0)
                cumulative_rewarded[credited] = 1
            else:
                credited = get
            _add(goal_xp, credited, plan.crop_xp.get(name, 0))
            direct_coin = plan.crop_coins.get(name, 0)
            _add(money[t], get, direct_coin)
            _add(goal_money, get, direct_coin)

            # 状态变量由整数动作经守恒式唯一确定，可用连续变量减小整数搜索。
            ready[t] = m.variable(("ready", name, t), high=capacity, integer=False)
            new_ready = {ready[t]: 1, get: 1}
            _add(new_ready, ready.get(t-1), -1)
            _add(new_ready, starts.get((name, t-delay)), -1)
            m.constraint(new_ready, low=0, high=0)
            if again is not None:
                ready_again[t] = m.variable(("ready_again", name, t), high=capacity, integer=False)
                new_again = {ready_again[t]: 1, again: 1}
                _add(new_again, ready_again.get(t-1), -1)
                _add(new_again, receives.get((name, t-regrowth)), -1)
                m.constraint(new_again, low=0, high=0)
            if job.auto_release_after_processing:
                _add(shelf_use[job.group, t], ready[t], 1)
            current_occupancy[t] = m.variable(("occupy", name, t), high=capacity, integer=False)
            in_use = {current_occupancy[t]: 1, begin: -1}
            _add(in_use, current_occupancy.get(t-1), -1)
            freeing = starts.get((name, t-delay)) if job.auto_release_after_processing else (
                again if again is not None else get)
            _add(in_use, freeing, 1)
            m.constraint(in_use, low=0, high=0)
            _add(group_use[job.group, t], current_occupancy[t], 1)
            occupied[name, t] = current_occupancy[t]
            if job.kind == "crop" and name != "小麦":
                _add(planting_total[t], current_occupancy[t], 1)
        if cumulative_rewarded:
            m.constraint(cumulative_rewarded, high=max(0, cap - plan.harvested_today.get(name, 0)))
        if allocated_starts:
            m.constraint(allocated_starts, high=plan.station_jobs[name])

    for group, capacity in plan.capacity.items():
        for t in times:
            prior = sum(units for end, units in plan.occupancies.get(group, ()) if end > t * plan.step)
            if group_use[group, t]:
                m.constraint(group_use[group, t], high=max(0, capacity - prior))
            if group in plan.collect_shelf and shelf_use[group, t]:
                m.constraint(shelf_use[group, t], high=plan.collect_shelf[group])
    for name, cap in protected_consumption.items():
        cumulative = {}
        for t in times:
            cumulative.update(allocated_consumption[name, t])
        if cumulative:
            m.constraint(cumulative, high=cap)
    if plan.strategy == "wheat":
        for t in times:
            if planting_total[t]:
                m.constraint(planting_total[t], high=plan.capacity.get("田地", 0) * .285)

    stock_bound = plan.warehouse_capacity
    floors = plan.floor
    goals = plan.targets
    threshold = {}
    for name in items:
        sale_guard = max(goals.get(name, 0), floors.get(name, 0)) + future_reserve[name] + protected_consumption[name]
        threshold[name] = sale_guard
        if name in plan.arrivals:
            arrivals = Counter()
            for ready, count in plan.arrivals[name]:
                arrivals[max(0, ceil(ready / plan.step))] += count
        else:
            arrivals = {}
        for t in times:
            if name in plan.sale_prices:
                cash = plan.sale_prices[name]
                sale = m.variable(("sale", name, t), high=stock_bound)
                sale_action = m.variable(("sale_event", name, t), high=1)
                _add(changes[name, t], sale, -1)
                _add(sales_spend[name, t], sale, 1)
                _add(money[t], sale, cash)
                _add(goal_money, sale, cash)
                m.constraint({sale: 1, sale_action: -stock_bound}, high=0)
                m.constraint({sale: 1, sale_action: -1}, low=0)
                action("出售", name, t, sale)
                _add(use_mouse[t], sale_action, plan.touch_seconds["sale"])
            state = m.variable(("stock", name, t), high=stock_bound, integer=False)
            store[name, t] = state
            delta = {state: 1}
            for column, amount in changes[name, t].items():
                _add(delta, column, -amount)
            if t:
                _add(delta, store[name, t-1], -1)
            fixed = (plan.opening_inventory.get(name, 0) if not t else 0) + arrivals.get(t, 0)
            m.constraint(delta, low=fixed, high=fixed)
            if name in floors:
                amount = floors[name]
                shortage = m.variable(("minimum_shortfall", name, t), high=amount, integer=False)
                m.constraint({state: 1, shortage: 1}, low=amount)
                shortages[name, t] = shortage
            if name in goals and t in {T-1, T//2}:
                amount = goals[name]
                short = m.variable(("target_shortfall", name, t), high=amount, integer=False)
                m.constraint({state: 1, short: 1}, low=amount)
                target_deficits[name, t] = short

            # 阈值动态扣除已发车货单和用于该货单的上游实际批量。
            if t:
                previous_direct = states[name, t-1, "reserved_direct"]
                previous_upstream = states[name, t-1, "reserved_upstream"]
            else:
                previous_direct, previous_upstream = None, None
            direct = m.variable(("pending_direct", name, t), high=future_reserve[name], integer=False)
            upstream = m.variable(("pending_upstream", name, t), high=protected_consumption[name], integer=False)
            states[name, t, "reserved_direct"] = direct
            states[name, t, "reserved_upstream"] = upstream
            direct_delta = {direct: 1, **departure_release[name, t]}
            _add(direct_delta, previous_direct, -1)
            direct_start = future_reserve[name] if not t else 0
            m.constraint(direct_delta, low=direct_start, high=direct_start)
            upstream_delta = {upstream: 1, **allocated_consumption[name, t]}
            _add(upstream_delta, previous_upstream, -1)
            first_upstream = protected_consumption[name] if not t else 0
            m.constraint(upstream_delta, low=first_upstream, high=first_upstream)

            # 驿站自身可降到保护线下；只有确实发生消耗的其它用途才施加保有量下界。
            for tag, spend, minimum, hold_upstream in (
                ("normal", regular_spend[name, t], floors.get(name, 0), True),
                ("earmarked", allocated_spend[name, t], floors.get(name, 0), False),
                ("sale", sales_spend[name, t], max(goals.get(name, 0), floors.get(name, 0)), True),
            ):
                bound = minimum + future_reserve[name] + (protected_consumption[name] if hold_upstream else 0)
                if not spend or not bound or (tag == "sale" and name not in plan.sale_prices):
                    continue
                enabled = (sale_action if tag == "sale" else m.variable(("spend_enabled", name, t, tag), high=1))
                detect = dict(spend)
                _add(detect, enabled, -(stock_bound * max(2, len(spend))))
                m.constraint(detect, high=0)
                reserve = {state: 1, direct: -1, enabled: -bound}
                if hold_upstream:
                    reserve[upstream] = -1
                m.constraint(reserve, low=minimum - bound)

    funds = {}
    for t in times:
        m.constraint({store[name, t]: 1 for name in items}, high=stock_bound)
        prefloor = (sum(plan.opening_inventory.values()) if not t else 0) + sum(
            amount for rows in plan.arrivals.values() for ready, amount in rows
            if max(0, ceil(ready / plan.step)) == t)
        # 收取先于交付和出售。单个工作格内部的暂时仓容也必须够用。
        early_inbound = dict(inbound_units[t])
        if t:
            for name in items:
                _add(early_inbound, store[name, t-1], 1)
        m.constraint(early_inbound, high=stock_bound - prefloor)
        after_rewards = {**early_inbound, **reward_units[t]}
        for name in items:
            for index, amount in (*departure_release[name, t].items(), *regular_spend[name, t].items()):
                if m.names[index][0] == "order":
                    _add(after_rewards, index, -amount)
        m.constraint(after_rewards, high=stock_bound - prefloor)
        funds[t] = m.variable(("funds", t), integer=False)
        balance = {funds[t]: 1}
        for index, units in money[t].items():
            _add(balance, index, -units)
        _add(balance, funds.get(t-1), -1)
        starting = plan.opening_coins if not t else 0
        m.constraint(balance, low=starting, high=starting)
        m.constraint(use_mouse[t], high=plan.step * plan.operation_fraction)

    service = [("station_count", goal_station_count, -1), ("station_delay_seconds", goal_station_delay, 1),
               *((key, goal_special[key], -1) for key in ("journey", "midautumn", "scholar")),
               ("moon_units", goal_moon, -1)]
    reduced_stock = dict.fromkeys(shortages.values(), 1)
    finish_goal = dict.fromkeys(target_deficits.values(), 1)
    economics = [("known_and_assumed_xp", goal_xp, -1), ("modeled_cash", goal_money, -1)]
    if plan.strategy == "wheat":
        objectives = [*service, ("wheat_harvest", goal_wheat, -1), ("stock_shortfall", reduced_stock, 1), *economics]
    elif plan.strategy == "inventory":
        objectives = [*service, ("stock_shortfall", reduced_stock, 1), ("target_shortfall", finish_goal, 1),
                      ("modeled_cash", goal_money, -1), ("known_and_assumed_xp", goal_xp, -1)]
    else:
        objectives = [*service, ("stock_shortfall", reduced_stock, 1), *economics,
                      ("target_shortfall", finish_goal, 1)]
    value, stages = m.solve(objectives, seconds_per_goal)
    if value is None:
        return {"stages": stages, "events": [], "metrics": {}, "status": "no_feasible_incumbent"}

    def val(index):
        return round(value[index]) if index is not None else 0

    def total(terms):
        return sum(val(index) * amount for index, amount in terms.items())

    events = []
    event_priority = {"收割": 0, "果园采收": 0, "果园再收": 0, "出货": 0, "畜养收取": 0,
                      "驿站发车": 1, "布告交付": 2, "开工": 3, "喂养": 3, "出售": 4, "播种": 5, "果园播种": 5}
    for t, event, name, col in sorted(operations, key=lambda row: (row[0], event_priority[row[1]], row[2])):
        if val(col):
            events.append({"second": t * plan.step, "until_second": (t + 1) * plan.step,
                           "next_rolling_commitment": t * plan.step < 15 * 60,
                           "action": event, "item": name, "batches_or_units": val(col)})
    land_average = {name: round(sum(val(occupied.get((name, t))) for t in times) / T, 3)
                    for name, process in processes.items() if process.kind == "crop"}
    land_peak = {name: max(val(occupied.get((name, t))) for t in times) for name in land_average}
    facility_utilization = {
        group: round(sum(total(group_use[group, t]) for t in times) / (capacity * T), 4)
        for group, capacity in plan.capacity.items() if capacity and group not in ("田地", "果园")
    }
    station_wait = {}
    for order in station:
        winner = next((t for t, col in dispatched[order.identity].items() if val(col)), None)
        station_wait[order.identity] = {"dispatched_at": winner * plan.step if winner is not None else None,
                                        "waiting_seconds_or_unmet_lower_bound": (
                                            max(0, (winner * plan.step if winner is not None else plan.horizon)
                                                - order.ready)), "source": order.source}
    final = {name: val(store[name, T-1]) for name in items}
    curve = [
        {"second": (t + 1) * plan.step, "money": val(funds[t]),
         "stock": {name: val(store[name, t]) for name in items},
         "in_land": {name: val(occupied[name, t]) for name in land_average},
         "reserved": {name: val(states[name, t, "reserved_direct"]) + val(states[name, t, "reserved_upstream"])
                      for name in items if future_reserve[name] or protected_consumption[name]},
         "operation_seconds": round(total(use_mouse[t]), 3)}
        for t in times
    ]
    durations = plan.horizon / 3600
    modeled_xp = total(goal_xp)
    modeled_cash = val(funds[T-1]) - plan.opening_coins
    metrics = {
        "model_xp_total": modeled_xp, "model_xp_per_hour": round(modeled_xp / durations, 3),
        "model_cash_delta": modeled_cash, "model_cash_per_hour": round(modeled_cash / durations, 3),
        "minimum_any_short_minutes": sum(plan.step / 60 for t in times
                                         if any(curve[t]["stock"][name] < minimum for name, minimum in floors.items())),
        "minimum_short_unit_minutes": total(reduced_stock) * plan.step / 60,
        "land_utilization": round(sum(land_average.values()) / max(1, plan.capacity.get("田地", 0)), 4),
        "workshop_and_livestock_utilization": facility_utilization,
        "station_waiting": station_wait, "moon_units": total(goal_moon),
        "land_mean_occupied": land_average, "land_peak_occupied": land_peak,
        "maintenance_by_item": {name: {"minimum": floors.get(name, 0), "target": goals.get(name),
                                       "initial_sale_threshold_including_reserve": threshold[name],
                                       "end_inventory": final[name]} for name in items},
        "warehouse_peak": max(sum(rec["stock"].values()) for rec in curve),
        "operation_seconds": round(sum(rec["operation_seconds"] for rec in curve), 3),
    }
    return {"status": "feasible", "horizon": plan.horizon, "decision_period": plan.step, "events": events,
            "stages": stages, "metrics": metrics, "stock_flow": curve}
