"""实拍配方的用料、工时下界和普通布告备货判断。"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import json
from pathlib import Path


_CATALOG = Path(__file__).resolve().parent / "assets" / "recipe_catalog.json"


@dataclass(frozen=True)
class Recipe:
    name: str
    kind: str
    station: str
    inputs: dict[str, int] | None
    output: int | None
    seconds: int | None
    observed_remaining: int
    sources: tuple[str, ...]

    @property
    def known_seconds(self):
        return self.seconds if self.seconds is not None else self.observed_remaining


@dataclass(frozen=True)
class StationLoad:
    batches: int
    serial_seconds: int
    parallel_slots: int | None
    parallel_lower_bound: int


@dataclass(frozen=True)
class ProductionPlan:
    demand: dict[str, int]
    stock_used: dict[str, int]
    jobs: dict[str, int]
    basic_items: dict[str, int]
    unresolved: dict[str, int]
    incomplete_timing: tuple[str, ...]
    stations: dict[str, StationLoad]
    critical_path_seconds: int
    lower_bound_seconds: int

    @property
    def complete(self):
        return not self.unresolved and not self.incomplete_timing

    @property
    def serial_work_seconds(self):
        return sum(load.serial_seconds for load in self.stations.values())


@dataclass(frozen=True)
class MaterialsDecision:
    action: str
    notes: dict[str, str]
    replacement: ProductionPlan


@lru_cache(maxsize=1)
def _catalog_data():
    return json.loads(_CATALOG.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_catalog():
    """以界面显示的物品名为键，未证实的配方字段保持未知。"""
    return {
        name: Recipe(name, row["kind"], row["station"], row.get("inputs"), row.get("output"),
                     row.get("seconds"), row.get("observed_remaining", 0), tuple(row.get("sources", ())))
        for name, row in _catalog_data()["products"].items()
    }


def _ordered(products, recipes):
    """产生先原料、后成品的顺序。重复依赖只进入一次。"""
    order = []
    active, visited = set(), set()

    def visit(name):
        if name in visited:
            return
        if name in active:
            raise ValueError(f"配方含循环依赖：{name}")
        active.add(name)
        recipe = recipes.get(name)
        if recipe is not None:
            for item in recipe.inputs or {}:
                visit(item)
        active.remove(name)
        visited.add(name)
        order.append(name)

    for product in products:
        visit(product)
    return order


def plan_production(demand, stock=None, *, parallel_slots=None, recipes=None):
    """合并同名需求并优先扣现货。产量未知的工序仅能计至少一批。"""
    default_catalog = recipes is None
    recipes = load_catalog() if default_catalog else recipes
    stock = {} if stock is None else stock
    slots = parallel_slots if parallel_slots is not None else (
        _catalog_data()["parallel_slots"] if default_catalog else {}
    )
    for name, count in (*demand.items(), *stock.items()):
        if type(count) is not int or count < 0:
            raise ValueError(f"{name}数量应为非负整数")
    if any(type(count) is not int or count < 1 for count in slots.values()):
        raise ValueError("有效并行位须为正整数")
    request = {name: count for name, count in demand.items() if count}
    order = _ordered(request, recipes)
    needed = Counter(request)
    used, jobs, basic, unresolved = {}, {}, {}, {}
    unknown_time = set()
    for name in reversed(order):
        total = needed[name]
        if not total:
            continue
        covered = min(total, stock.get(name, 0))
        if covered:
            used[name] = covered
        shortage = total - covered
        if not shortage:
            continue
        recipe = recipes.get(name)
        if recipe is None or recipe.inputs is None or recipe.output is None:
            unresolved[name] = shortage
        if recipe is None:
            continue
        if recipe.kind in ("crop", "orchard"):
            basic[name] = shortage
        batches = 1 if recipe.output is None else (shortage + recipe.output - 1) // recipe.output
        jobs[name] = batches
        if recipe.seconds is None:
            unknown_time.add(name)
        for item, count in (recipe.inputs or {}).items():
            needed[item] += batches * count

    durations = defaultdict(Counter)
    earliest = {}
    for name in order:
        if name not in jobs:
            continue
        recipe = recipes[name]
        seconds = recipe.known_seconds
        # 只有现货不够做一期的原料才必然延迟首批。库存共享使这里保持乐观下界。
        previous = max((earliest.get(item, 0) for item, count in (recipe.inputs or {}).items()
                        if stock.get(item, 0) < count), default=0)
        earliest[name] = previous + seconds
        durations[recipe.station][seconds] += jobs[name]
    stations = {}
    for station, lengths in durations.items():
        count = slots.get(station)
        work = sum(seconds * batches for seconds, batches in lengths.items())
        bound = max(lengths)
        if count is not None:
            bound = max(bound, (work + count - 1) // count)
            cumulative = 0
            for seconds in sorted(lengths, reverse=True):
                cumulative += lengths[seconds]
                # 每个并行位都只能顺序做，同批的进度不能跨两个工坊拆开。
                bound = max(bound, ((cumulative + count - 1) // count) * seconds)
        stations[station] = StationLoad(sum(lengths.values()), work, count, bound)
    chain = max(earliest.values(), default=0)
    lower_bound = max((chain, *(load.parallel_lower_bound for load in stations.values())))
    return ProductionPlan(request, used, jobs, basic, unresolved, tuple(sorted(unknown_time)), stations,
                          chain, lower_bound)


def unit_work_seconds(product, *, recipes=None):
    """返回稳定整批生产摊至每份的总工时，含各级原料，缺一项证据则返回 None。"""
    recipes = load_catalog() if recipes is None else recipes
    totals = {}
    for name in _ordered((product,), recipes):
        recipe = recipes.get(name)
        if (recipe is None or recipe.inputs is None or recipe.output is None or recipe.seconds is None
                or any(totals[item] is None for item in recipe.inputs)):
            totals[name] = None
            continue
        seconds = Fraction(recipe.seconds) + sum(totals[item] * count for item, count in recipe.inputs.items())
        totals[name] = seconds / recipe.output
    return totals[product]


def ordinary_board_materials(demand, stock, *, protected, maximum_work_seconds, recipes=None):
    """普通布告只用优先订单预留之外的现货，并按全链串行工时限制补货压力。"""
    if type(maximum_work_seconds) is not int or maximum_work_seconds < 0:
        raise ValueError("普通布告的工时预算应为非负整数秒")
    replacement = plan_production(demand, recipes=recipes)
    notes = {}
    refresh = False
    for item, count in replacement.demand.items():
        available = stock.get(item)
        if available is None:
            notes[item] = "现货未核实"
        elif available < count + protected.get(item, 0):
            notes[item] = "交付会占用优先订单预留或现货不足"
            refresh = True
        else:
            plan = plan_production({item: count}, recipes=recipes)
            if plan.serial_work_seconds >= maximum_work_seconds:
                notes[item] = "已知生产工时超出普通订单预算"
                refresh = True
            elif not plan.complete:
                notes[item] = "配方、批量或总耗时尚未核实"
    if replacement.serial_work_seconds >= maximum_work_seconds:
        notes["合计"] = "全单生产工时超出普通订单预算"
        refresh = True
    action = "refresh" if refresh else "review" if notes or not replacement.demand else "deliver"
    return MaterialsDecision(action, notes, replacement)


def ordinary_bulletin_policy(task, *, protected=None, maximum_work_seconds=3600):
    """普通任务工时到一小时起建议刷新。优先订单预留未核实，保留短任务。"""
    if task.kind != "ordinary" or task.state not in ("ready", "unavailable"):
        return "keep"
    demand, stock = Counter(), {}
    ambiguous = False
    for requirement in task.requirements:
        name, held, required = requirement.name, requirement.held, requirement.required
        if not name or type(required) is not int or required < 1:
            ambiguous = True
            continue
        demand[name] += required
        if type(held) is int and held >= 0:
            stock[name] = min(held, stock.get(name, held))
    if not demand:
        return "keep"
    decision = ordinary_board_materials(
        demand, stock, protected=protected or {}, maximum_work_seconds=maximum_work_seconds,
    )
    if decision.action == "refresh":
        return "refresh"
    if (decision.action == "deliver" and protected is not None and not ambiguous
            and task.state == "ready" and all(item.sufficient for item in task.requirements)):
        return "deliver"
    return "keep"
