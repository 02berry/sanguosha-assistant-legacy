"""以真实库存、车辆货单和配置库存线安排屯田生产与保护。"""

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
import json
from math import ceil
import os
from pathlib import Path
import sys

from farm_recipe_catalog import load_catalog, plan_production


DEFAULT_USAGE = {
    "面粉": 4, "米粉": 2, "豆腐": 2, "糖": 2,
    "玉米粉": 1, "南瓜饼": 1, "鸡草料": 2, "马草料": 2, "羊草料": 2,
}
_BASE_ORDER = ("小麦", "水稻", "大豆", "甘蔗", "玉米", "南瓜")


@dataclass(frozen=True)
class InventoryPolicy:
    minimum: dict[str, int]
    targets: dict[str, int]


@lru_cache(maxsize=1)
def inventory_policy():
    """默认配置随包提供，独立 exe 同目录的 inventory_policy.json 可覆盖。"""
    asset = Path(__file__).resolve().parent / "assets" / "inventory_policy.json"
    external = Path(sys.executable).resolve().with_name(asset.name) if getattr(sys, "frozen", False) else None
    override = os.environ.get("SGS_TUNTIAN_INVENTORY_POLICY")
    path = Path(override) if override else external if external is not None and external.is_file() else asset
    defaults = json.loads(asset.read_text(encoding="utf-8-sig"))
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    merged = {}
    recipes = load_catalog()
    for key in ("minimum", "targets"):
        values = defaults[key] | config.get(key, {})
        for name, amount in values.items():
            if name not in recipes or type(amount) is not int or amount < 0:
                raise ValueError(f"无效屯田库存设置 {key}/{name}={amount}")
        merged[key] = values
    floors, goals = merged["minimum"], merged["targets"]
    if any(value < floors.get(name, 0) for name, value in goals.items()):
        raise ValueError("日常目标库存不能低于同一物资的最低库存。")
    return InventoryPolicy(floors, goals)


@dataclass(frozen=True)
class VehicleAllocation:
    vehicle_id: str
    requested: dict[str, int]
    allocated: dict[str, int]
    missing: dict[str, int]
    complete: bool


@dataclass(frozen=True)
class InventoryProtection:
    stock: dict[str, int]
    minimum: dict[str, int]
    targets: dict[str, int]
    station_direct: dict[str, int]
    station_inputs: dict[str, int]
    station_jobs: dict[str, int]
    station_known: bool
    allocations: tuple[VehicleAllocation, ...]

    @property
    def protected(self):
        return dict(Counter(self.minimum) + Counter(self.station_direct) + Counter(self.station_inputs))

    def can_spend(self, requirements, *, purpose="production", product=None):
        """仅用已知库存授权消费。驿站直接装车可动用最低库存。"""
        if purpose not in ("board", "sale", "production", "station_production", "station"):
            raise ValueError(f"未知库存动作 {purpose}")
        if any(not name or type(amount) is not int or amount < 0 for name, amount in requirements.items()):
            return False
        amounts = _counts(requirements)
        if not amounts:
            return True
        if not self.station_known and purpose != "station":
            return False
        if purpose == "station":
            return all(self.stock.get(name, -1) >= count for name, count in amounts.items())
        if purpose == "station_production":
            if self.station_jobs.get(product, 0) < 1:
                return False
            return all(self.station_inputs.get(name, 0) >= count and
                       self.stock.get(name, -1) - count >=
                       self.minimum.get(name, 0) + self.station_direct.get(name, 0)
                       for name, count in amounts.items())
        protected = self.protected
        return all(self.stock.get(name, -1) - count >= protected.get(name, 0)
                   for name, count in amounts.items())


@dataclass(frozen=True)
class SupplyPlan:
    plant: dict[str, int]
    jobs: dict[str, int]
    reserve: dict[str, int]
    priorities: tuple[str, ...]
    phased_plant: dict[str, dict[str, int]]
    outstanding: dict[str, int]
    safety: dict[str, int]
    phased_jobs: dict[str, dict[str, int]]
    protection: InventoryProtection


def _counts(supplied):
    return Counter({name: amount for name, amount in (supplied or {}).items()
                    if type(amount) is int and amount > 0})


def _known_counts(supplied):
    return {name: amount for name, amount in (supplied or {}).items() if type(amount) is int and amount >= 0}


def _station_rows(station):
    if station is None:
        return (), True
    if isinstance(station, Mapping):
        return (("aggregate", _counts(station), True),), True
    recognized = getattr(station, "recognized_slots", None)
    complete = recognized == getattr(station, "total_slots", None) and recognized is not None
    vehicles = getattr(station, "vehicles", ())
    if not vehicles:
        return (("aggregate", _counts(station.requested), complete),), complete
    seen = set()
    rows = []
    for row in vehicles:
        identity = str(row.vehicle_id)
        if identity in seen:
            # 同一个货单出现两次不能重复预留，也不能宣称清楚全部车辆。
            complete = False
            continue
        seen.add(identity)
        row_complete = row.recognized_slots == row.total_slots
        rows.append((identity, _counts(row.requested), row_complete))
        complete &= row_complete
    return tuple(rows), complete


def build_protection(stock, *, station=None, policy=None, station_known=True, reserved=None, planned=None):
    """用同一份现货依次为各车辆分配货物，并拆出待生产原料的保护量。"""
    policy = policy or inventory_policy()
    known = _known_counts(stock)
    actual = Counter(known)
    rows, read_complete = _station_rows(station)
    if reserved:
        rows = (*rows, ("manual_reserve", _counts(reserved), True))
    direct, allocations = Counter(), []
    for vehicle_id, requested, complete in rows:
        assigned = {item: min(actual[item], count) for item, count in requested.items()}
        remaining = {item: count - assigned[item] for item, count in requested.items() if assigned[item] < count}
        actual.subtract(assigned)
        direct.update(requested)
        allocations.append(VehicleAllocation(vehicle_id, dict(requested), dict(+Counter(assigned)), remaining, complete))
    recipes = load_catalog()
    planning_stock = Counter(known)
    planning_stock.update(_counts(planned))
    production = plan_production(direct, planning_stock, recipes=recipes) if direct else None
    jobs, inputs = {}, Counter()
    if production:
        jobs = {name: count for name, count in production.jobs.items()
                if recipes[name].kind in ("workshop", "livestock")}
        for name, count in jobs.items():
            inputs.update({item: count * each for item, each in (recipes[name].inputs or {}).items()})
    return InventoryProtection(known, dict(policy.minimum), dict(policy.targets), dict(direct), dict(inputs),
                               jobs, station_known and read_complete, tuple(allocations))


def protection_for(session, *, stock=None, planned=None):
    """消费门禁使用最新读数，保留库存记忆中的已核实项目。"""
    station = getattr(session, "station_demand", None)
    verified = getattr(session, "station_manifest_verified", None)
    if verified is None:
        verified = station is not None or not getattr(session, "station_waiting", False)
    observed = _known_counts(getattr(session, "supply_stock", {}))
    observed.update(_known_counts(stock))
    with_policy = build_protection(observed, station=station, station_known=verified,
                                   policy=getattr(session, "inventory_policy", None), planned=planned)
    if not with_policy.station_known:
        session.station_manifest_recheck = True
    return with_policy


def remember_stock(session, stock):
    observed = _known_counts(getattr(session, "supply_stock", {}))
    latest = _known_counts(stock)
    gained = {name for name, amount in latest.items() if amount > observed.get(name, 0)}
    observed.update(latest)
    session.supply_stock = observed
    material = getattr(session, "bulletin_material_plan", None)
    if gained and getattr(session, "mature_continuous", False) is True and material:
        from farm_bulletin import _task_materials
        from time import monotonic

        for card in material.orders:
            if card.kind != "journey":
                continue
            needed, prior = _task_materials(card)
            if (needed and gained.intersection(needed)
                    and any(prior.get(item, 0) < amount for item, amount in needed.items())
                    and protection_for(session).can_spend(needed, purpose="board")):
                session.journey_restocked = True
                session.bulletin_next_check = monotonic()
                break


def _add_expected(pool, lots, horizon):
    for name, values in (lots or {}).items():
        if type(values) is int:
            values = ((horizon, values),)
        for eta, count in values:
            if type(count) is int and count > 0 and 0 <= eta <= horizon:
                # 到期未领取的产物仍在预计池。只有此时的持有量标记为0。
                pool[name].append((max(1, eta), count))


def _draw(pool, name, count, deadline):
    for slot, (eta, available) in enumerate(pool[name]):
        if eta > deadline or not count:
            break
        taken = min(count, available)
        pool[name][slot] = eta, available - taken
        count -= taken


def _safety_targets(usage, recipes, horizon):
    baseline = plan_production(usage, recipes=recipes).basic_items
    return {
        name: max(2, ceil(amount * min(recipes[name].seconds or 0, horizon) / 3600))
        for name, amount in baseline.items() if name in _BASE_ORDER
    }


def build_supply_plan(stock, *, station=None, special=None, planted=None, queued=None,
                      usage=None, horizon_seconds=4 * 3600, reserved=None, policy=None):
    """分期分配同一库存，再推导种植格数和生产批次。"""
    if horizon_seconds < 60:
        raise ValueError("经营计划时域至少为60秒")
    recipes = load_catalog()
    policy = policy or inventory_policy()
    usage = dict(DEFAULT_USAGE) if usage is None else _counts(usage)
    protection = build_protection(stock, station=station, policy=policy, reserved=reserved)
    pool = defaultdict(list)
    for name, count in _counts(stock).items():
        pool[name].append((0, count))
    _add_expected(pool, planted, horizon_seconds)
    _add_expected(pool, queued, horizon_seconds)
    for lots in pool.values():
        lots.sort()

    safety = _safety_targets(usage, recipes, horizon_seconds)
    for name, target in policy.targets.items():
        safety[name] = max(safety.get(name, 0), target)
    working_targets = {name: max(0, count - policy.minimum.get(name, 0)) for name, count in safety.items()}
    phases = (
        ("station", protection.station_direct, min(3600, horizon_seconds)),
        ("minimum", policy.minimum, min(7200, horizon_seconds)),
        ("special", _counts(special), min(7200, horizon_seconds)),
        ("chain", usage, horizon_seconds),
        ("safety", working_targets, horizon_seconds),
    )
    jobs, seeded, unresolved = Counter(), Counter(), Counter()
    priorities, phase_plant, phase_jobs = [], {}, {}
    for phase, demand, deadline in phases:
        usable_until = {name: max(deadline, min(horizon_seconds, recipes[name].seconds or 0))
                        if name in recipes else deadline for name in pool}
        available = {name: sum(count for eta, count in lots if eta <= usable_until[name])
                     for name, lots in pool.items()}
        requirement = plan_production(dict(demand), available, recipes=recipes)
        for name, count in requirement.stock_used.items():
            _draw(pool, name, count, usable_until[name])
        # 整批加工的多产份额成为后续需求可用的预计供应。
        needed = Counter(demand)
        for name, batches in requirement.jobs.items():
            for ingredient, count in (recipes[name].inputs or {}).items():
                needed[ingredient] += batches * count
        surplus_ready = max(1, requirement.lower_bound_seconds)
        if surplus_ready <= horizon_seconds:
            for name, batches in requirement.jobs.items():
                recipe = recipes[name]
                if recipe.kind not in ("workshop", "livestock") or not recipe.output:
                    continue
                surplus = batches * recipe.output - (needed[name] - requirement.stock_used.get(name, 0))
                if surplus > 0:
                    pool[name].append((surplus_ready, surplus))
                    pool[name].sort()
        crop_priority = sorted(
            (name for name in requirement.basic_items if name in _BASE_ORDER),
            key=lambda name: (-requirement.basic_items[name] * (recipes[name].seconds or 0),
                              -requirement.basic_items[name], _BASE_ORDER.index(name)),
        )
        phase_plant[phase] = {name: requirement.jobs[name] for name in crop_priority}
        seeded.update(phase_plant[phase])
        priorities.extend(name for name in crop_priority if name not in priorities)
        phase_jobs[phase] = {name: count for name, count in requirement.jobs.items()
                             if recipes[name].kind in ("workshop", "livestock")}
        jobs.update(phase_jobs[phase])
        unresolved.update(requirement.unresolved)

    return SupplyPlan(dict(seeded), dict(jobs), protection.protected, tuple(priorities), phase_plant,
                      dict(unresolved), safety, phase_jobs, protection)

