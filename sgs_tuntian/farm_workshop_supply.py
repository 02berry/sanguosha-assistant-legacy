"""按已核实的实际成品库存，为工坊空位选择可安全加工的配方。"""
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from farm_recipe_catalog import load_catalog, plan_production
from farm_v2_supply import build_protection, protection_for, remember_stock


# 补货目标用于上游缺口观测和同库存择优。
ORDINARY_TARGET = 12
FLOUR_TARGET = 24
_UNKNOWN_CARGO_CUSHION = 5


@lru_cache(maxsize=2)
def _reference(name):
    path = Path(__file__).resolve().parent / "assets" / "vision" / f"workshop_{name}_recipe.png"
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def _icon(frame, point):
    x, y = point
    return frame[y-19:y+19, x-19:x+19].copy()


def _matches_icon(icon, template):
    return cv2.matchTemplate(template, icon, cv2.TM_CCOEFF_NORMED).max() >= .94


@lru_cache(maxsize=1)
def _catalog_icons():
    names = sorted(name for name, recipe in load_catalog().items() if recipe.kind == "workshop")
    path = Path(__file__).resolve().parent / "assets" / "vision" / "workshop_catalog_recipes.png"
    atlas = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if atlas is None or atlas.shape != (42, 42 * len(names), 3):
        raise RuntimeError("工坊配方图谱与目录不一致。")
    return tuple(zip(names, np.split(atlas, len(names), axis=1)))


def _recipe_name(icon):
    ranked = sorted((float(cv2.matchTemplate(template, icon, cv2.TM_CCOEFF_NORMED).max()), name)
                    for name, template in _catalog_icons())
    score, name = ranked[-1]
    return name if score >= .94 and score - ranked[-2][0] >= .07 else None


def _queue_counts(frame, icons):
    """同一生产格同时命中相近的面粉袋时，取与该格最相像的配方。"""
    queue = frame[274:318, 120:836]
    candidates = []
    for idx, icon in enumerate(icons):
        for scale in (.46, .50, .54, .58, .62):
            small = cv2.resize(icon, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            scores = cv2.matchTemplate(queue, small, cv2.TM_CCOEFF_NORMED)
            maxima = (scores >= .83) & (scores == cv2.dilate(scores, np.ones((11, 11), np.uint8)))
            for y, x in zip(*np.nonzero(maxima)):
                candidates.append((float(scores[y,x]), int(x) + small.shape[1]//2, idx))
    centers = []
    counts = [0] * len(icons)
    for score, x, idx in sorted(candidates, reverse=True):
        if all(abs(x-other) > 19 for other in centers):
            centers.append(x)
            counts[idx] += 1
    return counts


@dataclass
class Reservation:
    icon: np.ndarray
    units: int
    name: str | None = None


class SupplyPlan:
    def __init__(self, frame, recipes, earlier, *, material=None, inventory=None, station=None, session=None):
        self.points = recipes
        self.icons = [_icon(frame, point) for point in recipes]
        self.names = [_recipe_name(icon) for icon in self.icons]
        self.pending = _queue_counts(frame, self.icons)
        self.flour = [name == "面粉" or _matches_icon(icon, _reference("flour"))
                      for name, icon in zip(self.names, self.icons)]
        feed = any(_matches_icon(icon, _reference("feed")) for icon in self.icons)
        self.batch = 2 if feed else 1
        self.recipes = load_catalog()
        self.reservations = earlier
        self.prior = [sum(entry.units for entry in earlier if (
            entry.name == name if entry.name and name else cv2.absdiff(entry.icon, icon).mean() < 8
        )) for name, icon in zip(self.names, self.icons)]
        self.inventory = inventory if inventory is not None else dict(material.available if material else {})
        self.requested = {name: amount for name, amount in material.requested.items()
                          if name in material.available and name in self.recipes} if material else {}
        self.session = session
        self.station = station
        self.special_reserve = material.requested if material else {}
        self.priority = set()
        self.blocked = ()
        self.skipped_lower_stock = ()
        self.stock_probes = ()
        self.restart_recipe = None
        self._fallback = {}
        self._reported_fallback = set()

    def _batch_size(self, name):
        return self.recipes[name].output if name else self.batch

    def _goal(self, recipe, is_flour, protection):
        if is_flour:
            return FLOUR_TARGET
        if recipe.name == "米粉":
            rice_floor = max(protection.targets.get("水稻", 0), protection.protected.get("水稻", 0))
            rice_surplus = max(0, protection.stock.get("水稻", 0) - rice_floor)
            extra = rice_surplus // recipe.inputs["水稻"] * recipe.output
            return min(FLOUR_TARGET, ORDINARY_TARGET + extra)
        return ORDINARY_TARGET

    def _surplus_safeguard(self, ingredients, protection):
        """货单待补时，只用本轮核实过且显著超过保护量的日常原料。"""
        session = self.session
        if session is None or getattr(session, "station_panel_status", None) not in ("load", "shortage"):
            return None
        cargo = getattr(session, "station_demand", None)
        total, recognized = getattr(cargo, "total_slots", None), getattr(cargo, "recognized_slots", None)
        if type(total) is not int or type(recognized) is not int or not 0 <= recognized < total:
            return None
        current = getattr(session, "workshop_raw_stock_verified", ()) or ()
        if any(item not in current or item not in self.inventory or item not in protection.targets
               for item in ingredients):
            return None
        missing = total - recognized
        protected = protection.protected
        floors = {item: max(protection.targets[item], protected.get(item, 0) + self.special_reserve.get(item, 0))
                  + missing * _UNKNOWN_CARGO_CUSHION for item in ingredients}
        if any(protection.stock.get(item, -1) - count < floors[item] for item, count in ingredients.items()):
            return None
        return missing, floors

    def choose(self, stocks, unavailable):
        for name, stock in zip(self.names, stocks):
            if name is not None and stock is not None:
                self.inventory[name] = stock
        expected = Counter()
        for entry in self.reservations:
            if entry.name:
                expected[entry.name] += entry.units
        for name, count in zip(self.names, self.pending):
            if name:
                expected[name] += count * self._batch_size(name)
        if self.session is not None:
            remember_stock(self.session, self.inventory)
            protection = protection_for(self.session, planned=expected)
        else:
            protection = build_protection(self.inventory, station=self.station, planned=expected)
        available = Counter(self.inventory) + expected
        needed = plan_production(self.requested, available) if self.requested else None
        station_jobs = set(protection.station_jobs)
        self.priority = station_jobs | (set(needed.jobs) if needed else set())
        rolling_jobs = set()
        immediate = Counter()
        if self.session is not None:
            from farm_livestock import imminent_feed_targets
            from farm_v22_demand import idle_workshop_inputs, live_production_usage, observe_workshop_shortage

            rolling = live_production_usage(self.session)
            immediate.update(imminent_feed_targets(self.session))
            immediate.update(idle_workshop_inputs(self.session))
            if rolling:
                forecast_stock = {name: max(0, amount - protection.protected.get(name, 0)
                                                 - self.requested.get(name, 0))
                                  for name, amount in available.items()}
                rolling_jobs = set(plan_production(rolling, forecast_stock).jobs)
        # 先走正常门禁，待补车辆的例外只用本轮核实的大幅库存余量。
        known_reservations = protection if protection.station_known else replace(protection, station_known=True)
        choices, blocked, probes, restart = [], [], [], []
        self._fallback.clear()
        for index, (point, stock, name) in enumerate(zip(self.points, stocks, self.names)):
            if stock is None or point in unavailable:
                continue
            urgent = name in self.priority
            recipe = self.recipes.get(name)
            if recipe is None or recipe.inputs is None:
                continue
            total = stock + self.prior[index] + self.pending[index] * self._batch_size(name)
            immediate_goal = immediate[name]
            if immediate_goal:
                immediate_goal += protection.protected.get(name, 0) + self.requested.get(name, 0)
            immediate_short = total < immediate_goal
            goal = max(immediate_goal, self._goal(recipe, self.flour[index], protection))
            if self.session is not None:
                observe_workshop_shortage(self.session, recipe, total, goal, protection)
            purpose = "station_production" if name in station_jobs else "production"
            if protection.station_known and all(item in protection.stock for item in recipe.inputs):
                floors = (Counter(protection.minimum) + Counter(protection.station_direct)
                          if name in station_jobs else Counter(protection.protected))
                if not urgent:
                    floors.update(self.requested)
                missing = sum(max(0, amount + floors[item] - protection.stock[item])
                              for item, amount in recipe.inputs.items())
                if missing:
                    restart.append((not immediate_short, not urgent, missing, stock, index))
            if not protection.can_spend(recipe.inputs, purpose=purpose, product=name):
                unknown = any(item not in protection.stock for item in recipe.inputs)
                if self.session is not None and unknown:
                    self.session.inventory_recheck = True
                if (self.session is not None and not protection.station_known
                        and known_reservations.can_spend(recipe.inputs, purpose=purpose, product=name)):
                    from farm_services import request_station_manifest_recheck

                    request_station_manifest_recheck(self.session)
                safeguard = self._surplus_safeguard(recipe.inputs, protection) if not protection.station_known else None
                if safeguard is None:
                    known_inputs = {item: amount for item, amount in recipe.inputs.items() if item in protection.stock}
                    can_read = protection.station_known or all(item in protection.targets for item in recipe.inputs)
                    if unknown and can_read and known_reservations.can_spend(known_inputs, purpose=purpose, product=name):
                        probes.append((not immediate_short, stock, index))
                    reason = "驿站货单待核" if not protection.station_known else (
                        "原料库存待核" if unknown else "原料需保留或不足")
                    blocked.append((stock, index, f"{name}现货{stock}，{reason}"))
                    continue
                self._fallback[index] = safeguard
            # 普通加工仍让特级订单保留直接交付品，驿站生产可以动用其上游预留。
            if purpose == "production" and not urgent and any(
                protection.stock[item] - amount < protection.protected.get(item, 0) + self.requested.get(item, 0)
                for item, amount in recipe.inputs.items()
            ):
                blocked.append((stock, index, f"{name}现货{stock}，原料需预留给特殊布告"))
                continue
            choices.append((not immediate_short, stock, name not in station_jobs, not urgent, name not in rolling_jobs,
                            total >= goal, total, index))
        chosen = min(choices) if choices else None
        blocked.sort()
        self.blocked = tuple(reason for _, _, reason in blocked)
        self.skipped_lower_stock = tuple(reason for stock, _, reason in blocked if chosen is not None and stock < chosen[1])
        self.stock_probes = tuple(index for regular, stock, index in sorted(probes)
                                  if chosen is None or (regular, stock) <= chosen[:2])
        self.restart_recipe = self.names[min(restart)[-1]] if not choices and restart else None
        return chosen[-1] if chosen is not None else None

    def hold_inputs(self, index):
        recipe = self.recipes[self.names[index]]
        source = getattr(self.session, "supply_stock", {})
        for name, count in recipe.inputs.items():
            if (held := self.inventory.get(name, source.get(name))) is not None:
                self.inventory[name] = max(0, held - count)
        if self.session is not None:
            remember_stock(self.session, self.inventory)

    def add(self, index):
        self.pending[index] += 1
        self.hold_inputs(index)
        if index in self._fallback and index not in self._reported_fallback:
            missing, floors = self._fallback[index]
            summary = "、".join(f"{name}{count}份" for name, count in floors.items())
            self.session.log(f"驿站有{missing}箱待核，工坊仅用已核实富余原料排产{self.names[index]}，本次至少留{summary}。")
            self._reported_fallback.add(index)

    def reserve(self):
        self.reservations.extend(Reservation(icon, count * self._batch_size(name), name)
                                 for icon, count, name in zip(self.icons, self.pending, self.names) if count)
