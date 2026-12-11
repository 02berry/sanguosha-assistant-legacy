"""以一分钟复算经营决策，比较相同可复现情景中的五种策略。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

from farm_recipe_catalog import load_catalog
from farm_v2_economics import (
    BOARD_ORDERS, MARKET_PRICES, SEED_COSTS, STATION_LOADS, export_parameter_tables, recipe_document, write_csv,
)
from farm_v2_supply import DEFAULT_USAGE, build_supply_plan


STEP = 60
STRATEGIES = {
    "A": "原小麦优先（左92使用小麦，右侧兼顾补料）",
    "B": "库存需求驱动（补订单、生产和安全库存）",
    "C": "经验优先（只按已知订单经验排序，作物经验缺证）",
    "D": "净币优先（少量原料能力保留，余地按已知出售毛利）",
    "E": "综合滚动（订单、工坊连续供给、缺货与余额）",
}
SEEDS = {"月光宝盒": "月牙儿", "桃子": "桃树种子", "火龙果": "火龙树种子"}
BOARD_PRIORITY = {"西游": 0, "中秋": 1, "名仕": 2, "普通": 3}

DEFAULT_SCENARIO = {
    "name": "以真实订单报价构造的8小时共同反事实",
    "hours": 8,
    "plain_plots": 128,
    "golden_plots_excluded": 1,
    "orchard_plots": 25,
    "initial_stock": {
        "小麦": 50, "水稻": 3, "大豆": 1, "甘蔗": 9, "玉米": 1, "南瓜": 10,
        "豆腐": 8, "鸡蛋": 49, "鸡蛋饼": 5, "蜜桃引": 9, "豆豉": 7, "月牙儿": 5,
        "桃树种子": 6, "火龙树种子": 6, "面粉": 5, "鸡草料": 2, "马草料": 2, "羊草料": 2,
    },
    "initial_coins": 5000,
    "warehouse_capacity": 1030,
    "animal_slots": {"鸡舍": 1, "马厩": 1, "羊圈": 1},
    "orders": list(BOARD_ORDERS),
    "station_calls": list(STATION_LOADS),
    "crop_rewards": {},
    "field_action_cap_per_minute": None,
    "modeled_moon_harvests": 2,
    "same_wallet_scenario": True,
    "assumptions": {
        "inventory": "拼合示例库存，土地开局为空。各策略完全相同，不称历史一帧。",
        "board": "任务材料与奖励取对应照片，出现的时间人为固定。供应完成不刷出随机后继。",
        "station": "共用两张真实货单。规定0、4小时可装，非历史到站时点。不把单次1285奖励套给车次。",
        "orchard": "月光宝盒以确认过的两收为下界。桃/火龙果只计首收，生长间隔未补造；果园25格。",
        "capacity": "普通田128格，另1格黄金田因收益未知排除。畜养每类保守设1格，不是实机槽位。",
        "touch": "仅经济轮转，不含截图延迟和操作漏格。工坊槽位为实测座数，设置自动取餐。",
        "cash": "以普通水稻扣款证实同币袋，结合现报价和成本。其余即时收获收益和未证实奖励保持空。",
        "shortage": "任一基础原料低于由常用配方和生长期生成的同一安全库存，累计该分钟。",
    },
}


@dataclass(frozen=True)
class Job:
    item: str
    ready: int
    remaining_harvests: int = 1


class Simulation:
    def __init__(self, scenario, strategy):
        self.scenario = scenario
        self.strategy = strategy
        self.recipes = load_catalog()
        self.limit = round(3600 * scenario["hours"])
        self.storage = scenario["warehouse_capacity"]
        self.stock = Counter(scenario["initial_stock"])
        self.balance = scenario["initial_coins"]
        self.fields = [None] * scenario["plain_plots"]
        self.orchard = [None] * scenario["orchard_plots"]
        self.factory_slots = recipe_document()["parallel_slots"]
        self.factory = {station: [] for station in self.factory_slots | scenario["animal_slots"]}
        self.calls_done, self.orders_done = set(), set()
        self.consumed, self.produced, self.sold, self.planted = (Counter() for _ in range(4))
        self.cost, self.sale_coins, self.board_coins, self.board_xp = 0, 0, 0, 0
        self.direct_coins, self.direct_xp = 0, 0
        self.station_wait, self.no_stock, self.land_use, self.factory_use = 0, 0, 0, 0
        self.policy = None
        if scenario.get("inventory_policy_v21"):
            from farm_v2_supply import inventory_policy

            self.policy = inventory_policy()
        self.crops_lower = self.policy.minimum if self.policy else build_supply_plan({}).safety
        self.steps, self.events = 0, []
        self.actions_left = None
        self.pointer_limit = scenario.get("mouse_seconds_per_minute")
        self.pointer_left = self.pointer_limit
        self.pointer_costs = scenario.get("mouse_seconds_per_action", {})
        self.pointer_usage = Counter()
        self.shortages = Counter()
        self.station_arrivals = set()
        self.station_receipts = 0
        self.special_delivered = 0
        self.ordinary_refreshes = 0
        self.harvested = Counter()
        self.earned_crop_coins, self.earned_crop_xp = Counter(), Counter()
        self.wallet_link = scenario["same_wallet_scenario"]
        self.boards = sorted(scenario["orders"], key=lambda ob: (BOARD_PRIORITY[ob["category"]], ob["at"], ob["id"]))
        self.calls = sorted(scenario["station_calls"], key=lambda ob: (ob["at"], ob["id"]))

    def _operation(self, kind):
        field = kind in ("harvest", "sow")
        seconds = self.pointer_costs.get(kind, 0.0)
        if field and self.actions_left == 0:
            return False
        if self.pointer_left is not None and seconds > self.pointer_left + 1e-9:
            return False
        if field and self.actions_left is not None:
            self.actions_left -= 1
        if self.pointer_left is not None:
            self.pointer_left = max(0.0, self.pointer_left - seconds)
        self.pointer_usage[kind] += seconds
        return True

    def _station_reserve(self, now):
        return sum((Counter(call["inputs"]) for call in self.calls
                    if call["id"] not in self.calls_done and call["at"] <= now + 7200), Counter())

    def _check_availability(self, goods, purpose, now, product=None):
        if self.policy is None:
            return self._enough(goods)
        from farm_v2_supply import build_protection

        plan = build_protection(self.stock, station=self._station_reserve(now), policy=self.policy)
        return plan.can_spend(goods, purpose=purpose, product=product)

    def _space(self, count):
        return sum(self.stock.values()) + count <= self.storage

    def _enough(self, goods):
        return all(self.stock[item] >= count for item, count in goods.items())

    def _consume(self, goods):
        assert self._enough(goods), goods
        self.stock.subtract(goods)
        self.consumed.update(goods)

    def _produce(self, goods):
        assert self._space(sum(goods.values())), goods
        self.stock.update(goods)
        self.produced.update(goods)

    def _harvest(self, jobs, now, *, orchard=False):
        for idx, job in enumerate(jobs):
            if job is None or job.ready > now:
                continue
            recipe = self.recipes[job.item]
            if not self._space(recipe.output):
                continue
            if not self._operation("orchard_harvest" if orchard else "harvest"):
                break
            self._produce({job.item: recipe.output})
            if orchard and job.remaining_harvests > 1:
                if job.item == "月光宝盒":
                    jobs[idx] = Job(job.item, now + 2400, job.remaining_harvests - 1)
                else:
                    # 桃与火龙果后续间隔未知，保留立株和占地，不累计未知批次。
                    jobs[idx] = Job(job.item, self.limit + STEP, job.remaining_harvests - 1)
            else:
                jobs[idx] = None
            if not orchard:
                self.harvested[job.item] += 1
                proven = self.scenario.get("crop_rewards", {}).get(job.item, {})
                # 收成收益可以通过明确的情景参数输入，空值不转成经验预测。
                gain = {}
                for key, tracked in (("coins", self.earned_crop_coins), ("xp", self.earned_crop_xp)):
                    amount = proven.get(key, 0)
                    # 衰减及上限只在情景显式给出时启用，游戏默认没有推定曲线。
                    for threshold, after in sorted(proven.get(key + "_decline", ())):
                        if self.harvested[job.item] >= threshold:
                            amount = after
                    scope = self.scenario.get("global_crop_reward_caps", {}).get(key)
                    if scope is not None:
                        amount = min(amount, max(0, scope - sum(tracked.values())))
                    if key + "_cap" in proven:
                        amount = min(amount, max(0, proven[key + "_cap"] - tracked[job.item]))
                    tracked[job.item] += amount
                    gain[key] = amount
                self.direct_coins += gain["coins"]
                self.direct_xp += gain["xp"]
                if self.wallet_link:
                    self.balance += gain["coins"]

    def _receipts(self, now):
        for station, jobs in self.factory.items():
            pending = []
            for job in jobs:
                amount = self.recipes[job.item].output
                if job.ready <= now and self._space(amount) and self._operation("workshop_collect"):
                    self._produce({job.item: amount})
                else:
                    pending.append(job)
            self.factory[station] = pending
        self._harvest(self.fields, now)
        self._harvest(self.orchard, now, orchard=True)

    def _station_service(self, now):
        pending = [call for call in self.calls if call["at"] <= now and call["id"] not in self.calls_done]
        for call in sorted(pending, key=lambda row: (row["at"], row["id"])):
            if call.get("receipt_due") and call["id"] not in self.station_arrivals:
                if not self._operation("station_receive"):
                    self.station_wait += STEP
                    continue
                self.station_arrivals.add(call["id"])
                self.station_receipts += 1
                self.events.append((now, "驿站收货", call["id"], 0))
            if not self._enough(call["inputs"]) or not self._operation("station_dispatch"):
                self.station_wait += STEP
                continue
            self._consume(call["inputs"])
            self.calls_done.add(call["id"])
            self.events.append((now, "发车", call["id"], now - call["at"]))
            period = call.get("repeat_seconds")
            if period and call.get("repeat_remaining", 0) > 0 and now + period <= self.limit:
                nxt = dict(call, id=call["id"] + "/返程", at=now + period, receipt_due=True,
                           repeat_remaining=call["repeat_remaining"] - 1)
                self.calls.append(nxt)
        return sum((Counter(call["inputs"]) for call in pending if call["id"] not in self.calls_done), Counter())

    def _deliveries(self, now, cart_reserve=None):
        if cart_reserve is None:
            cart_reserve = self._station_service(now)
        priorities = sorted(self.boards, key=lambda order: (
            BOARD_PRIORITY[order["category"]], -(order.get("xp") or 0) if self.strategy == "C" else 0,
            -(order.get("coins") or 0) if self.strategy == "D" else 0, order["at"], order["id"],
        ))
        for order in priorities:
            if order["at"] > now or order["id"] in self.orders_done:
                continue
            if order["category"] == "普通":
                if not order.get("free_refresh") or not self._operation("board_refresh"):
                    continue
                self.orders_done.add(order["id"])
                self.ordinary_refreshes += 1
                self.events.append((now, "免费刷新普通布告", order["id"], 0))
                upcoming = order.get("after_refresh")
                if upcoming:
                    wait = max(STEP, order.get("refresh_seconds", STEP))
                    self.boards.append(dict(upcoming, id=order["id"] + "/刷新后", at=now + wait))
                continue
            required = {name: count + cart_reserve[name] for name, count in order["inputs"].items()}
            fits = (self._check_availability(order["inputs"], "board", now) if self.policy
                    else self._enough(required))
            if not fits:
                continue
            if not self._space(sum(order["bonus"].values()) - sum(order["inputs"].values())):
                continue
            if not self._operation("board_deliver"):
                continue
            self._consume(order["inputs"])
            self._produce(order["bonus"])
            self.orders_done.add(order["id"])
            self.special_delivered += 1
            self.board_coins += order["coins"]
            self.board_xp += order["xp"]
            if self.wallet_link:
                self.balance += order["coins"]
            self.events.append((now, "交付特殊布告", order["id"], order["coins"]))

    def _expected(self, jobs, now):
        amounts = defaultdict(list)
        for job in jobs:
            if job is not None:
                amounts[job.item].append((max(1, job.ready - now), self.recipes[job.item].output))
        return amounts

    def _supply(self, now):
        cart, board = Counter(), Counter()
        for event in self.calls:
            if event["id"] not in self.calls_done and event["at"] <= now + 7200:
                cart.update(event["inputs"])
        live_boards = [o for o in self.boards if o["id"] not in self.orders_done and o["at"] <= now + 3600
                       and o["category"] != "普通"]
        if self.strategy == "C":
            # 经验数值只来自订单实拍，优先准备经验较高的临近订单。
            live_boards = sorted(live_boards, key=lambda o: (BOARD_PRIORITY[o["category"]], -o["xp"]))[:1]
        for event in live_boards:
            board.update(event["inputs"])
        usage = dict(DEFAULT_USAGE)
        if self.strategy in ("B", "E"):
            needed_livestock = {"鸡蛋": 3, "马奶": 2, "羊毛": 1}
            usage.update(needed_livestock)
        reserved = {} if self.policy else {"小麦": 50}
        pending = (job for jobs in self.factory.values() for job in jobs)
        plan = build_supply_plan(self.stock, station=cart, special=board, reserved=reserved, usage=usage,
                                 **({"policy": self.policy} if self.policy else {}),
                                 planted=self._expected([*self.fields, *self.orchard], now),
                                 queued=self._expected(pending, now))
        return plan, cart + board

    def _start_jobs(self, now, plan, protected):
        queue = Counter(plan.jobs)
        priority = tuple(dict.fromkeys(name for phase in plan.phased_jobs.values() for name in phase))
        for name in priority:
            recipe = self.recipes[name]
            station = recipe.station
            allowed = self.factory_slots.get(station, self.scenario["animal_slots"].get(station, 0))
            purpose = "station_production" if name in plan.phased_jobs.get("station", {}) else "production"
            while queue[name] and len(self.factory[station]) < allowed and now + recipe.seconds <= self.limit:
                if self.policy:
                    if not self._check_availability(recipe.inputs, purpose, now, product=name):
                        break
                elif not self._enough({item: count + protected[item] for item, count in recipe.inputs.items()}):
                    break
                if not self._operation("workshop_enqueue"):
                    break
                self._consume(recipe.inputs)
                self.factory[station].append(Job(name, now + recipe.seconds))
                queue[name] -= 1

    def _sale(self, plan, now):
        if now % 600 and sum(self.stock.values()) < self.storage - 30:
            return
        # 默认半量，只出售不减少承诺和安全底线的仓存。
        for name in MARKET_PRICES:
            if name != "小麦" and self._space(15):
                continue
            default = self.policy.targets.get(name, 0) if self.policy else (50 if name == "小麦" else 0)
            target = max(default, plan.reserve.get(name, 0))
            while self.stock[name] > target:
                current = self.stock[name]
                amount = (current + 1) // 2
                after = current - amount
                # 小麦若不会侵犯计划原料，可选距离50最近的界面半量。
                if after < plan.reserve.get(name, 0) or abs(after - target) >= abs(current - target):
                    break
                if self.policy and not self._check_availability({name: amount}, "sale", now):
                    break
                if not self._operation("sale"):
                    break
                self.stock[name] = after
                self.sold[name] += amount
                value = amount * MARKET_PRICES[name]
                self.sale_coins += value
                if self.wallet_link:
                    self.balance += value

    def _plant_field(self, now, plan):
        shortage = Counter(plan.plant)
        rank = {name: index for index, name in enumerate(plan.priorities)}
        rates = {name: (MARKET_PRICES[name] * self.recipes[name].output - SEED_COSTS[name]) * 3600
                 / self.recipes[name].seconds for name in MARKET_PRICES}
        phases = plan.phased_plant
        setup = sum(self.pointer_costs.get(task, 0) for task in ("sow", "harvest"))
        setup += self.pointer_costs.get("sale", 0) / max(1, self.scenario.get("sale_batch_units", 25))
        pointer_share = (self.pointer_limit or 60) / (60 * max(1, len(self.fields)))
        pointer_rates = {name: (MARKET_PRICES[name] * self.recipes[name].output - SEED_COSTS[name])
                         / (setup + self.recipes[name].seconds * pointer_share)
                         for name in MARKET_PRICES} if setup else rates
        committed_space = sum(self.stock.values()) + sum(self.recipes[job.item].output
                                                        for job in self.fields if job is not None)
        headroom = int(self.scenario.get("protected_free_warehouse_units", 0))
        verified_xp = {name: values["xp"] for name, values in self.scenario.get("crop_rewards", {}).items()
                       if "xp" in values}
        for i, old in enumerate(self.fields):
            if self.actions_left == 0:
                break
            if old is not None:
                continue
            viable = [name for name in MARKET_PRICES if now + self.recipes[name].seconds <= self.limit
                      and self.balance >= SEED_COSTS[name]]
            if not viable:
                break
            candidates = [name for name in viable if shortage[name] > 0 and
                          (name in rank or self.strategy == "A")]
            if self.strategy == "A" and i < min(92, len(self.fields)):
                candidates = ["小麦"] if "小麦" in viable else []
            if self.strategy == "D" and i >= max(1, len(self.fields) // 4):
                candidates = [name for name in candidates if phases["station"].get(name) or phases["special"].get(name)]
            if candidates:
                if self.strategy == "E":
                    # 先保障硬需求，再在可行选项中平衡流动性、长周期缺货和单位产出。
                    def score(name):
                        fixed = phases["station"].get(name, 0), phases["special"].get(name, 0)
                        lead = self.recipes[name].seconds
                        liquidity = max(0, 1 - self.balance / 2500)
                        return (bool(fixed[0]), bool(fixed[1]),
                                (shortage[name] / max(1, plan.safety.get(name, 1))) * (lead / 3600 + 1)
                                + rates[name] * (.004 + .010 * liquidity)
                                + verified_xp.get(name, 0) * 600 / lead)
                    name = max(candidates, key=score)
                else:
                    name = min(candidates, key=lambda crop: rank.get(crop, len(rank)))
            elif self.strategy in ("A", "D", "E"):
                if self.strategy == "E":
                    spare = self.storage - headroom - committed_space
                    viable = [crop for crop in viable if self.recipes[crop].output <= spare]
                    if not viable:
                        continue
                name = max(viable, key=(pointer_rates if self.strategy == "E" and self.pointer_limit else rates).get)
            elif self.strategy == "C" and verified_xp:
                rated = [name for name in viable if name in verified_xp]
                if not rated:
                    continue
                name = max(rated, key=lambda crop: verified_xp[crop] * 3600 / self.recipes[crop].seconds)
            else:
                continue
            if not self._operation("sow"):
                break
            shortage[name] -= 1
            self.balance -= SEED_COSTS[name]
            self.cost += SEED_COSTS[name]
            self.planted[name] += 1
            committed_space += self.recipes[name].output
            self.fields[i] = Job(name, now + self.recipes[name].seconds)

    def _plant_fruit(self, now):
        for i, job in enumerate(self.orchard):
            if job is not None:
                continue
            name = next((name for name, seed in SEEDS.items() if self.stock[seed] > 0
                         and now + self.recipes[name].seconds <= self.limit), None)
            if name and self._operation("orchard_sow"):
                self._consume({SEEDS[name]: 1})
                turns = self.scenario["modeled_moon_harvests"] if name == "月光宝盒" else 3
                self.orchard[i] = Job(name, now + self.recipes[name].seconds, turns)
                self.planted[name] += 1

    def run(self):
        for now in range(0, self.limit + STEP, STEP):
            self.actions_left = self.scenario.get("field_action_cap_per_minute")
            self.pointer_left = self.pointer_limit
            cart = self._station_service(now) if self.policy and now < self.limit else None
            self._receipts(now)
            if now == self.limit:
                continue
            self._deliveries(now, cart)
            plan, protected = self._supply(now)
            self._sale(plan, now)
            self._start_jobs(now, plan, protected)
            self._plant_fruit(now)
            self._plant_field(now, plan)
            self.steps += 1
            short = tuple(name for name, target in self.crops_lower.items() if self.stock[name] < target)
            self.no_stock += STEP * bool(short)
            self.shortages.update(short)
            self.land_use += sum(job is not None for job in self.fields)
            self.factory_use += sum(len(self.factory[station]) for station in self.factory_slots)
            assert 0 <= sum(self.stock.values()) <= self.storage and self.balance >= 0
        truth = Counter(self.scenario["initial_stock"])
        truth.update(self.produced)
        truth.subtract(self.consumed)
        truth.subtract(self.sold)
        assert truth == self.stock
        hrs = self.scenario["hours"]
        coin_subtotal = self.sale_coins + self.board_coins + self.direct_coins - self.cost
        if self.wallet_link:
            assert self.balance - self.scenario["initial_coins"] == coin_subtotal
        summary = {
            "策略": self.strategy, "说明": STRATEGIES[self.strategy],
            "经验每小时_完整": None, "可归因经验每小时_已录分量": round((self.board_xp + self.direct_xp) / hrs, 2),
            "净货币每小时_完整": None,
            "同币情景净额每小时_已录分量": round(coin_subtotal / hrs, 2) if self.wallet_link else None,
            "播种花费": self.cost, "出售入账": self.sale_coins, "布告币": self.board_coins,
            "普通地收取格次": sum(self.produced[name] // self.recipes[name].output for name in SEED_COSTS),
            "普通地播种格次": sum(self.planted[name] for name in SEED_COSTS),
            "缺货时间分钟": self.no_stock // 60, "各物品低于最低库存分钟": dict(self.shortages),
            "普通土地利用率": round(self.land_use / (len(self.fields) * self.steps), 4),
            "已知工坊利用率": round(self.factory_use / (sum(self.factory_slots.values()) * self.steps), 4),
            "驿站总等待车分钟": self.station_wait // 60, "驿站发车数": len(self.calls_done),
            "特殊布告交付数": self.special_delivered, "月光宝盒产量": self.produced["月光宝盒"],
            "普通布告免费刷新数": self.ordinary_refreshes, "驿站收货次数": self.station_receipts,
            "鼠标操作时间分钟": round(sum(self.pointer_usage.values()) / 60, 2) if self.pointer_limit is not None else None,
            "期末仓存": sum(self.stock.values()), "未发车数": len(self.calls) - len(self.calls_done),
        }
        names = self.stock.keys() | self.planted.keys() | self.produced.keys()
        details = [{"策略": self.strategy, "物品": name, "初始现货": self.scenario["initial_stock"].get(name, 0),
                    "新植格次": self.planted[name], "产出或奖励": self.produced[name], "消耗": self.consumed[name],
                    "出售": self.sold[name], "期末现货": self.stock[name]}
                   for name in sorted(names)]
        return summary, details, [{"策略": self.strategy, "时刻秒": event[0], "事件": event[1],
                                   "任务": event[2], "附值": event[3]} for event in self.events]


def run_all(out, scenario, *, strategies=None):
    horizon = scenario["hours"] * 3600
    if horizon < STEP or horizon % STEP:
        raise ValueError("仿真时域须为正整数分钟")
    if not 0 < scenario["plain_plots"] <= 129 or sum(scenario["initial_stock"].values()) > scenario["warehouse_capacity"]:
        raise ValueError("初值超过田格或仓容")
    cap = scenario.get("field_action_cap_per_minute")
    if cap is not None and (type(cap) is not int or cap < 1):
        raise ValueError("每分钟普通田手势额度须为正整数")
    if len({entry["id"] for entry in scenario["orders"] + scenario["station_calls"]}) != (
            len(scenario["orders"]) + len(scenario["station_calls"])):
        raise ValueError("车辆和订单编号须唯一")
    out.mkdir(parents=True, exist_ok=True)
    export_parameter_tables(out)
    (out / "情景输入.json").write_text(json.dumps(scenario, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    metrics, items, events = [], [], []
    for strategy in strategies or STRATEGIES:
        result, stock, log = Simulation(scenario, strategy).run()
        metrics.append(result)
        items.extend(stock)
        events.extend(log)
    write_csv(out / "策略对比.csv", metrics)
    write_csv(out / "逐品库存流水.csv", items)
    write_csv(out / "订单与车辆事件.csv", events)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenario", type=Path, help="JSON情景，省略时用共同示例")
    args = parser.parse_args()
    scenario = json.loads(args.scenario.read_text(encoding="utf-8-sig")) if args.scenario else DEFAULT_SCENARIO
    for row in run_all(args.output, scenario):
        print(row)


if __name__ == "__main__":
    main()

