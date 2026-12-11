"""布告决策使用已核实的货币报价和共享库存保护。"""
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import sys

from farm_recipe_catalog import plan_production
from farm_v2_economics import MARKET_PRICES
from farm_v2_supply import protection_for


@dataclass(frozen=True)
class BulletinValuePolicy:
    min_xp_per_coin: float = .10
    min_net_coins: int = 0
    max_replacement_seconds: int = 7200
    unknown_recheck_seconds: int = 600


@dataclass(frozen=True)
class BulletinDecision:
    action: str
    reason: str
    replacement_seconds: int | None = None
    material_value: int | None = None
    net_coins: int | None = None
    xp_per_coin: float | None = None
    cooldown_seconds: int | None = None
    scarce: tuple[str, ...] = ()

    def evidence(self):
        return asdict(self)


@lru_cache(maxsize=1)
def value_policy():
    filename = "bulletin_value_policy.json"
    path = Path(__file__).resolve().parent / "assets" / filename
    local = Path(sys.executable).resolve().with_name(filename)
    override = os.environ.get("SGS_TUNTIAN_BULLETIN_POLICY")
    selected = Path(override) if override else local if getattr(sys, "frozen", False) and local.is_file() else path
    policy = BulletinValuePolicy(**json.loads(selected.read_text(encoding="utf-8-sig")))
    if (type(policy.min_xp_per_coin) not in (int, float) or not math.isfinite(policy.min_xp_per_coin)
            or policy.min_xp_per_coin < 0 or type(policy.min_net_coins) is not int or policy.min_net_coins < 0
            or type(policy.max_replacement_seconds) is not int or policy.max_replacement_seconds <= 0
            or type(policy.unknown_recheck_seconds) is not int or policy.unknown_recheck_seconds < 60):
        raise ValueError("布告经营阈值无效。")
    return policy


@lru_cache(maxsize=1)
def verified_sale_prices():
    """已实拍的基础作物和成品报价，旧缓存价格只能用于敏感性分析。"""
    path = Path(__file__).resolve().parent / "assets" / "sale_quote_candidates.json"
    quotes = dict(MARKET_PRICES)
    for row in json.loads(path.read_text(encoding="utf-8"))["items"]:
        valid = {sample["total_coins"] // sample["quantity"]
                 for sample in row.get("current_live_quote_samples") or ()
                 if sample.get("evidence") and type(sample.get("quantity")) is int and sample["quantity"] > 0
                 and type(sample.get("total_coins")) is int and sample["total_coins"] > 0
                 and sample["total_coins"] % sample["quantity"] == 0}
        if len(valid) == 1:
            quotes[row["name"]] = valid.pop()
    return quotes


def evaluate_ordinary(task, demand, stock, protection, *, special_reserve=None, policy=None, prices=None,
                      cooldown_seconds=None):
    """比较交付、等待和免费刷新，源数据读不全时保留可疑订单。"""
    policy = value_policy() if policy is None else policy
    prices = verified_sale_prices() if prices is None else prices
    if task.state == "waiting":
        return BulletinDecision("hold", "cooldown", cooldown_seconds=cooldown_seconds)
    # 换掉确实没有材料的普通单，不必等物品名、库存数字和货币价值全部读出。
    if task.state == "unavailable" or any(
        not item.sufficient and item.held is not None and item.required is not None and item.held < item.required
        for item in task.requirements
    ):
        short = tuple(sorted({item.name for item in task.requirements if item.name and not item.sufficient}))
        return BulletinDecision("refresh", "ordinary_material_shortage", cooldown_seconds=cooldown_seconds, scarce=short)
    if not demand:
        return BulletinDecision("hold", "requirements_unconfirmed", cooldown_seconds=cooldown_seconds)
    missing = tuple(sorted(name for name, count in demand.items() if stock.get(name, count) < count))
    if type(task.coins) is not int or type(task.experience) is not int:
        return BulletinDecision("hold", "rewards_unconfirmed", cooldown_seconds=cooldown_seconds, scarce=missing)
    unknown_prices = tuple(sorted(name for name in demand if name not in prices))
    if unknown_prices:
        known_lower_value = sum(prices[name] * amount for name, amount in demand.items() if name in prices)
        if (task.coins - known_lower_value < policy.min_net_coins
                or task.experience / max(1, known_lower_value) < policy.min_xp_per_coin):
            return BulletinDecision("refresh", "below_value_even_at_known_lower_bound",
                                    cooldown_seconds=cooldown_seconds, scarce=unknown_prices)
        return BulletinDecision("hold", "sale_prices_unconfirmed", cooldown_seconds=cooldown_seconds,
                                scarce=unknown_prices)
    material_value = sum(prices[name] * amount for name, amount in demand.items())
    net = task.coins - material_value
    rate = task.experience / max(1, material_value)
    replacement = plan_production(demand)
    value = {"replacement_seconds": replacement.lower_bound_seconds if replacement.complete else None,
             "material_value": material_value, "net_coins": net, "xp_per_coin": rate,
             "cooldown_seconds": cooldown_seconds}
    if net < policy.min_net_coins or rate < policy.min_xp_per_coin:
        return BulletinDecision("refresh", "below_value_threshold", **value)
    if not protection.station_known or special_reserve is None:
        return BulletinDecision("hold", "priority_reservations_unconfirmed", **value)
    combined = dict(Counter(demand) + Counter({name: special_reserve.get(name, 0) for name in demand}))
    scarce = tuple(sorted(name for name, count in combined.items()
                          if stock.get(name, -1) < count + protection.protected.get(name, 0)))
    if (scarce or task.state != "ready" or not all(item.sufficient for item in task.requirements)
            or not protection.can_spend(combined, purpose="board")):
        return BulletinDecision("hold", "high_value_awaiting_stock", scarce=scarce or missing, **value)
    if replacement.complete and replacement.lower_bound_seconds > policy.max_replacement_seconds:
        return BulletinDecision("hold", "replenishment_too_slow", **value)
    return BulletinDecision("deliver", "positive_value_and_available_stock", **value)


def decide_ordinary(session, task, demand, stock):
    material = getattr(session, "bulletin_material_plan", None)
    reserves = material.requested if material is not None and material.reservations_complete else None
    before = getattr(session, "bulletin_last_cooldown", {})
    protection = protection_for(session, stock=stock)
    return evaluate_ordinary(task, demand, stock, protection, special_reserve=reserves,
                             cooldown_seconds=before.get(task.slot))

