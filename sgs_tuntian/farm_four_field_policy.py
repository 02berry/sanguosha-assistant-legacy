"""为两片经营主田和两片补料田选择当前作物。"""

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from time import monotonic

from farm_v2_economics import CROP_KEYS
from farm_wheat_debuff import (active_crop_debuff, crop_base_growth_seconds, crop_growth_seconds, crop_period_source,
                              net_coins_per_hour)


_NAMES = {key: name for name, key in CROP_KEYS.items()}
_PROVISIONAL_XP = {
    "wheat": (1, "用户既往观察与历史配置"),
    "rice": (1, "用户观察待复核"),
    "soy": (2, "历史配置待复核"),
    "cane": (4, "用户观察待复核"),
    "corn": (1, "用户观察待复核，与历史配置4有出入"),
    "pumpkin": (7, "历史配置待复核"),
}
_SUPPLY_PHASES = (
    ("station", "驿站预留补料"),
    ("minimum", "基础保护库存"),
    ("special", "特殊布告补料"),
    ("chain", "工坊及畜养上游补料"),
    ("safety", "日常安全库存"),
)
NO_VERIFIED_SUPPLY_DEFICIT = "补料田暂无已核实的原料缺口"


@dataclass(frozen=True)
class FourFieldCrop:
    crop: str
    reason: str


def _supply_choice(session, rotation, periods):
    plan = getattr(session, "v2_supply_plan", None)
    phased = plan.phased_plant if plan else {}
    use = dict(rotation.deficits)
    priority = tuple(dict.fromkeys((*rotation.crop_priority, *periods)))
    observed = set(plan.protection.stock if plan else ())
    observed.update(_NAMES[crop] for crop, count in getattr(rotation, "stocks", {}).items()
                    if crop in _NAMES and count is not None)
    # 未读到现货时，轮作只采信已确认的驿站与特殊布告需求。
    commitments = {name: sum(phased.get(phase, {}).get(name, 0) for phase in ("station", "special"))
                   for name in _NAMES.values() if name not in observed}
    # 已播补料在轮作状态中扣减，优先抵消更早的需求阶段。
    used = {name: max(0, commitments.get(name, count) - use.get(CROP_KEYS[name], 0))
            for name, count in (plan.plant.items() if plan else ()) if name in CROP_KEYS}
    for phase, reason in _SUPPLY_PHASES:
        for crop in priority:
            if crop not in periods or use.get(crop, 0) <= 0:
                continue
            name = _NAMES[crop]
            if name in commitments and phase not in ("station", "special"):
                continue
            units = phased.get(phase, {}).get(name, 0)
            assigned = min(units, used.get(name, 0))
            used[name] = used.get(name, 0) - assigned
            if units > assigned:
                deficit = min(use[crop], units - assigned)
                return FourFieldCrop(crop, f"{reason}优先{name}，阶段缺口约{deficit}格，本田统一播种")
    for crop in priority:
        if crop in periods and use.get(crop, 0) > 0:
            name = _NAMES[crop]
            deficit = min(use[crop], commitments[name]) if name in commitments else use[crop]
            if deficit > 0:
                return FourFieldCrop(crop, f"已核实的{name}缺口约{deficit}格，本田统一播种")
    return None


def _crop_xp(session, crop):
    verified = getattr(session, "v22_crop_xp_per_plot", None) or {}
    amount = verified.get(_NAMES[crop])
    if isinstance(amount, Real) and not isinstance(amount, bool) and isfinite(amount) and amount >= 0:
        return float(amount), "本日普通田账本实测"
    return _PROVISIONAL_XP[crop]


def _primary_choice(session, periods, now):
    wheat_period = periods.get("wheat")
    effects = {crop: effect.percent for crop in periods
               if (effect := active_crop_debuff(session, crop, now=now)) is not None}
    if (wheat_period is not None and not effects and _crop_xp(session, "wheat")[0] > 0
            and wheat_period <= crop_base_growth_seconds("wheat") + 10):
        return FourFieldCrop("wheat", f"主田优先小麦，当前约{wheat_period / 60:.1f}分钟成熟")

    inputs = {crop: (*_crop_xp(session, crop), crop_period_source(session, crop, now=now)) for crop in periods}
    evidence = tuple(sorted((crop, round(periods[crop] / 5), effects.get(crop), *inputs[crop]) for crop in periods))
    cached = getattr(session, "_four_field_primary_xp_comparison", None)
    if cached is not None and cached[0] == evidence:
        return cached[1]

    rates = {crop: inputs[crop][0] * 3600 / seconds for crop, seconds in periods.items()}
    order = sorted(rates, key=lambda crop: (rates[crop], net_coins_per_hour(_NAMES[crop], periods[crop]),
                                           -periods[crop]), reverse=True)
    best = order[0]
    _, xp_source, period_source = inputs[best]
    reason = (f"按单位时间经验选择{_NAMES[best]}，预计{rates[best]:.1f}经验/格/小时，"
              f"{periods[best] / 60:.1f}分钟成熟。经验依据{xp_source}，周期依据{period_source}")
    choice = FourFieldCrop(best, reason)
    session._four_field_primary_xp_comparison = evidence, choice
    log = getattr(session, "log", None)
    if log is not None:
        comparison = "、".join(f"{_NAMES[crop]}{rates[crop]:.1f}经验/格/小时"
                              f"（{inputs[crop][1]}，{periods[crop] / 60:.1f}分钟，{inputs[crop][2]}）"
                              for crop in order)
        log(f"主田作物经验估算 {comparison}。")
    return choice


def choose_four_field_crop(session, rotation, *, primary, eligible, now=None):
    """两片主田比较经验效率，补料田按已核实供需选择。"""
    now = monotonic() if now is None else now
    periods = {crop: period for crop in dict.fromkeys(eligible) if crop in _NAMES and
               rotation.crop_review.get(crop, 0) <= now and (period := crop_growth_seconds(session, crop, now=now))}
    if not periods:
        return None
    if primary:
        return _primary_choice(session, periods, now)
    if (choice := _supply_choice(session, rotation, periods)) is not None:
        return choice
    # 补料没有可核的缺口时仍可利用空田。只在整田收空时选下一轮的单一作物。
    choice = _primary_choice(session, periods, now)
    return FourFieldCrop(choice.crop, f"补料田暂无确认缺口，整片临时安排{_NAMES[choice.crop]}")


def choose_economic_crop(session, rotation, eligible, *, now):
    """一键种植的余田，按扣种子费后的每格每小时净收益排序。"""
    periods = {crop: crop_growth_seconds(session, crop, now=now) for crop in eligible
               if rotation.crop_review.get(crop, 0) <= now}
    ranked = [(net_coins_per_hour(_NAMES[crop], seconds), -seconds, crop)
              for crop, seconds in periods.items() if seconds > 0]
    if not ranked:
        return None
    rate, _, crop = max(ranked)
    effect = active_crop_debuff(session, crop, now=now)
    status = f"、减益{effect.percent}%" if effect is not None else ""
    return FourFieldCrop(crop, f"余田统一播种{_NAMES[crop]}，约{rate:.1f}屯田币/格/小时，"
                              f"成熟周期{periods[crop] / 60:.1f}分钟{status}")


def growth_primary_crop(session, level):
    """使用同一套经验排序，只比较当前等级可播、能够核对播后结果的普通作物。"""
    from crop_vision import batch_crop_supported
    from farm_beginner_progress import upcoming_unlocks
    from farm_v2_economics import SEED_COSTS
    from farm_yield_meter import read_tuntian_coins

    if not level:
        return "wheat"
    now = monotonic()
    wheat = crop_growth_seconds(session, "wheat", now=now)
    if (wheat <= crop_base_growth_seconds("wheat") + 10 and _crop_xp(session, "wheat")[0] > 0
            and not active_crop_debuff(session, "wheat", now=now)):
        return "wheat"
    coins = read_tuntian_coins(session.last_frame)
    periods = {"wheat": wheat}
    crops = ("wheat", "rice", "soy", "cane", "corn", "pumpkin")
    for current in range(1, level + 1):
        for item in upcoming_unlocks(current)["crops"]:
            if 10002 <= item <= 10006:
                crop = crops[item - 10001]
                if batch_crop_supported(crop) and coins is not None and coins >= SEED_COSTS[_NAMES[crop]]:
                    periods[crop] = crop_growth_seconds(session, crop, now=now)
    return _primary_choice(session, periods, now).crop


def assign_field_crop(session, rotation, ledger, region, *, occupied, fully_empty, eligible, wheat_only, now):
    """同一田区的播种计划锁定至一轮收空，现场已核实的作物优先。"""
    eligible = tuple(eligible)
    current, _ = ledger.field_crops.get(region.key, (None, False))
    kinds = {crop for crop in occupied.values() if crop in _NAMES}
    if not fully_empty:
        if len(kinds) > 1:
            return None, "现有多种作物，等收空后再为整田选择单一作物"
        detected = next(iter(kinds), None)
        if detected is not None:
            ledger.set_field_crop(region.key, detected, started=True)
            current = detected
        if current not in eligible:
            return None, "整田作物仍待核对或有上一轮作物未收空"
        return FourFieldCrop(current, f"沿用本田的{_NAMES[current]}，补满本轮空地"), None
    primary = region.key in getattr(session, "primary_field_keys", ())
    if wheat_only:
        choice = FourFieldCrop("wheat", "纯小麦模式，整田统一播种")
    else:
        choice = choose_four_field_crop(session, rotation, primary=primary, eligible=eligible, now=now)
    if choice is None:
        if not primary and not any(rotation.deficits.get(crop, 0) > 0 for crop in eligible):
            return None, NO_VERIFIED_SUPPLY_DEFICIT
        return None, "没有核实可播种的合适作物"
    ledger.set_field_crop(region.key, choice.crop)
    return choice, None
