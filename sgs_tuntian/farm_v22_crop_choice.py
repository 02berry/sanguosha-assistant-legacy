"""按已核实的每格经验和周期安排生产链之外的余地。"""
from __future__ import annotations

from math import isfinite
from numbers import Real

from farm_recipe_catalog import load_catalog


def choose_spare_crop(eligible, *, verified_xp=None, verified_depleted=(), seconds=None):
    """仅比较同一收益口径下的已核实数据。小麦仍有收益但具体数值未知时保留基线。"""
    catalog = load_catalog()
    verified_xp = verified_xp or {}
    periods = {name: recipe.seconds for name, recipe in catalog.items() if recipe.kind == "crop"}
    periods.update(seconds or {})
    depleted = set(verified_depleted)
    usable = [name for name in dict.fromkeys(eligible) if name not in depleted and periods.get(name)]
    known = {name: float(verified_xp[name]) / periods[name] for name in usable
             if isinstance(verified_xp.get(name), Real) and not isinstance(verified_xp[name], bool)
             and isfinite(verified_xp[name]) and verified_xp[name] >= 0}
    if "小麦" in usable and "小麦" not in known:
        return "小麦"
    positive = {name: rate for name, rate in known.items() if rate > 0}
    if positive:
        return max(positive, key=lambda name: (positive[name], -periods[name], name))
    # 只在已知收益均为零或不可选时，优先尝试周期短且收益尚未确认的作物。
    unknown = [name for name in usable if name not in known]
    return min(unknown, key=lambda name: (periods[name], name), default=None)
