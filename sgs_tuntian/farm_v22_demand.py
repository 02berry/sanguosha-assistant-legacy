"""将已观察的设施和经营消耗转换成滚动生产需求。"""
from collections import Counter
from contextlib import closing
from datetime import UTC, datetime, timedelta
import json
from math import ceil
import sqlite3
from time import monotonic

from farm_recipe_catalog import load_catalog
from farm_telemetry import default_database


_WORKSHOP_OBSERVATION_TTL = 15 * 60


def observe_idle_workshop(session, identity, recipe=None, *, now=None):
    """每座已核实停工的工坊，只为下一批可恢复生产的配方登记一次用料。"""
    from farm_workshop import _same_building

    now = monotonic() if now is None else now
    rows = getattr(session, "idle_workshop_recipes", [])
    if not rows and recipe is None:
        return
    previous = next((old for key, old, _ in rows if _same_building(key, identity)), None)
    current = [(key, name, seen) for key, name, seen in rows
               if now - seen < _WORKSHOP_OBSERVATION_TTL and not _same_building(key, identity)]
    if recipe is not None:
        current.append((identity, recipe, now))
    session.idle_workshop_recipes = current
    if previous != recipe:
        session.production_demand_changed = True
        if recipe:
            getattr(session, "ready_idle_recipes", set()).discard(recipe)


def _idle_workshop_batches(session, now):
    return Counter(name for _, name, seen in getattr(session, "idle_workshop_recipes", ())
                   if now - seen < _WORKSHOP_OBSERVATION_TTL)


def idle_workshop_inputs(session, *, now=None):
    now = monotonic() if now is None else now
    catalog = load_catalog()
    needed = Counter()
    for name, batches in _idle_workshop_batches(session, now).items():
        needed.update({item: amount * batches for item, amount in catalog[name].inputs.items()})
    return dict(needed)


def observe_workshop_shortage(session, recipe, total, target, protection, *, now=None):
    """记录工坊现货与排产目标之间由已知原料不足造成的缺口。"""
    now = monotonic() if now is None else now
    if not recipe.inputs or not recipe.output:
        return
    batches = ceil(max(0, target - total) / recipe.output)
    known = protection.stock
    protected = protection.protected
    missing = {name: batches * amount + protected.get(name, 0) - known[name]
               for name, amount in recipe.inputs.items() if name in known and
               known[name] < batches * amount + protected.get(name, 0)} if batches else {}
    observations = getattr(session, "workshop_shortage_observations", None)
    if observations is None:
        observations = session.workshop_shortage_observations = {}
    previous = observations.get(recipe.name)
    if missing:
        observations[recipe.name] = (now, target, missing)
        if previous is None or now - previous[0] >= _WORKSHOP_OBSERVATION_TTL or previous[2] != missing:
            session.production_demand_changed = True
            supplies = "、".join(f"{name}{count}" for name, count in missing.items())
            session.log(f"工坊补货目标{recipe.name}{target}份，现货与在制{total}份，核实上游缺{supplies}份。")
    elif not batches or all(name in known for name in recipe.inputs):
        observations.pop(recipe.name, None)


def _include_live_targets(session, usage, now, horizon_seconds):
    from farm_livestock import imminent_feed_targets
    from farm_v2_supply import protection_for

    result = dict(usage)
    for feed, count in imminent_feed_targets(session, now=now, horizon_seconds=horizon_seconds).items():
        # 产能历史和本轮空碗观察对应同一批动物，取下限的较大值。
        result[feed] = max(result.get(feed, 0), count)
    idle = _idle_workshop_batches(session, now)
    if idle:
        held = protection_for(session)
        catalog = load_catalog()
        special = getattr(getattr(session, "bulletin_material_plan", None), "requested", {})
        ready = {name for name in idle if held.can_spend(catalog[name].inputs) and all(
            held.stock[item] - amount >= held.protected.get(item, 0) + special.get(item, 0)
            for item, amount in catalog[name].inputs.items())}
        if ready - getattr(session, "ready_idle_recipes", set()):
            session.workshop_next_output = min(now, getattr(session, "workshop_next_output", float("inf")))
        session.ready_idle_recipes = ready
    for name, batches in idle.items():
        stock = getattr(session, "supply_stock", {}).get(name)
        if stock is not None:
            arrivals = getattr(session, "workshop_supply_queue", {}).get(name, ())
            queued = sum(count for eta, count in arrivals if 0 <= eta <= horizon_seconds)
            result[name] = max(result.get(name, 0), stock + queued + batches * load_catalog()[name].output)
    for product, (observed_at, target, _) in getattr(session, "workshop_shortage_observations", {}).items():
        if now - observed_at < _WORKSHOP_OBSERVATION_TTL:
            result[product] = max(result.get(product, 0), target)
    return result


def observed_chain_usage(sections, recent_materials, *, horizon_seconds=4 * 3600, recipes=None):
    recipes = load_catalog() if recipes is None else recipes
    usage = Counter()
    for row in sections.get("livestock", {}).values():
        period = row.get("period_seconds")
        capacity = row.get("animals")
        feed_each = row.get("feed_per_animal")
        feed = row.get("feed_item")
        if (feed in recipes and type(period) is int and period > 0 and
                type(capacity) is int and capacity > 0 and type(feed_each) is int and feed_each > 0):
            usage[feed] += ceil(horizon_seconds * capacity * feed_each / period)
    workshop_capacity = Counter()
    for row in sections.get("workshop", {}).values():
        slots = row.get("parallel_slots")
        facility = row.get("facility")
        if facility and type(slots) is int and slots > 0:
            workshop_capacity[facility] += slots
    by_station = {}
    for product, count in recent_materials.items():
        recipe = recipes.get(product)
        if (product not in usage and recipe and recipe.seconds and recipe.output and
                recipe.station in workshop_capacity and type(count) is int and count > 0):
            by_station.setdefault(recipe.station, {})[product] = count
    for station, orders in by_station.items():
        seconds = sum(ceil(count / recipes[name].output) * recipes[name].seconds for name, count in orders.items())
        ratio = min(1, horizon_seconds * workshop_capacity[station] / seconds)
        for name, count in orders.items():
            quantity = int(count * ratio)
            if quantity:
                usage[name] += quantity
    return dict(usage)


def _observed_orders(session, horizon_seconds):
    ledger = getattr(session, "telemetry", None)
    database = ledger.database if ledger is not None else default_database()
    if not database.is_file():
        return {}
    today = datetime.now(UTC)
    window = 24 * 3600
    cutoff = (today - timedelta(seconds=window)).isoformat()
    account = getattr(session, "telemetry_account", "local")
    counts = Counter()
    try:
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True, timeout=.35)) as connection:
            events = connection.execute(
                "SELECT action,extra_json FROM events WHERE source='live' AND account=? "
                "AND julianday(occurred_at)>=julianday(?) AND quantity>0 "
                "AND action IN ('station_dispatch','bulletin_deliver')", (account, cutoff))
            for action, stored in events:
                event = json.loads(stored or "{}")
                demand = event.get("manifest") if action == "station_dispatch" else event.get("materials")
                if isinstance(demand, dict):
                    counts.update({name: amount for name, amount in demand.items()
                                   if type(amount) is int and amount > 0})
    except (OSError, sqlite3.Error, ValueError):
        return {}
    return {name: ceil(count * horizon_seconds / window) for name, count in counts.items()}


def live_production_usage(session, *, horizon_seconds=4 * 3600):
    """保持数十秒缓存，避免在每轮视觉扫描中重复查询SQLite。"""
    now = monotonic()
    cached = getattr(session, "_v22_chain_usage", None)
    if cached and cached[0] == horizon_seconds and now - cached[1] < 45:
        return _include_live_targets(session, cached[2], now, horizon_seconds)
    from farm_capacity import read_capacity

    try:
        report = read_capacity(database=getattr(session, "capacity_database", None),
                               account=getattr(session, "telemetry_account", "local"))
    except (OSError, sqlite3.Error, ValueError):
        report = {}
    observed = _observed_orders(session, horizon_seconds)
    usage = observed_chain_usage(report.get("sections", {}), observed, horizon_seconds=horizon_seconds)
    session._v22_chain_usage = (horizon_seconds, now, usage)
    session.v22_crop_xp_per_plot = update_spare_crop_evidence(session)
    if cached is None or cached[2] != usage:
        items = "、".join(f"{item}{count}" for item, count in sorted(usage.items()))
        session.log(f"4小时生产链需求（设施与账本）{items or '当前实拍证据不足，沿用最低库存、直接货单与作物日常目标'}。")
    return _include_live_targets(session, usage, now, horizon_seconds)


def update_spare_crop_evidence(session):
    """只采用本日普通地同一作物已确证且能归因的正经验/格。"""
    ledger = getattr(session, "telemetry", None)
    database = ledger.database if ledger is not None else default_database()
    if not database.is_file():
        return {}
    sql = """
        SELECT item, SUM(xp_delta)/TOTAL(quantity) AS rate
        FROM events
        WHERE source='live' AND account=? AND local_day=date('now','+8 hours')
          AND action='harvest' AND land_type='ordinary' AND unit='plots'
          AND xp_delta>0 AND quantity>0 AND attribution IN ('clean','level_transition') AND item<>'mixed'
        GROUP BY item
    """
    try:
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True, timeout=.35)) as connection:
            return dict(connection.execute(sql, (getattr(session, "telemetry_account", "local"),)))
    except (OSError, sqlite3.Error):
        return {}

