"""时序可行的滚动近似排程。大型 MILP 达不到交互时限时，可复算地生成批次计划。"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import ceil, floor

from farm_recipe_catalog import Recipe, plan_production
from farm_v22_rolling import _ordinary_ok, _validate


@dataclass
class Run:
    name: str
    ready: float
    count: int
    second_cut: bool = False


def schedule_forward(plan):
    _validate(plan)
    stock, coins = Counter(plan.opening_inventory), plan.opening_coins
    opening_cash = coins
    pending = {order.identity: order for order in plan.orders}
    station = {key: item for key, item in pending.items() if item.category == "station"}
    work = []
    tape, flow = [], []
    processes = {job.product: job for job in plan.processes}
    recipes = {name: Recipe(name, job.kind, job.group, job.inputs, job.output, job.seconds, 0, ())
               for name, job in processes.items()}
    touch_kinds = {
        "crop": ("播种", "收割"), "orchard": ("果园播种", "果园采收"),
        "workshop": ("开工", "出货"), "livestock": ("喂养", "畜养收取"),
    }
    hard_floor = Counter(plan.floor)
    targets = Counter(plan.targets)
    sent = {}
    usage = Counter()
    occupancy_sum, occupancy_peak = Counter(), Counter()
    pending_cap = Counter(plan.xp_caps)
    pending_cap.subtract(plan.harvested_today)
    xp, moon, any_short, short_unit_minutes, warehouse_peak = 0, 0, 0, 0, sum(stock.values())
    calendar = sorted((eta, name, amount) for name, arrivals in plan.arrivals.items() for eta, amount in arrivals)
    step_time, deadline, cursor = 0, 0, 0

    def audit():
        nonlocal warehouse_peak
        assert sum(stock.values()) <= plan.warehouse_capacity
        assert all(value >= 0 for value in stock.values()) and coins >= 0
        warehouse_peak = max(warehouse_peak, sum(stock.values()))

    def execute(event, name, count, seconds):
        nonlocal cursor
        assert count > 0 and 0 <= seconds and cursor + seconds <= deadline + .00001
        begin = cursor
        cursor += seconds
        tape.append({"second": round(begin, 3), "until_second": round(cursor, 3),
                     "next_rolling_commitment": begin < 15 * 60, "action": event, "item": name,
                     "batches_or_units": count})
        return cursor

    def duration(job, phase):
        return plan.touch_seconds[job.kind + phase] / (plan.field_tempo_factor if job.kind == "crop" else 1)

    def remaining_actions(seconds):
        return floor((deadline - cursor + .000001) / seconds) if seconds else 1_000_000

    def can_take(inputs, protection):
        return all(stock[name] >= amount + protection[name] for name, amount in inputs.items())

    def units_available(inputs, safety):
        return min((max(0, stock[name] - safety[name]) // amount for name, amount in inputs.items()), default=1_000_000)

    def current_group_count(group):
        return (sum(run.count for run in work if processes[run.name].group == group)
                + sum(units for end, units in plan.occupancies.get(group, ()) if end > cursor))

    def scheduled_products():
        # 所有尚未收取的批次只记一次。再生二收留给到期后，不重复抵扣同一需求。
        result = Counter()
        for run in work:
            result[run.name] += run.count * processes[run.name].output
        return result

    def reservation(expected):
        direct = Counter(plan.opening_reserved)
        for order in pending.values():
            if order.category == "station":
                direct.update(order.inputs)
        stage = plan_production(direct, dict(stock + expected), parallel_slots=plan.capacity, recipes=recipes)
        upstream = Counter()
        for name, batches in stage.jobs.items():
            if name in processes and processes[name].kind in ("workshop", "livestock"):
                upstream.update({key: amount * batches for key, amount in processes[name].inputs.items()})
        return direct, upstream, stage

    def candidates(expected, direct, upstream, requested):
        available = stock + expected
        repeated = Counter()
        for row in requested:
            # 特殊布告先计算原料需求，普通单依净值且只接受现货，避免抢长周期原料。
            repeated.update(row.inputs)
        feed = Counter()
        for job in processes.values():
            if job.kind == "livestock" and step_time + job.seconds < plan.horizon:
                free = max(0, plan.capacity[job.group] - current_group_count(job.group))
                feed.update({name: count * free for name, count in job.inputs.items()})
        desired = targets | (hard_floor + direct + repeated + feed)
        forecast = plan_production(dict(desired), dict(available), parallel_slots=plan.capacity, recipes=recipes)
        dynamic = targets.copy()
        # 上游计划需求以物料总量表示，既反映现有能力，又让长周期原料提前种。
        for name, amount in forecast.basic_items.items():
            if name in targets:
                dynamic[name] = max(dynamic[name], hard_floor[name] + direct[name] + upstream[name] + amount)
        return forecast, dynamic

    for step_time in range(0, plan.horizon, plan.step):
        deadline = min(step_time + plan.step * plan.operation_fraction, plan.horizon)
        cursor = float(step_time)
        while calendar and calendar[0][0] <= step_time:
            _, name, units = calendar.pop(0)
            if sum(stock.values()) + units > plan.warehouse_capacity:
                raise ValueError("已有到货超过预设仓容，需要补充领取延迟的证据")
            stock[name] += units
        direct, upstream, _ = reservation(scheduled_products())
        for run in sorted(tuple(work), key=lambda run: (run.ready, run.name)):
            if run.ready >= deadline:
                continue
            item = processes[run.name]
            cursor = max(cursor, run.ready)
            time_per_unit = duration(item, "_collect")
            count = min(run.count, remaining_actions(time_per_unit),
                        (plan.warehouse_capacity - sum(stock.values())) // item.output)
            if count <= 0:
                continue
            event = "果园再收" if run.second_cut else touch_kinds[item.kind][1]
            end = execute(event, run.name, count, count * time_per_unit)
            stock[run.name] += count * item.output
            if run.name == "月光宝盒":
                moon += count * item.output
            credited = min(count, max(0, pending_cap[run.name])) if run.name in plan.xp_caps else count
            xp += credited * plan.crop_xp.get(run.name, 0)
            pending_cap[run.name] -= credited
            coins += count * plan.crop_coins.get(run.name, 0)
            run.count -= count
            if not run.count:
                work.remove(run)
            if item.regrowth_seconds and not run.second_cut:
                work.append(Run(run.name, end + item.regrowth_seconds, count, True))
            audit()

        board_sequence = {"journey": 0, "midautumn": 1, "scholar": 2, "ordinary": 3}
        eligible = sorted((order for order in pending.values() if order.ready <= step_time),
                          key=lambda order: (board_sequence.get(order.category, -1), order.ready, order.identity))
        for order in eligible:
            is_station = order.category == "station"
            if order.category == "ordinary" and not _ordinary_ok(
                    order, plan.sale_prices, plan.board_minimum_xp_per_sale_coin):
                continue
            seconds = plan.touch_seconds["station" if is_station else "board"]
            safety = Counter() if is_station else hard_floor + direct + upstream
            if not remaining_actions(seconds) or not can_take(order.inputs, safety):
                continue
            if sum(stock.values()) - sum(order.inputs.values()) + sum(order.bonus.values()) > plan.warehouse_capacity:
                continue
            execute("驿站发车" if is_station else "布告交付", order.identity, 1, seconds)
            stock.subtract(order.inputs)
            stock.update(order.bonus)
            coins += order.coins
            xp += order.xp
            del pending[order.identity]
            if is_station:
                sent[order.identity] = cursor
                direct, upstream, _ = reservation(scheduled_products())
            audit()

        # 优先给下一次准备日程留出仓容，跨长周期不得卖掉安全量或订单预留。
        expected = scheduled_products()
        direct, upstream, priority = reservation(expected)
        special = [row for row in pending.values() if row.category in ("journey", "midautumn", "scholar")]
        result, dynamic = candidates(expected, direct, upstream, special)
        schedule_spare = plan.warehouse_capacity - sum(stock.values())
        sale_line = (targets | hard_floor) + direct + upstream
        sale_subjects = sorted(plan.sale_prices, key=lambda name: (name != "小麦", -stock[name], name))
        if schedule_spare < plan.capacity.get("田地", 0) or step_time + plan.step >= plan.horizon:
            for name in sale_subjects:
                sellable = stock[name] - max(sale_line[name], dynamic[name])
                seconds = plan.touch_seconds["sale"]
                if sellable <= 0 or not remaining_actions(seconds):
                    continue
                execute("出售", name, sellable, seconds)
                stock[name] -= sellable
                coins += sellable * plan.sale_prices[name]
                audit()

        demand = Counter(result.jobs) | Counter(priority.jobs)
        priority_names = set(priority.jobs)
        kinds = ("orchard", "livestock", "workshop", "crop")
        ordered_names = sorted(processes, key=lambda name: (
            name not in priority_names, kinds.index(processes[name].kind), -processes[name].seconds, name))
        planted = Counter()

        def start(name, requested, safety):
            nonlocal coins
            job = processes[name]
            sw = duration(job, "_start")
            free = plan.capacity[job.group] - current_group_count(job.group)
            cash_limit = coins // job.cost if job.cost else free
            count = min(requested, free, remaining_actions(sw), units_available(job.inputs, safety), cash_limit)
            if plan.stagger and job.kind == "crop":
                count = min(count, max(0, plan.capacity[job.group] // 4 - planted[name]))
            if count <= 0 or cursor + count * sw + job.seconds >= plan.horizon:
                return 0
            if job.kind == "workshop":
                shelf = plan.collect_shelf.get(job.group)
                ready = sum(run.count for run in work if processes[run.name].group == job.group and run.ready <= cursor)
                if shelf is not None and ready >= shelf:
                    return 0
            finish = execute(touch_kinds[job.kind][0], name, count, count * sw)
            coins -= count * job.cost
            stock.subtract({key: count * amount for key, amount in job.inputs.items()})
            work.append(Run(name, finish + job.seconds, count))
            if job.kind == "crop":
                planted[name] += count
            audit()
            return count

        for name in ordered_names:
            job = processes[name]
            if job.kind == "crop":
                continue
            need = demand[name]
            if job.kind == "orchard":
                need = plan.capacity[job.group]  # 月光在相同kind内优先，其次填桃与火龙
            elif job.kind == "livestock" and name not in priority_names:
                need = max(need, plan.capacity[job.group] - current_group_count(job.group))
            use_station = name in priority_names and job.kind in ("workshop", "livestock")
            safety = hard_floor + direct + (Counter() if use_station else upstream)
            if job.kind == "orchard":
                others = sorted(ordered_names, key=lambda item: (item != "月光宝盒", item != "桃子", item))
                if name != next((item for item in others if processes[item].kind == "orchard"), None):
                    # 果品存在订单时仍保留月光优先，普通树用同一次循环的剩余位置。
                    continue
                for item in others:
                    if processes[item].kind == "orchard":
                        start(item, need, safety)
            else:
                start(name, need, safety)

        crop_names = [name for name in ordered_names if processes[name].kind == "crop"]
        if plan.strategy == "wheat" and "小麦" in crop_names:
            job = processes["小麦"]
            already = sum(run.count for run in work if run.name == "小麦")
            start("小麦", max(0, floor(plan.capacity[job.group] * .715) - already), Counter())
        for name in crop_names:
            job = processes[name]
            want = max(demand[name], ceil(max(0, dynamic[name] - stock[name] - expected[name]) / job.output))
            if want:
                start(name, want, Counter())

        def rank(name):
            job = processes[name]
            value = (plan.sale_prices.get(name, 0) * job.output + plan.crop_coins.get(name, 0) - job.cost) / job.seconds
            explicit = plan.crop_xp.get(name, 0)
            if name in plan.xp_caps and pending_cap[name] <= 0:
                explicit = 0
            xp_rate = explicit / job.seconds
            if plan.strategy == "inventory":
                return value, xp_rate, -job.seconds
            if plan.strategy == "wheat":
                return name == "小麦", xp_rate, -job.seconds
            if not plan.crop_xp:
                return name == "小麦", value, -job.seconds
            return xp_rate, value, -job.seconds

        free_land = max(0, plan.capacity.get("田地", 0) - current_group_count("田地"))
        for name in sorted(crop_names, key=rank, reverse=True):
            # 播后要有空间收。将工坊未领取产物也计入近期入库。
            expected = scheduled_products()
            stock_space = max(0, plan.warehouse_capacity - sum(stock.values()) - sum(expected.values()))
            if stock_space < processes[name].output:
                break
            new = start(name, min(free_land, stock_space // processes[name].output), Counter())
            free_land -= new
            if not free_land:
                break

        for name in crop_names:
            count = sum(run.count for run in work if run.name == name)
            occupancy_sum[name] += count
            occupancy_peak[name] = max(occupancy_peak[name], count)
        for group in plan.capacity:
            usage[group] += current_group_count(group)
        warehouse_peak = max(warehouse_peak, sum(stock.values()))
        virtual_short = sum(max(0, units - stock[name]) for name, units in hard_floor.items())
        if virtual_short:
            any_short += plan.step / 60
            short_unit_minutes += virtual_short * plan.step / 60
        direct, upstream, _ = reservation(scheduled_products())
        flow.append({"second": min(step_time + plan.step, plan.horizon), "money": coins,
                     "stock": dict(stock), "reserved": dict(direct + upstream),
                     "dynamic_targets": dict(dynamic),
                     "operation_seconds": round(sum(row["until_second"] - row["second"] for row in tape
                                                    if step_time <= row["second"] < deadline), 3)})

    steps, hours = len(flow), plan.horizon / 3600
    station_waiting = {key: {"dispatched_at": sent.get(key), "source": order.source,
                             "waiting_seconds_or_unmet_lower_bound": round(
                                 max(0, sent.get(key, plan.horizon) - order.ready), 2)}
                       for key, order in station.items()}
    metrics = {"model_xp_total": xp, "model_xp_per_hour": round(xp/hours, 3),
               "model_cash_delta": coins-opening_cash, "model_cash_per_hour": round((coins-opening_cash)/hours, 3),
               "minimum_any_short_minutes": any_short, "minimum_short_unit_minutes": short_unit_minutes,
               "land_utilization": round(usage["田地"] / max(1, plan.capacity["田地"] * steps), 4),
               "workshop_and_livestock_utilization": {name: round(usage[name] / (count * steps), 4)
                   for name, count in plan.capacity.items() if count and name not in ("田地", "果园")},
               "station_waiting": station_waiting, "moon_units": moon, "warehouse_peak": warehouse_peak,
               "land_mean_occupied": {name: round(count / steps, 3) for name, count in occupancy_sum.items()},
               "land_peak_occupied": dict(occupancy_peak),
               "operation_seconds": round(sum(row["operation_seconds"] for row in flow), 3),
               "end_inventory": dict(stock)}
    return {"status": "feasible_heuristic", "horizon": plan.horizon, "decision_period": plan.step,
            "events": tape, "stages": [], "metrics": metrics, "stock_flow": flow}


def verify_forward(plan, result):
    """用输出的批次时间和动作独立重放，核对库存、农地、产能、每次收取及保护规则。"""
    inventory = Counter(plan.opening_inventory)
    opening_warehouse = sum(inventory.values())
    cash, xp, moon = plan.opening_coins, 0, 0
    remaining_xp = Counter(plan.xp_caps)
    remaining_xp.subtract(plan.harvested_today)
    expected_runs = defaultdict(list)
    catalog = {p.product: p for p in plan.processes}
    orders = {row.identity: row for row in plan.orders}
    sent = set()
    previous_end, peak = 0, opening_warehouse
    arrival_list = sorted((eta, name, quantity) for name, rows in plan.arrivals.items() for eta, quantity in rows)

    def credited_arrivals(now):
        nonlocal peak
        while arrival_list and ceil(arrival_list[0][0] / plan.step) * plan.step <= now:
            _, name, count = arrival_list.pop(0)
            inventory[name] += count
        peak = max(peak, sum(inventory.values()))
        assert peak <= plan.warehouse_capacity

    for index, event in enumerate(result["events"], 1):
        begin, end = event["second"], event["until_second"]
        task, name, quantity = event["action"], event["item"], event["batches_or_units"]
        assert begin >= previous_end - .001 and end >= begin and quantity >= 1, (index, event)
        window_start = floor((begin + .000001) / plan.step) * plan.step
        assert end <= window_start + plan.step * plan.operation_fraction + .002, (index, end)
        credited_arrivals(begin)
        previous_end = end
        reserved = Counter(plan.opening_reserved)
        for key, order in orders.items():
            if key not in sent and order.category == "station":
                reserved.update(order.inputs)
        if task in ("播种", "果园播种", "开工", "喂养"):
            recipe = catalog[name]
            for ingredient, units in recipe.inputs.items():
                remain = inventory[ingredient] - units * quantity
                assert remain >= plan.floor.get(ingredient, 0) + reserved[ingredient], (index, ingredient, remain)
                inventory[ingredient] = remain
            cash -= recipe.cost * quantity
            active = sum(run.count for product in expected_runs if catalog[product].group == recipe.group
                         for run in expected_runs[product])
            active += sum(units for eta, units in plan.occupancies.get(recipe.group, ()) if eta > begin)
            assert active + quantity <= plan.capacity[recipe.group], (index, name, active)
            expected_runs[name].append(Run(name, end + recipe.seconds, quantity))
        elif task in ("收割", "果园采收", "果园再收", "畜养收取", "出货"):
            recipe = catalog[name]
            todo = quantity
            # 复核建账以输出的毫秒精度，比逐事件钟允许两毫秒四舍五入误差。
            for run in sorted(tuple(expected_runs[name]), key=lambda row: row.ready):
                if run.ready > begin + .002 or run.second_cut != (task == "果园再收"):
                    continue
                selected = min(todo, run.count)
                run.count -= selected
                todo -= selected
                if not run.count:
                    expected_runs[name].remove(run)
                if not todo:
                    break
            assert todo == 0, (index, name, quantity, todo)
            if recipe.regrowth_seconds and task == "果园采收":
                expected_runs[name].append(Run(name, end + recipe.regrowth_seconds, quantity, True))
            units = recipe.output * quantity
            inventory[name] += units
            if name == "月光宝盒":
                moon += units
            credited = min(quantity, max(remaining_xp[name], 0)) if name in plan.xp_caps else quantity
            remaining_xp[name] -= credited
            xp += credited * plan.crop_xp.get(name, 0)
            cash += quantity * plan.crop_coins.get(name, 0)
        elif task in ("布告交付", "驿站发车"):
            order = orders[name]
            assert name not in sent and begin >= order.ready, (index, name)
            sent.add(name)
            for ingredient, units in order.inputs.items():
                inventory[ingredient] -= units
                if task == "布告交付":
                    assert inventory[ingredient] >= plan.floor.get(ingredient, 0) + reserved[ingredient], (index, name)
            if order.category == "ordinary":
                assert _ordinary_ok(order, plan.sale_prices, plan.board_minimum_xp_per_sale_coin), (index, name)
            inventory.update(order.bonus)
            cash += order.coins
            xp += order.xp
        elif task == "出售":
            inventory[name] -= quantity
            cash += quantity * plan.sale_prices[name]
            assert inventory[name] >= max(plan.floor.get(name, 0), plan.targets.get(name, 0)) + reserved[name], (
                index, name, inventory[name])
        else:
            raise ValueError(f"未知动作：{task}")
        assert all(value >= 0 for value in inventory.values()) and cash >= 0, (index, event)
        peak = max(peak, sum(inventory.values()))
        assert peak <= plan.warehouse_capacity, (index, peak)
    credited_arrivals(plan.horizon - .001)
    metrics = result["metrics"]
    assert inventory == Counter(metrics["end_inventory"]), (inventory, metrics["end_inventory"])
    assert (cash - plan.opening_coins, xp, moon, peak) == (
        metrics["model_cash_delta"], metrics["model_xp_total"], metrics["moon_units"], metrics["warehouse_peak"])
    return {"checked_actions": len(result["events"]), "warehouse_peak_same": peak, "funds_same": cash,
            "final_inventory_matches": True, "xp_matches_scenario": xp, "moon_matches_scenario": moon}
