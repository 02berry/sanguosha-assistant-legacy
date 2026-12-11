"""组合 V2.2 账号盘点、本地操作日志、历史真报价，输出同初态滚动方案与敏感性。"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

from farm_recipe_catalog import load_catalog, plan_production
from farm_v21_model import historical_orders, measured_motion
from farm_v22_forward import schedule_forward, verify_forward
from farm_v22_rolling import Order, PlanInput, Process, solve_plan
from farm_v2_economics import BOARD_ORDERS, MARKET_PRICES, SEED_COSTS, STATION_LOADS, recipe_document, write_csv
from farm_v2_supply import inventory_policy


ROOT = Path(__file__).resolve().parent
DEFAULT_CAPACITY = ROOT / "test_temp/v22_capacity/account_capacity.json"
DEFAULT_HISTORICAL_ORDERS = ROOT / "test_temp/v21_20261128/live_events.sqlite3"
DEFAULT_OUTPUT = ROOT / "test_temp/v22_model"
KIND = {"西游": "journey", "中秋": "midautumn", "名仕": "scholar", "名士": "scholar"}
ORCHARD_SEED = {"月光宝盒": "月牙儿", "桃子": "桃树种子", "火龙果": "火龙树种子"}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _relative(path):
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def measured_touch(paths):
    rows = []
    for path in paths:
        if not path.is_file():
            continue
        for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (event.get("type") != "gesture" or event.get("tempo", "normal") != "normal"
                    or event.get("elapsed_ms", 0) <= 0 or event.get("action") not in ("sow", "harvest")):
                continue
            rows.append({"action": event["action"], "generation": "2.2", "field": event.get("field"),
                         "batch_seconds": event["elapsed_ms"] / 1000, "touched_plots": len(event["touched"]),
                         "confirmed_plots": len(event["confirmed"]), "reason": event.get("reason", ""),
                         "cross_screen": event.get("cross_screen", False), "source": f"{_relative(path)}:{line_number}"})
    _, earlier = measured_motion([ROOT / "test_temp/v21_fields"])
    rates = {}
    for kind in ("sow", "harvest"):
        current = [row for row in rows if row["action"] == kind]
        confirmed = sum(row["confirmed_plots"] for row in current)
        usable = current if confirmed >= 8 else [row for row in earlier if row["action"] == kind and row["used_in_model"]]
        total = sum(row["confirmed_plots"] for row in usable)
        if not total:
            raise ValueError(f"{kind}未找到正常档实测样本")
        rates[kind] = sum(row["batch_seconds"] for row in usable) / total
        for row in current:
            row["used_in_model"] = row in usable
        for row in earlier:
            if row["action"] == kind:
                row["used_in_model"] = row in usable
    return rates, [*rows, *earlier]


def _facilities(sections):
    machines, shelves = Counter(), Counter()
    for row in sections["workshop"].values():
        name = row["facility"]
        # 只有独立的活动加工格计入并行，排队格不能增加每小时可完工量。
        if type(row.get("parallel_slots")) is int and row["parallel_slots"] > 0:
            machines[name] += row["parallel_slots"]
            if type(row.get("collect_slots")) is int:
                shelves[name] += row["collect_slots"]
    animal_rates = {}
    for row in sections["livestock"].values():
        if not (row.get("animals") and row.get("period_seconds") and row.get("yield_per_animal")
                and row.get("feed_item") and row.get("feed_per_animal")):
            continue
        machines[row["facility"]] += row["animals"]
        animal_rates[row["product"]] = row
    machines["田地"] = sum(row["normal"] for row in sections["land"].values())
    machines["果园"] = sections["land"]["orchard"]["fruit"]
    processes, omitted = [], {}
    for product, recipe in sections["recipe"].items():
        kind = recipe["kind"]
        if not (recipe["seconds"] and recipe["output"] and isinstance(recipe["inputs"], dict)):
            omitted[product] = "生产时间、产量或配料未知"
            continue
        station = recipe["station"]
        common = {"product": product, "kind": kind, "seconds": recipe["seconds"],
                  "output": recipe["output"], "inputs": recipe["inputs"]}
        if kind == "crop":
            job = Process(**common, group="田地", cost=SEED_COSTS[product])
        elif kind == "orchard":
            job = Process(**{**common, "inputs": {ORCHARD_SEED[product]: 1}}, group="果园",
                          regrowth_seconds=recipe_document()["products"][product].get("regrowth_seconds_approx"))
        elif kind == "livestock":
            row = animal_rates.get(product)
            if row is None:
                omitted[product] = "活跃动物数量或喂养工艺缺证"
                continue
            job = Process(**{**common, "seconds": row["period_seconds"], "output": row["yield_per_animal"],
                             "inputs": {row["feed_item"]: row["feed_per_animal"]}}, group=row["facility"])
        elif kind == "workshop" and machines[station]:
            job = Process(**common, group=station, auto_release_after_processing=True)
        else:
            omitted[product] = "对应设施未证实开放"
            continue
        processes.append(job)
    return dict(machines), dict(shelves), processes, omitted


def _orders(sections, history, simulated_orders):
    confirmed, extra_cases = [], []
    for key, row in sections.get("bulletin_task", {}).items():
        req = row["requirements"]
        if (not req or not all(item["name"] and type(item["required"]) is int for item in req)
                or type(row.get("coins")) is not int or type(row.get("experience")) is not int
                or row["kind"] not in ("ordinary", "journey", "midautumn", "scholar")):
            continue
        materials = Counter()
        for item in req:
            materials[item["name"]] += item["required"]
        bonus = {"月牙儿": row["bonus"]} if row["kind"] == "journey" and type(row.get("bonus")) is int else {}
        confirmed.append(Order(key, row["kind"], 0, dict(materials), row["coins"], row["experience"], bonus,
                               row.get("evidence") or "capacity.sqlite3"))
    for key, row in sections["station"].items():
        if isinstance(row.get("items"), dict) and row["items"] and row["total_slots"] == row["recognized_slots"]:
            confirmed.append(Order(key, "station", row.get("remaining_seconds") or 0, row["items"],
                                   source=row.get("evidence") or "capacity.sqlite3"))
    if not simulated_orders:
        return confirmed, []
    specials, refresh = historical_orders(history)
    historical = specials or BOARD_ORDERS
    for index, row in enumerate(historical[:4]):
        extra_cases.append(Order(row["id"], KIND[row["category"]], index * 1500, row["inputs"], row["coins"],
                                 row["xp"], row["bonus"], row["source"]))
    # 车次与货单实例取实拍。时点和同初态组合用于反事实比较，未伪称当前3个在途货单。
    for index, row in enumerate(STATION_LOADS):
        extra_cases.append(Order("历史载货回放-" + row["id"], "station", (index + 1) * 1800, row["inputs"],
                                 source=row["source"]))
    return [*confirmed, *extra_cases], refresh


def build_scenario(capacity, logs, history, *, horizon, step):
    raw = _read(capacity)
    sections = raw["sections"]
    machines, shelves, processes, omitted = _facilities(sections)
    policy = inventory_policy()
    warehouse = sections["warehouse"]["main"]
    rates, touch_proof = measured_touch(logs)
    stock = {name: units for name, units in warehouse["stock"].items() if type(units) is int}
    missing_units = max(0, warehouse["used"] - sum(stock.values()))
    known_prices = {**MARKET_PRICES, **{
        name: row["unit_coins"] for name, row in sections["sale_quote"].items()
        if row.get("confidence") == "verified_live" and type(row.get("unit_coins")) is int
    }}
    timed_guesses = {"orchard_start": .75, "orchard_collect": .75, "workshop_start": 1.8,
                     "workshop_collect": 1.25, "livestock_start": .8, "livestock_collect": .7,
                     "board": 3.0, "station": 7.0, "sale": 3.5}
    orders, refresh = _orders(sections, history, True)
    direct = Counter()
    for row in orders:
        if row.category == "station":
            direct.update(row.inputs)
    vectors = plan_production(direct, stock, parallel_slots=machines, recipes=load_catalog())
    jobs = {product: count for product, count in vectors.jobs.items()
            if product in {p.product for p in processes if p.kind in ("livestock", "workshop")}}
    reserved = Counter()
    for product, count in jobs.items():
        reserved.update({name: units * count for name, units in load_catalog()[product].inputs.items()})
    # 当前实机在制和在田逐格完工时间未盘点。比较统一从盘点仓存、空产能的反事实开始。
    orchard_scenario = {"月牙儿": 4, "桃树种子": 3, "火龙树种子": 3}
    stock.update(orchard_scenario)
    plan = PlanInput(stock, policy.minimum, policy.targets, warehouse["capacity"] - missing_units, 5000, machines,
                     processes, orders, known_prices,
                     {"crop_start": rates["sow"], "crop_collect": rates["harvest"], **timed_guesses}, {},
                     collect_shelf=shelves,
                     station_jobs=jobs, station_upstream=dict(reserved), horizon=horizon, step=step,
                     board_minimum_xp_per_sale_coin=.10)
    chronology = [{"vehicle": key, "destination": row["destination"], "due_after_snapshot_seconds": row["remaining_seconds"],
                   "remaining_load_unknown": row.get("items") is None, "full_transport_seconds": row["transport_seconds"],
                   "proof": row["evidence"]} for key, row in sections["station"].items()]
    xp_candidate_rows = sections["crop_xp_candidate"]
    station_feasibility = {}
    for order in orders:
        if order.category != "station":
            continue
        order_plan = plan_production(order.inputs, stock, parallel_slots=machines, recipes=load_catalog())
        station_feasibility[order.identity] = {
            "missing_recipe_or_output": order_plan.unresolved, "missing_timing": order_plan.incomplete_timing,
            "production_chain_lower_bound_seconds": order_plan.lower_bound_seconds,
            "known_inputs": order.inputs,
        }
    annotations = {
        "source_capacity": _relative(capacity), "observed_warehouse": warehouse,
        "unscanned_inventory_occupied_warehouse_units": missing_units,
        "source_live_station_eta_unoptimized": chronology,
        "sample_order_material_lower_bounds": station_feasibility,
        "incomplete_processes": omitted, "board_historical_refresh_examples": refresh,
        "assumptions": {
            "准入": "比较采用实机清点产能和仓库存的反事实。仓库未读格只保留占用。现田、现排队与动物剩余时间缺证，统一设置为空闲，不能直接下发为当前账号任务。",
            "仓容": "物品比例按份数；游戏实际锁定已知但库存名称未读的容量。示例种子计仓容，是保守条件。",
            "时域": "近似方案使用秒级手势时间和有序动作，开工后才起算生长或加工时间。校验用整数模型以工作格表示，另留一格避免同格时差导致假成熟。",
            "操作": "作物用正常档实拍每个核实格的总时间，包含同批失败；其他设施用公开情景假设。每个工作格的额度等于该格墙钟，未预扣固定35秒/分钟。",
            "驿站": "当前3车剩余时间单独列出。未读取当期下一张货单，比较采用2张历史实拍货单及假定出现时点。等待仅指此历史货单情景。",
            "布告": "比较采用当期已读完整任务与少量历史实拍任务。普通单经济门槛与实机一致，已知单价、净币不低于0、经验/料值至少0.10。实机另限制补货耗时7200秒并按未知重检调度，情景未模拟。未推断随机刷新后继。",
            "收益": "货币按已验证的播种成本和出售报价，以及选入的布告奖励；未核实直接收获币、动物/工坊经验不计入可归因小计。5000为充足的保守初始现金情景值，不是HUD快照。",
            "经验": "没有确认作物精确每格经验。档案候选仅敏感性。无XP参数时汇总是已纳入报价的经验部分，不能外推实际每小时经验。",
            "黄金田": "登记1格，实际产量、播种价和经验单列待测，未将其按普通格加入容量。",
            "果园": "播种种子未完整读到，假设额外种子为对照情景，规格见 orchard_seed_case。月光宝盒按已观察的两收下界；桃和火龙果再生时长未知，仅算首收。",
            "经济目标": "先守已建模驿站和特殊布告以及月光宝盒与库存下界，再经验、净币。净币是现金流水，未把保有的终端物资按价格折币。以同初始仓库比较，现金指标含期初可出售结存。",
            "产能": "工坊用各独立生产位，每座串行排产；聚合同类设施后按同时占用数排程。畜养按实盘的各物种实际动物数量，单只周期和用料仍属于既有配置与历史实拍参数。",
            "滚动": "只将头15分钟当作拟执行计划。订单或仓存变化时必须用新证据重跑，后续均为滚动预测。",
            "求解器": "全账号情景用同一可验算的事件排程启发式，精确整数模型在小规模校验例中逐阶段证明。",
        },
        "touch_history": touch_proof, "touch_hypotheses_only": timed_guesses, "orchard_seed_case": orchard_scenario,
        "crop_xp_archived_candidates": xp_candidate_rows,
    }
    return plan, annotations


def _scenarios(plan, annotations, basic):
    config_xp = {name: row["plantexp_field"] for name, row in annotations["crop_xp_archived_candidates"].items()}
    baseline = {name: row["daily_harvest_exp_count_field"]
                for name, row in annotations["crop_xp_archived_candidates"].items()}
    scenarios = {
        "B_库存_实报价": replace(plan, strategy="inventory"),
        "E_综合_实报价": plan,
        "A_小麦优先_档案经验假设": replace(plan, strategy="wheat", crop_xp=config_xp),
        "E_综合_档案经验假设": replace(plan, crop_xp=config_xp),
        "E_综合_剩余100次小麦经验假设": replace(plan, crop_xp=config_xp, xp_caps=baseline,
                                            harvested_today={"小麦": max(0, baseline.get("小麦", 0)-100)}),
        "E_综合_播收吞吐提高25%假设": replace(plan, crop_xp=config_xp, field_tempo_factor=1.25),
        "E_综合_错峰批量上界假设": replace(plan, crop_xp=config_xp, stagger=True),
    }
    if basic:
        return {"E_综合_档案经验假设": scenarios["E_综合_档案经验假设"]}
    return scenarios


def write_runs(output, plan, annotations, *, per_stage, basic, mip=False):
    output.mkdir(parents=True, exist_ok=True)
    _save(output / "滚动情景和证据.json", annotations)
    write_csv(output / "执行吞吐实拍样本.csv", annotations["touch_history"])
    all_runs, results = [], {}
    for name, case in _scenarios(plan, annotations, basic).items():
        before = time.monotonic()
        result = solve_plan(case, per_stage) if mip else schedule_forward(case)
        if not mip:
            result["independent_replay"] = verify_forward(case, result)
        result["solver_seconds"] = round(time.monotonic() - before, 3)
        result["xp_interpretation"] = "历史候选XP假设" if case.crop_xp else "已计价任务经验小计，田地经验待测"
        stages, metrics = result["stages"], result["metrics"]
        _save(output / (name + ".json"), {"case": asdict(case), "result": result})
        if result["events"]:
            write_csv(output / (name + "_时间计划.csv"), result["events"])
        all_runs.append({"scenario": name, "status": result["status"], "xp_interpretation": result["xp_interpretation"],
                         "xp_per_hour": metrics.get("model_xp_per_hour"), "cash_per_hour": metrics.get("model_cash_per_hour"),
                         "short_minutes": metrics.get("minimum_any_short_minutes"),
                         "land_utilization": metrics.get("land_utilization"),
                         "modeled_moon_units": metrics.get("moon_units"), "solver_seconds": result["solver_seconds"],
                         "touch_seconds": metrics.get("operation_seconds"),
                         "station_wait": metrics.get("station_waiting"), "facility_utilization": metrics.get(
                             "workshop_and_livestock_utilization"),
                         "land_mix": metrics.get("land_mean_occupied"),
                         "unproven_stages": [row["goal"] for row in stages if row["status"] != 0]})
        print(name, result["status"], metrics.get("model_xp_total"), metrics.get("model_cash_delta"),
              result["solver_seconds"], flush=True)
        results[name] = result
    write_csv(output / "共同初态策略比较.csv", all_runs)
    return all_runs, results


def small_mip_example(output, per_stage):
    """可手算的4格/15分钟场景，验证整数模型保护、及时发车、经验及现金的优先关系。"""
    example = PlanInput(
        opening_inventory={"小麦": 5}, floor={"小麦": 5}, targets={"小麦": 6}, warehouse_capacity=40,
        opening_coins=20, capacity={"田地": 4}, processes=[Process("小麦", "田地", "crop", 120, 1, {})],
        orders=[Order("说明用的7份小麦货单", "station", 250, {"小麦": 7}, source="手工校验场景")],
        sale_prices={"小麦": 2}, touch_seconds={"crop_start": .5, "crop_collect": .7, "sale": 4,
                                               "board": 5, "station": 5},
        crop_xp={"小麦": 1}, step=60, horizon=900,
    )
    result = solve_plan(example, per_stage)
    _save(output / "小规模MILP可复核校验.json", {"case": asdict(example), "result": result})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--capacity", type=Path, default=DEFAULT_CAPACITY)
    parser.add_argument("--trace", type=Path, action="append")
    parser.add_argument("--history", type=Path, default=DEFAULT_HISTORICAL_ORDERS)
    parser.add_argument("--hours", type=float, default=4.0)
    parser.add_argument("--step", type=int, default=60)
    parser.add_argument("--per-stage", type=float, default=6)
    parser.add_argument("--basic", action="store_true")
    parser.add_argument("--mip", action="store_true", help="尝试直接求解整个场景的时间索引整数模型")
    parser.add_argument("--small-mip", action="store_true", help="另外生成已知可枚举范围的4格校验例")
    arguments = parser.parse_args()
    logs = arguments.trace or sorted((ROOT / "test_temp/v22_fields").glob("**/trace*.jsonl"))
    plan, annotations = build_scenario(arguments.capacity.resolve(), logs, arguments.history.resolve(),
                                       horizon=round(arguments.hours * 3600), step=arguments.step)
    write_runs(arguments.output, plan, annotations, per_stage=arguments.per_stage, basic=arguments.basic,
               mip=arguments.mip)
    if arguments.small_mip:
        small_mip_example(arguments.output, arguments.per_stage)


if __name__ == "__main__":
    main()
