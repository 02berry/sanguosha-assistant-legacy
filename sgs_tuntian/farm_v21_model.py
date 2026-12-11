"""用实机批次耗时与任务历史构造 V2.1 同初态经营情景。"""
from collections import Counter
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import argparse
import json
import sqlite3

from farm_recipe_catalog import load_catalog
from farm_v2_economics import MARKET_PRICES, market_value, write_csv
from farm_v2_simulation import DEFAULT_SCENARIO, run_all


_KIND = {"journey": "西游", "midautumn": "中秋", "scholar": "名仕", "ordinary": "普通"}
_ROOT = Path(__file__).resolve().parent


def _inputs(text):
    entries = json.loads(text or "[]")
    if not entries or any(not entry.get("name") or type(entry.get("required")) is not int
                          or entry["required"] < 1 for entry in entries):
        return None
    totals = Counter()
    for item in entries:
        totals[item["name"]] += item["required"]
    return dict(totals)


def _special(row, starts):
    scope = _KIND.get(row["kind"])
    needed = _inputs(row["materials_json"])
    if scope not in ("西游", "中秋", "名仕") or needed is None:
        return None
    if row["reward_coin"] is None or row["reward_xp"] is None:
        return None
    known_extra = json.loads(row["reward_extra_json"] or "null")
    rewards = ({name: count for name, count in known_extra.items() if (name in load_catalog() or name in ("月牙儿", "桃树种子", "火龙树种子"))
                and type(count) is int and count > 0}
               if isinstance(known_extra, dict) else {})
    return {
        "id": f"observed-board-{row['id']}", "category": scope, "at": starts, "inputs": needed,
        "coins": row["reward_coin"], "xp": row["reward_xp"], "bonus": rewards,
        "source": f"board_tasks:{row['id']}",
    }


def historical_orders(database):
    """只采用实际看清需求及奖励的任务，重复打开不会增加抽样频率。"""
    if database is None or not database.is_file():
        return [], []
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        rows = list(conn.execute("""
            SELECT * FROM board_tasks WHERE source IN ('live','live_diagnostic')
            ORDER BY first_seen,id
        """))
        first = datetime.fromisoformat(rows[0]["first_seen"]) if rows else None
        if first is None:
            return [], []
        by_id = {row["id"]: row for row in rows}
        transitions = list(conn.execute("SELECT * FROM board_transitions WHERE phase='refreshed'"))
        consumed_follow = {row["next_task_id"] for row in transitions if row["task_id"] in by_id}
        specials = []
        for row in rows:
            delay = max(0, round((datetime.fromisoformat(row["first_seen"]) - first).total_seconds()))
            task = _special(row, delay)
            if task and row["id"] not in consumed_follow:
                specials.append(task)
        refreshes = []
        for event in transitions:
            before = by_id.get(event["task_id"])
            after = by_id.get(event["next_task_id"])
            if before is None or before["kind"] != "ordinary":
                continue
            stamp = datetime.fromisoformat(event["occurred_at"])
            at = max(0, round((stamp - first).total_seconds()))
            refresh = {"id": f"observed-refresh-{event['id']}", "category": "普通", "at": at,
                       "free_refresh": True, "inputs": _inputs(before["materials_json"]) or {},
                       "source": f"board_transitions:{event['id']}"}
            if after:
                replacement = _special(after, 0)
                if replacement:
                    refresh["after_refresh"] = replacement
                    refresh["refresh_seconds"] = max(60, round(
                        (datetime.fromisoformat(after["first_seen"]) - stamp).total_seconds()))
            refreshes.append(refresh)
    return specials, refreshes


def measured_motion(folders):
    """由相同档位的实际落点回执估计批次总操作时间，包含无成果的安全尝试。"""
    rows = []
    for folder in folders:
        for log in sorted(folder.glob("*/operation.json")):
            data = json.loads(log.read_text(encoding="utf-8-sig"))
            kind = data.get("action")
            if kind not in ("sow", "harvest") or data.get("tempo") != "normal":
                continue
            gesture = data.get("operation", {})
            elapsed = gesture.get("elapsed_ms", data.get("elapsed_ms"))
            confirmed = data.get("confirmed")
            if not isinstance(elapsed, (int, float)) or elapsed <= 0 or type(confirmed) is not int:
                continue
            rows.append({"action": kind, "generation": "2.0", "batch_seconds": elapsed / 1000,
                         "confirmed_plots": confirmed, "source": str(log.relative_to(_ROOT))
                         if log.is_relative_to(_ROOT) else str(log)})
        for log in sorted(folder.glob("*/audit.json")):
            data = json.loads(log.read_text(encoding="utf-8-sig"))
            kind = data.get("kind")
            if kind not in ("sow", "harvest"):
                continue
            for field in data.get("fields", {}).values():
                for batch in field.get("batches", ()):
                    if batch.get("tempo") != "normal" or not batch.get("elapsed_ms"):
                        continue
                    rows.append({"action": kind, "generation": "2.1", "batch_seconds": batch["elapsed_ms"] / 1000,
                                 "confirmed_plots": len(batch.get("confirmed", ())),
                                 "source": (str(log.relative_to(_ROOT)) if log.is_relative_to(_ROOT) else str(log))
                                 + "#" + batch.get("label", "")})
    results = {}
    for kind in ("sow", "harvest"):
        subset = [row for row in rows if row["action"] == kind]
        newer = [row for row in subset if row["generation"] == "2.1"]
        usable = newer if sum(row["confirmed_plots"] for row in newer) >= 8 else subset
        total = sum(row["confirmed_plots"] for row in usable)
        for row in subset:
            row["used_in_model"] = row in usable and total > 0
        if total:
            results[kind] = round(sum(row["batch_seconds"] for row in usable) / total, 4)
    return results, rows


def make_scenario(observations, history):
    costs, inputs = measured_motion(observations)
    sample = deepcopy(DEFAULT_SCENARIO)
    sample["name"] = "V2.1共同初态及有限鼠标预算"
    sample["inventory_policy_v21"] = True
    sample["hours"] = 12
    sample["protected_free_warehouse_units"] = 45
    # 供给、渲染和等待均占用墙钟，分钟额度是同一估计情景而非实测全天。
    sample["mouse_seconds_per_minute"] = 35
    provisional = {
        "station_receive": 3.0, "station_dispatch": 4.0, "board_deliver": 2.2, "board_refresh": 2.4,
        "workshop_collect": 1.25, "workshop_enqueue": 1.8, "orchard_harvest": .7, "orchard_sow": .7, "sale": 3.5,
    }
    sample["mouse_seconds_per_action"] = {
        **provisional, "sow": costs.get("sow", .75), "harvest": costs.get("harvest", .55),
    }
    sample["mouse_timing_source"] = {"live_batch_per_confirmed_plot": costs,
                                     "assumed_until_measured": {**provisional},
                                     "raw_batches": inputs}
    sample["sale_batch_units"] = 25
    sample["station_calls"][0].update(repeat_seconds=21600, repeat_remaining=1)
    specials, refreshes = historical_orders(history)
    if specials:
        sample["orders"] = specials
    sample["orders"].extend(refreshes)
    sample["board_history_counts"] = {"quoted_special": len(specials), "verified_refresh": len(refreshes)}
    sample["assumptions"].update(
        touch="正常档实拍批耗时除以核实格数；缺实测动作采用显式假设。每分钟按35秒容量，而非全程实测。",
        station="首辆按实拍江陵约6小时到期；同模板续航一次属于情景设定。其他线路没有凭一次倒计时反推全程。",
        board="仅采用证据充分的真实历史任务或固定实拍报价；记录外材料和刷新分布保持空缺。",
        capacity="普通128格，黄金田单列。畜养每类保守设1格，非实机槽数。综合策略余地还保留45份仓容。",
        shortage="本期最低保有量为6种基础作物、鸡蛋、马奶、羊毛各5份。时长以任一最低库存不足计。",
        reward="实际收益、递减阈值、跨作物上限和重置条件尚无可推广值；可在情景显式输入曲线作灵敏度测试。",
    )
    return sample



def export_opportunity_cost(output, scenario):
    config = _ROOT / "assets/sale_quote_candidates.json"
    if not config.is_file():
        return
    archived = json.loads(config.read_text("utf-8"))
    quotes = {entry["name"]: entry["config_sale_unit"] for entry in archived["items"]
              if type(entry["config_sale_unit"]) is int}
    result = []
    for order in scenario["orders"]:
        if order["category"] == "普通":
            continue
        requirements = order["inputs"]
        proof = market_value(requirements)
        candidate = (sum(quotes[name] * amount for name, amount in requirements.items())
                     if requirements.keys() <= quotes.keys() else None)
        result.append({
            "任务": order["id"], "材料": requirements, "任务金币报价": order["coins"],
            "按已验证售价直接出售": proof,
            "按已验证售价交单额外值": order["coins"] - proof if proof is not None else None,
            "按旧配置候选售价出售": candidate,
            "按旧配置候选计算额外值": order["coins"] - candidate if candidate is not None else None,
            "稀有奖励单列": order["bonus"], "候选来源": archived["source"],
            "说明": "旧配置敏感性列不替代实机成交报价，奖励物品未折币。",
        })
    write_csv(output / "布告相对直接出售与机会成本.csv", result)

    records = []
    for name, recipe in load_catalog().items():
        if recipe.kind != "workshop":
            continue
        def estimate(price):
            if name not in price or not recipe.inputs.keys() <= price.keys() or not recipe.seconds:
                return None
            return round(3600 * (price[name] * recipe.output
                                - sum(price[part] * count for part, count in recipe.inputs.items())) / recipe.seconds, 4)
        records.append({"商品": name, "每批原料": recipe.inputs, "每批数量": recipe.output,
                        "生产秒": recipe.seconds, "已实拍报价单位时间增值": estimate(MARKET_PRICES),
                        "旧配置候选单位时间增值": estimate(quotes), "候选来源": archived["source"]})
    write_csv(output / "工坊直接出售增值敏感性.csv", records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--database", type=Path)
    parser.add_argument("--observations", type=Path, action="append")
    args = parser.parse_args()
    sources = args.observations or [_ROOT / "test_temp/v2_motion", _ROOT / "test_temp/v21_fields"]
    scenario = make_scenario(sources, args.database.resolve() if args.database else None)
    for row in run_all(args.output, scenario, strategies=("A", "B", "E")):
        print(row)
    write_csv(args.output / "实拍手势成本基准.csv", scenario["mouse_timing_source"]["raw_batches"])
    export_opportunity_cost(args.output, scenario)


if __name__ == "__main__":
    main()

