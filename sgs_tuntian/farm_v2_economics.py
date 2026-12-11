"""屯田经营参数台账及可复核的直接收益计算。空值保留待测。"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import csv
import json
from pathlib import Path
import sqlite3


ASSET_DIR = Path(__file__).resolve().parent / "assets"
MARKET_PRICES = {"小麦": 2, "水稻": 6, "大豆": 8, "甘蔗": 14, "玉米": 18, "南瓜": 30}
SEED_COSTS = {"小麦": 0, "水稻": 2, "大豆": 3, "甘蔗": 5, "玉米": 7, "南瓜": 10}
CROP_KEYS = dict(zip(MARKET_PRICES, ("wheat", "rice", "soy", "cane", "corn", "pumpkin")))
BOARD_ORDERS = (
    {
        "id": "journey-zhizunbao", "category": "西游", "at": 0,
        "inputs": {"豆腐": 2, "玉米": 12, "鸡蛋": 3, "鸡蛋饼": 1, "蜜桃引": 2, "豆豉": 1},
        "coins": 1068, "xp": 122, "bonus": {"月牙儿": 1},
        "source": "test_temp/c1_relayout/design_xiyou_slot10.png",
    },
    {
        "id": "journey-zixia", "category": "西游", "at": 2 * 3600,
        "inputs": {"南瓜发糕": 2, "糯米糕": 2, "羊毛": 4, "甜酒酿": 1, "蜜桃引": 2},
        "coins": 2173, "xp": 362, "bonus": {"月牙儿": 1},
        "source": "test_temp/c1_board_audit/board_special_selected.png",
    },
)
STATION_LOADS = (
    {
        "id": "station-jiangling", "at": 0,
        "inputs": {"麦芽糖": 2, "豆腐": 3, "鸡蛋饼": 1, "南瓜发糕": 1, "南瓜": 12},
        "source": "test_temp/frames/station_load.png；test_temp/frames/station_departed.png",
    },
    {
        "id": "station-later-route-unconfirmed", "at": 14400,
        "inputs": {"马奶酒": 1, "南瓜发糕": 1, "马奶": 3, "鸡蛋糕": 1, "玉米粉": 3},
        "source": "test_temp/live_station_audit_inside_20261128_143739_233436.png",
    },
)


@dataclass(frozen=True)
class Param:
    scope: str
    item: str
    key: str
    value: object
    unit: str
    source_type: str
    source: str
    observed_trials: int | None
    confidence: str
    note: str = ""


@lru_cache(maxsize=1)
def recipe_document():
    # 原项目配方保留各个实拍路径及配方配置的版本证据。
    return json.loads((ASSET_DIR / "recipe_catalog.json").read_text(encoding="utf-8"))


def parameters():
    catalog = recipe_document()
    rows = []

    def entry(scope, item, key, value, unit, source_type, source, trials, confidence, note=""):
        rows.append(Param(scope, item, key, value, unit, source_type, source, trials, confidence, note))

    for name, product in catalog["products"].items():
        kind = product["kind"]
        sources = "；".join(product.get("sources", []))
        config = product.get("config_file", "")
        source = "；".join(filter(None, (config, sources)))
        source_type = "当前游戏实拍" if not config else "缓存配置与文档实拍"
        for key, field, unit in (
            ("production_seconds", "seconds", "秒/批"), ("quantity", "output", "份/批"),
            ("inputs", "inputs", "份/批"),
        ):
            value = product.get(field)
            trials = None
            if key == "production_seconds" and name == "月光宝盒":
                trials = 2
            if key == "quantity" and name in ("小麦", "水稻", "大豆", "月光宝盒"):
                trials = 1
            note = product.get("seconds_basis", "") if key == "production_seconds" else ""
            if kind == "crop" and key == "quantity":
                note = "仅普通小地。玉米、南瓜等配置产量仍需新版本独立复核。" if trials is None else "仅普通小地。"
            entry(kind, name, key, value, unit, source_type if value is not None else "待测", source,
                  trials, "中" if value is not None else "未知", note)
        if kind in ("crop", "orchard"):
            seeds = product.get("plant_cost")
            cost = SEED_COSTS.get(name, seeds)
            entry(kind, name, "plant_cost", cost, "五铢钱/格" if kind == "crop" else "种子/格",
                  "用户实操确认与缓存配置" if kind == "crop" else source_type,
                  "V2.0需求第1节；" + source if kind == "crop" else source, None, "高" if kind == "crop" else "中")
            entry(kind, name, "harvests_per_plant", product.get("harvests_per_plant"), "次/株",
                  source_type if product.get("harvests_per_plant") else "待测", source if name != "月光宝盒" else
                  "test_temp/frames/orchard_regrowth_time.png", 2 if name == "月光宝盒" else None,
                  "中" if product.get("harvests_per_plant") else "未知", "月光宝盒已观察两次，尚未完成寿命统计。"
                  if name == "月光宝盒" else "")
        if kind == "orchard":
            regrow = product.get("regrowth_seconds_approx")
            entry(kind, name, "regrowth_seconds", regrow, "秒/次", "当前游戏实拍" if regrow else "待测",
                  "test_temp/frames/orchard_regrowth_time.png" if regrow else "", 1 if regrow else 0,
                  "高" if regrow else "未知", "首收后立即拍到39分47秒，近似按40分钟。"
                  if regrow else "不能沿用月光宝盒的间隔。")
        quote = MARKET_PRICES.get(name)
        quote_path = ("test_temp/frames/wheat_sale.png" if name == "小麦" else
                      "test_temp/frames/sale_" + CROP_KEYS[name] + ".png") if quote else ""
        entry(kind, name, "sale_price", quote, "五铢钱/份", "当前游戏报价" if quote else "待测",
              quote_path, 1 if quote else 0, "高" if quote else "未知",
              "小麦有多次实机成交，其余仅核实同品报价。" if quote else "")
        for key, unit in (("reward_xp", "经验/批"), ("reward_coins", "五铢钱/批"),
                          ("xp_cap", "经验/日"), ("coin_cap", "五铢钱/日")):
            if key.endswith("cap") and kind not in ("crop", "orchard"):
                continue
            entry(kind, name, key, None, unit, "待测", "", 0, "未知",
                  "用户明确旧免费加速与收益规则已变化。" if name == "小麦" and key.endswith("cap") else "")

    def fact(scope, item, key, value, unit, kind, source, count, confidence, note=""):
        entry(scope, item, key, value, unit, kind, source, count, confidence, note)

    fact("layout", "左田", "registered_cells", 92, "格", "用户确认、地图标定", "assets/field_layout/regions.json", 1, "高")
    fact("layout", "右田", "registered_cells", 37, "格", "用户确认、地图标定", "assets/field_layout/regions.json", 1, "高")
    fact("layout", "黄金田", "registered_cells", 1, "格", "地图标定", "assets/field_layout/regions.json", 1, "高")
    fact("layout", "果园", "registered_cells", 25, "格", "用户确认、地图标定", "farm_orchard_grid.py", 1, "高")
    fact("layout", "仓库", "capacity", 1030, "份", "当前游戏实拍", "test_temp/frames/sale_rice.png", 1, "高")
    for name in SEED_COSTS:
        for key, unit in (("yield_gold_plot", "份/格"), ("xp_gold_plot", "经验/格"),
                          ("coins_gold_plot", "五铢钱/格"), ("seed_cost_gold_plot", "五铢钱/格")):
            fact("golden", name, key, None, unit, "待测", "", 0, "未知")
    for name, slots in catalog["parallel_slots"].items():
        fact("capacity", name, "parallel_slots", slots, "座", "当前游戏实拍", "屯田产物配方与工时.md", 1, "高")
    for name in ("鸡舍", "马厩", "羊圈"):
        fact("capacity", name, "parallel_slots", None, "格", "待测", "", 0, "未知", "须清点实际可生产栏位。")

    fact("currency", "五铢钱与屯田币", "same_wallet", True, "", "当前游戏配对实拍",
         "test_temp/frames/rice_seed_open.png；test_temp/frames/rice_growing.png；test_temp/frames/sale_rice.png",
         1, "高", "四格水稻新苗使HUD余额34609→34601，恰等于4×2，元宝均8271；出售是同一币图标。")
    fact("crop", "水稻", "verified_seed_coins_per_plot", 2, "五铢钱/格", "当前游戏配对实拍",
         "test_temp/frames/rice_seed_open.png；test_temp/frames/rice_growing.png", 1, "高",
         "同批4格小田，HUD扣8。")
    for name, count, before, action, after in (
        ("水稻", 4, "rice_tool_current", "rice_harvested_four", "after_rice_inventory"),
        ("大豆", 5, "soy_ripe_tool", "soy_harvested_five", "after_soy_inventory"),
    ):
        frames = "；".join("test_temp/frames/" + key + ".png" for key in (before, action, after))
        fact("crop", name, "sample_harvest", {"ordinary_plots": count, "wallet_before": 34601,
                                              "wallet_after": 34601, "stars": True}, "",
             "当前游戏三帧配对", frames, 1, "高",
             "该批没有观察到币袋增长，含经验闪光。不能据此概括所有时间或得出每格经验。")
    fact("crop", "大豆", "xp_popup_sample", 2, "UI当时显示的经验", "当前游戏单帧实拍",
         "test_temp/frames/soy_harvested_five.png", 1, "中",
         "收五格的动画中等级条显示+2，单帧截取不足以判定是每格、首波还是某一时点累积。")
    for crop, xp in (("甘蔗", 4), ("水稻", 1), ("玉米", 1)):
        fact("crop", crop, "user_tentative_xp", xp, "疑似经验/格", "用户人工观察", "V2.1需求第3节",
             None, "待复核", "只作为实测线索，未写入收割收益配置或衰减模型。")
    for item in ("货币", "经验"):
        fact("reward", item, "cap_scope", None, "按作物或全账号", "待测", "", 0, "未知")
        fact("reward", item, "reset_condition", None, "恢复条件或时间", "待测", "", 0, "未知")
    fact("crop", "小麦", "starts_with_direct_coin", None, "是否", "待测", "", 0, "未知",
         "需要同日从低累计收割开始和接近上限两段实测。")
    fact("currency", "小麦", "free_last_minute_acceleration", False, "", "用户当前实操确认", "V2.0需求第1节",
         None, "高", "本模型没有加速动作。")
    fact("station", "示例线路", "remaining_seconds", {"江陵": 17231, "濮阳": 2927}, "秒",
         "当前游戏实拍", "test_temp/live_station_audit_inside_20261128_143739_233436.png", 1, "高",
         "倒计时快照，不能作为出发至到达时长。")
    fact("station", "用户回忆的线路", "trip_seconds", [14400, 18000, 21600], "秒", "既有口述",
         "屯田玩法与实测.md", None, "低", "全程时长及车次对应关系待重测。")
    fact("station", "一次收货", "reward_coins", 1285, "屯田币",
         "当前游戏实拍", "test_temp/live_station_audit_inside_20261128_143739_233436.png；"
         "test_temp/live_station_audit_result_20261128_143740_186761.png", 1, "高",
         "同一操作前后34601→35886，奖励归属具体车辆待核。")
    fact("station", "江陵", "first_departure_countdown", 21596, "秒", "当前游戏同次发车实拍",
         "test_temp/frames/station_departed.png", 1, "高", "发车后5时59分56秒，仅对应此航次。")
    fact("station", "地图数字1", "map_badge", 1, "辆可收货", "当前游戏前后配对实拍",
         "test_temp/frames/station_badge.png；test_temp/frames/station_return.png", 1, "高",
         "数字1同次开站确有1辆可收货、2辆运输中。数字2、3仍未核实。")
    for load in STATION_LOADS:
        fact("station", load["id"], "full_load_requirements", load["inputs"], "份/车",
             "当前游戏实拍图标交叉校验", load["source"] + "；assets/vision/workshop_catalog_recipes.png",
             1, "高", "仅取这一辆显示的需求，未外推刷新规则。")
    for name, unit in (("reward_xp", "经验/车"), ("waiting_loss", "屯田币/小时"),
                       ("map_badge_2", "含义"), ("map_badge_3", "含义")):
        fact("station", "车型待对应", name, None, unit, "待测", "", 0, "未知")
    for task in BOARD_ORDERS:
        for key, unit in (("inputs", "份/单"), ("coins", "屯田币/单"), ("xp", "经验/单"), ("bonus", "份/单")):
            fact("bulletin", task["id"], key, task[key], unit, "当前游戏报价", task["source"], 1, "高",
                 "报酬按单截图，不对同角色其他委托外推。")
    fact("orchard", "情缘", "bond_per_moon", None, "情缘/盒", "待测", "", 0, "未知")
    fact("ranking", "排行", "ranking_metric", None, "指标", "待测", "", 0, "未知")
    return rows


def market_value(items):
    """物料若能按已验证单价出售，返回其直接出售机会价值。缺价时保持空值。"""
    if any(name not in MARKET_PRICES for name in items):
        return None
    return sum(MARKET_PRICES[name] * count for name, count in items.items())


def unit_economics():
    rows = []
    for name, product in recipe_document()["products"].items():
        duration, output = product.get("seconds"), product.get("output")
        sale, inputs = MARKET_PRICES.get(name), product.get("inputs")
        market_inputs = market_value(inputs) if inputs is not None else None
        crop_direct = (sale * output - SEED_COSTS[name]) * 3600 / duration if product["kind"] == "crop" else None
        workshop = ((sale * output - market_inputs) * 3600 / duration
                    if product["kind"] == "workshop" and sale is not None and market_inputs is not None
                    and output is not None and duration else None)
        rows.append({
            "item": name, "kind": product["kind"], "base_opportunity_coins_per_batch": (
                market_inputs if product["kind"] in ("workshop", "livestock") else None),
            "ordinary_plot_sale_margin_per_hour": crop_direct, "plot_xp_per_hour": None,
            "workshop_value_added_per_hour": workshop,
        })
    for order in BOARD_ORDERS:
        value = market_value(order["inputs"])
        rows.append({"item": order["id"], "kind": "bulletin", "base_opportunity_coins_per_batch": value,
                     "ordinary_plot_sale_margin_per_hour": None, "plot_xp_per_hour": None,
                     "workshop_value_added_per_hour": None,
                     "premium_over_direct_sale": order["coins"] - value if value is not None else None})
    return rows


def write_csv(path, rows):
    keys = tuple(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, keys)
        writer.writeheader()
        writer.writerows({
            k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list, tuple, bool)) else v
            for k, v in row.items()
        } for row in rows)


def export_parameter_tables(out):
    """生成便于手核的长表、JSON和本地 SQLite 数据表。"""
    rows = [asdict(row) for row in parameters()]
    (out / "经营参数.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_csv(out / "经营参数.csv", rows)
    write_csv(out / "单位收益与机会成本.csv", unit_economics())
    with sqlite3.connect(out / "经营参数.sqlite3") as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS parameters (scope TEXT, item TEXT, key TEXT, value_json TEXT, "
                     "unit TEXT, source_type TEXT, source TEXT, observed_trials INTEGER, confidence TEXT, note TEXT, "
                     "PRIMARY KEY (scope, item, key))")
        conn.execute("DELETE FROM parameters")
        conn.executemany("INSERT INTO parameters VALUES (?,?,?,?,?,?,?,?,?,?)", [
            (row["scope"], row["item"], row["key"], None if row["value"] is None else
             json.dumps(row["value"], ensure_ascii=False), row["unit"], row["source_type"], row["source"],
             row["observed_trials"], row["confidence"], row["note"]) for row in rows
        ])

