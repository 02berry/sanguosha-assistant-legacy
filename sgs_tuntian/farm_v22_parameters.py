"""可复核的 V2.2 参数快照，保留历史候选和未知值。"""
from dataclasses import asdict
from pathlib import Path
import json
import sqlite3

from farm_bulletin_value import verified_sale_prices
from farm_v2_economics import ASSET_DIR, MARKET_PRICES, Param, parameters, write_csv


def export_v22_parameters(out, *, capacity=None, ledger=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    entries = {(p.scope,p.item,p.key):p for p in parameters()}

    def fact(scope, item, key, value, unit, source_type, source, trials, confidence, note=""):
        entries[scope,item,key] = Param(scope,item,key,value,unit,source_type,source,trials,confidence,note)

    stages = ("小麦", "水稻", "大豆", "甘蔗", "玉米", "南瓜")
    for name, experience, limit in zip(stages, (1,1,2,4,4,7), (600,800,1000,1000,1500,1800)):
        prefix = ("历史配置候选","用户提供的 V2.2 历史配置线索",0,"待复核","仅用于敏感性输入")
        fact("crop",name,"historical_plantexp_candidate",experience,"经验/格",*prefix)
        fact("crop",name,"historical_daily_harvest_exp_count_candidate",limit,"疑似经验收割次数",*prefix)

    quotes = verified_sale_prices()
    data = json.loads((ASSET_DIR/"sale_quote_candidates.json").read_text(encoding="utf-8"))
    for row in data["items"]:
        name = row["name"]
        samples = row.get("current_live_quote_samples") or ()
        if samples and name in quotes and name not in MARKET_PRICES:
            evidence = "；".join(sample["evidence"] for sample in samples)
            fact(row["kind"],name,"sale_price",quotes[name],"五铢钱/份","V2.2仓库报价",evidence,
                 len(samples),"高","只看报价，未成交")
        fact(row["kind"],name,"archived_sale_candidate",row["config_sale_unit"],"五铢钱/份",
             "历史缓存","assets/sale_quote_candidates.json",0,"线索","当前实拍报价有单独参数")

    if capacity is not None and Path(capacity).is_file():
        evidence = json.loads(Path(capacity).read_text(encoding="utf-8-sig"))
        sections = evidence.get("sections", {})
        for category, columns in (
            ("livestock",{"animals":"只","period_seconds":"秒","yield_per_animal":"份","feed_per_animal":"份"}),
            ("workshop",{"parallel_slots":"位","queue_slots":"格","collect_slots":"格"}),
            ("warehouse",{"used":"份","capacity":"份"}),
        ):
            for identity,row in sections.get(category, {}).items():
                for field,unit in columns.items():
                    value = row.get(field)
                    fact(category,identity,field,value,unit,"V2.2账号产能盘点",str(Path(capacity).name),
                         1 if value is not None else 0,"已记录" if value is not None else "未知")

    if ledger is not None and Path(ledger).is_file():
        with sqlite3.connect(ledger) as connection:
            harvest = connection.execute(
                """SELECT item,land_type,COUNT(*),COUNT(coin_delta),COUNT(xp_delta),
                          SUM(coin_delta),SUM(xp_delta),SUM(quantity)
                   FROM events WHERE action='harvest' AND source='live' AND quantity>0
                   AND item IS NOT NULL AND item<>'mixed' GROUP BY item,land_type""")
            for item,land,batches,coin_n,xp_n,coins,xp,plots in harvest:
                fact("crop_event",f"{item}/{land}","confirmed_live_harvest_totals",
                     {"batches":batches,"plots":plots,"coin_samples":coin_n,"xp_samples":xp_n,"coins":coins,"xp":xp},
                     "", "V2.2正常综合经营账本",str(Path(ledger).name),batches,"已记录",
                     "只有可归因数字参与求和，未读数不填0")

    rows = [asdict(row) for row in sorted(entries.values(), key=lambda row:(row.scope,row.item,row.key))]
    json_path = out/"经营参数.json"
    json_path.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    write_csv(out/"经营参数.csv",rows)
    with sqlite3.connect(out/"经营参数.sqlite3") as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS parameters (scope TEXT,item TEXT,key TEXT,value_json TEXT,"
                           "unit TEXT,source_type TEXT,source TEXT,observed_trials INTEGER,confidence TEXT,note TEXT,"
                           "PRIMARY KEY(scope,item,key))")
        connection.execute("DELETE FROM parameters")
        connection.executemany("INSERT INTO parameters VALUES(?,?,?,?,?,?,?,?,?,?)",[
            (row["scope"],row["item"],row["key"],None if row["value"] is None else
             json.dumps(row["value"],ensure_ascii=False),row["unit"],row["source_type"],row["source"],
             row["observed_trials"],row["confidence"],row["note"]) for row in rows])
    return json_path

