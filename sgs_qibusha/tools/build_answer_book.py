"""把逐关录像、已写操作和实机验证记录合并成可离线检索的攻略册。"""

import csv
from collections import Counter
from html import escape
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from qibusha.__main__ import DATA, ROOT
from qibusha.catalog import read_json
from qibusha.skills import expand_skill_actions, skill_names
from .guide_batch import checked_rehearsal


def optional(path):
    return read_json(path) if path.is_file() else {}


def timed(url, seconds=None):
    if seconds is None:
        return url
    parts = urlsplit(url)
    query = dict(parse_qsl(parts.query))
    query["t"] = int(seconds)
    return urlunsplit(parts._replace(query=urlencode(query)))


def link(url, label):
    return f'<a href="{escape(url, quote=True)}">{escape(str(label))}</a>'


def get_sources(draft, entries, index):
    sources = list(draft.get("sources", []))
    for url in [draft.get("source"), *draft.get("additional_sources", [])]:
        if url:
            sources.append({"url": url, "author": "攻略录像"})
    for ref in entries:
        video = index["videos"][ref["bvid"]]
        url = f'https://www.bilibili.com/video/{ref["bvid"]}/?p={ref["page"]}'
        url = timed(url, ref.get("seek_seconds"))
        if all(url != s["url"] for s in sources):
            sources.append({"url": url, "author": index["series"][video["series"]]["author"]})
    return sources


def stage_article(n, entries, index, measured, counts, packaged=None):
    key = f"{n:03d}.json"
    draft = optional(DATA / "drafts" / key)
    recipe = optional(DATA / "recipes" / key)
    plan = optional(ROOT / "test_temp" / f"stage{n}_capture_steps.json")
    semantic = optional(DATA / "operations" / key)
    src = get_sources(draft, entries, index)
    observed = next((r for r in entries if r.get("observed_stage_name")), {})
    name = draft.get("stage_name") or draft.get("title") or observed.get("observed_stage_name", "")
    diff = draft.get("difficulty")
    if diff not in ("普通", "困难", "噩梦"):
        diff = observed.get("observed_difficulty") or "待核难度"
    issue = ""
    variant = draft.get("native_variant", {})
    limits = [draft.get("evidence_limit"), variant.get("difference"), variant.get("result")]
    status = "待提取录像"
    steps = draft.get("steps", [])
    if steps:
        status = "已写录像攻略"
        counts["transcribed"] += 1
    if semantic:
        status = "已拆解录像动作"
        counts["semantic"] += 1
    if plan:
        status = "已写点击表"
        counts["plan"] += 1
        issue = checked_rehearsal(n)
        if not issue:
            status = "已通过离线预演"
    if any(limits):
        status = "有待核步骤"
    measurement = measured.get(n)
    if packaged and not recipe:
        status = ("分段判胜，待完整复测" if measurement and measurement.get("回放范围") == "分段续跑"
                  else "已编入，待实机")
        counts["packaged"] += 1
    if recipe and recipe.get("status") == "replay_ready":
        status = "可实机回放"
        counts["ready"] += 1
    if issue and "实机偏差" in issue and not recipe and status != "分段判胜，待完整复测":
        status = "待修实机偏差"
    heading = f"第{n}关" + (f"　{name}" if name else "")
    parts = [f'<article id="s{n}" data-state="{status}" data-difficulty="{escape(diff)}">',
             f'<h2>{escape(heading)}</h2><p>{escape(diff)} · {status}</p>']
    for k, title in (("player", "操作武将"), ("objective", "胜利条件")):
        if draft.get(k):
            parts.append(f"<p><b>{title}</b>　{escape(draft[k])}</p>")
    if steps:
        parts.append("<h3>录像顺序</h3><ol>")
        for item in steps:
            action = item if isinstance(item, str) else item["action"]
            span = item.get("seconds") if isinstance(item, dict) else None
            stamp = ""
            if span and src:
                url = item.get("source_url") or src[0]["url"]
                stamp = "　" + link(timed(url, span[0]), "–".join(map(str, span)) + "秒")
            parts.append(f"<li>{escape(action)}{stamp}</li>")
        parts.append("</ol>")
    notes = draft.get("notes", [])
    if isinstance(notes, str):
        notes = [notes]
    for note in [*limits, *notes]:
        if note:
            parts.append(f"<p>{escape(note)}</p>")
    if recipe or packaged or plan:
        configured = recipe or packaged
        if configured:
            actions = expand_skill_actions(configured["actions"], n, dict(configured["locators"]))
            if skills := skill_names(configured["actions"]):
                parts.append(f"<p>技能库　{escape('、'.join(skills))}</p>")
        else:
            actions = plan
        path = "data/recipes/" + key if recipe else ("data/rehearsed.json" if packaged else f"test_temp/stage{n}_capture_steps.json")
        parts.append(f'<details><summary>点击表 · {len(actions)}步</summary><ol>')
        for a in actions:
            label = a.get("label") or a.get("capture")
            verb = "拖动" if "swipe" in a else "点击" if any(
                k in a for k in ("tap", "finish_tap", "seat", "hand_slot", "picker_slot", "control")
            ) else "等待"
            parts.append(f"<li>{verb}　{escape(label)}</li>")
        parts.append("</ol>" + link(path, "打开完整指令") + "</details>")
    if semantic:
        parts.append("<p>" + link("data/operations/" + key, "已拆解的录像动作和待核项") + "</p>")
    if plan and not recipe and issue:
        parts.append(f"<p>点击表验证进度　{escape(issue)}</p>")
    if measurement:
        scope = measurement.get("回放范围", "实测记录")
        duration = "本段" if scope == "分段续跑" else "单关"
        detail = f"{duration} {measurement['单关耗时（秒）']} 秒"
        if (gap := measurement.get("最长助手间隔（毫秒）")) is not None:
            detail += f" · 最长助手操作间隔 {gap:g} 毫秒"
        parts.append("<p>" + link("runs/" + measurement["运行目录"] + "/report.json", "官方版" + scope)
                     + "　" + escape(detail) + "</p>")
    parts.append("<p>录像　" + "　".join(link(s["url"], s.get("author") or "查看") for s in src) + "</p></article>")
    return "".join(parts)


def measured_stages():
    summary = ROOT / "runs/实机验证汇总.csv"
    measured = {}
    latest_official = {}
    if summary.is_file():
        with summary.open(encoding="utf-8-sig", newline="") as file:
            measured.update((int(row["关号"]), row) for row in csv.DictReader(file))
    for path in sorted((ROOT / "runs").glob("*/report.json")):
        report = read_json(path)
        mode = report.get("mode")
        if mode not in {"guide_batch", "official_prepared_chain"}:
            continue
        for row in report.get("stages", []):
            if row["status"] != "cleared" or row.get("seconds") is None:
                continue
            stage = row["stage"]
            record = {"运行目录": path.parent.name, "单关耗时（秒）": str(row["seconds"])}
            if mode == "guide_batch":
                measured.setdefault(stage, record)
                continue
            partial = bool(row.get("detail"))
            record["回放范围"] = "分段续跑" if partial else "完整回放"
            timing = row.get("battle_timing", {}).get("assistant_timing", {})
            record["最长助手间隔（毫秒）"] = timing.get("max_assistant_interval_ms")
            previous = latest_official.get(stage, {})
            if not partial or previous.get("回放范围") != "完整回放":
                latest_official[stage] = record
    measured.update(latest_official)
    return measured


def main():
    index = read_json(DATA / "source_index.json")
    measured = measured_stages()
    total = index["stage_count"]
    counts = Counter()
    pack = optional(DATA / "rehearsed.json")
    packaged = {row["stage"]: row for row in pack.get("stages", [])} if pack else {}
    articles = [stage_article(n, index["stages"][str(n)], index, measured, counts, packaged.get(n))
                for n in range(1, total + 1)]
    states = ("待提取录像", "已写录像攻略", "已拆解录像动作", "已写点击表", "已通过离线预演",
              "待修实机偏差", "有待核步骤", "已编入，待实机", "分段判胜，待完整复测", "可实机回放")
    options = "".join(f"<option>{s}</option>" for s in states)
    caption = (f"全部{total}关 · 有录像步骤{counts['transcribed']}关 · "
               f"助手已编入{counts['ready'] + counts['packaged']}关"
               f"（有实机记录{counts['ready']}关，录像预置{counts['packaged']}关）")
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>七步杀攻略册</title>
<style>body{font:16px/1.65 system-ui,sans-serif;max-width:60rem;margin:auto;padding:1rem;color:#202b32;background:#faf9f4}
a{color:#085e75}header{border-bottom:2px solid #a7b6ae}h1,h2,h3{line-height:1.25}h3{font-size:1.08rem}
input,select,button{font:inherit;padding:.25rem .45rem}label{display:inline-block;margin:0 .5rem .4rem 0}
article{border-bottom:1px solid #bbb;padding:1rem 0}article p{margin:.5rem 0}li{margin:.35rem 0}
summary{cursor:pointer}nav{padding:.7rem 0}button{margin-right:.4rem}#result{margin-left:.5rem}</style>
<header><h1>七步杀攻略册</h1><p>CAPTION</p><p><a href="三国杀回合与点击规则.md">回合阶段与各类牌的点击顺序</a></p>
<label>查找 <input id="query" type="search" placeholder="关号、武将、牌名"></label>
<label>难度 <select id="difficulty"><option value="">全部</option><option>普通</option><option>困难</option><option>噩梦</option></select></label>
<label>进度 <select id="state"><option value="">全部</option>OPTIONS</select></label>
<nav><button id="prev">上一关</button><button id="next">下一关</button><span id="result" aria-live="polite"></span></nav></header>
<main>ARTICLES</main><script>
const el=id=>document.getElementById(id), rows=Array.from(document.querySelectorAll('article'));
const entries=rows.map(node=>({node,text:node.textContent}));let matches=[],pos=0;
function show(){rows.forEach(n=>n.hidden=true);if(matches.length)matches[pos].node.hidden=false;
el('prev').disabled=pos===0;el('next').disabled=pos+1>=matches.length;
el('result').textContent=matches.length?(pos+1)+' / '+matches.length+' 个匹配关卡':'没有匹配的关卡';}
function filter(){const q=el('query').value.trim(),d=el('difficulty').value,s=el('state').value;
matches=entries.filter(({node,text})=>(!q||(/^\\d+$/.test(q)?node.id==='s'+Number(q):text.includes(q)))&&
(!d||node.dataset.difficulty===d)&&(!s||node.dataset.state===s));
pos=0;show();}
for(const id of ['query','difficulty','state'])el(id).addEventListener('input',filter);
function step(n){pos+=n;history.replaceState(null,'','#'+matches[pos].node.id);show();}
el('prev').onclick=()=>step(-1);el('next').onclick=()=>step(1);
function openHash(){filter();let index=matches.findIndex(e=>e.node.id===location.hash.slice(1));if(index>=0){pos=index;show();}}
openHash();window.addEventListener('hashchange',openHash);
</script></html>""".replace("CAPTION", caption).replace("OPTIONS", options).replace("ARTICLES", "\n".join(articles))
    target = ROOT / "七步杀攻略册.html"
    scratch = target.with_suffix(".tmp")
    scratch.write_text(html, encoding="utf-8")
    scratch.replace(target)
    print(caption)


if __name__ == "__main__":
    main()
