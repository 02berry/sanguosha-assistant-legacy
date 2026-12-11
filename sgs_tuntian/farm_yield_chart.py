"""从真实累计收割CSV生成可离线查看的收益曲线。"""
import csv
import json
from pathlib import Path


_PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>屯田收益观测</title>
<style>
:root{color-scheme:light;font-family:"Microsoft YaHei",sans-serif;color:#182a23;background:#f4f8f5}
body{margin:0;padding:28px 4vw}main{max-width:1000px;margin:auto}h1{margin:0 0 16px;font-size:28px}
section{background:#fff;border:1px solid #d0e0d5;border-radius:12px;padding:18px}
.options{display:flex;gap:14px;flex-wrap:wrap;margin-bottom:16px}
label{display:grid;gap:5px;font-size:14px}select{padding:7px;color:inherit;border:1px solid #9db7a6;border-radius:6px;background:#fff}
canvas{width:100%;height:360px;display:block}p{line-height:1.6}
.hint{font-size:14px;color:#4b6253}.stats{font-weight:600;margin:7px 0}#empty{margin:20px 0}
@media(max-width:620px){body{padding:16px}canvas{height:290px}}
</style>
</head>
<body><main>
<h1>屯田收益观测</h1>
<section>
<div class="options">
<label>日期<select id="day"></select></label>
<label>作物<select id="crop"></select></label>
<label>田型<select id="land"></select></label>
<label>纵轴<select id="metric">
<option value="coins">直接收获屯田币/确认格</option>
<option value="xp">准确经验/确认格</option>
<option value="pixels">经验条增量像素/批</option>
</select></label>
<label>横轴<select id="axis">
<option value="cumulative">当天累计确认收割格</option>
<option value="elapsed">连接运行秒数</option>
<option value="wall">首条样本后的分钟</option>
</select></label>
</div>
<p id="stats" class="stats"></p>
<p id="empty" hidden>当前选择没有可归因的数字。未知数值保留为空，等待下一批观测。</p>
<canvas id="chart" role="img" aria-label="实机收割收益观测"></canvas>
<p class="hint">分组只使用实机且可确认的收割，经验条像素和准确经验分开显示。重连后的运行秒数从新连接开始。相同连接的相邻有效样本连线。</p>
</section></main>
<script>
const rows=DATA_PLACEHOLDER;
const ids=["day","crop","land","metric","axis"];
const inputs=Object.fromEntries(ids.map(n=>[n,document.getElementById(n)]));
const title={cumulative:"当天累计确认收割格",elapsed:"连接运行秒数",wall:"首条样本后的分钟"};
const landText={ordinary:"普通田",golden:"黄金田",orchard:"果园",mixed:"混合田型",unknown:"田型未知"};
function options(id, choices, names={}){
 const input=inputs[id], previous=input.value;
 input.replaceChildren(...choices.map(value=>new Option(names[value]||value,value)));
 if(choices.includes(previous))input.value=previous;
}
function unique(vals){return [...new Set(vals)]}
function refreshFilters(changed){
 if(changed==="initial")options("day",unique(rows.map(o=>o.day)).sort().reverse());
 const days=rows.filter(o=>o.day===inputs.day.value);
 if(changed==="initial"||changed==="day")options("crop",unique(days.map(o=>o.crop)));
 const crops=days.filter(o=>o.crop===inputs.crop.value);
 if(["initial","day","crop"].includes(changed))options("land",unique(crops.map(o=>o.land)),landText);
 return crops.filter(o=>o.land===inputs.land.value);
}
function draw(changed){
 const group=refreshFilters(changed);
 const axis=inputs.axis.value, metric=inputs.metric.value;
 const values=group.filter(o=>Number.isFinite(o[axis])&&Number.isFinite(o[metric]));
 document.getElementById("stats").textContent="确认收割记录 "+group.length+" 批，当前有效数字 "+values.length+" 批";
 const canvas=document.getElementById("chart"), empty=document.getElementById("empty");
 canvas.hidden=!values.length; canvas.style.display=values.length?"block":"none";empty.hidden=!!values.length;
 if(!values.length)return;
 const size=canvas.getBoundingClientRect(), ratio=window.devicePixelRatio||1;
 canvas.width=Math.round(size.width*ratio);canvas.height=Math.round(size.height*ratio);
 const ctx=canvas.getContext("2d");
 ctx.scale(ratio,ratio);
 const w=size.width,h=size.height,L=57,T=19,R=w-18,B=h-47;
 const a=Math.min(...values.map(o=>o[axis])),b=Math.max(...values.map(o=>o[axis]));
 const c=Math.min(0,...values.map(o=>o[metric])),d=Math.max(0,...values.map(o=>o[metric]));
 const x0=a===b?Math.max(0,a-1):a,x1=a===b?b+1:b;
 const y0=c===d?c-1:c,y1=c===d?d+1:d;
 const X=x=>L+(x-x0)*(R-L)/(x1-x0),Y=y=>B-(y-y0)*(B-T)/(y1-y0);
 ctx.font="12px Microsoft YaHei, sans-serif";
 ctx.strokeStyle="#dae7df";ctx.fillStyle="#496658";
 ctx.textAlign="right";
 for(let i=0;i<=4;i++){
  const y=i*(y1-y0)/4+y0,yy=Y(y);
  ctx.beginPath();ctx.moveTo(L,yy);ctx.lineTo(R,yy);ctx.stroke();
  ctx.fillText(Number(y.toPrecision(4)).toString(),L-7,yy+4);
 }
 ctx.textAlign="center";
 for(let i=0;i<=4;i++){
  const x=i*(x1-x0)/4+x0,xx=X(x);
  ctx.fillText(Number(x.toPrecision(4)).toString(),xx,B+18);
 }
 ctx.fillText(title[axis],(L+R)/2,B+40);
 ctx.strokeStyle="#22684b";ctx.fillStyle="#22684b";ctx.lineWidth=1.5;
 let prev=null;
 for(const row of group){
  if(!Number.isFinite(row[axis])||!Number.isFinite(row[metric])){prev=null;continue}
  const x=X(row[axis]),y=Y(row[metric]);
  if(prev&&prev.session===row.session){ctx.beginPath();ctx.moveTo(X(prev[axis]),Y(prev[metric]));ctx.lineTo(x,y);ctx.stroke()}
  ctx.beginPath();ctx.arc(x,y,4,0,Math.PI*2);ctx.fill();prev=row;
 }
}
for(const id of ids)inputs[id].addEventListener("change",()=>draw(id));
window.addEventListener("resize",()=>draw("resize"));
draw("initial");
</script></body></html>
"""


def _numeric(raw):
    return float(raw) if raw else None


def export_yield_chart(trend_csv, output):
    """数值缺失的批次保留间隔，页面内不加载外部数据。"""
    with Path(trend_csv).open(encoding="utf-8-sig", newline="") as stream:
        rows = [{
            "day": row["local_day"], "crop": row["item"], "land": row["land_type"] or "unknown",
            "session": row["session_id"] or None, "cumulative": _numeric(row["cumulative_confirmed_plots"]),
            "elapsed": _numeric(row["active_elapsed_s"]), "wall": _numeric(row["minutes_since_first_observation"]),
            "coins": _numeric(row["coin_per_confirmed_plot"]), "xp": _numeric(row["xp_per_confirmed_plot"]),
            "pixels": _numeric(row["xp_pixels"]),
        } for row in csv.DictReader(stream)]
    payload = json.dumps(rows, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    target = Path(output)
    target.write_text(_PAGE.replace("DATA_PLACEHOLDER", payload, 1), encoding="utf-8")
    return target

