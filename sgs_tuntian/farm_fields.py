"""按果园附近实测地块位置，逐区播种、收割并核对每一块小麦。"""
from collections import Counter
from pathlib import Path
import json

import cv2
import numpy as np

from farm_atlas import Atlas
from farm_camera import dismiss_field_tool
from farm_planting import sow
from farm_field_visibility import partial_strip_empty

_NAMES = {"upper":"左上麦田", "strip":"中间长条", "lower":"右下大片"}
_PLOTS = Path(__file__).resolve().parent / "assets" / "field_plots.json"


def _within(point, coords, radius):
    x,y=point
    return any(abs(px-x) <= radius and abs(py-y) <= radius for px,py in coords)


def _visible(atlas, frame, view, plots):
    """实际泥土、麦苗或麦穗必须与当前地图位置一致。遮挡处留给后续视角。"""
    if view.screen != "map" or atlas.locate(frame) is None:
        return {}
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    scale = 1.0 / atlas.transform[0,0]
    states = {}
    for target,point in zip(plots,atlas.to_screen(plots)):
        x,y=map(round,point)
        if not (34<x<924 and 85<y<437) or atlas.mask[y,x]==0:
            continue
        w,h=max(8,round(20*scale)),max(6,round(10*scale))
        soil=hsv[y-h:y+h+1,x-w:x+w+1]
        if not soil.size:
            continue
        bare=cv2.inRange(soil,(15,124,162),(23,182,217))
        # 利用小镰刀和金黄穗子相对地块的位置，避免邻格误判。
        distance=45 if target == (1085,755) else 32
        if _within((x,y-round(distance*scale)),view.ready,max(10,round(12*scale))):
            state="成熟"
        elif _within((x,y),view.growing,max(10,round(15*scale))):
            state="生长"
        elif np.count_nonzero(bare) / bare.size > .84:
            state="空田"
        else:
            # 连片麦田中的叶片有时被邻格交叠。直接检查该格中央的麦叶与棕土。
            green=cv2.inRange(soil,(43,120,86),(71,238,211))
            gold=cv2.inRange(soil,(13,154,200),(30,230,255))
            if np.mean(green>0) > .18 and np.mean(bare>0)>.04:
                state="生长"
            elif np.mean(gold>0)>.38 and _within((x,y-round(distance*scale)),view.ready,22*scale):
                state="成熟"
            elif partial_strip_empty(target, bare, scale):
                state="空田"
            else:
                continue
        states[target]=(state,(x,y))
    return states


def _registered(session, atlas, view, target):
    def reached(current):
        return bool(_visible(atlas, session.last_frame, current, (target,)))

    if reached(view):
        return view
    # 导航只需让目标进入可核验的范围。地图上缘的格子无法居中。
    for attempt in range(2):
        try:
            return atlas.goto(target, view, tolerance=112, max_steps=9, accept=reached)
        except RuntimeError as error:
            view = session.inspect()
            if view.screen != "map":
                raise
            if reached(view):
                return view
            if attempt:
                raise
            from farm_entry import return_to_farm_entrance
            session.log(f"麦田定位需恢复默认视角。{error}")
            view = return_to_farm_entrance(session, view)
            if reached(view):
                return view


def _cover(session,atlas,view,plots):
    known={}
    visited=Counter()
    failures=Counter()
    for attempt in range(max(50,len(plots)*2)):
        session.wait(0)
        observed=_visible(atlas,session.last_frame,view,plots)
        for target,(state,_) in observed.items():
            if state=="空田":
                known.pop(target,None)
            else:
                known[target]=state
        if len(known)==len(plots):
            return view,known
        possible=[p for p,(state,xy) in observed.items() if state=="空田" and
                  visited[p]<5 and failures[p]<4]
        if possible:
            target=max(possible,key=lambda p: (
                sum(abs(q[0]-p[0])<300 and abs(q[1]-p[1])<160 for q in possible),
                -np.hypot(observed[p][1][0]-480,observed[p][1][1]-269)))
            visited[target]+=1
            x, y = observed[target][1]
            # 屋檐或动物提示可能遮住左半格，再次尝试时从该格右半边打开。
            offsets = ((0, -4), (12, -9), (-12, -7), (17, -4))
            dx, dy = offsets[min(failures[target], 3)]
            zoom = atlas.transform[0, 0]
            touch = (x + round(dx / zoom), y + round(dy / zoom))
            try:
                neighbours = [xy for state, xy in observed.values() if state == "空田"]
                view, count = sow(session, view, touch, neighbours)
            except RuntimeError as error:
                view = session.inspect()
                if view.screen in ("seed", "sickle"):
                    view = dismiss_field_tool(session, view)
                if view.screen not in ("map", "full"):
                    raise
                failures[target] += 1
                session.log(f"地块 {target} 此次播种未确认，回到地图复查。{error}")
            if view.screen=="full":
                view=session.sell_wheat(view)
            continue
        pending=[p for p in plots if p not in known]
        target=min(pending,key=lambda p: (visited[p]+failures[p],
                       -sum(abs(q[0]-p[0])<270 and abs(q[1]-p[1])<120 for q in pending)))
        if visited[target]>=4 or failures[target]>=3:
            raise RuntimeError(f"尚有 {len(pending)} 块麦田未确认，最近位置 {target}。")
        visited[target]+=1
        view=_registered(session,atlas,view,target)
        if target not in _visible(atlas,session.last_frame,view,(target,)):
            failures[target]+=1
    raise RuntimeError(f"本区仍有 {len(plots)-len(known)} 块缺少播种反馈。")


def _harvest(session, atlas, view, plots):
    pending = set(plots)
    attempts = Counter()
    removed = 0
    while pending:
        session.wait(0)
        observed = _visible(atlas, session.last_frame, view, sorted(pending))
        pending.difference_update(p for p, (state, _) in observed.items() if state != "成熟")
        if not pending:
            break
        ripe = [p for p in pending if p in observed]
        if ripe:
            target = min(ripe, key=lambda p: (
                attempts[p], np.hypot(observed[p][1][0] - 480, observed[p][1][1] - 269)
            ))
            x, y = observed[target][1]
            height = (45 if target == (1085, 755) else 32) / atlas.transform[0, 0]
            marker = min(view.ready, key=lambda q: np.hypot(q[0] - x, q[1] - y + height))
            view, count = session.harvest_batch(view, target=marker)
            if view.screen == "full":
                view = session.sell_wheat(view)
            else:
                removed += count
        else:
            target = min(pending, key=lambda p: (
                attempts[p], -sum(abs(p[0]-q[0]) < 240 and abs(p[1]-q[1]) < 125 for q in pending)
            ))
            view = _registered(session, atlas, view, target)
        attempts[target] += 1
        if attempts[target] >= 4:
            check = _visible(atlas, session.last_frame, view, [target])
            if target not in check or check[target][0] == "成熟":
                raise RuntimeError(f"麦田 {target} 多次复查仍未确认收割状态。")
            pending.discard(target)
    return view, removed


def run_fields(session,view,*,continuous):
    atlas=Atlas(session)
    zones={k:[tuple(p) for p in v] for k,v in json.loads(_PLOTS.read_text(encoding="utf-8")).items()}
    rounds=0
    last_services={}
    while True:
        for label,plots in zones.items():
            if continuous and rounds:
                view,count=_harvest(session,atlas,view,plots)
                session.log(f"{_NAMES[label]}本轮确认收割 {count} 块。")
            view,verified=_cover(session,atlas,view,plots)
            if not continuous:
                snapshot=session.save_snapshot(f"verified_{label}")
                if snapshot:
                    session.log(f"{_NAMES[label]}现场截图 {snapshot}")
            session.log(f"{_NAMES[label]}已逐块核对 {len(verified)}/{len(plots)} 块有小麦。")
        rounds+=1
        session.log(f"第 {rounds} 轮三区铺满，共 {sum(map(len,zones.values()))} 块。")
        if not continuous:
            return view
        from farm_services import schedule_services
        view=schedule_services(session,view,last_services)
        session.wait(10)

