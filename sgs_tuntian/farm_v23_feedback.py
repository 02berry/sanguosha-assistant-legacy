"""保存实际画面，生成固定田位、识别证据和待人工校对的截图。"""
from collections import Counter, deque
from dataclasses import replace
import csv
from datetime import datetime
from hashlib import sha256
import json
from math import hypot
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

from farm_atlas import _hud_mask
from farm_camera import viewport_transform
from farm_field_review_page import status_mark_size, write_review_page
from farm_field_layout import FieldAtlas, four_field_regions, regions, spacing
from farm_orchard_grid import FIELD_WORLD_CENTER, _FIELD_WORLD_ZOOM, _safe as orchard_safe, plots as orchard_plots, read
from farm_round_scan import scan_patch
from farm_vision import FarmVision
from farm_world_ledger import WorldLedger


_COLORS = {"empty": (255, 221, 145), "growing": (161, 255, 171), "ripe": (133, 227, 255),
           "unknown": (189, 198, 255), "occluded": (255, 243, 245)}
_STROKES = {
    "occluded": (((-.36, -.36), (.36, .36)), ((-.36, .36), (.36, -.36))),
    "ripe": (((-.4, -.02), (-.13, .27), (.4, -.32)),),
}
_DIGITS = {"growing": "1", "unknown": "?"}


class _FramePose:
    def __init__(self, transform):
        self.transform = transform
        self.mask = _hud_mask()
        self.matrix = cv2.invertAffineTransform(transform)

    def locate(self, frame):
        return self.transform

    def to_screen(self, points):
        return project(points, self.matrix)


def project(points, matrix):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return points @ matrix[:, :2].T + matrix[:, 2]


class RoundSampler:
    """实机控制时仅拿已有帧。选择样本和绘制在释放触点后进行。"""

    def __init__(self, directory, log=print):
        self.directory = Path(directory)
        self.log = log
        self.map_frames = deque(maxlen=48)
        self.map_angles = {}
        self.gesture_frames = deque(maxlen=42)
        self.last_scan = {}
        self.first_map = None
        self.four_fields = False

    def scan_frame(self, frame, view, region, atlas, scan, *, secondary_ready=None):
        if view.screen != "map" or atlas.transform is None:
            return
        scope = region.key
        self.four_fields = getattr(atlas, 'four_fields', False)
        now = monotonic()
        matrix = atlas.transform.copy()
        angle = (scope, round(matrix[0, 0], 1), round(matrix[0, 2] / 90), round(matrix[1, 2] / 90))
        if angle in self.map_angles and now-self.last_scan.get(scope, -10.) < 3.:
            return
        self.last_scan[scope] = now
        explicit = {scope: {"empty": set(scan.empty), "growing": set(scan.growing_sites),
                            "ripe": set(scan.ready_sites) | set(secondary_ready or ())}}
        entry = (frame, "map", scope, None, matrix, explicit)
        self.map_frames.append(entry)
        # 即使在同个角度多次截图，也为其他视角保留样本。
        if angle not in self.map_angles:
            if len(self.map_angles) == 12:
                del self.map_angles[next(iter(self.map_angles))]
            self.map_angles[angle] = entry
        if self.first_map is None:
            self.first_map = entry

    def action_frames(self, operation, before_frame, after_frame, field):
        if not operation.touched and not operation.proof_frames:
            return
        for key, frame in (("before", before_frame), ("tool", operation.proof_frames.get("02_tool")),
                           ("after", after_frame if operation.confirmed else None)):
            if frame is not None:
                self.gesture_frames.append((frame, f"{operation.action}_{key}", field, before_frame, None, {}))

    def finish(self):
        inputs = (([self.first_map] if self.first_map else []) + list(self.map_angles.values())
                  + list(self.map_frames) + list(self.gesture_frames))
        if not inputs:
            return None
        result = write_review(self.directory, inputs, four_fields=self.four_fields)
        self.log(f"人工校对样本已保存 {result}")
        return result


def _ratio(values, mask):
    return float(np.mean(values[mask])) if np.any(mask) else None


def _precision(value):
    return round(value, 4) if value is not None else None


def _measure(frame, hsv, gray, diamond, status_mask):
    xs, ys = diamond[:, 0], diamond[:, 1]
    x0, x1 = max(0, int(min(xs))), min(959, int(max(xs)))
    y0, y1 = max(0, int(min(ys))), min(539, int(max(ys)))
    if x1 <= x0 or y1 <= y0:
        return None
    offsets = np.array((x0, y0))
    shape = hsv[y0:y1+1, x0:x1+1]
    visible = status_mask[y0:y1+1, x0:x1+1] != 0
    mask = np.zeros(shape.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, diamond-offsets, 1)
    mask = mask.astype(bool)
    if not np.any(mask):
        return None
    center = diamond.mean(axis=0)
    inner = np.zeros(shape.shape[:2], np.uint8)
    core = np.rint(center+(diamond-center)*.32).astype(np.int32)-offsets
    cv2.fillConvexPoly(inner, core, 1)
    core = inner.astype(bool)
    usable = mask & visible
    usable_core = core & visible
    soil = cv2.inRange(shape, (15, 124, 162), (23, 184, 219)) != 0
    leaf = cv2.inRange(shape, (42, 111, 80), (78, 247, 221)) != 0
    grain = cv2.inRange(shape, (10, 153, 222), (35, 255, 255)) != 0
    water = cv2.inRange(shape, (73, 80, 115), (103, 255, 255)) != 0
    plant = leaf | grain
    edges = cv2.Canny(gray[y0:y1+1, x0:x1+1], 32, 84) > 0
    ideal = max(1, cv2.contourArea(diamond))
    visible_pixels = np.count_nonzero(usable)
    planting_mask = mask & ~visible
    return {
        "visible_fraction": _precision(min(1., visible_pixels/ideal)),
        "hud_fraction": _precision(_ratio(planting_mask, mask)),
        "bare_soil_fraction": _precision(_ratio(soil, usable)),
        "plant_fraction": _precision(_ratio(plant, usable)),
        "green_fraction": _precision(_ratio(leaf, usable)),
        "gold_fraction": _precision(_ratio(grain, usable)),
        "water_fraction": _precision(_ratio(water, usable)),
        "center_soil_fraction": _precision(_ratio(soil, usable_core)),
        "center_plant_fraction": _precision(_ratio(plant, usable_core)),
        "center_luma_std": _precision(float(gray[y0:y1+1, x0:x1+1][usable_core].std()) if np.any(usable_core) else None),
        "center_edge_density": _precision(_ratio(edges, usable_core)),
    }


def _hud(view):
    mask = _hud_mask()
    if view.screen in ("seed", "sickle"):
        mask[404:513, 190:771] = 0
        # 地图底栏和任务书在工具里隐藏，头像与余额还在。
        mask[139:205, 18:339] = 255
        mask[445:527, 18:190] = 255
        mask[445:527, 772:944] = 255
    return mask


def _rows(frame, atlas, view, explicit, *, field_regions=None):
    ledger = WorldLedger(field_regions=field_regions)
    base = cv2.invertAffineTransform(atlas.transform)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hud = _hud(view)
    map_view = replace(view, screen="map")
    seed = view.controls.get("selected_empty")
    scans = {region.key: scan_patch(atlas, frame, map_view, region.plots,
                                   spacing=spacing(), large_plots=region.large_plots) for region in (field_regions or regions())}
    center = project((FIELD_WORLD_CENTER,),base)[0]
    orchard = (*center, _FIELD_WORLD_ZOOM / atlas.transform[0,0])
    orchard_states = {}
    if any(orchard_safe(*point) for point in orchard_plots(orchard).values()):
        _, orchard_states = read(frame, orchard)
    for info in ledger.geometry.values():
        x, y = info.world
        half = (75 * _FIELD_WORLD_ZOOM if info.kind == "orchard"
                else spacing() * (2 if info.kind == "golden" else 1))
        world_edges = ((x-half,y),(x,y-half/2),(x+half,y),(x,y+half/2))
        diamond = np.rint(project(world_edges,base)).astype(np.int32)
        features = _measure(frame,hsv,gray,diamond,hud)
        if features is None:
            continue
        point = tuple(map(round, project([(x,y)],base)[0]))
        confidence = "低"
        predicted, reason = "unknown", "当前画面未取得数组判定证据"
        if info.field == "orchard":
            old = orchard_states.get(info.orchard_key)
            if old in ("空地","再生","成熟"):
                predicted = {"空地":"empty","再生":"growing","成熟":"ripe"}[old]
                reason,confidence = "果园独立图样","中"
            safe = orchard_safe(*point)
        else:
            scope = info.field if field_regions is not None else ("main" if info.field == "left" else "industry")
            evidence = scans[scope]
            by_state = explicit.get(scope) or {"empty":evidence.empty,"growing":evidence.growing_sites,"ripe":evidence.ready_sites}
            if (seed is not None and hypot(point[0]-seed[0],point[1]-seed[1])<=9
                    and features["center_soil_fraction"] is not None and features["center_soil_fraction"]>=.8):
                predicted, reason,confidence = "empty","种子栏选中裸地黄框与中心裸土","高"
            elif info.world in by_state["ripe"]:
                predicted, reason,confidence = "ripe","镰刀或已知成熟作物在该格","高"
            elif info.world in by_state["empty"]:
                predicted, reason,confidence = "empty","普通扫描通过裸土与中心颜色规则","中"
            elif info.world in by_state["growing"]:
                predicted, reason,confidence = "growing","普通扫描通过苗、叶或金色特征规则","中"
            safe = (37 < point[0] < 923 and 87 < point[1] < (396 if view.screen in ("seed","sickle") else 435)
                    and hud[point[1],point[0]]>0)
        if not safe or features["visible_fraction"] < .54:
            predicted,confidence = "occluded","低"
            reason = "当前HUD或视口边缘遮挡" if features["hud_fraction"]>.14 else "中心不在安全操作区"
        if predicted != "occluded" and view.screen in ("sickle","seed") and predicted != "unknown":
            confidence = "中"
        yield {"tile_id":info.id,"state":predicted,"field":info.field,"kind":info.kind,
               "world_x":x,"world_y":y,"x":point[0],"y":point[1],"diamond":diamond.tolist(),
               **features,"safe_operation_proxy":bool(safe),"confidence":confidence,"reason":reason}


def render(frame, rows, name):
    output = frame.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    dark = (30, 39, 20)
    for row in rows:
        state = row["state"]
        x, y = row["x"], row["y"]
        if not (0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]):
            continue
        size = status_mark_size(row)
        if size < 4:
            continue
        thickness = max(1, round(size / 12))
        if state == "empty":
            radius = round(.35 * size)
            cv2.circle(output, (x, y), radius, dark, thickness + 2, cv2.LINE_AA)
            cv2.circle(output, (x, y), radius, _COLORS[state], thickness, cv2.LINE_AA)
        elif state in _STROKES:
            paths = [np.rint([(x + dx * size, y + dy * size) for dx, dy in stroke]).astype(np.int32)
                     for stroke in _STROKES[state]]
            cv2.polylines(output, paths, False, dark, thickness + 2, cv2.LINE_AA)
            cv2.polylines(output, paths, False, _COLORS[state], thickness, cv2.LINE_AA)
        else:
            digit = _DIGITS[state]
            base, _ = cv2.getTextSize(digit, font, 1., thickness)
            scale = .81 * size / max(base)
            (width, height), _ = cv2.getTextSize(digit, font, scale, thickness)
            anchor = (x - width // 2, y + height // 2)
            cv2.putText(output, digit, anchor, font, scale, dark, thickness + 2, cv2.LINE_AA)
            cv2.putText(output, digit, anchor, font, scale, _COLORS[state], thickness, cv2.LINE_AA)
    cv2.rectangle(output, (872, 0), (959, 23), (36, 40, 31), -1)
    cv2.putText(output, name, (881, 17), font, .55, (253, 250, 231), 1, cv2.LINE_AA)
    return output


def _reviewable(row):
    """用于选片的可见性标准，未知作物只要看得清也能提交人工校对。"""
    return (row["state"] != "occluded" and row["safe_operation_proxy"]
            and row["visible_fraction"] >= .78 and row["hud_fraction"] <= .18)


def review_coverage(records, layout=None):
    """指出仍需补拍的田格，区分局部入镜和从未入镜。"""
    layout = WorldLedger().geometry if layout is None else layout
    visible = {
        row["tile_id"] for record in records for row in record["tiles"] if _reviewable(row)
    }
    projected = {row["tile_id"] for record in records for row in record["tiles"]}
    result = {}
    for field in dict.fromkeys(tile.field for tile in layout.values()):
        registered = {tile.id for tile in layout.values() if tile.field == field}
        result[field] = {
            "registered": len(registered),
            "reviewable": len(registered & visible),
            "obscured_only": sorted((registered & projected) - visible),
            "outside_all_samples": sorted(registered - projected),
        }
    return result


def _choose(records):
    visible = {r["digest"]: tuple(x for x in r["tiles"] if _reviewable(x)) for r in records}

    def shown(record):
        return visible[record["digest"]]

    def count(record, state):
        return sum(row["state"] == state for row in shown(record))

    goals = (
        ("开阔裸地",lambda r: count(r,"empty") if r["view"]=="map" else -1),
        ("密集相邻田",lambda r: sum(.44 < (x["bare_soil_fraction"] or 0) < .82
                                   for x in shown(r)) if r["view"] == "map" else -1),
        ("刚播种之后",lambda r: count(r,"growing") if r["phase"]=="sow_after" else -1),
        ("稳定生长期",lambda r: count(r,"growing") if r["view"]=="map" and r["phase"]!="sow_after" else -1),
        ("出现成熟镰刀",lambda r: count(r,"ripe")*2 + (r["phase"]=="harvest_before")),
        ("放大或工具状态",lambda r: len(shown(r)) if r["view"] in ("seed","sickle") else -1),
        ("右田及边缘",lambda r: sum(x["field"] == "right" for x in shown(r))
                         if r["view"] == "map" else -1),
        ("另一角度", None),
        ("复拍遮挡格", None),
        ("复拍遮挡格", None),
    )
    used = set()
    covered = set()
    blocked = set()
    result = []
    for label, key in goals:
        candidates = [r for r in records if r["digest"] not in used and shown(r)]
        if not candidates:
            break

        def priority(record):
            ids = {row["tile_id"] for row in shown(record)}
            return (
                key(record) if key is not None else 0,
                len(ids - covered),
                len(ids & blocked),
                record["view"] == "map",
                len(ids),
            )

        selected = max(candidates, key=priority)
        if label == "复拍遮挡格" and priority(selected)[1] == 0:
            break
        covered.update(row["tile_id"] for row in shown(selected))
        blocked.update(row["tile_id"] for row in selected["tiles"] if row["tile_id"] not in covered)
        blocked.difference_update(covered)
        selected["focus"] = label if key is None or key(selected) > 0 else "补充角度"
        used.add(selected["digest"])
        result.append(selected)
    return result


def _store_picture(path, frame):
    ok, data = cv2.imencode(".png",frame)
    if not ok:
        raise ValueError(f"截图编码失败 {path}")
    data.tofile(path)


def write_review(destination, frames, *, four_fields=False):
    out = Path(destination)
    out.mkdir(parents=True,exist_ok=True)
    field_regions = four_field_regions() if four_fields else None
    vision, field_atlas = FarmVision(), FieldAtlas(four_fields=four_fields)
    seen, records = set(), []
    for frame, phase, scope, before, located, explicit in frames:
        digest = sha256(frame.tobytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        view = vision.inspect(frame)
        if view.screen not in ("map","seed","sickle"):
            continue
        independent = field_atlas.locate(frame) if located is None else None
        matrix = located if located is not None else independent
        reference = "田区实时配准" if located is not None else "固定地标"
        if matrix is None and before is not None and before is not frame:
            preceding = field_atlas.locate(before)
            relative = viewport_transform(before,frame,scale_bounds=(.55,1.95)) if preceding is not None else None
            if relative is not None:
                matrix = (np.vstack((preceding,(0,0,1))) @ np.vstack((cv2.invertAffineTransform(relative),(0,0,1))))[:2]
                reference = "工具前后实拍配准"
        if matrix is None:
            continue
        rows = list(_rows(frame, _FramePose(matrix), view, explicit, field_regions=field_regions))
        if rows:
            records.append({"frame":frame,"phase":phase,"scope":scope,"view":view.screen,
                            "pixels_per_world":round(1./float(matrix[0,0]),4),
                            "reference":reference,"screen_to_world":matrix.tolist(),"digest":digest,"tiles":rows,
                            "counts":dict(Counter(row["state"] for row in rows))})
    picked = _choose(records)
    if not picked:
        raise RuntimeError("本轮没有可核对坐标的截图。")
    for target in (out/"原图",out/"识别"):
        target.mkdir(exist_ok=True)
    sample_data = []
    table = []
    for index,row in enumerate(picked,1):
        name = f"S{index:02}"
        raw, painted = f"原图/{name}.png",f"识别/{name}.png"
        _store_picture(out/raw,row["frame"])
        _store_picture(out/painted,render(row["frame"],row["tiles"],name))
        sample_data.append({"sample_id":name,"raw":raw,"overlay":painted,**{k:v for k,v in row.items() if k!="frame"}})
        table.extend({"sample_id":name,"phase":row["phase"],"view":row["view"],
                      "pixels_per_world":row["pixels_per_world"],**item} for item in row["tiles"])
    with (out/"逐格特征.csv").open("w",newline="",encoding="utf-8-sig") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    ledger = WorldLedger(field_regions=field_regions)
    manifest = {
        "round_id":out.name,"created_at":datetime.now().astimezone().isoformat(),
        "layout_id":ledger.layout_id,"registration":"当前布局背景地标已核对",
        "human_review":"pending","samples":sample_data,
        "review_coverage": review_coverage(sample_data, ledger.geometry)}
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    page = write_review_page(out, manifest)
    # 同屏预览仍保留完整原图链接。使用两列保证格号能放大查看。
    thumbnails=[]
    for row in sample_data:
        p=out/row["overlay"]
        image=cv2.imdecode(np.fromfile(p,dtype=np.uint8),cv2.IMREAD_COLOR)
        thumbnails.append(cv2.resize(image,(720,405),interpolation=cv2.INTER_AREA))
    if len(thumbnails)%2:
        thumbnails.append(np.zeros_like(thumbnails[0]))
    _store_picture(out/"校对总览.png",np.vstack([np.hstack(thumbnails[i:i+2]) for i in range(0,len(thumbnails),2)]))
    return page



def replay_history(database, destination):
    """同一张原图及田格坐标重放新规则，并将缺失检测保留为未知。"""
    from collections import defaultdict
    from farm_v23_labels import dataset_rows

    database = Path(database)
    tested = defaultdict(list)
    for row in dataset_rows(database):
        tested[row["round_id"],row["sample_id"]].append(row)
    vision = FarmVision()
    result = []
    for (round_id,sample_id), records in tested.items():
        first = records[0]
        filepath = database.parent / first["raw_path"]
        contents = filepath.read_bytes()
        if sha256(contents).hexdigest() != first["raw_sha256"]:
            raise ValueError(f"原图哈希变化 {round_id}/{sample_id}")
        source = cv2.imdecode(np.frombuffer(contents,np.uint8),cv2.IMREAD_COLOR)
        view = vision.inspect(source)
        meta = json.loads(first["metadata_json"])
        valid = {}
        old_pose = np.asarray(meta.get("screen_to_world"),dtype=np.float64)
        if old_pose.shape == (2,3) and view.screen in ("map","seed","sickle"):
            valid = {tile["tile_id"]:tile["state"] for tile in _rows(source,_FramePose(old_pose),view,{})}
        for record in records:
            result.append({"round_id":round_id,"sample_id":sample_id,"tile_id":record["tile_id"],
                           "raw_sha256":record["raw_sha256"],"state":valid.get(record["tile_id"],"unknown")})
    Path(destination).write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return len(result)


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description="回放人工校对的历史田格原图")
    cli.add_argument("--database",required=True,type=Path)
    cli.add_argument("--replay",required=True,type=Path)
    args = cli.parse_args()
    print(f"已回放 {replay_history(args.database,args.replay)} 个田格观测")
