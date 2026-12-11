
"""屯田固定视角边界实测，只触发限次测量手势，不改布局或仓库。"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from threading import Event, Thread
from time import monotonic
import ctypes
import json

import cv2
import numpy as np

from capture import Emulator, _signature
from farm_app import active_game_control
from farm_camera import dismiss_field_tool, viewport_transform
from farm_field_layout import regions, spacing
from farm_fixed_wheat_localize import LeftExperimentAtlas
from farm_harvest import _crop, _highlighted_crop
from farm_logic import FarmSession, _Stopped
from farm_planting import open_seed
from farm_plot_motion import lattice_projection, reproject
from farm_round_scan import scan_patch
from farm_v23_feedback import _store_picture
from shortcuts import VK_F9


_LIMITS = {
    "left": (120, 96, 75, 60, 49, 39, 31, 22, 13, 6, 2),
    "right": (839, 863, 884, 899, 910, 920, 928, 937, 946, 953, 958),
    "top": (120, 96, 75, 60, 49, 39, 31, 22, 17, 10, 3),
    "bottom": (419, 443, 464, 479, 490, 500, 508, 517, 522, 529, 536),
}
_AXES = {"left": (0, 1), "right": (0, -1), "top": (1, 1), "bottom": (1, -1)}
_MID = {"left": 245, "right": 220, "top": 430, "bottom": 815}
_TOOL_MASK = np.zeros((540, 960), dtype=np.uint8)
_TOOL_MASK[80:440, 36:933] = 255
_TOOL_MASK[134:204, :341] = 0
_TOOL_MASK[204:405, 435:540] = 0


def _append(path, row):
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


class Drift:
    """特征光流按相邻实拍帧累加，只接受原尺寸下的一致平移。"""
    def __init__(self, reference):
        self.gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
        self.total = np.zeros(2)
        self.points = cv2.goodFeaturesToTrack(
            self.gray, maxCorners=280, qualityLevel=.025, minDistance=11, mask=_TOOL_MASK,
        )

    def update(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if self.points is None:
            return None
        next_points, mask, _ = cv2.calcOpticalFlowPyrLK(
            self.gray, gray, self.points, None, winSize=(29, 29), maxLevel=4,
        )
        if next_points is None:
            return None
        good = mask[:, 0] != 0
        if good.sum() < 16:
            return None
        first = self.points[good, 0]
        later = next_points[good, 0]
        back, coherent, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, later[:, None], None,
                                                     winSize=(29, 29), maxLevel=4)
        if back is None:
            return None
        verify = (coherent[:, 0] != 0) & (np.linalg.norm(back[:, 0] - first, axis=1) <= 1.5)
        if verify.sum() < 12:
            return None
        difference = later[verify] - first[verify]
        moved = np.median(difference, axis=0)
        inliers = np.linalg.norm(difference - moved, axis=1) < 2.5
        supporting = first[verify][inliers]
        if (len(supporting) < 12 or inliers.mean() < .62 or np.ptp(supporting[:, 0]) < 100
                or np.ptp(supporting[:, 1]) < 56 or np.linalg.norm(moved) > 105):
            return None
        self.total += moved
        self.gray = gray
        self.points = cv2.goodFeaturesToTrack(
            gray, maxCorners=280, qualityLevel=.025, minDistance=11, mask=_TOOL_MASK,
        )
        return float(moved[0]), float(moved[1]), len(supporting)


class Probe:
    def __init__(self, emulator, stop, directory, anchor_dir):
        self.emu = emulator
        self.directory = directory
        self.session = FarmSession(emulator, stop, lambda message: print(message, flush=True))
        self.atlas = LeftExperimentAtlas(self.session, anchor_dir / "启动前.png", anchor_dir / "实拍辅助地标.json")
        self.session._harvest_atlas = self.atlas
        self.fields = regions()
        self.opened = 0

    def map_view(self):
        view = self.session.inspect()
        if view.screen in ("seed", "sickle"):
            view = dismiss_field_tool(self.session, view)
        if view.screen == "unknown":
            view = self.session.expect(lambda item: item.screen in ("map", "full"),
                                       "测量前地图未稳定。", timeout=2.8, delay=.14)
        if view.screen != "map":
            raise RuntimeError(f"当前为{view.screen}，停止本次测量。")
        if self.atlas.locate(self.session.last_frame) is None:
            view = self.atlas.goto(self.fields[0].world, view, max_steps=3, tolerance=50,
                                   accept=lambda _: self.atlas.transform is not None)
        if self.atlas.locate(self.session.last_frame) is None:
            raise RuntimeError("地图定位不足，未点击田格。")
        return view

    def open_tool(self, mode, placement):
        view = self.map_view()
        before = self.session.last_frame.copy()
        map_pose = self.atlas.transform.copy()
        world_to_map = cv2.invertAffineTransform(map_pose)
        options = []
        for region in self.fields:
            if region.key != "main":
                continue
            seen = scan_patch(self.atlas, before, view, region.plots, spacing=spacing(),
                              large_plots=region.large_plots)
            states = seen.empty if mode == "seed" else seen.ready_sites
            for world, point in states.items():
                wx, wy = world
                xy = tuple(map(round, world_to_map @ (*world, 1)))
                if world in region.large_plots or not (74 < xy[0] < 890 and 109 < xy[1] < 405):
                    continue
                cost = {"center": np.linalg.norm(np.asarray(world) - region.world),
                        "edge": -np.linalg.norm(np.asarray(world) - region.world),
                        "corner": min(np.linalg.norm(np.asarray(world) - other) for other in
                                      ((179, 225), (348, 140), (590, 261), (421, 346)))}[placement]
                if mode == "sickle":
                    crop = _crop(self.session.vision, before, point)
                    if crop is None or np.linalg.norm(np.asarray(crop.ground) - xy) > 15:
                        continue
                    point = crop.ground
                options.append((float(cost), world, point, xy))
        if not options and mode == "seed":
            from farm_harvest import _confirmed_empty
            for point in view.empty:
                x, y = point
                if 100 < x < 860 and 115 < y < 394 and _confirmed_empty(before, (point,), point) == point:
                    options.append((float(np.hypot(x-480,y-269)), None, point, point))
        if not options:
            raise RuntimeError(f"当前视角没有核实可用的{mode}作业起点。")
        _, world, point, map_xy = min(options)
        self.opened += 1
        name = f"{mode}_{self.opened:02}_{placement}"
        _store_picture(self.directory / f"{name}_map.png", before)
        if mode == "seed":
            tool, selected, _ = open_seed(self.session, view, point)
            origin = tool.controls.get("wheat_seed")
        else:
            self.session.tap(point)
            tool = self.session.expect(lambda item: item.screen in ("sickle", "full"),
                                       "没有打开已核实的镰刀工具。", timeout=3.3, delay=.12)
            selected = None
            origin = tool.controls.get("sickle_tool")
        image = self.session.last_frame.copy()
        _store_picture(self.directory / f"{name}_tool.png", image)
        if tool.screen != mode or origin is None:
            raise RuntimeError(f"{mode}打开后出现{tool.screen}，未开始拖动。")
        projection, source = reproject(self.session, self.atlas, before, image, world_to_map,
                                       scale_bounds=(.5, 2.62))
        if mode == "sickle":
            from farm_harvest import _Crop
            choices = [(480, 269)]
            found = _highlighted_crop(image, (_Crop(point, choices[0], False),), choices[0])
            if found is None and projection is not None:
                exact = tuple(map(round, projection @ (*world, 1)))
                if 120 < exact[0] < 840 and 100 < exact[1] < 396:
                    found = _highlighted_crop(image, (_Crop(point, exact, False),), exact)
            selected = found.ground if found is not None else None
        if selected is None:
            raise RuntimeError("未同时核实工具与高亮田格，未开始触摸。")
        if world is None:
            projection, anchored_source = None, None
        else:
            projection, anchored_source = reproject(self.session, self.atlas, before, image, world_to_map,
                                                     anchor=(world, selected), scale_bounds=(.5, 2.62))
        if projection is None and world is not None:
            observed = [*tool.empty, *tool.growing]
            if mode == "sickle":
                observed.extend(c.ground for marker in tool.ready if (c := _crop(self.session.vision, image, marker)))
            projection = lattice_projection((world, selected), set(self.fields[0].plots), observed,
                                            world_to_map[0, 0], scale_bounds=(.50, 2.62))
            if projection is not None:
                anchored_source = "实拍黄框与田格双斜轴"
        source = anchored_source
        payload = {
            "mode": mode, "placement": placement, "selected_point": list(map(int, selected)),
            "anchor_world": list(map(int, world)) if world is not None else None,
            "map_selected_point": list(map(int, map_xy)),
            "map_world_to_screen": world_to_map.tolist(), "photo": f"{name}_tool.png",
            "map_photo": f"{name}_map.png", "projection_source": source or None,
            "world_to_screen": projection.tolist() if projection is not None else None,
        }
        self.last_geometry = payload
        _append(self.directory / "工具与田格几何.jsonl", payload)
        print(name, "黄框", selected, "地图点", map_xy, "投影", source, flush=True)
        return tool, tuple(map(int, origin)), tuple(map(int, selected)), name

    def _hold_to(self, start, end, speed=1400.):
        hop = max(1, int(np.linalg.norm(np.subtract(end, start)) / 25))
        for index in range(1, hop + 1):
            self.session.wait(min(.032, 25/speed))
            self.emu.touch_move(*(int(round(a + (b-a)*index/hop)) for a,b in zip(start,end)))

    def horizontal(self, mode, offset_x=0):
        tool, origin, selected, name = self.open_tool(mode, "center")
        geometry = self.last_geometry
        if geometry["world_to_screen"] is None:
            dismiss_field_tool(self.session, tool)
            raise RuntimeError("水平折返试验缺少黄框锚定画面，未触摸。")
        matrix = np.asarray(geometry["world_to_screen"], dtype=float)
        from farm_fixed_wheat_plan import sites_by_index
        by_index = sites_by_index()
        reverse = {value: key for key, value in by_index.items()}
        a, b = reverse[tuple(geometry["anchor_world"])]
        paths = []
        for direction in (1, -1):
            for down in ((1,0),(0,1),(-1,0),(0,-1)):
                for length in range(5, 1, -1):
                    row = [(a+direction*i,b-direction*i) for i in range(length)]
                    end_a, end_b = row[-1]
                    row += [(end_a+down[0]-direction*i,end_b+down[1]+direction*i) for i in range(length)]
                    if not all(site in by_index for site in row):
                        continue
                    world = [by_index[site] for site in row]
                    pixels = [tuple(map(round,matrix@(*site,1))) for site in world]
                    if all(120<x+offset_x<835 and 120<y<389 for x,y in pixels):
                        paths.append((world,pixels,length))
        if not paths:
            dismiss_field_tool(self.session, tool)
            raise RuntimeError("同一安全视角未找到两条可验证的水平行。")
        world, pixels, length = max(paths,key=lambda item:item[2])
        pixels[0] = selected
        base = self.session.last_frame.copy()
        before = self.session.vision.inspect(base)
        from farm_harvest import _confirmed_empty
        actionable = set()
        for i, point in enumerate(pixels):
            if mode == "seed" and _confirmed_empty(base, before.empty, point) is not None:
                actionable.add(i)
            if mode == "sickle" and any(np.linalg.norm(np.subtract(c.ground, point)) <= 14
                   for marker in before.ready if (c := _crop(self.session.vision, base, marker))):
                actionable.add(i)
        tracker = Drift(base)
        destinations = [pixels[0], *((x+offset_x,y) for x,y in pixels[1:])]
        current = origin
        touched = []
        try:
            self.emu.touch_down(*origin)
            self.session.wait(.12)
            for point in destinations:
                self._hold_to(current, point, speed=980.)
                self.session.wait(.075)
                current = point
                touched.append(point)
            held = self.emu.frame().copy()
            shift = tracker.update(held)
            _store_picture(self.directory / f"{name}_horizontal_held.png", held)
        finally:
            self.emu.touch_up()
        self.session.wait(.4)
        raw_after = self.emu.frame().copy()
        panel = self.session.vision.inspect(raw_after)
        _store_picture(self.directory / f"{name}_horizontal_after.png", raw_after)
        frame_transform = viewport_transform(base, raw_after, scale_bounds=(.92,1.12))
        verified = []
        if frame_transform is not None and panel.screen in ("map","seed","sickle"):
            for i in sorted(actionable & set(range(len(touched)))):
                result = tuple(map(round, frame_transform @ (*pixels[i],1)))
                if mode == "seed":
                    success = any(np.linalg.norm(np.subtract(here, result)) < 13 for here in panel.growing)
                else:
                    success = _confirmed_empty(raw_after, panel.empty, result) is not None
                if success:
                    verified.append(i)
        _append(self.directory / "水平蛇形实测.jsonl",dict(
            mode=mode, trial=name, row_length=length, world_sites=world, reached=touched,
            centers=pixels, offset_x=offset_x, actionable_before=sorted(actionable),
            verified_indices=verified,
            camera_shift_px=list(shift[:2]) if shift is not None else None, post_screen=panel.screen,
            tool_photo=f"{name}_tool.png", held_photo=f"{name}_horizontal_held.png",
            after_photo=f"{name}_horizontal_after.png",
        ))
        print("水平两行",mode,len(touched),"核实",len(verified),"镜头位移",shift,"后验",panel.screen,flush=True)
        if panel.screen in ("map","seed","sickle"):
            self.map_view()

    def edge(self, mode, side, repeat):
        tool, origin, start, name = self.open_tool(mode, "center")
        moment = 0.
        axis, direction = _AXES[side]
        fixed = _MID[side]
        point = lambda coordinate: (coordinate, fixed) if axis == 0 else (fixed, coordinate)
        current = start
        tag = f"{name}_{side}_r{repeat}"
        try:
            self.emu.touch_down(*origin)
            self.session.wait(.105)
            self._hold_to(origin, start)
            self.session.wait(.10)
            initial = self.emu.frame().copy()
            _store_picture(self.directory / f"{tag}_hold.png", initial)
            tracker = Drift(initial)
            for j, value in enumerate(_LIMITS[side]):
                goal = point(value)
                zero = tracker.total.copy()
                self._hold_to(current, goal)
                current = goal
                moment = monotonic()
                record = {"mode": mode, "edge": side, "position": goal, "repeat": repeat,
                          "trial": tag, "t_enter_ms": 0., "t_park_ms": None, "samples": []}
                triggered = False
                misses = 0

                def sample():
                    nonlocal misses
                    raw = self.emu.frame().copy()
                    at = round((monotonic()-moment)*1000, 1)
                    change = tracker.update(raw)
                    misses = misses+1 if change is None else 0
                    total = tracker.total-zero
                    record["samples"].append({"t_ms": at, "dx": float(total[0]), "dy": float(total[1]),
                                              "ok": change is not None,
                                              "inliers": change[2] if change is not None else 0})
                    return raw, total

                for i in range(6):
                    self.session.wait(.040)
                    frame, shift = sample()
                    if misses >= 2:
                        record.update(invalid=True, reason="持按期间定位连续两帧丢失")
                        _store_picture(self.directory / f"{tag}_lost.png", frame)
                        break
                    if direction * shift[axis] >= 3.5 and abs(shift[1-axis]) <= 7.0:
                        triggered = True
                        _store_picture(self.directory / f"{tag}_trigger.png", frame)
                        if direction * shift[axis] < 22 and monotonic() - moment < .073:
                            self.session.wait(.021)
                            follow_frame, _ = sample()
                            _store_picture(self.directory / f"{tag}_timing.png", follow_frame)
                        break
                    if np.linalg.norm(shift) >= 18:
                        record.update(invalid=True, reason="出现与目标方向不一致的镜头位移")
                        _store_picture(self.directory / f"{tag}_wrong_direction.png", frame)
                        break
                if triggered or record.get("invalid"):
                    parking = point(165 if side in ("left", "top") else (780 if axis==0 else 371))
                    # 不再停留在外圈，返回已经核过的内部位置再观察停止延迟。
                    self.emu.touch_move(*parking)
                    record["park_position"] = parking
                    record["t_park_ms"] = round((monotonic()-moment)*1000, 1)
                    if not record.get("invalid"):
                        for _ in range(8):
                            self.session.wait(.050)
                            stopped_frame, _ = sample()
                            if misses >= 2:
                                break
                        _store_picture(self.directory / f"{tag}_settled.png", stopped_frame)
                    _append(self.directory / "边缘逐步实测.jsonl", record)
                    print(tag, "边界", goal, "发生移动", triggered, "证据", record.get("reason", "已记录"), flush=True)
                    break
                if j == len(_LIMITS[side])-1:
                    _store_picture(self.directory / f"{tag}_last_safe.png", frame)
                _append(self.directory / "边缘逐步实测.jsonl", record)
        finally:
            self.emu.touch_up()
        self.session.wait(.45)
        self.map_view()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--anchors", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=("seed","sickle"), default=["seed","sickle"])
    parser.add_argument("--edges", nargs="+", choices=tuple(_LIMITS), default=list(_LIMITS))
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--geometry-only", action="store_true")
    parser.add_argument("--horizontal", action="store_true")
    parser.add_argument("--capture-android", action="store_true")
    parser.add_argument("--offset-x", type=int, choices=(0,8,16,24), default=0)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    stop=Event()

    def key_watch():
        key = _signature(ctypes.WinDLL("user32", use_last_error=True), "GetAsyncKeyState", ctypes.c_short, ctypes.c_int)
        while not stop.wait(.04):
            if key(VK_F9) & 0x8000:
                stop.set()
                return

    Thread(target=key_watch, daemon=True).start()
    with active_game_control(print):
        emu=Emulator(capture_android=args.capture_android)
        try:
            if not emu.fast_touch:
                raise RuntimeError("快速触摸未就绪。")
            probe=Probe(emu,stop,args.output,args.anchors)
            for mode in args.modes:
                if args.horizontal:
                    try:
                        probe.horizontal(mode,args.offset_x)
                    except RuntimeError as error:
                        print("水平试次受限",mode,error,flush=True)
                elif args.geometry_only:
                    for placement in ("center","edge","corner"):
                        try:
                            view, _, _, _ = probe.open_tool(mode,placement)
                            dismiss_field_tool(probe.session, view)
                        except RuntimeError as error:
                            print("开工具测量受限",mode,placement,error,flush=True)
                            break
                else:
                    for side in args.edges:
                        for repeat in range(1,args.repeats+1):
                            try:
                                probe.edge(mode,side,repeat)
                            except RuntimeError as error:
                                _append(args.output/"试次异常.jsonl",{"mode":mode,"edge":side,"repeat":repeat,"error":str(error)})
                                print("边界试次停止",mode,side,error,flush=True)
                                break
                        if probe.session.inspect().screen == "full":
                            break
        except _Stopped:
            print("F9停止。")
        finally:
            stop.set()
            emu.close()


if __name__=="__main__":
    main()

