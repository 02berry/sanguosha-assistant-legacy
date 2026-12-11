
"""只复核现有地标的显隐、点击回中和画面定位，不调整布局或库存。"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from threading import Event, Thread
import ctypes

import cv2
import numpy as np

from capture import Emulator, _signature
from farm_app import active_game_control
from farm_camera import dismiss_field_tool, viewport_transform
from farm_fixed_wheat_localize import LeftExperimentAtlas
from farm_logic import FarmSession, _Stopped
from farm_safe_field_probe import Drift, _append
from farm_v23_feedback import _store_picture
from farm_warehouse import _close, _open
from shortcuts import VK_F9


def map_state(session, view, *, close_selected=False):
    if view.screen in ("seed", "sickle"):
        view = dismiss_field_tool(session, view)
    if view.screen == "full":
        session.tap_control(view, "full_dismiss", "仓满确认按钮未核实。")
        view = session.expect(lambda item: item.screen in ("map", "warehouse", "warehouse_selected",
                                                             "warehouse_upgrade"),
                              "关闭提示后地图未稳定。", timeout=3.)
    if view.screen == "warehouse":
        view = _close(session, view)
    if view.screen == "warehouse_upgrade":
        session.tap_control(view, "close", "仓库升级提示关闭按钮未核实。")
        view = session.expect(lambda item: item.screen in ("map", "warehouse_selected"),
                              "没有确认离开升级提示。")
    if view.screen == "warehouse_selected" and close_selected:
        view = _close(session, _open(session, view))
    return view


def granary(session, atlas, folder):
    offsets = ((0, 0), (80, 56), (-76, -55))
    view = map_state(session, session.inspect(), close_selected=True)
    for index, delta in enumerate(offsets, 1):
        if view.screen == "warehouse_selected" and "close" not in view.controls:
            # 熟悉地图的平移动作取消选中，必须重新验证回到地图。
            gesture = atlas._gesture(session.last_frame, delta if delta != (0, 0) else (70, 50))
            if gesture is None:
                raise RuntimeError("粮仓选择态没有安全草地可用于取消选择。")
            view = atlas._drag_map(gesture)
        if view.screen != "map":
            raise RuntimeError(f"要求普通地图，实际 {view.screen}。")
        pose_before = atlas.locate(session.last_frame)
        if "warehouse" not in view.controls:
            view = atlas.goto((594, 467), view, anchor=(520,310), max_steps=4, tolerance=44,
                              accept=lambda current: "warehouse" in current.controls)
            pose_before = atlas.locate(session.last_frame)
        if index > 1 and "warehouse" in view.controls and view.screen == "map":
            gesture = atlas._gesture(session.last_frame, delta)
            if gesture is not None:
                view = atlas._drag_map(gesture)
                pose_before = atlas.locate(session.last_frame)
        point = view.controls.get("warehouse")
        if point is None:
            raise RuntimeError("当前没有核实到丰字粮仓入口。")
        reference = session.last_frame.copy()
        _store_picture(folder / f"粮仓{index:02}_前.png", reference)
        session.tap(point)
        panel = session.expect(lambda item: item.screen in ("warehouse_selected", "warehouse"),
                               "点粮仓后未验证选择状态。", timeout=3.7, delay=.16)
        session.wait(.30)
        panel = session.inspect()
        image = session.last_frame.copy()
        _store_picture(folder / f"粮仓{index:02}_后.png", image)
        pose_after = atlas.locate(image)
        before_to_after = viewport_transform(reference, image, scale_bounds=(.65,1.63))
        direct = (before_to_after @ (*point,1)).tolist() if before_to_after is not None else None
        row = dict(index=index, input_point=point, after_screen=panel.screen,
                   projected_clicked_marker=direct,
                   before_screen_to_world=pose_before.tolist() if pose_before is not None else None,
                   after_screen_to_world=pose_after.tolist() if pose_after is not None else None,
                   relative_zoom=float(before_to_after[0,0]) if before_to_after is not None else None,
                   map_relative=before_to_after.tolist() if before_to_after is not None else None,
                   before_photo=f"粮仓{index:02}_前.png", after_photo=f"粮仓{index:02}_后.png")
        _append(folder/"粮仓回中.jsonl", row)
        print("粮仓",index,"点",point,"回中",direct,"比例",row["relative_zoom"],panel.screen,flush=True)
        view = map_state(session,panel,close_selected=True)


def water(session, atlas, folder):
    view = map_state(session,session.inspect(),close_selected=True)
    if view.screen == "warehouse_selected":
        gesture = atlas._gesture(session.last_frame,(68,51))
        if gesture is not None:
            view = atlas._drag_map(gesture)
    if view.screen != "map":
        raise RuntimeError("没有准备好现有水面地标的正常地图。")
    # 编辑截图中单格水面的候选世界坐标，场地状态仍以当前实拍为准。
    target=(687,602)
    try:
        view = atlas.goto(target,view,anchor=(480,275),max_steps=5,tolerance=48)
    finally:
        _store_picture(folder/"水面候选现场.png",session.last_frame)
    for index, delta in enumerate(((0,0),(113,52),(-155,-51)),1):
        if delta != (0,0):
            gesture = atlas._gesture(session.last_frame,delta)
            if gesture is None:
                break
            view = atlas._drag_map(gesture)
        pose=atlas.locate(session.last_frame)
        file=f"水面视角{index:02}.png"
        _store_picture(folder/file,session.last_frame)
        point=atlas.to_screen((target,))[0] if pose is not None else None
        _append(folder/"水面取景.jsonl",dict(photo=file,projection_hint=point,
                 screen_to_world=pose.tolist() if pose is not None else None))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--anchors",type=Path,required=True)
    cli.add_argument("--mode",choices=("granary","water","both"),default="both")
    args=cli.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    stop=Event()
    def key_watch():
        key=_signature(ctypes.WinDLL("user32",use_last_error=True),"GetAsyncKeyState",ctypes.c_short,ctypes.c_int)
        while not stop.wait(.04):
            if key(VK_F9) & 0x8000:
                stop.set()
                return
    Thread(target=key_watch,daemon=True).start()
    with active_game_control(print):
        emu=Emulator()
        try:
            session=FarmSession(emu,stop,lambda message: print(message,flush=True))
            atlas=LeftExperimentAtlas(session,args.anchors/"启动前.png",args.anchors/"实拍辅助地标.json")
            for task in (("granary","water") if args.mode=="both" else (args.mode,)):
                try:
                    (granary if task=="granary" else water)(session,atlas,args.output)
                except RuntimeError as error:
                    print(task,error,flush=True)
                    if session.last_frame is not None:
                        _store_picture(args.output/f"{task}_受限.png",session.last_frame)
        except _Stopped:
            print("F9停止。")
        finally:
            stop.set()
            emu.close()


if __name__=="__main__":
    main()

