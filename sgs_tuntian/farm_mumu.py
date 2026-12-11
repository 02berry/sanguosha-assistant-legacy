"""通过 MuMu 管理器定位本机安卓实例及其 ADB 端口。"""
import csv
import json
import os
from pathlib import Path
import shutil


def executables(win, adb_path, run, error):
    selected = Path(adb_path).expanduser().resolve() if adb_path else None
    if selected and not selected.is_file():
        raise error(f"找不到指定的 ADB：{selected}")
    folders = [selected.parent] if selected else []
    tasklist = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "tasklist.exe"
    for name in ("MuMuNxMain.exe", "MuMuNxDevice.exe", "MuMuPlayer.exe", "NemuPlayer.exe"):
        try:
            result = run(tasklist, "/FI", f"IMAGENAME eq {name}", "/FO", "CSV", "/NH")
        except error:
            continue
        for row in csv.reader(result.splitlines()):
            if len(row) < 2 or row[0].lower() != name.lower() or not row[1].isdigit():
                continue
            path = win.process_path(int(row[1]))
            if path:
                folders.append(path.parent)
                if name == "MuMuNxDevice.exe":
                    folders.extend(parent / "nx_main" for parent in path.parent.parents)
    manager_in_path = shutil.which("MuMuManager.exe")
    if manager_in_path:
        folders.append(Path(manager_in_path).parent)
    for folder in dict.fromkeys(folders):
        manager = folder / "MuMuManager.exe"
        adb = selected or folder / "adb.exe"
        if manager.is_file() and adb.is_file():
            return manager, adb
    raise error("找不到 MuMu 管理器和 ADB。请先启动 MuMu 安卓设备。")


def active_instance(manager, index, run, instance_type, error):
    try:
        info = json.loads(run(manager, "info", "-v", str(index) if index is not None else "all"))
        if not isinstance(info, dict):
            raise ValueError("未返回实例信息")
    except ValueError as cause:
        raise error("无法解析 MuMu 实例信息。") from cause
    rows = (info,) if "index" in info else info.values()
    active = []
    for row in rows:
        if not isinstance(row, dict) or not row.get("is_android_started"):
            continue
        try:
            key, pid, port = (int(row[field]) for field in ("index", "pid", "adb_port"))
            root, render = (int(row[field], 16) if isinstance(row[field], str) else int(row[field])
                            for field in ("main_wnd", "render_wnd"))
        except (KeyError, TypeError, ValueError):
            continue
        if (index is None or key == index) and pid > 0 and root > 0 and 0 < port <= 65535:
            active.append(instance_type(key, root, render, pid, pid, f"127.0.0.1:{port}"))
    if not active:
        raise error("未找到已启动的 MuMu 安卓设备。请确认设备索引并打开屯田。")
    if len(active) != 1:
        raise error("有多个 MuMu 设备正在运行，请在连接设置中指定设备索引。")
    return active[0]
