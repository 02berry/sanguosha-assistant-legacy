"""定位雷电或 MuMu 的游戏画面，并通过 ADB 发送触摸操作。"""

from __future__ import annotations

import ctypes as ct
import csv
import json
import locale
import os
import re
import shutil
import subprocess
import time
from contextlib import contextmanager
from ctypes import wintypes as wt
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event, Lock, Thread

import cv2
import numpy as np

from touch import CaptureError, ScrcpyTouch
from vision import Vision


WIDTH, HEIGHT = 960, 540
_FOREGROUND_INTERVAL = 0.65
_FOREGROUND_MAX_AGE = 1.35
_KNOWN_GAME_PACKAGE = re.compile(r"(?:com\.sgshd|com\.bf\.sgs\.hdexp)(?:\.[A-Za-z0-9_]+)*\Z")
_CHANNEL_NAMES = {
    "com.bf.sgs.hdexp": "官方渠道",
    "com.sgshd.nearme.gamecenter": "OPPO渠道",
    "com.bf.sgs.hdexp.uc": "九游渠道",
    "com.bf.sgs.mi": "小米渠道",
}
_CHANNEL_MARKERS = {
    "vivo": "vivo",
    "xiaomi": "小米",
    "mi": "小米",
    "tencent": "腾讯",
    "yyb": "应用宝",
}
_INSTANCE_LINE = re.compile(
    r"^(\d+),(.*?),(-?\d+),(-?\d+),([01]),(-?\d+),(-?\d+)(?:,\d+,\d+,\d+)?$"
)
_ACTIVITY_PATTERN = re.compile(r"(?:mResumedActivity|topResumedActivity).*?\bu\d+\s+([\w.]+)/")
_DISPLAY_PATTERN = re.compile(r"(?:Physical|Override) size: (\d+)x(\d+)")


def _run(executable: Path, *args: str, timeout: float = 4.0) -> str:
    try:
        completed = subprocess.run(
            [str(executable), *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    except subprocess.TimeoutExpired as error:
        raise CaptureError(f"{executable.stem} 响应超时。请检查模拟器。") from error
    except OSError as error:
        raise CaptureError(f"无法运行 {executable.name}：{error}") from error

    encoding = locale.getencoding()
    if completed.returncode:
        detail = completed.stderr.decode(encoding, errors="replace").strip()
        detail = detail or f"退出码 {completed.returncode}"
        raise CaptureError(f"{executable.name} 执行失败：{detail}")
    return completed.stdout.decode(encoding, errors="replace")


def _channel_description(package: str) -> str:
    if package in _CHANNEL_NAMES:
        return f"{_CHANNEL_NAMES[package]} ({package})"
    # 渠道后缀只作日志提示。未知包仍然按前台和画面验证。
    if _KNOWN_GAME_PACKAGE.fullmatch(package):
        marker = _CHANNEL_MARKERS.get(package.rsplit(".", 1)[-1].lower())
        if marker:
            return f"{marker}渠道标记 ({package})"
    return f"前台客户端 {package}"


@dataclass(frozen=True)
class _Instance:
    index: int
    root: int
    render: int
    pid: int
    vm_pid: int
    endpoint: str = ""
    bound_serial: str = ""

    @property
    def serial(self) -> str:
        return self.bound_serial or self.endpoint or f"emulator-{5554 + 2 * self.index}"

    @property
    def label(self) -> str:
        return "MuMu" if self.endpoint else "雷电"


def _active_instance(console: Path, index=None) -> _Instance:
    active = []
    for line in _run(console, "list2").splitlines():
        match = _INSTANCE_LINE.fullmatch(line.strip())
        if match and match[5] == "1" and (index is None or int(match[1]) == index):
            active.append(
                _Instance(
                    int(match[1]),
                    int(match[3]) & 0xFFFFFFFF,
                    int(match[4]) & 0xFFFFFFFF,
                    int(match[6]),
                    int(match[7]),
                )
            )
    if not active:
        raise CaptureError("雷电模拟器尚未启动完成。打开三国杀后重试。")
    if len(active) > 1:
        raise CaptureError("检测到多个正在运行的雷电实例。请只保留要钓鱼的一个实例。")
    return active[0]


def _active_mumu_instances(manager: Path) -> list[_Instance]:
    try:
        info = json.loads(_run(manager, "info", "-v", "all"))
        if not isinstance(info, dict):
            raise ValueError("info 不是对象")
    except ValueError as error:
        raise CaptureError("无法读取 MuMu 实例信息。请更新 MuMu 后重试。") from error

    active = []
    rows = (info,) if "index" in info else info.values()
    for row in rows:
        if not isinstance(row, dict) or not row.get("is_android_started"):
            continue
        try:
            index, pid, port = int(row["index"]), int(row["pid"]), int(row["adb_port"])
            handles = [int(row[key], 16) if isinstance(row[key], str) else int(row[key])
                       for key in ("main_wnd", "render_wnd")]
        except (KeyError, TypeError, ValueError):
            continue
        if pid > 0 and all(handle > 0 for handle in handles) and 0 < port <= 65535:
            active.append(_Instance(index, *handles, pid, pid, f"127.0.0.1:{port}"))
    if not active:
        raise CaptureError("MuMu 安卓设备尚未就绪。启动设备并打开钓鱼界面后重试。")
    return active


def _signature(library, name, result, *arguments):
    function = getattr(library, name)
    function.argtypes = arguments
    function.restype = result
    return function


class _BitmapHeader(ct.Structure):
    _fields_ = [
        ("size", wt.DWORD), ("width", wt.LONG), ("height", wt.LONG),
        ("planes", wt.WORD), ("depth", wt.WORD), ("compression", wt.DWORD),
        ("size_image", wt.DWORD), ("x_pixels", wt.LONG), ("y_pixels", wt.LONG),
        ("colors_used", wt.DWORD), ("important_colors", wt.DWORD),
    ]


class _Win32:
    def __init__(self):
        user = ct.WinDLL("user32", use_last_error=True)
        gdi = ct.WinDLL("gdi32", use_last_error=True)
        kernel = ct.WinDLL("kernel32", use_last_error=True)
        dwm = ct.WinDLL("dwmapi", use_last_error=True)
        self.open_process = _signature(kernel, "OpenProcess", wt.HANDLE, wt.DWORD, wt.BOOL, wt.DWORD)
        self.close_handle = _signature(kernel, "CloseHandle", wt.BOOL, wt.HANDLE)
        self.query_image = _signature(
            kernel, "QueryFullProcessImageNameW", wt.BOOL,
            wt.HANDLE, wt.DWORD, wt.LPWSTR, ct.POINTER(wt.DWORD),
        )
        self.thread_dpi = _signature(user, "SetThreadDpiAwarenessContext", wt.HANDLE, wt.HANDLE)
        self.is_window = _signature(user, "IsWindow", wt.BOOL, wt.HWND)
        self.is_visible = _signature(user, "IsWindowVisible", wt.BOOL, wt.HWND)
        self.is_minimized = _signature(user, "IsIconic", wt.BOOL, wt.HWND)
        self.get_pid = _signature(user, "GetWindowThreadProcessId", wt.DWORD, wt.HWND, ct.POINTER(wt.DWORD))
        self.get_ancestor = _signature(user, "GetAncestor", wt.HWND, wt.HWND, wt.UINT)
        self.client_rect = _signature(user, "GetClientRect", wt.BOOL, wt.HWND, ct.POINTER(wt.RECT))
        self.client_to_screen = _signature(user, "ClientToScreen", wt.BOOL, wt.HWND, ct.POINTER(wt.POINT))
        self.window_from_point = _signature(user, "WindowFromPoint", wt.HWND, wt.POINT)
        self.dwm_attribute = _signature(
            dwm, "DwmGetWindowAttribute", wt.LONG, wt.HWND, wt.DWORD, ct.c_void_p, wt.DWORD,
        )
        self.screen_dc = _signature(user, "GetDC", wt.HDC, wt.HWND)
        self.release_dc = _signature(user, "ReleaseDC", ct.c_int, wt.HWND, wt.HDC)
        self.create_dc = _signature(gdi, "CreateCompatibleDC", wt.HDC, wt.HDC)
        self.delete_dc = _signature(gdi, "DeleteDC", wt.BOOL, wt.HDC)
        self.create_bitmap = _signature(
            gdi, "CreateDIBSection", wt.HBITMAP, wt.HDC, ct.POINTER(_BitmapHeader),
            wt.UINT, ct.POINTER(ct.c_void_p), wt.HANDLE, wt.DWORD,
        )
        self.select_object = _signature(gdi, "SelectObject", wt.HANDLE, wt.HDC, wt.HANDLE)
        self.delete_object = _signature(gdi, "DeleteObject", wt.BOOL, wt.HANDLE)
        self.bitblt = _signature(
            gdi, "BitBlt", wt.BOOL, wt.HDC,
            ct.c_int, ct.c_int, ct.c_int, ct.c_int, wt.HDC, ct.c_int, ct.c_int, wt.DWORD,
        )

    def process_path(self, pid: int) -> Path | None:
        process = self.open_process(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not process:
            return None
        try:
            path = ct.create_unicode_buffer(32768)
            size = wt.DWORD(len(path))
            if self.query_image(process, 0, path, ct.byref(size)):
                return Path(path.value)
            return None
        finally:
            self.close_handle(process)

    def window_pid(self, hwnd: int) -> int:
        pid = wt.DWORD()
        self.get_pid(hwnd, ct.byref(pid))
        return pid.value

    @contextmanager
    def physical_pixels(self):
        # 只改变捕获线程的 DPI 上下文，避免改变 Tk 主窗口的缩放。
        previous = self.thread_dpi(ct.c_void_p(-4))  # PER_MONITOR_AWARE_V2
        try:
            yield
        finally:
            if previous:
                self.thread_dpi(previous)


def _console_in(directory: Path) -> Path | None:
    return next(
        (
            directory / name for name in ("ldconsole.exe", "dnconsole.exe")
            if (directory / name).is_file()
        ),
        None,
    )


def _running_directories(win: _Win32, image_name: str) -> list[Path]:
    tasklist = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "tasklist.exe"
    try:
        result = _run(tasklist, "/FI", f"IMAGENAME eq {image_name}", "/FO", "CSV", "/NH")
    except CaptureError:
        return []
    directories = []
    for row in csv.reader(result.splitlines()):
        if len(row) > 1 and row[0].lower() == image_name.lower() and row[1].isdigit():
            image = win.process_path(int(row[1]))
            if image:
                directories.append(image.parent)
    return directories


def _executables(win: _Win32, selected_adb: Path | None) -> tuple[Path, Path]:
    directories = [selected_adb.parent] if selected_adb else []
    directories.extend(_running_directories(win, "dnplayer.exe"))

    for name in ("ldconsole.exe", "dnconsole.exe", "adb.exe"):
        found = shutil.which(name)
        if found:
            directories.append(Path(found).parent)
    program_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    directories.extend([Path(r"D:\leidian\LDPlayer9"), program_files / "leidian" / "LDPlayer9"])

    for folder in dict.fromkeys(directories):
        console = _console_in(folder)
        adb = selected_adb or folder / "adb.exe"
        if console and adb.is_file():
            return console, adb
    raise CaptureError("找不到雷电的 ldconsole.exe 和 adb.exe。请指定雷电目录里的 adb.exe。")


def _mumu_executables(win: _Win32, selected_adb: Path | None) -> tuple[Path, Path]:
    directories = [selected_adb.parent] if selected_adb else []
    for name in ("MuMuNxMain.exe", "MuMuPlayer.exe", "NemuPlayer.exe"):
        directories.extend(_running_directories(win, name))
    for shell in _running_directories(win, "MuMuNxDevice.exe"):
        directories.extend(parent / "nx_main" for parent in shell.parents)
    found = shutil.which("MuMuManager.exe")
    if found:
        directories.append(Path(found).parent)
    for directory in dict.fromkeys(directories):
        manager = directory / "MuMuManager.exe"
        adb = selected_adb or directory / "adb.exe"
        if manager.is_file() and adb.is_file():
            return manager, adb
    raise CaptureError("找不到 MuMu 的管理器和 ADB。请先启动 MuMu 安卓设备。")


def _connections(win: _Win32, adb_path, backend: str, *, index=None) -> list[tuple[_Instance, Path]]:
    selected_adb = Path(adb_path).expanduser().resolve() if adb_path else None
    if selected_adb and not selected_adb.is_file():
        raise CaptureError(f"找不到指定的 ADB：{selected_adb}")
    candidates, errors = [], []
    if backend in ("auto", "ldplayer"):
        try:
            console, adb = _executables(win, selected_adb)
            candidates.append((_active_instance(console, index), adb))
        except CaptureError as error:
            errors.append(str(error))
    if backend in ("auto", "mumu"):
        try:
            manager, adb = _mumu_executables(win, selected_adb)
            candidates.extend((instance, adb) for instance in _active_mumu_instances(manager)
                              if index is None or instance.index == index)
        except CaptureError as error:
            errors.append(str(error))
    if not candidates:
        raise CaptureError("\n".join(errors) or "请选择自动识别、雷电或 MuMu。")
    return candidates


class _Surface:
    def __init__(self, win: _Win32):
        self.win = win
        self.dc = None
        self.bitmap = None
        self.old_bitmap = None
        self.pixels = None
        self.size = (0, 0)

    def _allocate(self, screen_dc, width, height):
        self.close()
        self.dc = self.win.create_dc(screen_dc)
        pointer = ct.c_void_p()
        # 负高度使内存中的第一行对应画面顶部，32 位位图每行天然对齐。
        header = _BitmapHeader(ct.sizeof(_BitmapHeader), width, -height, 1, 32, 0)
        if self.dc:
            self.bitmap = self.win.create_bitmap(self.dc, ct.byref(header), 0, ct.byref(pointer), None, 0)
        if self.bitmap and pointer.value:
            self.old_bitmap = self.win.select_object(self.dc, self.bitmap)
        if self.old_bitmap in (None, 0, ct.c_void_p(-1).value):
            self.old_bitmap = None
            self.close()
            raise CaptureError("无法分配用于模拟器截图的 Windows 位图。")

        memory = (ct.c_ubyte * (width * height * 4)).from_address(pointer.value)
        self.pixels = np.ctypeslib.as_array(memory).reshape(height, width, 4)
        self.size = width, height

    def frame(self, x: int, y: int, width: int, height: int) -> np.ndarray:
        screen_dc = self.win.screen_dc(None)
        if not screen_dc:
            raise CaptureError("无法访问 Windows 桌面。解锁桌面后重试。")
        try:
            if self.size != (width, height):
                self._allocate(screen_dc, width, height)
            # SRCCOPY | CAPTUREBLT：复制桌面已合成的可见像素。
            if not self.win.bitblt(self.dc, 0, 0, width, height, screen_dc, x, y, 0x40CC0020):
                raise CaptureError("Windows 截图失败。检查模拟器窗口是否完整显示。")
            image = cv2.resize(self.pixels, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
            return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        finally:
            self.win.release_dc(None, screen_dc)

    def close(self):
        self.pixels = None
        self.size = (0, 0)
        if self.old_bitmap:
            self.win.select_object(self.dc, self.old_bitmap)
        if self.bitmap:
            self.win.delete_object(self.bitmap)
        if self.dc:
            self.win.delete_dc(self.dc)
        self.dc = self.bitmap = self.old_bitmap = None


class _WindowGraphicsCapture:
    """后台接收顶层窗口帧，只保留子视口内的游戏画面。"""

    def __init__(self, hwnd, game_crop):
        from windows_capture import WindowsCapture

        self._game_crop = game_crop
        self._ready = Event()
        self._last_frame = None
        self._closed = False
        self._capture = WindowsCapture(window_hwnd=hwnd, cursor_capture=False)
        self._capture.event(self.on_frame_arrived)
        self._capture.event(self.on_closed)
        self._control = self._capture.start_free_threaded()

    def on_frame_arrived(self, frame, control):
        if self._closed:
            return
        try:
            left, top, width, height = self._game_crop(frame.width, frame.height)
        except CaptureError:
            return  # 拖动窗口、改变布局时可能连续收到前后尺寸的帧。
        raw = frame.frame_buffer[top:top + height, left:left + width]
        image = cv2.resize(raw, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        if np.ptp(image[::16, ::16], axis=(0, 1)).max() >= 12:
            self._last_frame = (time.monotonic(), image)
            self._ready.set()

    def on_closed(self):
        self._closed = True
        self._ready.set()

    def frame(self, wait=0.0):
        if wait:
            self._ready.wait(wait)
        latest = self._last_frame
        if not self._closed and latest and time.monotonic() - latest[0] < 0.8:
            return latest[1]
        return None

    def close(self):
        self.on_closed()
        if not self._control.is_finished():
            self._control.stop()


class Emulator:
    """单个模拟器实例的屏幕和触摸连接，坐标统一为 960×540。"""

    def __init__(self, adb_path=None, *, backend="auto", binding=None):
        if os.name != "nt":
            raise CaptureError("模拟器捕获需要 Windows。")
        self._win = _Win32()
        self._closed = False
        self._focus_stop = Event()
        self._package = None
        self._touch = None
        self._graphics = None
        self._surface = _Surface(self._win)
        self._frame_lock = Lock()

        try:
            connections = (_connections(self._win, adb_path, backend) if binding is None else
                           _connections(self._win, adb_path, backend, index=binding["index"]))
            instance, adb = connections[0] if len(connections) == 1 else self._pick_fishing_instance(connections)
            if binding is not None:
                if instance.endpoint and instance.endpoint != binding["serial"]:
                    raise CaptureError("MuMu 的 ADB 地址已改变，请重新启动任务。")
                # 雷电窗口由所选实例编号定位；ADB 复用总助手已确认的地址，避免 emulator-N 被其他模拟器占用。
                instance = replace(instance, bound_serial=binding["serial"])
            self._open_capture(instance, adb)
            if binding is None:
                self._attach_foreground()
            else:
                self._verify_binding(binding)
            self.fast_touch_error = ""
            try:
                self._touch = ScrcpyTouch(self._adb, self._instance.serial, self._android_size, _run)
            except (CaptureError, OSError) as error:
                self.fast_touch_error = str(error)
            self._focus_state = self._read_foreground(), ""
        except Exception:
            self.close()
            raise
        self.fast_touch = self._touch is not None
        self.prefer_native_cast = bool(self._instance.endpoint)
        mode = "快速触摸" if self.fast_touch else "ADB 触摸（兼容模式）"
        capture_mode = "窗口捕获" if self._graphics else "可见区域捕获"
        client = _channel_description(self._package)
        width, height = self._android_size
        label = self._instance.label
        self.description = f"{label}实例 {self._instance.index + 1} · {client} · {width}×{height} · {mode} / {capture_mode}"
        self._focus_thread = Thread(target=self._monitor_foreground, name="emulator-foreground", daemon=True)
        self._focus_thread.start()

    def _pick_fishing_instance(self, connections):
        # 此处只读取前台和画面，在选定唯一实例前不初始化触摸。
        matches = []
        for connection in connections:
            try:
                self._open_capture(*connection)
                self._confirm_fishing_scene(self._foreground_package())
                matches.append(connection)
            except CaptureError:
                pass
            finally:
                self._close_capture()
        if len(matches) == 1:
            return matches[0]
        raise CaptureError("检测到多个模拟器实例。请只在目标实例打开阿超钓鱼，或在运行设置中指定模拟器。")

    def _open_capture(self, instance: _Instance, adb: Path):
        self._instance, self._adb = instance, adb
        self._check_window()
        serial = instance.serial
        devices = _run(adb, "devices").splitlines()
        if instance.endpoint and not any(row.split()[:2] == [serial, "device"] for row in devices):
            _run(adb, "connect", serial)
            devices = _run(adb, "devices").splitlines()
        if not any(row.split()[:2] == [serial, "device"] for row in devices):
            raise CaptureError(f"ADB 未连接{instance.label}实例 {serial}。请检查模拟器的本地 ADB 设置。")
        display = _DISPLAY_PATTERN.findall(self._android("wm", "size"))
        if not display:
            raise CaptureError("无法读取模拟器的 Android 分辨率。")
        width, height = sorted(map(int, display[-1]), reverse=True)
        if height <= 0 or abs(width / height - WIDTH / HEIGHT) > 0.035:
            raise CaptureError(f"{instance.label}分辨率 {width}×{height} 需调整为 16:9 横屏。")
        self._android_size = width, height
        try:
            self._graphics = _WindowGraphicsCapture(instance.root, self._game_crop)
        except Exception:
            # Windows Graphics Capture 不可用时沿用完整可见截图。
            self._graphics = None

    def _android(self, *args, timeout=4.0):
        return _run(self._adb, "-s", self._instance.serial, "shell", *args, timeout=timeout)

    def _foreground_package(self) -> str:
        activity = self._android(
            'dumpsys activity activities | grep -E "mResumedActivity|topResumedActivity"',
            timeout=1.2,
        )
        match = _ACTIVITY_PATTERN.search(activity)
        if not match:
            raise CaptureError("无法读取模拟器当前的前台应用。请先打开阿超钓鱼界面。")
        return match[1]

    def _attach_foreground(self):
        package = self._foreground_package()
        if package not in _CHANNEL_NAMES and package != "com.sgshd":
            self._confirm_fishing_scene(package)
        self._package = package

    def _verify_binding(self, binding):
        package = self._foreground_package()
        if package != binding["package"]:
            raise CaptureError("所选三国杀客户端已切出，请返回该客户端后重试。")
        self._confirm_fishing_scene(package)
        self._package = package

    def _confirm_fishing_scene(self, package):
        vision = Vision()
        previous_frame, previous_scene = None, None
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            try:
                frame = self._capture_frame()
            except CaptureError:
                previous_frame, previous_scene = None, None
            else:
                if frame is not previous_frame:
                    scene = self._fishing_scene(vision, frame)
                    if scene and scene == previous_scene:
                        return
                    previous_frame, previous_scene = frame, scene
            time.sleep(.10)
        raise CaptureError(f"模拟器前台客户端为 {package}。请进入阿超钓鱼，停在开始钓鱼或抛竿界面后重试。")

    @staticmethod
    def _fishing_scene(vision, frame) -> str | None:
        # 新渠道先认鱼形返回键，再独立确认另一个钓鱼控件。
        vision.inspect(frame)
        if vision.find("back", (810, 13, 942, 89)).score < .90:
            return None
        if vision.find("menu_trim", (280, 55, 682, 89), 1).score >= .90:
            return "bait"
        if vision.retry() is not None:
            return "result"
        buttons = ((name, vision.find(name, (729, 344, 894, 508))) for name in ("start", "cast", "reel"))
        button, match = max(buttons, key=lambda pair: pair[1].score)
        if match.score < .75:
            return None
        if button == "reel" and vision.find("tension_edge", (268, 26, 304, 77), 1).score < .85:
            return None
        return button

    def _read_foreground(self) -> float:
        package = self._foreground_package()
        if package != self._package:
            # 每次启动跟随前台选择渠道，同一竿的触摸保留在原客户端。
            is_launcher = package and (package == "app.lawnchair" or package.startswith("com.android.launcher"))
            if is_launcher and getattr(getattr(self, "_instance", None), "endpoint", None):
                raise CaptureError(
                    f"[SGS-202] MuMu 钓鱼时退回安卓桌面 · 前台为 {package}。\n"
                    "MuMu 多开管理器 → 对应设备的齿轮 → 设备设置 → 其他 → 应用保活 → 关。"
                    "保存后重新打开设备和三国杀，再开始钓鱼。"
                )
            raise CaptureError(f"模拟器前台已切换为 {package}。请切回原客户端，或按 F12 停止后再按 F10。")
        return time.monotonic()

    def _monitor_foreground(self):
        # 单独检查前台，避免 adb 启动时间打断收线时的逐帧判断。
        while not self._focus_stop.wait(_FOREGROUND_INTERVAL):
            try:
                checked_at = self._read_foreground()
                self._focus_state = checked_at, ""
            except CaptureError as error:
                self._focus_state = time.monotonic(), str(error)
                if not self._focus_stop.is_set() and self._touch:
                    self._touch.release_all()

    def _check_foreground(self):
        if self._closed:
            raise CaptureError("模拟器连接已关闭。")
        checked_at, error = self._focus_state
        if error:
            raise CaptureError(error)
        if time.monotonic() - checked_at > _FOREGROUND_MAX_AGE:
            raise CaptureError("模拟器前台状态验证超时。正在等待下一次检查。")

    def _check_window(self):
        if self._closed:
            raise CaptureError("模拟器连接已关闭。")
        instance, win = self._instance, self._win
        image = win.process_path(instance.pid)
        root_pid = win.window_pid(instance.root)
        render_pid = win.window_pid(instance.render)
        root = win.get_ancestor(instance.render, 2)  # GA_ROOT
        expected = ("mumunxdevice.exe", "mumuplayer.exe", "nemuplayer.exe") if instance.endpoint else ("dnplayer.exe",)
        if (
            not image or image.name.lower() not in expected
            or root_pid != instance.pid or render_pid not in (instance.pid, instance.vm_pid)
            or root != instance.root
            or not win.is_window(instance.render)
        ):
            raise CaptureError(f"{instance.label}游戏窗口已关闭或重新创建。请重新连接。")
        if win.is_minimized(instance.root) or not win.is_visible(instance.render):
            raise CaptureError(f"请还原{instance.label}窗口，使游戏画面可见。")

    def _viewport(self, *, check_occlusion=True) -> tuple[int, int, int, int]:
        self._check_window()
        win, instance = self._win, self._instance
        rect, origin = wt.RECT(), wt.POINT()
        if not (
            win.client_rect(instance.render, ct.byref(rect))
            and win.client_to_screen(instance.render, ct.byref(origin))
        ):
            raise CaptureError(f"无法定位{instance.label}游戏显示区。请重新连接。")
        width, height = rect.right - rect.left, rect.bottom - rect.top
        if width < 480 or height < 270 or abs(width / height - WIDTH / HEIGHT) > 0.05:
            raise CaptureError(f"{instance.label}显示区为 {width}×{height}。请关闭键位编辑，并以 16:9 横屏显示。")

        if not check_occlusion:
            return origin.x, origin.y, width, height

        # 逐个采样显示区，避免把盖在游戏上的工具面板或其他窗口当成游戏画面。
        samples = (0.04, 0.25, 0.50, 0.75, 0.96)
        for fy in samples:
            for fx in samples:
                point = wt.POINT(origin.x + int(width * fx), origin.y + int(height * fy))
                hovered = win.window_from_point(point)
                if not hovered or win.get_ancestor(hovered, 2) != instance.root:
                    raise CaptureError(f"{instance.label}游戏画面被遮挡或移出屏幕。请移开遮挡窗口后重新开始。")
        return origin.x, origin.y, width, height

    def _game_crop(self, frame_width, frame_height):
        with self._win.physical_pixels():
            x, y, width, height = self._viewport(check_occlusion=False)
            bounds = wt.RECT()
            # WGC 顶层帧按 DWM 扩展边界排列，视口坐标须换算为帧内相对坐标。
            result = self._win.dwm_attribute(
                self._instance.root, 9, ct.byref(bounds), ct.sizeof(bounds),
            )
        if result != 0 or (bounds.right - bounds.left, bounds.bottom - bounds.top) != (frame_width, frame_height):
            raise CaptureError("窗口大小正在变化。")
        left, top = x - bounds.left, y - bounds.top
        if left < 0 or top < 0 or left + width > frame_width or top + height > frame_height:
            raise CaptureError("窗口捕获没有覆盖完整的游戏显示区。")
        return left, top, width, height

    def frame(self) -> np.ndarray:
        self._check_foreground()
        return self._capture_frame()

    def _capture_frame(self) -> np.ndarray:
        with self._frame_lock, self._win.physical_pixels():
            if self._graphics:
                self._check_window()
                image = self._graphics.frame(wait=0.25)
                if image is not None:
                    return image
            image = self._surface.frame(*self._viewport())
        sample = image[::16, ::16]
        if np.ptp(sample, axis=(0, 1)).max() < 12:
            raise CaptureError("截图为空或正在切换画面。请确认游戏画面稳定。")
        return image

    def _coords(self, x, y) -> tuple[int, int]:
        if not (0 <= x < WIDTH and 0 <= y < HEIGHT):
            raise CaptureError(f"触摸坐标 ({x}, {y}) 超出游戏画面。")
        width, height = self._android_size
        return min(round(x * width / WIDTH), width - 1), min(round(y * height / HEIGHT), height - 1)

    def _validate_input(self):
        with self._win.physical_pixels():
            graphics_available = self._graphics is not None and self._graphics.frame() is not None
            self._viewport(check_occlusion=not graphics_available)
        self._check_foreground()

    def touch_down(self, x, y):
        """按住主触点。会在释放失败或长时间无操作时尝试清理。"""
        if self._touch is None:
            raise CaptureError(f"按住操作需要快速触摸。{self.fast_touch_error}")
        position = self._coords(x, y)
        self._validate_input()
        self._touch.down(position, watchdog=True)

    def touch_move(self, x, y):
        if self._touch is None:
            raise CaptureError(f"移动已按下触点需要快速触摸。{self.fast_touch_error}")
        position = self._coords(x, y)
        self._validate_input()
        self._touch.move(position)

    def touch_up(self):
        # 即使游戏离开前台，仍应松开已经按下的触点。
        if self._touch:
            self._touch.up()

    def tap(self, x, y):
        position = self._coords(x, y)
        self._validate_input()
        if self._touch is None:
            self._android("input", "tap", *map(str, position), timeout=3.0)
            return

        # 点按走副触点，主触点可以同时保持收线。
        self._touch.down(position, pointer=1)
        try:
            time.sleep(0.024)
        finally:
            self._touch.up(pointer=1)

    def native_swipe(self, x, y, ex, ey, ms):
        """供快速触摸未触发爆发时，用 Android 默认滑动事件补试。"""
        start, end = self._coords(x, y), self._coords(ex, ey)
        if not 1 <= ms <= 5000:
            raise CaptureError("滑动时间需为 1–5000 毫秒。")
        self._validate_input()
        self._android("input", "swipe", *map(str, (*start, *end, round(ms))), timeout=3.0 + ms / 1000)

    def swipe(self, x, y, ex, ey, ms):
        start, end = self._coords(x, y), self._coords(ex, ey)
        if not 1 <= ms <= 5000:
            raise CaptureError("滑动时间需为 1–5000 毫秒。")
        if self._touch is None:
            self.native_swipe(x, y, ex, ey, ms)
            return
        self._validate_input()

        duration = ms / 1000
        steps = max(1, round(duration * 60))
        start_time = time.monotonic()
        self._touch.down(start, pointer=1)
        try:
            for step in range(1, steps + 1):
                fraction = step / steps
                wait = start_time + duration * fraction - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                point = (
                    round(start[0] + (end[0] - start[0]) * fraction),
                    round(start[1] + (end[1] - start[1]) * fraction),
                )
                self._touch.move(point, pointer=1)
        finally:
            self._touch.up(pointer=1)

    def close(self):
        self._closed = True
        self._focus_stop.set()
        try:
            if self._touch:
                self._touch.close()
        finally:
            self._close_capture()

    def _close_capture(self):
        with self._frame_lock:
            try:
                if self._graphics:
                    self._graphics.close()
            finally:
                self._graphics = None
                self._surface.close()
