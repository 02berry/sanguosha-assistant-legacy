"""定位雷电或 MuMu 游戏画面，通过定向 ADB 发送触摸操作。"""

from __future__ import annotations

import ctypes as ct
import csv
import locale
import os
import re
import shutil
import subprocess
import time
import uuid
from contextlib import contextmanager
from ctypes import wintypes as wt
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event, Lock, Thread

import cv2
import numpy as np

from touch import CaptureError, ScrcpyTouch


WIDTH, HEIGHT = 960, 540
_FOREGROUND_INTERVAL = 0.65
_FOREGROUND_MAX_AGE = 1.35
_GAME_PACKAGE = re.compile(r"(?:com\.sgshd(?:\.[\w.]+)?|com\.bf\.sgs\.hdexp)\Z")
OPPO_PACKAGE = "com.sgshd.nearme.gamecenter"
ANDROID_LAUNCHERS = frozenset(("com.android.launcher", "com.android.launcher3", "com.ldmnq.launcher3", "app.lawnchair"))
_INSTANCE_LINE = re.compile(
    r"^(\d+),(.*?),(-?\d+),(-?\d+),([01]),(-?\d+),(-?\d+)(?:,\d+,\d+,\d+)?$"
)
_ACTIVITY_PATTERN = re.compile(r"(?:mResumedActivity|topResumedActivity).*?\bu\d+\s+([\w.]+)/")
_DISPLAY_PATTERN = re.compile(r"(?:Physical|Override) size: (\d+)x(\d+)")


class _WindowChanged(CaptureError):
    """雷电报告的游戏窗口句柄已经变化。"""


class _InstanceUnavailable(CaptureError):
    """本次没有找到可用的目标实例。"""


class TargetMismatch(Exception):
    """终止当前工作，不进入普通场景识别和重连重试。"""


@dataclass
class FarmTarget:
    """同一次指定运行从第一次连接到重连，始终使用同一实例和游戏包。"""

    index: int | None = None
    package: str | None = None
    bound: bool = False
    backend: str = "ldplayer"
    verify_layout: bool = True
    profile: object = field(default=None, init=False, compare=False, repr=False)

    def __post_init__(self):
        if self.backend not in ("ldplayer", "mumu"):
            raise ValueError("请选择雷电或 MuMu 模拟器。")
        if self.index is not None and (type(self.index) is not int or self.index < 0):
            raise ValueError("模拟器索引须为大于等于零的整数。")
        if self.package is not None and not _GAME_PACKAGE.fullmatch(self.package):
            raise ValueError("请填写三国杀移动版的完整 Android 包名。")

    def bind(self, index, package):
        if self.index is not None and self.index != index:
            raise TargetMismatch(f"选定雷电索引为 {self.index}，实际为 {index}，已停止。")
        if self.package and self.package != package:
            raise TargetMismatch(f"选定客户端为 {self.package}，实际为 {package}，已停止。")
        self.index, self.package, self.bound = index, package, True


def foreground_package(state):
    packages = {match[1] for match in _ACTIVITY_PATTERN.finditer(state)}
    if len(packages) > 1:
        raise TargetMismatch("安卓报告了多个前台客户端，已停止。")
    return next(iter(packages), None)


def check_local_adb_service():
    if any(os.environ.get(name) for name in (
        "ADB_SERVER_SOCKET", "ADB_SERVER_PORT", "ANDROID_ADB_SERVER_ADDRESS", "ANDROID_ADB_SERVER_PORT",
    )):
        raise TargetMismatch("指定实例仅支持雷电本机 ADB 服务。")


def verify_local_device_binding(console, adb, instance):
    # 同一索引在另一个 ADB 服务也可能存在。用控制台定向读取的系统启动 ID 核对。
    check_local_adb_service()
    command = "cat /proc/sys/kernel/random/boot_id"
    def console_shell(cmd):
        return _run(console, "adb", "--index", str(instance.index), "--command", "shell " + cmd).strip()

    def serial_shell(cmd):
        return _run(adb, "-s", instance.serial, "shell", cmd).strip()

    try:
        via_console, via_serial = console_shell(command), serial_shell(command)
    except CaptureError:
        via_console = via_serial = ""
    id_pattern = r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"
    if re.fullmatch(id_pattern, via_console) and re.fullmatch(id_pattern, via_serial):
        if via_serial != via_console:
            raise TargetMismatch("雷电控制台与 ADB 设备的启动标识不同，已停止。")
        return
    # 部分安卓版本不让 shell 读取 boot_id。在指定实例的临时目录建立随机标记再交叉读取。
    marker = f"/data/local/tmp/tuntian-{uuid.uuid4().hex}"
    try:
        console_shell("touch " + marker)
        if serial_shell("ls " + marker) != marker:
            raise TargetMismatch("无法确认指定实例与 ADB 设备对应，已停止。")
    except CaptureError as error:
        raise TargetMismatch("无法确认指定实例与 ADB 设备对应，已停止。") from error
    finally:
        try:
            console_shell("rm -f " + marker)
        except CaptureError as error:
            raise TargetMismatch("指定实例的连接核对未完成，已停止。") from error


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
        raise CaptureError(f"{executable.stem} 响应超时。请检查雷电模拟器。") from error
    except OSError as error:
        raise CaptureError(f"无法运行 {executable.name}：{error}") from error

    encoding = locale.getencoding()
    if completed.returncode:
        detail = completed.stderr.decode(encoding, errors="replace").strip()
        detail = detail or f"退出码 {completed.returncode}"
        raise CaptureError(f"{executable.name} 执行失败：{detail}")
    return completed.stdout.decode(encoding, errors="replace")


@dataclass(frozen=True)
class _Instance:
    index: int
    root: int
    render: int
    pid: int
    vm_pid: int
    endpoint: str = ""

    @property
    def serial(self) -> str:
        return self.endpoint or f"emulator-{5554 + 2 * self.index}"


def _active_instance(console: Path, index=None) -> _Instance:
    active = []
    for line in _run(console, "list2").splitlines():
        match = _INSTANCE_LINE.fullmatch(line.strip())
        if match and match[5] == "1":
            active.append(
                _Instance(
                    int(match[1]),
                    int(match[3]) & 0xFFFFFFFF,
                    int(match[4]) & 0xFFFFFFFF,
                    int(match[6]),
                    int(match[7]),
                )
            )
    if index is not None:
        selected = [instance for instance in active if instance.index == index]
        if len(selected) != 1:
            raise _InstanceUnavailable(f"未找到正在运行的雷电索引 {index}。")
        return selected[0]
    if not active:
        raise _InstanceUnavailable("雷电模拟器尚未启动完成。打开三国杀后重试。")
    if len(active) > 1:
        raise _InstanceUnavailable("检测到多个正在运行的雷电实例。请在连接设置中指定屯田实例的索引。")
    return active[0]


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
        self.show_window_async = _signature(user, "ShowWindowAsync", wt.BOOL, wt.HWND, ct.c_int)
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


def _executables(win: _Win32, adb_path: str | os.PathLike | None) -> tuple[Path, Path]:
    selected_adb = Path(adb_path).expanduser().resolve() if adb_path else None
    if selected_adb and not selected_adb.is_file():
        raise CaptureError(f"找不到指定的 ADB：{selected_adb}")

    directories: list[Path] = []
    if selected_adb:
        directories.append(selected_adb.parent)
    # 从正在运行的雷电进程读取路径，兼容非默认盘符和目录。
    tasklist = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "tasklist.exe"
    try:
        rows = csv.reader(_run(tasklist, "/FI", "IMAGENAME eq dnplayer.exe", "/FO", "CSV", "/NH").splitlines())
        for row in rows:
            if len(row) > 1 and row[0].lower() == "dnplayer.exe" and row[1].isdigit():
                image = win.process_path(int(row[1]))
                if image:
                    directories.append(image.parent)
    except CaptureError:
        pass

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
            raise CaptureError("无法分配用于雷电截图的 Windows 位图。")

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
                raise CaptureError("Windows 截图失败。检查雷电窗口是否完整显示。")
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
    """后台接收雷电顶层窗口帧，只保留子视口内的游戏画面。"""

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
            self._last_frame = (time.monotonic(), (width, height), image)
            self._ready.set()

    def on_closed(self):
        self._closed = True
        self._ready.set()

    def frame(self, wait=0.0, *, size=None):
        if wait:
            self._ready.wait(wait)
        latest = self._last_frame
        if (not self._closed and latest and time.monotonic() - latest[0] < 0.8
                and (size is None or size == latest[1])):
            return latest[2]
        return None

    @property
    def closed(self):
        return self._closed

    def close(self):
        self.on_closed()
        if not self._control.is_finished():
            self._control.stop()


class Emulator:
    """单个模拟器实例的屏幕和触摸连接，坐标统一为 960×540。"""

    def __init__(self, adb_path=None, *, read_only=False, capture_android=False, background_run=False, target=None):
        if os.name != "nt":
            raise CaptureError("雷电捕获需要 Windows。")
        self._win = _Win32()
        self._target = target
        self._mumu = target is not None and target.backend == "mumu"
        self._simulator = "MuMu" if self._mumu else "雷电"
        if self._mumu:
            from farm_mumu import executables

            self._console, self._adb = executables(self._win, adb_path, _run, CaptureError)
        else:
            self._console, self._adb = _executables(self._win, adb_path)
        try:
            self._instance = self._current_instance()
        except _InstanceUnavailable as error:
            if target is not None and not target.bound:
                raise TargetMismatch(str(error)) from error
            raise
        self._closed = False
        self._read_only = read_only
        self._background_run = background_run or target is not None
        self._capture_android = capture_android or self._background_run
        self.watchdog = None
        self._focus_stop = Event()
        self._target_error = None
        self._package = None
        self._surface = _Surface(self._win)
        self._frame_lock = Lock()

        # 对照 Windows 进程和 Android 序列号，避免截图与触摸落到不同实例。
        expected_devs = self._instance.serial
        if target is not None:
            check_local_adb_service()
        devices = _run(self._adb, "devices").splitlines()
        if self._mumu and not any(line.split()[:2] == [expected_devs, "device"] for line in devices):
            _run(self._adb, "connect", expected_devs)
            devices = _run(self._adb, "devices").splitlines()
        if not any(line.split()[:2] == [expected_devs, "device"] for line in devices):
            raise CaptureError(f"ADB 未连接{self._simulator}实例 {expected_devs}。请开启本地 ADB 调试。")
        self._check_window_handles()
        if not self._background_run:
            self._restore_window()
            self._check_window()
        display = _DISPLAY_PATTERN.findall(self._android("wm", "size"))
        if not display:
            raise CaptureError("无法读取雷电的 Android 分辨率。")
        width, height = sorted(map(int, display[-1]), reverse=True)
        if height <= 0 or abs(width / height - WIDTH / HEIGHT) > 0.035:
            raise CaptureError(f"雷电分辨率 {width}×{height} 需调整为 16:9 横屏。")
        self._android_size = width, height
        self._focus_state = self._read_foreground(), ""
        if target is not None and not self._mumu:
            verify_local_device_binding(self._console, self._adb, self._instance)
        self._touch = None
        self.fast_touch_error = ""
        if not read_only:
            try:
                self._touch = ScrcpyTouch(self._adb, expected_devs, self._android_size, _run)
            except (CaptureError, OSError) as error:
                self.fast_touch_error = str(error)
        self.fast_touch = self._touch is not None
        self._graphics = None if self._capture_android else self._open_graphics()
        mode = "快速触摸" if self.fast_touch else "ADB 触摸（兼容模式）"
        if read_only:
            mode = "仅识别画面"
        if self._capture_android:
            capture_mode = "安卓直取截图（后台）" if self._background_run else "安卓直取截图"
        else:
            capture_mode = "窗口捕获" if self._graphics else "可见区域捕获"
        self.description = f"{self._simulator}索引 {self._instance.index} · {self._package} · {width}×{height} · {mode} / {capture_mode}"
        # 建立快速触摸和画面采集可能花数秒，首次输入前刷新验证时间。
        try:
            self._focus_state = self._read_foreground(), ""
        except (CaptureError, TargetMismatch):
            self.close()
            raise
        self._focus_thread = Thread(target=self._monitor_foreground, name="emulator-foreground", daemon=True)
        self._focus_thread.start()

    def _current_instance(self):
        index = self._target.index if self._target is not None else None
        if self._mumu:
            from farm_mumu import active_instance

            return active_instance(self._console, index, _run, _Instance, _InstanceUnavailable)
        return _active_instance(self._console, index)

    def _android(self, *args, timeout=4.0):
        return _run(self._adb, "-s", self._instance.serial, "shell", *args, timeout=timeout)

    def _read_foreground(self) -> float:
        activity = self._android(
            'dumpsys activity activities | grep -E "mResumedActivity|topResumedActivity"',
            timeout=1.2,
        )
        if self._target is None:
            match = _ACTIVITY_PATTERN.search(activity)
            package = match[1] if match else None
        else:
            package = foreground_package(activity)
            if not self._target.bound and (not package or not _GAME_PACKAGE.fullmatch(package)):
                raise TargetMismatch("首次连接请在指定模拟器打开要使用的三国杀客户端。")
        if self._target is not None and self._target.package and package and package != self._target.package:
            if not self._target.bound or package not in ANDROID_LAUNCHERS:
                raise TargetMismatch(f"模拟器索引 {self._instance.index} 的前台为 {package}，目标为 {self._target.package}，已停止。")
        if not package or not _GAME_PACKAGE.fullmatch(package):
            raise CaptureError("三国杀当前不在雷电前台。请打开游戏并回到屯田界面。")
        if self._target is not None:
            self._target.bind(self._instance.index, package)
        if self._package and package != self._package:
            raise CaptureError("雷电中的游戏进程发生变化。请停止并重新连接。")
        self._package = package
        return time.monotonic()

    def _monitor_foreground(self):
        # 单独检查前台，避免 adb 启动时间打断收线时的逐帧判断。
        while not self._focus_stop.wait(_FOREGROUND_INTERVAL):
            try:
                checked_at = self._read_foreground()
                self._focus_state = checked_at, ""
            except (CaptureError, TargetMismatch) as error:
                if isinstance(error, TargetMismatch):
                    self._target_error = error
                self._focus_state = time.monotonic(), str(error)
                if not self._focus_stop.is_set() and self._touch:
                    self._touch.release_all()
                if self._target_error:
                    return

    def _check_foreground(self):
        if self._target_error:
            raise self._target_error
        if self._closed:
            raise CaptureError("雷电连接已关闭。")
        checked_at, error = self._focus_state
        if error:
            raise CaptureError(error)
        if time.monotonic() - checked_at > _FOREGROUND_MAX_AGE:
            self._focus_state = self._read_foreground(), ""

    def _check_window_handles(self):
        if self._closed:
            raise CaptureError("雷电连接已关闭。")
        instance, win = self._instance, self._win
        image = win.process_path(instance.pid)
        root_pid = win.window_pid(instance.root)
        if instance.endpoint:
            if (not image or image.name.lower() not in ("mumunxdevice.exe", "mumuplayer.exe", "nemuplayer.exe")
                    or root_pid != instance.pid or not win.is_window(instance.root)):
                raise _WindowChanged("MuMu 设备窗口已关闭或重新创建。")
            return
        render_pid = win.window_pid(instance.render)
        root = win.get_ancestor(instance.render, 2)  # GA_ROOT
        if (
            not image or image.name.lower() != "dnplayer.exe"
            or root_pid != instance.pid or render_pid not in (instance.pid, instance.vm_pid)
            or root != instance.root
            or not win.is_window(instance.render)
        ):
            raise _WindowChanged("雷电游戏窗口已关闭或重新创建。")

    def _check_window(self):
        self._check_window_handles()
        instance, win = self._instance, self._win
        if win.is_minimized(instance.root) or not win.is_visible(instance.render):
            raise CaptureError("请还原雷电窗口，使游戏画面可见。")

    def _restore_window(self):
        root = self._instance.root
        if not self._win.is_minimized(root):
            return
        self._win.show_window_async(root, 9)  # SW_RESTORE
        for _ in range(12):
            if not self._win.is_minimized(root):
                return
            time.sleep(0.025)

    def _open_graphics(self):
        try:
            return _WindowGraphicsCapture(self._instance.root, self._game_crop)
        except Exception:
            # 即使 Windows Graphics Capture 无法创建，也保留可见窗口截图功能。
            return None

    def _prepare_window(self):
        """仅在取新画面时恢复窗口；触摸端仍要求原目标窗口可用。"""
        try:
            self._check_window_handles()
        except _WindowChanged:
            before = self._instance
            current = self._current_instance()
            if (current.index, current.pid, current.vm_pid, current.serial) != (
                    before.index, before.pid, before.vm_pid, before.serial):
                raise CaptureError("雷电实例或虚拟机进程已重启，请停止后重新连接。") from None
            if self._graphics:
                self._graphics.close()
                self._graphics = None
            self._instance = current
            self._check_window_handles()
            self._graphics = None if self._capture_android else self._open_graphics()
        if not self._background_run:
            self._restore_window()
        if self._graphics and self._graphics.closed:
            self._graphics.close()
            self._graphics = self._open_graphics()

    def _viewport(self, *, check_occlusion=True) -> tuple[int, int, int, int]:
        self._check_window()
        win, instance = self._win, self._instance
        rect, origin = wt.RECT(), wt.POINT()
        if not (
            win.client_rect(instance.render, ct.byref(rect))
            and win.client_to_screen(instance.render, ct.byref(origin))
        ):
            raise CaptureError("无法定位雷电游戏显示区。请重新连接。")
        width, height = rect.right - rect.left, rect.bottom - rect.top
        if width < 480 or height < 270 or abs(width / height - WIDTH / HEIGHT) > 0.05:
            raise CaptureError(f"雷电显示区为 {width}×{height}。请关闭键位编辑，并以 16:9 横屏显示。")

        if not check_occlusion:
            return origin.x, origin.y, width, height

        # 逐个采样显示区，避免把盖在游戏上的工具面板或其他窗口当成游戏画面。
        samples = (0.04, 0.25, 0.50, 0.75, 0.96)
        for fy in samples:
            for fx in samples:
                point = wt.POINT(origin.x + int(width * fx), origin.y + int(height * fy))
                hovered = win.window_from_point(point)
                if not hovered or win.get_ancestor(hovered, 2) != instance.root:
                    raise CaptureError("雷电游戏画面被遮挡或移出屏幕。请移开遮挡窗口后重新开始。")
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
        with self._frame_lock, self._win.physical_pixels():
            self._prepare_window()
            self._check_foreground()
            if self._capture_android:
                image = self._android_frame()
            else:
                if self._graphics:
                    viewport = self._viewport(check_occlusion=False)
                    image = self._graphics.frame(wait=0.25, size=viewport[2:])
                    if image is not None:
                        return self._checked_frame(image)
                image = self._surface.frame(*self._viewport())
        sample = image[::16, ::16]
        if np.ptp(sample, axis=(0, 1)).max() < 12:
            raise CaptureError("雷电截图为空或正在切换画面。请确认游戏画面稳定。")
        return self._checked_frame(image)

    def _android_frame(self):
        """从已核实的同一雷电实例取一张新画面，绕过桌面合成器。"""
        command = [str(self._adb), "-s", self._instance.serial, "exec-out", "screencap", "-p"]
        try:
            shot = subprocess.run(command, capture_output=True, stdin=subprocess.DEVNULL,
                                  timeout=3.0, check=True, creationflags=subprocess.CREATE_NO_WINDOW)
        except (OSError, subprocess.SubprocessError) as error:
            raise CaptureError("安卓直取截图失败，等待同一雷电实例恢复。") from error
        encoded = np.frombuffer(shot.stdout, dtype=np.uint8)
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None
        if frame is None or frame.shape[1::-1] != self._android_size:
            raise CaptureError("安卓直取截图分辨率不符，暂停使用该画面。")
        return cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)

    def _checked_frame(self, image):
        if self.watchdog is not None:
            self.watchdog.note_frame(image)
        return image

    def _note_input(self):
        if self.watchdog is not None:
            self.watchdog.note_input()

    def _coords(self, x, y) -> tuple[int, int]:
        if not (0 <= x < WIDTH and 0 <= y < HEIGHT):
            raise CaptureError(f"触摸坐标 ({x}, {y}) 超出游戏画面。")
        width, height = self._android_size
        return min(round(x * width / WIDTH), width - 1), min(round(y * height / HEIGHT), height - 1)

    def _validate_input(self, *, new_gesture=True):
        if self._read_only:
            raise CaptureError("当前连接仅允许识别画面。")
        if self._background_run:
            self._check_window_handles()
        else:
            with self._win.physical_pixels():
                viewport = self._viewport(check_occlusion=False)
                if not self._capture_android and (not self._graphics or self._graphics.frame(size=viewport[2:]) is None):
                    self._viewport()
        self._check_foreground()
        if self._target is not None and new_gesture:
            # 点击和起拖前现读前台。连续 move 使用监视线程，保留拖动轨迹的节奏。
            self._focus_state = self._read_foreground(), ""

    def touch_down(self, x, y):
        """按住主触点。会在释放失败或长时间无操作时尝试清理。"""
        if self._touch is None:
            raise CaptureError(f"按住操作需要快速触摸。{self.fast_touch_error}")
        position = self._coords(x, y)
        self._validate_input()
        self._touch.down(position, watchdog=True)
        self._note_input()

    def touch_move(self, x, y):
        if self._touch is None:
            raise CaptureError(f"移动已按下触点需要快速触摸。{self.fast_touch_error}")
        position = self._coords(x, y)
        self._validate_input(new_gesture=False)
        self._touch.move(position)

    def touch_up(self):
        # 即使游戏离开前台，仍应松开已经按下的触点。
        if self._touch:
            self._touch.up()

    def tap(self, x, y):
        position = self._coords(x, y)
        self._validate_input()
        self._note_input()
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
        self._note_input()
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
        self._note_input()
        try:
            for step in range(1, steps + 1):
                fraction = step / steps
                wait = start_time + duration * fraction - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                if self._target is not None:
                    self._check_foreground()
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
            with self._frame_lock:
                try:
                    if self._graphics:
                        self._graphics.close()
                finally:
                    self._surface.close()
