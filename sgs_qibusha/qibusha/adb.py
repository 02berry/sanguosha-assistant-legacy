"""通过雷电 ADB 读取游戏画面并发送普通触屏输入。"""

from __future__ import annotations

import ctypes
import msvcrt
import re
import shlex
import shutil
import struct
import subprocess
import time
from contextlib import contextmanager
from ctypes import wintypes
from pathlib import Path
from weakref import finalize

from PIL import Image

from .adb_stream import RawScreenStream, RawScreenStreamError
from .vision import Frame


class DeviceError(RuntimeError):
    """设备、前台或截图校验失败。"""


class DeviceTransportError(DeviceError):
    """ADB 传输中断，提交中的触屏动作可能已经生效。"""


class HostMemoryPressure(DeviceError):
    """系统提交内存不足，暂停向模拟器发送命令。"""

    def __init__(self, commit_available, *, threshold=None):
        self.commit_available = commit_available
        self.threshold = MIN_COMMIT_HEADROOM if threshold is None else threshold
        super().__init__(
            f"Windows 系统提交内存仅剩 {commit_available / GIB:.2f} GiB，"
            f"低于 {self.threshold / GIB:g} GiB，已暂停七步杀操作。"
        )


DEFAULT_PACKAGE = "com.bf.sgs.hdexp"
JIUYOU_PACKAGE = "com.bf.sgs.hdexp.uc"
OPPO_PACKAGE = "com.sgshd.nearme.gamecenter"
GIB = 1024**3
MIN_COMMIT_HEADROOM = 2 * GIB
PRE_BATTLE_COMMIT_HEADROOM = 3 * GIB
TRANSIENT_ERRORS = (
    "connection reset", "protocol fault", "device offline", "error: closed",
    "cannot connect to daemon", "daemon still not running", "no devices/emulators found", "device boot id changed",
)


def _adb_path(adb=None):
    path = adb or shutil.which("adb") or r"D:\leidian\LDPlayer9\adb.exe"
    if not Path(path).is_file():
        raise DeviceError("找不到 ADB，可通过 --adb 指定雷电 adb.exe 的路径。")
    return path


def _run_adb(adb, args, timeout):
    try:
        result = subprocess.run(
            [str(adb), *args],
            capture_output=True,
            timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired as error:
        raise DeviceTransportError(f"ADB 命令超时（{args[0]}）") from error
    except OSError as error:
        raise DeviceError(f"ADB 命令执行失败（{args[0]}）") from error
    if result.returncode:
        detail = result.stderr.decode("utf-8", "replace").strip()
        normalized = detail.casefold()
        transport = any(message in normalized for message in TRANSIENT_ERRORS)
        transport = transport or bool(re.search(r"\bdevice '[^']+' not found\b|\bno device with transport id\b", normalized))
        error_type = DeviceTransportError if transport else DeviceError
        raise error_type(f"ADB 返回错误（{args[0]}）{detail}")
    return result.stdout


def _online_serials(output):
    serials = []
    for line in output.decode("utf-8", "replace").splitlines():
        columns = line.split()
        if len(columns) == 2 and columns[1] == "device":
            serials.append(columns[0])
    return tuple(serials)


def list_online_serials(adb=None):
    """从 ADB 服务列出在线设备，无需读取任何设备的画面。"""
    return _online_serials(_run_adb(_adb_path(adb), ("devices",), timeout=4))


LOCAL_LDPLAYER_SERIAL = "127.0.0.2:5555"


def connect_local_ldplayer(adb):
    """连接雷电 0 号实例的 NAT 端口，并验证连接实际由雷电进程接收。"""
    _run_adb(adb, ("connect", LOCAL_LDPLAYER_SERIAL), timeout=5)
    devices = _run_adb(adb, ("devices", "-l"), timeout=4).decode("utf-8", "replace")
    transport = re.search(rf"(?m)^{re.escape(LOCAL_LDPLAYER_SERIAL)}\s+device\s+[^\r\n]*\btransport_id:(\d+)", devices)
    if not transport:
        raise DeviceTransportError("本机雷电专用 ADB 连接尚未上线")
    inspect = (
        "$owners = Get-NetTCPConnection -State Established -LocalAddress 127.0.0.2 "
        "-LocalPort 5555 -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique\n"
        "foreach ($ownerId in $owners) { (Get-Process -Id $ownerId -ErrorAction SilentlyContinue).Path }"
    )
    try:
        owners = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", inspect],
            capture_output=True, timeout=8, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise DeviceError("无法核对本机雷电 ADB 的端口归属") from error
    owner_paths = {line.strip().lower() for line in owners.stdout.decode("utf-8", "replace").splitlines() if line.strip()}
    if owners.returncode or len(owner_paths) != 1 or not next(iter(owner_paths)).endswith(r"\ldplayer9box\vboxnetnat.exe"):
        raise DeviceError("本机雷电专用 ADB 连接的端口归属无法确认")
    return transport[1]


class _PerformanceInformation(ctypes.Structure):
    _fields_ = [
        ("size", wintypes.DWORD),
        ("commit_total", ctypes.c_size_t),
        ("commit_limit", ctypes.c_size_t),
        ("commit_peak", ctypes.c_size_t),
        ("physical_total", ctypes.c_size_t),
        ("physical_available", ctypes.c_size_t),
        ("system_cache", ctypes.c_size_t),
        ("kernel_total", ctypes.c_size_t),
        ("kernel_paged", ctypes.c_size_t),
        ("kernel_nonpaged", ctypes.c_size_t),
        ("page_size", ctypes.c_size_t),
        ("handle_count", wintypes.DWORD),
        ("process_count", wintypes.DWORD),
        ("thread_count", wintypes.DWORD),
    ]


def available_commit_bytes() -> int | None:
    """从 Windows 读取系统提交上限与已提交页数，无须启动子进程。"""
    info = _PerformanceInformation()
    info.size = ctypes.sizeof(info)
    try:
        query = ctypes.windll.psapi.GetPerformanceInfo
        query.argtypes = [ctypes.POINTER(_PerformanceInformation), wintypes.DWORD]
        query.restype = wintypes.BOOL
        if not query(ctypes.byref(info), info.size) or not info.page_size:
            return None
    except (AttributeError, OSError):
        return None
    return max(0, info.commit_limit - info.commit_total) * info.page_size


@contextmanager
def exclusive_run(directory):
    """防止两个助手窗口同时控制运行中的模拟器。"""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".device.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise DeviceError("已有七步杀助手正在运行。") from error
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def _decode_raw_screen(data):
    if len(data) < 16:
        return None
    width, height, pixel_format = struct.unpack_from("<III", data)
    if pixel_format not in (1, 2) or not (0 < width <= 8192 and 0 < height <= 8192):
        return None
    offset = len(data) - width * height * 4
    if offset not in (12, 16):
        return None
    image = Image.frombytes("RGB", (width, height), memoryview(data)[offset:], "raw", "RGBX")
    return Frame(image)


class Device:
    def __init__(self, adb=None, serial=None, *, package=DEFAULT_PACKAGE, read_only=False, battle_memory_notify=None,
                 transport_id=None):
        self.adb = _adb_path(adb)
        self.package = package
        self.read_only = read_only
        self._size = None
        self._screen_stream = None
        self._stream_cleanup = None
        self._focus_dump_section = "windows"
        self._battle_memory_notify = battle_memory_notify
        self.pending_memory_pressure = None
        self.serial = serial if serial == LOCAL_LDPLAYER_SERIAL else self._select(serial)
        # 绑定传输编号，断线后的新连接不能接收旧会话的触屏输入。
        self._check_commit_headroom()
        self._transport_id = (connect_local_ldplayer(self.adb) if self.serial == LOCAL_LDPLAYER_SERIAL
                              else transport_id)
        self._boot_id = None
        if self._transport_id and not read_only:
            boot_id = self._read(*self._target_options(), "shell", "cat", "/proc/sys/kernel/random/boot_id").strip()
            if not re.fullmatch(rb"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", boot_id):
                raise DeviceError("无法核对雷电 Android 的启动标识")
            self._boot_id = boot_id.decode("ascii")
        if not read_only and self.serial == "emulator-5554" and Path(self.adb).with_name("ldconsole.exe").is_file():
            raise DeviceError(f"雷电的默认 ADB 别名可能被其他模拟器占用，请选择 {LOCAL_LDPLAYER_SERIAL}")
        self._raw_capture = not read_only and (self.serial.startswith("emulator-") or self.serial == LOCAL_LDPLAYER_SERIAL)
        self._stream_enabled = self._raw_capture
        self.check_foreground()

    @property
    def boot_id(self):
        return self._boot_id

    def _check_commit_headroom(self):
        if not self.read_only:
            available = available_commit_bytes()
            if available is not None and available < MIN_COMMIT_HEADROOM:
                if self._battle_memory_notify is not None:
                    if self.pending_memory_pressure is None:
                        self.pending_memory_pressure = HostMemoryPressure(available)
                        self._battle_memory_notify(
                            f"Windows 提交内存余量 {available / GIB:.2f} GiB，本局结算后执行低内存保护。"
                        )
                    return
                self.close()
                raise HostMemoryPressure(available)

    def watch_battle_memory(self, notify):
        """对局和结算期间记录低内存，交给调用者在结算边界处理。"""
        self._battle_memory_notify = notify

    def finish_battle_memory_watch(self):
        self._battle_memory_notify = None
        pressure, self.pending_memory_pressure = self.pending_memory_pressure, None
        return pressure

    def _command(self, *args, timeout=8):
        self._check_commit_headroom()
        return _run_adb(self.adb, args, timeout)

    def _read(self, *args):
        # 查询可重发，触屏输入交给流程读取新画面后再决定下一步。
        for delay in (0.25, 0.75):
            try:
                return self._command(*args)
            except DeviceTransportError:
                time.sleep(delay)
        return self._command(*args)

    def _select(self, requested):
        devices = _online_serials(self._read("devices"))
        if requested:
            if requested not in devices:
                raise DeviceError(f"指定设备未在线（{requested}）")
            return requested
        if len(devices) != 1:
            raise DeviceError("请连接唯一一台在线 ADB 设备，或指定目标设备。")
        return devices[0]

    def _device_command(self, *args):
        return self._command(*self._target_options(), *args)

    def _target_options(self):
        return ("-t", self._transport_id) if self._transport_id else ("-s", self.serial)

    def check_foreground(self):
        section = self._focus_dump_section
        packages = set()
        # 旧版在 windows 段报告焦点，新版雷电 Android 把焦点放在 displays 段。
        for source in (section, "displays" if section == "windows" else "windows"):
            output = self._read(*self._target_options(), "shell", "dumpsys", "window", source).decode("utf-8", "replace")
            packages = set(re.findall(r"(?m)^\s*mCurrentFocus=Window\{[^\n]*\bu\d+\s+([\w.]+)/", output))
            if packages:
                self._focus_dump_section = source
                break
        if packages != {self.package}:
            actual = "、".join(sorted(packages)) or "无法识别"
            raise DeviceError(f"前台为 {actual}（ADB 设备 {self.serial}），请在该安卓设备打开所选客户端。")

    def close(self):
        """释放常驻截图进程。普通截图和触屏仍由相同的 ADB 设备执行。"""
        if cleanup := self._stream_cleanup:
            self._stream_cleanup = None
            self._screen_stream = None
            cleanup()

    def _capture_from_stream(self):
        self._check_commit_headroom()
        try:
            if self._screen_stream is None:
                self._screen_stream = RawScreenStream(self.adb, self.serial, transport_id=self._transport_id)
                self._stream_cleanup = finalize(self, self._screen_stream.close)
            frame = _decode_raw_screen(self._screen_stream.capture())
            if frame is None:
                raise RawScreenStreamError("无法解码常驻 RAW 截图")
            return frame
        except RawScreenStreamError:
            # 流异常后丢弃未完成的帧。重新走已验证的独立 RAW/PNG 读取路径。
            self._stream_enabled = False
            self.close()
            return None

    def capture(self):
        command = (*self._target_options(), "exec-out", "screencap")
        frame = self._capture_from_stream() if self._stream_enabled else None
        if frame is None and self._raw_capture:
            frame = _decode_raw_screen(self._read(*command))
            if frame is None:
                self._raw_capture = False
        if frame is None:
            frame = Frame.from_png(self._read(*command, "-p"))
        width, height = frame.size
        if (width * 9 != height * 16) or width < 960:
            raise DeviceError(f"当前分辨率 {width}×{height}，请让雷电横屏使用 16:9，宽度至少 960。")
        if self._size and self._size != frame.size:
            raise DeviceError("运行中画面尺寸改变，请重新启动助手。")
        self._size = frame.size
        return frame

    def _input(self, *args):
        if self.read_only:
            raise DeviceError("只读会话禁止触屏操作。")
        self.check_foreground()
        if self._boot_id:
            command = shlex.join(["input", *map(str, args)])
            self._device_command("shell", f'if [ "$(cat /proc/sys/kernel/random/boot_id)" = {self._boot_id} ]; '
                                 f'then {command}; else echo "device boot id changed" >&2; exit 1; fi')
        else:
            self._device_command("shell", "input", *map(str, args))

    def tap(self, point):
        self._input("tap", *point)

    def type_stage_number(self, number):
        if type(number) is not int or not 1 <= number <= 9999:
            raise ValueError("关号须为 1 至 9999 的整数")
        self._input("text", str(number))

    def replace_numeric_input(self, number):
        if type(number) is not int or not 1 <= number <= 999999:
            raise ValueError("数量须为 1 至 999999 的整数")
        self._input("keyevent", "KEYCODE_MOVE_END", *(["KEYCODE_DEL"] * 10))
        self._input("text", str(number))

    def swipe(self, start, end, milliseconds=450):
        self._input("swipe", *start, *end, milliseconds)
