"""用固定版本 scrcpy 控制通道发送 Android 触点，不启动音视频或同步剪贴板。"""

from __future__ import annotations

import hashlib
import secrets
import socket
import struct
import subprocess
import time
from pathlib import Path
from threading import RLock, Timer, current_thread


_VERSION = "4.0"
_SERVER_SHA256 = "84924bd564a1eb6089c872c7521f968058977f91f5ff02514a8c74aff3210f3a"
# Genymobile/scrcpy v4.0，app/tests/test_control_msg_serialize.c
_PACKET = struct.Struct(">BBQiiHHHII")
_DOWN, _UP, _MOVE = 0, 1, 2
_IDLE_RELEASE_SECONDS = 5.0


class CaptureError(RuntimeError):
    """连接雷电、验证游戏画面或发送触摸时的错误。"""


class ScrcpyTouch:
    """按实例隔离的 ADB 回环连接和最多两个触点。"""

    def __init__(self, adb, serial: str, size: tuple[int, int], run):
        self._adb = adb
        self._serial = serial
        self._run = run
        self._size = size
        self._lock = RLock()
        self._active: dict[int, tuple[int, int]] = {}
        self._watchdogs: dict[int, Timer] = {}
        self._release_after: dict[int, float] = {}
        self._process = None
        self._socket = None
        self._port = None
        self._uploaded = False
        self._closed = False
        scid = f"{secrets.randbits(31):08x}"
        self._remote = f"/data/local/tmp/sgs-tuntian-{scid}.jar"
        try:
            self._open(scid)
        except Exception:
            self.close()
            raise

    def _command(self, *args: str, timeout: float = 4.0) -> str:
        return self._run(self._adb, "-s", self._serial, *args, timeout=timeout)

    def _open(self, scid: str):
        asset = Path(__file__).resolve().parent / "assets" / f"scrcpy-server-v{_VERSION}"
        try:
            fingerprint = hashlib.sha256(asset.read_bytes()).hexdigest()
        except OSError as error:
            raise CaptureError("缺少快速触摸组件。") from error
        if fingerprint != _SERVER_SHA256:
            raise CaptureError("快速触摸组件的校验值不匹配。")

        self._uploaded = True
        self._command("push", str(asset), self._remote)
        port = self._command("forward", "tcp:0", f"localabstract:scrcpy_{scid}").strip()
        if not port.isdecimal() or not 0 < int(port) <= 65535:
            raise CaptureError("ADB 没有返回有效的本地触摸端口。")
        self._port = port

        self._process = subprocess.Popen(
            [
                str(self._adb), "-s", self._serial, "shell",
                f"CLASSPATH={self._remote}", "app_process", "/",
                "com.genymobile.scrcpy.Server", _VERSION, f"scid={scid}",
                "tunnel_forward=true", "audio=false", "video=false", "control=true",
                "clipboard_autosync=false", "power_on=false", "cleanup=false",
                "send_device_meta=false", "send_dummy_byte=true", "log_level=error",
            ],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )

        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline and self._process.poll() is None:
            try:
                client = socket.create_connection(("127.0.0.1", int(port)), timeout=0.3)
                with client:
                    if client.recv(1) != b"\0":
                        time.sleep(0.05)
                        continue
                    self._socket = client.dup()
                    self._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    self._socket.settimeout(0.3)
                    return
            except OSError:
                time.sleep(0.05)
        raise CaptureError("雷电未响应快速触摸组件。")

    def _send(self, action: int, pointer: int, point: tuple[int, int]):
        if self._socket is None:
            raise CaptureError("快速触摸连接已关闭。")
        x, y = point
        pressure = 0 if action == _UP else 0xFFFF
        message = _PACKET.pack(2, action, pointer, x, y, *self._size, pressure, 0, 0)
        try:
            self._socket.sendall(message)
        except OSError as error:
            raise CaptureError("快速触摸连接中断。停止后重新连接雷电。") from error

    def down(self, point: tuple[int, int], pointer: int = 0, *, watchdog: bool = False):
        with self._lock:
            if self._closed:
                raise CaptureError("快速触摸连接已关闭。")
            if pointer in self._active:
                raise CaptureError("该触点已按下，请先松开。")
            self._send(_DOWN, pointer, point)
            self._active[pointer] = point
            if watchdog:
                self._release_after[pointer] = time.monotonic() + _IDLE_RELEASE_SECONDS
                self._watch(pointer, _IDLE_RELEASE_SECONDS)

    def move(self, point: tuple[int, int], pointer: int = 0):
        with self._lock:
            if pointer not in self._active:
                raise CaptureError("该触点尚未按下或已按超时释放。")
            self._send(_MOVE, pointer, point)
            self._active[pointer] = point
            if pointer in self._release_after:
                self._release_after[pointer] = time.monotonic() + _IDLE_RELEASE_SECONDS

    def up(self, pointer: int = 0):
        with self._lock:
            self._release_after.pop(pointer, None)
            timer = self._watchdogs.pop(pointer, None)
            if timer:
                timer.cancel()
            if pointer in self._active:
                self._send(_UP, pointer, self._active[pointer])
                self._active.pop(pointer)

    def _watch(self, pointer: int, delay: float):
        timer = Timer(delay, self._expire, args=(pointer,))
        timer.daemon = True
        self._watchdogs[pointer] = timer
        timer.start()

    def _expire(self, pointer: int):
        with self._lock:
            if self._watchdogs.get(pointer) is not current_thread():
                return
            remaining = self._release_after[pointer] - time.monotonic()
            if remaining > 0:
                # 连续扫田可长按。只有控制端不再发出移动时才自动抬手。
                self._watch(pointer, remaining)
                return
            try:
                self.up(pointer)
            except CaptureError:
                pass  # 连接断开时会在控制器退出后由 Android 清理。

    def release_all(self):
        with self._lock:
            for pointer in tuple(self._active):
                try:
                    self.up(pointer)
                except CaptureError:
                    pass

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self.release_all()
            self._active.clear()
            if self._socket:
                self._socket.close()
                self._socket = None

        if self._process:
            try:
                self._process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                self._process.kill()
                try:
                    self._process.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
        if self._port:
            try:
                self._command("forward", "--remove", f"tcp:{self._port}", timeout=1.5)
            except RuntimeError:
                pass
        if self._uploaded:
            try:
                self._command("shell", "rm", "-f", self._remote, timeout=1.5)
            except RuntimeError:
                pass
