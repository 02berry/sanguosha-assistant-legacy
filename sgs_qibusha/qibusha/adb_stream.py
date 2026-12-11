"""用常驻 ADB shell 按请求读取单张 RAW 截图。"""

from concurrent.futures import Future, TimeoutError as FutureTimeout
from math import isfinite
from queue import Queue
import struct
import subprocess
from threading import Lock, Thread
from uuid import uuid4


_RAW_HEADER = struct.Struct("<III")
_MAX_PAYLOAD = 64 * 1024 * 1024
_CLOSE_TIMEOUT = 2.0
_REMOTE_SCRIPT = (
    """while IFS= read -r tag; do """
    """printf 'QB:%s:BEGIN\n' "$tag"; """
    """screencap || exit; """
    """printf 'QB:%s:END\n' "$tag"; """
    """done"""
)


class RawScreenStreamError(RuntimeError):
    """常驻截屏无法提供可验证的新帧，需要切回普通截图。"""


def _read_exact(stream, size):
    data = bytearray(size)
    view = memoryview(data)
    offset = 0
    while offset < size:
        received = stream.readinto(view[offset:])
        if not received:
            raise RawScreenStreamError("常驻 RAW 截图在帧结束前中断")
        offset += received
    return data


def _read_frame(stream, tag, expected_layout):
    begin = b"QB:" + tag + b":BEGIN\n"
    end = b"QB:" + tag + b":END\n"
    marker = _read_exact(stream, len(begin))
    if marker == begin[:-1] + b"\r" and _read_exact(stream, 1) == b"\n":
        end = end[:-1] + b"\r\n"
    elif marker != begin:
        raise RawScreenStreamError("常驻 RAW 截图的请求标记不匹配")

    header = _read_exact(stream, _RAW_HEADER.size)
    width, height, pixel_format = layout = _RAW_HEADER.unpack(header)
    payload_size = width * height * 4
    if not (960 <= width <= 8192 and 0 < height and width * 9 == height * 16
            and pixel_format in (1, 2) and payload_size <= _MAX_PAYLOAD):
        raise RawScreenStreamError(f"常驻 RAW 截图的尺寸或格式无效：{width}×{height}，格式 {pixel_format}")
    if expected_layout is not None and expected_layout != layout:
        raise RawScreenStreamError("常驻 RAW 截图的尺寸或格式在运行中变化")

    payload = _read_exact(stream, payload_size)
    tail = _read_exact(stream, len(end))
    if tail == end:
        return b"".join((header, payload)), layout
    # 16 字节头的附加字段已进入 payload，最后四个像素字节则进入 tail。
    if tail[4:] == end[:-4] and _read_exact(stream, 4) == end[-4:]:
        return b"".join((header, payload, tail[:4])), layout
    raise RawScreenStreamError("常驻 RAW 截图的帧长度或结束标记不匹配")


class RawScreenStream:
    """一次只允许一个截图请求。超时或损坏后关闭会话，不复用失步的流。"""

    def __init__(self, adb, serial, *, transport_id=None):
        self._requests = Queue(maxsize=2)  # 最多一个截图请求和一个关闭信号
        self._state = Lock()
        self._in_flight = Lock()
        self._closing = Lock()
        self._closed = False
        target = ("-t", transport_id) if transport_id else ("-s", serial)
        try:
            self._process = subprocess.Popen(
                [str(adb), *target, "shell", "-T", _REMOTE_SCRIPT],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                bufsize=0, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as error:
            raise RawScreenStreamError("无法启动常驻 ADB 截图会话") from error

        self._worker = Thread(target=self._serve, name="adb-raw-screen", daemon=True)
        try:
            self._worker.start()
        except RuntimeError as error:
            self.close()
            raise RawScreenStreamError("无法启动常驻 ADB 截图线程") from error

    def _serve(self):
        layout = None
        process = self._process
        while (request := self._requests.get()) is not None:
            try:
                tag = uuid4().hex.encode("ascii")
                line = tag + b"\n"
                if process.stdin.write(line) != len(line):
                    raise RawScreenStreamError("常驻 RAW 截图请求未完整写入")
                frame, layout = _read_frame(process.stdout, tag, layout)
            except (RawScreenStreamError, OSError, ValueError) as error:
                request.set_exception(error)
                return
            request.set_result(frame)
            del frame, request

    def capture(self, timeout=1.2) -> bytes:
        """请求一张新 RAW 帧，完整返回原始 12/16 字节头和像素。"""
        if not (isfinite(timeout) and timeout > 0):
            raise ValueError("常驻截屏超时须为正有限数")
        if not self._in_flight.acquire(blocking=False):
            raise RawScreenStreamError("已有常驻截图请求在处理")
        try:
            try:
                with self._state:
                    if self._closed or not self._worker.is_alive() or self._process.poll() is not None:
                        raise RawScreenStreamError("常驻 ADB 截图会话已关闭")
                    request = Future()
                    self._requests.put_nowait(request)
                return request.result(timeout=timeout)
            except FutureTimeout as error:
                self.close()
                raise RawScreenStreamError(f"常驻 ADB 截图等待超过 {timeout:g} 秒") from error
            except (RawScreenStreamError, OSError, ValueError) as error:
                self.close()
                if isinstance(error, RawScreenStreamError):
                    raise
                raise RawScreenStreamError("常驻 ADB 截图读写失败") from error
        finally:
            self._in_flight.release()

    def close(self):
        """终止自身的 ADB 子进程并等待读取线程退出，可重复调用。"""
        with self._closing:
            with self._state:
                if self._closed:
                    return
                self._closed = True
                self._requests.put_nowait(None)
            process = self._process
            try:
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=_CLOSE_TIMEOUT)
                if self._worker.ident is not None:
                    self._worker.join(timeout=_CLOSE_TIMEOUT)
                if self._worker.is_alive():
                    raise RawScreenStreamError("常驻 ADB 截图线程未退出")
            except (OSError, subprocess.TimeoutExpired) as error:
                raise RawScreenStreamError("无法关闭常驻 ADB 截图子进程") from error
            finally:
                process.stdin.close()
                process.stdout.close()
