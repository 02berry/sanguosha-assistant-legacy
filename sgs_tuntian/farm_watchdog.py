"""区分正常等候和雷电卡死，自动恢复指定实例、游戏与屯田入口。"""
from __future__ import annotations

from dataclasses import dataclass
from time import monotonic

from capture import (ANDROID_LAUNCHERS, CaptureError, OPPO_PACKAGE, TargetMismatch, _DISPLAY_PATTERN, _GAME_PACKAGE,
                     _INSTANCE_LINE, _Win32, _executables, _run, foreground_package, verify_local_device_binding)


_DEFAULT_PACKAGE = OPPO_PACKAGE
_STALL_SECONDS = 32
_RESTART_BACKOFF = 180


class FrozenGame(CaptureError):
    """有用户输入且游戏画面长时间没有更新。"""


@dataclass(frozen=True)
class _BootTarget:
    index: int
    package: str

    @property
    def serial(self):
        return f"emulator-{5554 + 2 * self.index}"


class RecoveryWatchdog:
    def __init__(self, adb_path=None, *, background_run=False, binding=None):
        self.adb_path = adb_path
        self.binding = binding
        self.background_run = background_run or binding is not None
        self.console = self.adb = None
        self.target = None
        self.last_restart = -float("inf")
        self.last_launch = -float("inf")
        self.reset_progress()

    def reset_progress(self):
        self.frame_signature = None
        self.changed_at = monotonic()
        self.requested_at = None
        self.inputs = 0
        self.stalled = False

    def bind(self, emulator):
        if self.binding is not None:
            self.binding.bind(emulator._instance.index, emulator._package)
        self.console, self.adb = emulator._console, emulator._adb
        if _GAME_PACKAGE.fullmatch(emulator._package or ""):
            self.target = _BootTarget(emulator._instance.index, emulator._package)
        self.reset_progress()

    def note_input(self):
        if self.frame_signature is None:
            return
        self.inputs += 1
        if self.requested_at is None:
            self.requested_at = monotonic()

    def note_frame(self, frame):
        # 顶部跑马灯和进度等数值不会替真实地景提供响应证据。
        signature = frame[79:444:7, 21:939:7].tobytes()
        stamp = monotonic()
        if signature != self.frame_signature:
            self.stalled = False
            self.frame_signature = signature
            self.changed_at = stamp
            self.requested_at = None
            self.inputs = 0
        elif self.inputs >= 2 and self.requested_at is not None and stamp - max(
                self.changed_at, self.requested_at) >= _STALL_SECONDS:
            self.stalled = True
            raise FrozenGame("多次输入后屯田地景仍无变化，已判定游戏卡住。")

    def _rows(self):
        return {
            int(row[1]): (row[5] == "1", int(row[6]), int(row[7]))
            for line in _run(self.console, "list2", timeout=4).splitlines()
            if (row := _INSTANCE_LINE.fullmatch(line.strip())) is not None
        }

    def _find_target(self):
        if self.binding is not None and (not self.binding.bound or self.target is None):
            raise CaptureError("尚未核实指定实例和客户端，等待连接。")
        if self.console is None:
            self.console, self.adb = _executables(_Win32(), self.adb_path)
        rows = self._rows()
        active = [key for key, item in rows.items() if item[0] or item[1] > 0 or item[2] > 0]
        if self.target is None:
            options = active or list(rows)
            if len(options) != 1:
                raise CaptureError("可恢复的雷电实例不唯一。")
            self.target = _BootTarget(options[0], _DEFAULT_PACKAGE)
        if self.target.index not in rows or (self.binding is None and any(index != self.target.index for index in active)):
            raise CaptureError("雷电当前实例与助手记录不同，请确认要恢复的实例。")
        return rows[self.target.index]

    def _shell(self, *args, timeout=3):
        return _run(self.adb, "-s", self.target.serial, "shell", *args, timeout=timeout)

    def _healthy(self):
        try:
            return bool(_DISPLAY_PATTERN.search(self._shell("wm", "size", timeout=4)))
        except CaptureError:
            return False

    def _game_foreground(self):
        state = self._shell("dumpsys", "activity", "activities", timeout=4)
        if self.binding is not None:
            package = foreground_package(state)
            if package == self.target.package:
                return True
            if package not in ANDROID_LAUNCHERS:
                raise TargetMismatch(f"重连时无法核实屯田前台（{package or '未知'}），已停止。")
            return False
        return any(self.target.package + "/" in line for line in state.splitlines()
                   if "mResumedActivity" in line or "topResumedActivity" in line)

    def _relay_game(self, stop, log):
        if stop.is_set():
            return False
        if self.binding is not None:
            verify_local_device_binding(self.console, self.adb, self.target)
            if self._game_foreground():
                return False
        if self.background_run:
            self._shell("monkey", "-p", self.target.package, "-c", "android.intent.category.LAUNCHER", "1", timeout=10)
        else:
            _run(self.console, "runapp", "--index", str(self.target.index),
                 "--packagename", self.target.package, timeout=10)
        self.last_launch = monotonic()
        self.reset_progress()
        log("已启动三国杀，等待已登录账号进入大厅。")
        return not stop.wait(5)

    def _wait(self, stop, seconds, check):
        deadline = monotonic() + seconds
        while monotonic() < deadline and not stop.is_set():
            try:
                if check():
                    return True
            except CaptureError:
                pass
            if stop.wait(2):
                break
        return False

    def _boot(self, stop, log, *, restart):
        index = str(self.target.index)
        if restart:
            if stop.is_set():
                return False
            self.last_restart = monotonic()
            log(f"雷电实例{self.target.index + 1}未响应，正在关闭后重新启动。")
            _run(self.console, "quit", "--index", index, timeout=12)
            if not self._wait(stop, 30, lambda: self._rows().get(self.target.index, (False, -1, -1)) == (False, -1, -1)):
                if stop.is_set():
                    return False
                raise CaptureError("等待指定雷电实例退出超时。")
        if stop.is_set():
            return False
        _run(self.console, "launch", "--index", index, timeout=10)
        log(f"正在打开雷电实例{self.target.index + 1}。")
        if not self._wait(stop, 100, self._healthy):
            if stop.is_set():
                return False
            raise CaptureError("雷电已启动，但安卓连接仍未就绪。")
        return self._relay_game(stop, log)

    def recover(self, stop, log, error, attempts):
        """普通识别失败仍走原重连，只有失联或画面冻结才重启。"""
        if stop.is_set():
            return False
        frozen = self.stalled or isinstance(error, FrozenGame)
        if attempts < 2 and not frozen:
            return False
        active, pid, vm_pid = self._find_target()
        if not active:
            if self.background_run:
                return False
            if pid <= 0 and vm_pid <= 0:
                return self._boot(stop, log, restart=False)
            return False
        healthy = self._healthy()
        if (frozen or not healthy) and monotonic() - self.last_restart >= _RESTART_BACKOFF:
            # 雷电重新启动会创建新的桌面窗口，后台模式等待原实例恢复。
            if self.background_run:
                return False
            if not frozen and (stop.wait(1.5) or self._healthy()):
                return False
            return self._boot(stop, log, restart=True)
        if healthy and monotonic() - self.last_launch >= 25 and not self._game_foreground():
            return self._relay_game(stop, log)
        return False

