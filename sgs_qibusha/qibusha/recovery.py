"""Windows 提交内存不足或连接失效时重启明确绑定的本机雷电。"""

from __future__ import annotations

import ctypes
import os
import re
import subprocess
import time
from contextlib import contextmanager
from ctypes import wintypes
from datetime import datetime
from pathlib import Path

from .adb import (DEFAULT_PACKAGE, JIUYOU_PACKAGE, OPPO_PACKAGE, GIB, LOCAL_LDPLAYER_SERIAL, DeviceError, DeviceTransportError,
                  HostMemoryPressure, _run_adb, available_commit_bytes, connect_local_ldplayer)
from .game import GAME_ENTRY_ANCHORS
from .replay import BattleDefeat, ReplayError, Stopped
from .session import JiuyouSession


LOCAL_LDPLAYER_ADB = Path(r"D:\leidian\LDPlayer9\adb.exe")
LOCAL_LDPLAYER_INDEX = 0
RESTART_COMMIT_HEADROOM = 4 * GIB
MAX_RESTARTS = 2
CONSOLE_LAUNCH_GRACE_SECONDS = 8


class _InstanceListingUnavailable(DeviceError):
    """雷电启动过渡期间暂时无法读取完整实例列表。"""


@contextmanager
def watch_process_exit(pids):
    """持有旧进程句柄，避免轮询时把复用该 PID 的进程误认成旧实例。"""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    open_process = kernel.OpenProcess
    open_process.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    open_process.restype = wintypes.HANDLE
    wait = kernel.WaitForSingleObject
    wait.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    wait.restype = wintypes.DWORD
    close = kernel.CloseHandle
    close.argtypes = (wintypes.HANDLE,)
    close.restype = wintypes.BOOL
    handles = []
    try:
        for pid in pids:
            handle = open_process(0x00100000, False, pid)
            if handle:
                handles.append(handle)
            elif ctypes.get_last_error() != 87:
                raise DeviceError(f"无法确认雷电进程 {pid} 的退出状态")
        yield lambda: all(wait(handle, 0) == 0 for handle in handles)
    finally:
        for handle in handles:
            close(handle)


class LocalLDPlayer:
    def __init__(self, stopped, *, adb=None, serial=None, index=0, package=DEFAULT_PACKAGE, reconnect=True):
        self.stopped = stopped
        self.adb = Path(adb or LOCAL_LDPLAYER_ADB).resolve()
        self.console = self.adb.with_name("ldconsole.exe")
        if (
            index != LOCAL_LDPLAYER_INDEX
            or serial not in (None, LOCAL_LDPLAYER_SERIAL, "emulator-5554")
            or package not in (DEFAULT_PACKAGE, JIUYOU_PACKAGE, OPPO_PACKAGE)
            or self.adb.name.lower() != "adb.exe"
            or not self.adb.is_file()
            or not self.console.is_file()
        ):
            raise DeviceError("自动恢复需要绑定本机雷电 0 号实例及选定的三国杀客户端")
        if any(os.environ.get(name) for name in (
            "ADB_SERVER_SOCKET", "ADB_SERVER_PORT", "ANDROID_ADB_SERVER_ADDRESS", "ANDROID_ADB_SERVER_PORT",
        )):
            raise DeviceError("检测到自定义 ADB 服务，无法确认本机雷电实例绑定")
        self.serial = LOCAL_LDPLAYER_SERIAL
        self.package = package
        self.reconnect = reconnect

    def _check_stop(self):
        if self.stopped.is_set():
            raise Stopped("已停止")

    def _command(self, *args):
        self._check_stop()
        try:
            completed = subprocess.run(
                [str(self.console), *args], capture_output=True, timeout=12,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise DeviceError(f"雷电控制台执行失败（{args[0]}）") from error
        if completed.returncode:
            raise DeviceError(f"雷电控制台返回错误（{args[0]}，退出码 {completed.returncode}）")
        return completed.stdout.decode("utf-8-sig", errors="replace").strip()

    def _bound_instance(self):
        instances = {}
        for line in self._command("list2").splitlines():
            fields = line.split(",")
            try:
                if len(fields) not in (7, 10):
                    raise ValueError()
                index, state, frontend, backend = (int(fields[i]) for i in (0, 4, 5, 6))
                if index in instances or state not in (0, 1):
                    raise ValueError()
            except ValueError as error:
                raise _InstanceListingUnavailable("雷电 list2 返回的实例信息无法辨认") from error
            instances[index] = state, {pid for pid in (frontend, backend) if pid > 0}
        instance = instances.get(LOCAL_LDPLAYER_INDEX)
        if any(state or pids for index, (state, pids) in instances.items() if index != LOCAL_LDPLAYER_INDEX):
            raise DeviceError("无法确认唯一运行的本机雷电 0 号实例")
        if instance is None:
            raise _InstanceListingUnavailable("雷电 list2 暂未列出 0 号实例")
        return instance

    def _android_booted(self):
        try:
            transport_id = connect_local_ldplayer(self.adb)
            boot = _run_adb(self.adb, ("-t", transport_id, "shell", "getprop", "sys.boot_completed"), timeout=5)
        except DeviceTransportError:
            return False
        return boot.strip() == b"1"

    def _launch_game(self):
        transport_id = connect_local_ldplayer(self.adb)
        adb_shell = ("-t", transport_id, "shell")
        # 雷电的 Android 能解析包级启动意图，但实际启动需要显式组件。
        resolved = _run_adb(self.adb, (*adb_shell, "cmd", "package", "resolve-activity", "--brief",
                                       "-a", "android.intent.action.MAIN", "-c", "android.intent.category.LAUNCHER",
                                       "-p", self.package), timeout=12).decode("ascii", errors="replace")
        components = [line.strip() for line in resolved.splitlines()
                      if re.fullmatch(rf"{re.escape(self.package)}/[\w.$]+", line.strip(), re.ASCII)]
        if len(components) != 1:
            raise DeviceError("无法核对所选客户端的 Android 启动组件")
        output = _run_adb(self.adb, (*adb_shell, "am", "start", "-W", "-n", components[0]), timeout=20)
        if b"Status: ok" not in output or b"Error:" in output:
            raise DeviceError("无法在已核对的雷电实例启动所选客户端")

    def _launch_frontend(self):
        executable = self.console.with_name("dnplayer.exe")
        if not executable.is_file():
            raise DeviceError("雷电控制台未启动实例，未找到同目录的雷电前端")
        try:
            subprocess.Popen([str(executable), "index=0"], cwd=executable.parent,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as error:
            raise DeviceError("雷电前端未启动0号实例") from error

    def _wait(self, read, timeout, description):
        deadline = time.monotonic() + timeout
        while True:
            self._check_stop()
            if result := read():
                return result
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise DeviceError(f"自动恢复等待超时（{description}）")
            if self.stopped.wait(min(1, remaining)):
                self._check_stop()

    @staticmethod
    def _wait_game_entry(game, interrupted_stage, *, preserve_battle=False, settled_stage=None, allow_relogin=True):
        handled = set()

        def entry(screen):
            if game.hit(screen, "official_login_fields") and game.hit(screen, "official_login_submit"):
                raise ReplayError("官服已进入账号登录窗口，请在雷电登录原测试账号后继续")
            if game.hit(screen, "official_relogin_prompt"):
                if not allow_relogin:
                    raise Stopped("游戏断线或登录失效，助手已停止")
                point = game.hit(screen, "official_relogin_button")
                if point and "official_relogin_button" not in handled:
                    return screen, "official_relogin_button", point
                return None
            for anchor in ("official_announcement", "official_start_game", "battle_plus", "result_back"):
                if point := game.hit(screen, anchor):
                    if anchor in handled:
                        return None
                    # 启动按钮有时先于已保存账号出现。等到两者在同一帧都有效再点击。
                    if anchor == "official_start_game" and not game.hit(screen, "official_saved_account"):
                        return None
                    return screen, anchor, point
            if any(game.hit(screen, name) for name in GAME_ENTRY_ANCHORS):
                return screen, "ready", None
            if game.hit(screen, "start") and game.hit(screen, "detail_back"):
                return screen, "ready", None
            return None

        for _ in range(4):
            screen, state, point = game.replay.wait(
                entry, timeout=60, description="等待官方版大厅或恢复的七步杀画面，请检查登录状态",
            )
            if state == "ready":
                return
            if state == "result_back":
                if settled_stage is not None:
                    if (game._intro_stage(screen, mvp=True) != settled_stage
                            or not (game.hit(screen, "victory") or game.hit(screen, "defeat"))):
                        raise ReplayError("重启后无法核对本局结算关号")
                    if not preserve_battle:
                        game.return_to_list()
                    return
                if preserve_battle:
                    if interrupted_stage is None or game._intro_stage(screen) != interrupted_stage:
                        raise ReplayError("恢复后结算关号与中断记录不符")
                    return
                if not game.hit(screen, "victory"):
                    raise ReplayError("恢复后显示未核实的对局结算")
                game.return_to_list()
                return
            if state == "battle_plus":
                if settled_stage is not None:
                    game.await_battle(settled_stage)
                    try:
                        game._finish_battle()
                    except BattleDefeat:
                        pass
                    if not preserve_battle:
                        game.return_to_list()
                    return
                if interrupted_stage is None:
                    raise ReplayError("恢复后仍在对局，但本次运行没有可核对的中断关号")
                game.await_battle(interrupted_stage)
                if not preserve_battle:
                    game.recover()
                return
            handled.add(state)
            if state == "official_announcement":
                point = game.point(screen, 170, 500)
            game.replay.tap(point)
            game.replay.delay(2)
        raise ReplayError("官方版启动后未进入可识别页面")

    def restart(self, reason, report, make_game, notify, *, preserve_battle=False):
        memory_pressure = isinstance(reason, HostMemoryPressure)
        events = report.info.setdefault("memory_restarts" if memory_pressure else "transport_restarts", [])
        attempts = report.info.get("stage_attempts", 0)
        # 长批次可多次恢复。只有重启后一直无法处理任何关卡时才限制连续重启。
        if sum(event.get("attempts_before_recovery", 0) == attempts for event in events) >= MAX_RESTARTS:
            raise DeviceError(f"连续 {MAX_RESTARTS} 次自动重启后仍未完成任何关卡尝试，已达重启上限") from reason
        event = {
            "attempt": len(events) + 1,
            "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "attempts_before_recovery": attempts,
            "index": LOCAL_LDPLAYER_INDEX,
            "serial": self.serial,
            "package": self.package,
            "interrupted_stage": getattr(reason, "interrupted_stage", None),
            "status": "running",
        }
        settled_stage = getattr(reason, "settled_stage", None)
        if settled_stage is not None:
            event["settled_stage"] = settled_stage
        if memory_pressure:
            event.update(commit_available_bytes=reason.commit_available, commit_threshold_bytes=reason.threshold)
        else:
            event["transport_error"] = str(reason)
        events.append(event)
        report.info["phase"] = "recovering"
        report.save()
        started = time.monotonic()
        index = ("--index", str(LOCAL_LDPLAYER_INDEX))
        try:
            if settled_stage is not None:
                notify(f"第{settled_stage}关已保存结算，正在为低内存保护恢复本机雷电 0 号实例。")
            else:
                notify(f"{reason} 正在恢复本机雷电 0 号实例。")
            event["step"] = "identify_instance"
            _, old_pids = self._bound_instance()
            if len(old_pids) != 2:
                raise DeviceError("雷电 0 号实例缺少明确的前端和虚拟机进程")
            event["old_pids"] = sorted(old_pids)
            with watch_process_exit(old_pids) as exited:
                event["step"] = "wait_exit"
                self._command("quit", *index)
                self._wait(exited, 45, "旧雷电进程退出")

            event["step"] = "wait_commit"

            def recovered_commit():
                remaining = available_commit_bytes()
                return remaining if remaining is not None and remaining >= RESTART_COMMIT_HEADROOM else None

            event["recovered_commit_available_bytes"] = self._wait(
                recovered_commit, 45, "Windows 系统提交余量恢复至 4 GiB",
            )

            def android_ready():
                try:
                    state, pids = self._bound_instance()
                except _InstanceListingUnavailable:
                    return None
                if (not state and not pids and event["launch_method"] == "console"
                        and time.monotonic() >= launch_deadline):
                    self._launch_frontend()
                    event["launch_method"] = "frontend_retry"
                    report.save()
                    return None
                if state != 1 or len(pids) != 2 or old_pids.intersection(pids):
                    return None
                return pids if self._android_booted() else None

            event["step"] = "launch_android"
            event["launch_method"] = "console"
            self._command("launch", *index)
            launch_deadline = time.monotonic() + CONSOLE_LAUNCH_GRACE_SECONDS
            event["new_pids"] = sorted(self._wait(android_ready, 120, "雷电 Android 启动完成"))
            event["step"] = "launch_game"
            self._launch_game()

            def connect_game():
                try:
                    game = make_game()
                except HostMemoryPressure:
                    raise
                except DeviceError:
                    return None
                try:
                    login_policy = {} if self.reconnect else {"allow_relogin": False}
                    if self.package == JIUYOU_PACKAGE and self.reconnect:
                        if settled_stage is None:
                            JiuyouSession().enter(game, event["interrupted_stage"])
                        else:
                            JiuyouSession().enter(game, settled_stage=settled_stage)
                    elif settled_stage is not None:
                        self._wait_game_entry(game, None, preserve_battle=preserve_battle,
                                              settled_stage=settled_stage, **login_policy)
                    else:
                        self._wait_game_entry(game, event["interrupted_stage"], preserve_battle=preserve_battle,
                                              **login_policy)
                except DeviceTransportError:
                    game.replay.device.close()
                    return None
                except Exception:
                    game.replay.device.close()
                    raise
                return game

            event["step"] = "wait_game_entry"
            game = self._wait(connect_game, 60, "选定的三国杀客户端进入前台")
            event["status"] = "resumed"
            report.info["phase"] = "running"
            notify("雷电和选定的三国杀客户端已恢复，继续处理未通关关卡。")
            return game
        except (Stopped, KeyboardInterrupt):
            event["status"] = "stopped"
            raise
        except Exception as error:
            event.update(status="failed", error=str(error))
            raise
        finally:
            event["seconds"] = round(time.monotonic() - started, 3)
            report.save()
