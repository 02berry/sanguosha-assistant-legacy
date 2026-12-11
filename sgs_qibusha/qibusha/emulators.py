"""发现本机雷电和 MuMu，按已选实例和 Android 客户端绑定操作。"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

from .adb import (DEFAULT_PACKAGE, JIUYOU_PACKAGE, OPPO_PACKAGE, LOCAL_LDPLAYER_SERIAL,
                  DeviceError, DeviceTransportError, _run_adb, available_commit_bytes, connect_local_ldplayer)
from .recovery import LOCAL_LDPLAYER_ADB, RESTART_COMMIT_HEADROOM


CLIENTS = {"官方版": DEFAULT_PACKAGE, "九游": JIUYOU_PACKAGE, "OPPO": OPPO_PACKAGE}
AUTO = "自动识别"


def _manager(path, *args):
    try:
        result = subprocess.run(
            [str(path), *args], capture_output=True, timeout=12,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise DeviceError(f"{path.name} 执行 {args[0]} 失败") from error
    if result.returncode:
        raise DeviceError(f"{path.name} 执行 {args[0]} 返回 {result.returncode}")
    return result.stdout.decode("utf-8-sig", errors="replace")


@dataclass(frozen=True)
class Emulator:
    name: str
    manager: Path
    adb: Path
    index: int = 0

    def choose_mumu_instance(self):
        if self.name != "MuMu":
            return self
        try:
            rows = json.loads(_manager(self.manager, "info", "-v", "all"))
            indices = {int(key): info for key, info in rows.items()
                       if key.isdecimal() and isinstance(info, dict) and "is_process_started" in info}
        except (AttributeError, TypeError, ValueError, DeviceError):
            return self  # 某些旧版只支持按索引读取设备。
        active = [index for index, info in indices.items() if info["is_process_started"]]
        if len(active) > 1:
            raise DeviceError("运行中的 MuMu 实例有多个，请让 MuMu 仅保留本次要运行的设备")
        if active:
            return replace(self, index=active[0])
        if len(indices) == 1:
            return replace(self, index=next(iter(indices)))
        return self

    def ensure_fishing_keepalive_off(self):
        key = "app_keptlive"
        args = ("setting", "--vmindex", str(self.index), "--key", key)

        def enabled():
            value = json.loads(_manager(self.manager, *args)).get(key)
            if value in (False, "false"):
                return False
            if value in (True, "true"):
                return True
            raise ValueError("管理器未返回应用保活开关状态")

        if not enabled():
            return False
        _manager(self.manager, *args, "--value", "false")
        if enabled():
            raise DeviceError("MuMu 写入后回读仍显示应用保活已开启")
        return True

    def mumu_instance(self):
        try:
            index = str(self.index)
            rows = json.loads(_manager(self.manager, "info", "-v", index))
            instance = rows.get(index, rows)
            if not isinstance(instance, dict) or "is_process_started" not in instance:
                raise ValueError("缺少进程状态")
            return instance
        except (AttributeError, TypeError, ValueError) as error:
            raise DeviceError(f"无法读取 MuMu {self.index} 号实例状态") from error

    def running_serial(self):
        if self.name == "雷电":
            rows = [line.split(",") for line in _manager(self.manager, "list2").splitlines() if line]
            if any(row[0] != "0" and len(row) >= 7 and row[4] == "1" for row in rows):
                raise DeviceError("雷电只支持绑定 0 号实例，请核对当前运行的雷电实例")
            return LOCAL_LDPLAYER_SERIAL if any(len(row) >= 7 and row[0] == "0" and row[4] == "1"
                                                for row in rows) else None
        try:
            instance = self.mumu_instance()
            if not instance.get("is_android_started"):
                return None
            address = ipaddress.IPv4Address(instance.get("adb_host_ip") or "127.0.0.1")
            port = int(instance["adb_port"])
            if not 1 <= port <= 65535 or not (address.is_loopback or address.is_private):
                raise ValueError("ADB 地址不属于本机或局域网")
            return f"{address}:{port}"
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise DeviceError(f"无法核对 MuMu {self.index} 号实例的 ADB 地址") from error

    def launch(self):
        if self.name == "雷电":
            _manager(self.manager, "launch", "--index", "0")
        else:
            _manager(self.manager, "control", "-v", str(self.index), "launch")

    def connect(self, serial):
        if self.name == "雷电":
            return connect_local_ldplayer(self.adb)
        _run_adb(self.adb, ("connect", serial), timeout=5)
        listing = _run_adb(self.adb, ("devices", "-l"), timeout=4).decode("utf-8", "replace")
        match = re.search(rf"(?m)^{re.escape(serial)}\s+device\s+[^\r\n]*\btransport_id:(\d+)", listing)
        if not match:
            raise DeviceTransportError(f"MuMu {self.index} 号实例的 ADB 尚未上线")
        return match[1]


def installed_emulators():
    program_dirs = [Path(os.environ[key]) for key in ("ProgramFiles", "ProgramFiles(x86)") if os.environ.get(key)]
    ld_adbs = [LOCAL_LDPLAYER_ADB, *(folder / "LDPlayer" / "LDPlayer9" / "adb.exe" for folder in program_dirs)]
    roots = [Path(r"D:\mumu\MuMuPlayer"),
             *(folder / "Netease" / name for folder in program_dirs for name in ("MuMuPlayer", "MuMu"))]
    found = {}
    for adb in ld_adbs:
        manager = adb.with_name("ldconsole.exe")
        if adb.is_file() and manager.is_file():
            found["雷电"] = Emulator("雷电", manager, adb)
            break
    for root in roots:
        folder = root / "nx_main"
        manager = next((folder / name for name in ("MuMuManager.exe", "mumu-cli.exe")
                        if (folder / name).is_file()), None)
        adb = folder / "adb.exe"
        if manager and adb.is_file():
            found["MuMu"] = Emulator("MuMu", manager, found["雷电"].adb if "雷电" in found else adb)
            break
    return found


@dataclass(frozen=True)
class Connection:
    emulator: Emulator
    serial: str
    transport_id: str

    def shell(self, *args, timeout=8):
        return _run_adb(self.emulator.adb, ("-t", self.transport_id, "shell", *args), timeout)

    def foreground(self):
        for area in ("displays", "windows"):
            output = self.shell("dumpsys", "window", area).decode("utf-8", "replace")
            packages = set(re.findall(r"(?m)^\s*mCurrentFocus=Window\{[^\n]*\bu\d+\s+([\w.]+)/", output))
            if packages:
                return next(iter(packages)) if len(packages) == 1 else None
        return None

    def installed_clients(self):
        listing = self.shell("pm", "list", "packages").decode("ascii", "replace").splitlines()
        return [package for package in CLIENTS.values() if f"package:{package}" in listing]

    def launch_client(self, package):
        if self.foreground() == package:
            return
        resolved = self.shell("cmd", "package", "resolve-activity", "--brief", "-a", "android.intent.action.MAIN",
                              "-c", "android.intent.category.LAUNCHER", "-p", package, timeout=12)
        names = [line for line in resolved.decode("ascii", "replace").splitlines()
                 if re.fullmatch(rf"{re.escape(package)}/[\w.$]+", line.strip(), re.ASCII)]
        if len(names) != 1:
            raise DeviceError("所选三国杀客户端未安装，或没有可核对的启动入口")
        result = self.shell("am", "start", "-W", "-n", names[0].strip(), timeout=20)
        if b"Error:" in result or self.foreground() != package:
            raise DeviceError("所选三国杀客户端未进入前台")


def connect_running(emulator):
    if serial := emulator.running_serial():
        return Connection(emulator, serial, emulator.connect(serial))
    return None


def select_connection(emulators, emulator_name, client_name, wait, *, start_emulator=True, selected=None):
    package = CLIENTS.get(client_name)
    if emulator_name != AUTO:
        emulator = emulators.get(emulator_name)
        if emulator is None:
            raise DeviceError(f"未找到{emulator_name}安装目录")
        if emulator.name == "MuMu":
            emulator = emulator.choose_mumu_instance()
        if selected:
            selected(emulator)
        connection = connect_running(emulator)
        if connection is None:
            if not start_emulator:
                raise DeviceError(f"请先打开{emulator_name}和三国杀客户端")
            emulator.launch()

            def ready():
                try:
                    return connect_running(emulator)
                except DeviceTransportError:
                    return None

            connection = wait(ready, 100, f"{emulator_name}启动")
    else:
        discovered = []
        for emulator in emulators.values():
            try:
                if emulator.name == "MuMu":
                    emulator = emulator.choose_mumu_instance()
                if connected := connect_running(emulator):
                    discovered.append((connected, connected.foreground()))
            except DeviceError:
                continue
        matching = [item for item, foreground in discovered if
                    foreground == package] if package else [
                        item for item, foreground in discovered if foreground in CLIENTS.values()]
        if len(matching) == 1:
            connection = matching[0]
        elif package and not matching and len(discovered) == 1:
            connection = discovered[0][0]
        else:
            raise DeviceError("请指定模拟器，或让唯一一台模拟器打开要运行的三国杀客户端")
        if selected:
            selected(connection.emulator)
    if package is None:
        foreground = connection.foreground()
        if foreground in CLIENTS.values():
            package = foreground
        elif len(installed := connection.installed_clients()) == 1:
            package = installed[0]
        else:
            raise DeviceError("请在所选模拟器打开三国杀，或指定客户端版本")
    return connection, package


class MuMuRecovery:
    """结算边界只重启当前绑定的 MuMu 0 号实例。"""

    def __init__(self, emulator, package, wait, enter):
        self.emulator, self.package, self.wait, self.enter = emulator, package, wait, enter

    def restart(self, reason, report, make_game, notify):
        attempts = report.info.get("stage_attempts", 0)
        events = report.info.setdefault("memory_restarts", [])
        if sum(event["attempts_before_recovery"] == attempts for event in events) >= 2:
            raise DeviceError("MuMu 已连续恢复两次，仍未完成任何关卡") from reason
        event = {"attempt": len(events) + 1, "attempts_before_recovery": attempts,
                 "emulator": "MuMu", "index": self.emulator.index, "status": "running",
                 "settled_stage": getattr(reason, "settled_stage", None)}
        events.append(event)
        report.info["phase"] = "recovering"
        report.save()
        try:
            notify("已到结算边界，正在恢复 MuMu 0 号实例")
            _manager(self.emulator.manager, "control", "-v", str(self.emulator.index), "shutdown")
            self.wait(lambda: not self.emulator.mumu_instance()["is_process_started"], 45, "MuMu 实例退出")
            self.wait(lambda: (available_commit_bytes() or 0) >= RESTART_COMMIT_HEADROOM, 45, "提交内存恢复")
            self.emulator.launch()

            def ready():
                try:
                    return connect_running(self.emulator)
                except DeviceTransportError:
                    return None

            connection = self.wait(ready, 100, "MuMu Android 启动")
            connection.launch_client(self.package)
            game = make_game()
            try:
                self.enter(game, event["settled_stage"])
            except BaseException:
                game.replay.device.close()
                raise
            event["status"] = "resumed"
            report.info["phase"] = "running"
            return game
        except BaseException:
            event["status"] = "interrupted"
            raise
        finally:
            report.save()
