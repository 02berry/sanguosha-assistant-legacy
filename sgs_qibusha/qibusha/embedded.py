"""统一助手的钓鱼、屯田页签与设备控制。"""

import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread
import tkinter as tk
from tkinter import ttk

from .__main__ import ROOT
from .activities import prepare_activity
from .adb import exclusive_run
from .desktop import bind_client, device_wait
from .diagnostics import diagnose, format_diagnostic
from .emulators import CLIENTS


PROJECTS = {"fishing": "achao_fishing", "farm": "sgs_tuntian"}


def component_command(mode, *, ui=False):
    if getattr(sys, "frozen", False):
        directory = Path(sys.executable).resolve().parent / "components" / mode
        program = directory / "component.exe"
        if not program.is_file():
            raise RuntimeError(f"发布包缺少 {mode} 组件")
        return [str(program), "ui" if ui else "worker", mode], directory
    directory = ROOT.parent / PROJECTS[mode]
    python = directory / ".venv" / "Scripts" / "python.exe"
    if not python.is_file():
        raise RuntimeError(f"无法启动 {mode} 模块，本地运行环境缺失")
    script = Path(__file__).with_name("module_ui.py" if ui else "module_worker.py")
    return [str(python), "-X", "utf8", "-u", "-B", str(script), mode], directory


def target_options(connection, package):
    return {"serial": connection.serial, "package": package, "index": getattr(connection.emulator, "index", 0),
            "adb_path": str(connection.emulator.adb),
            "backend": "mumu" if connection.emulator.name == "MuMu" else "ldplayer"}


class EmbeddedPage:
    def __init__(self, host, parent, name, mode):
        self.host = host
        self.parent = parent
        self.name = name
        self.mode = mode
        self.child = None
        self.finished = None
        self.stopped = None
        self.minimum = None
        self.window_handle = None
        self.error = None
        self.info = ttk.Label(parent, text=f"{name}就绪", padding=10, wraplength=720, justify="left")
        self.info.pack(anchor="nw")
        self.retry_button = ttk.Button(parent, text="重新加载页签", command=self.retry)
        self.container = None

    def retry(self):
        if self.host.closing or self.child or self.finished:
            return
        self.error = None
        self.retry_button.pack_forget()
        self.open()

    def open(self):
        if self.child is not None or self.error:
            return
        self.info.configure(text=f"正在准备{self.name}…")
        self.container = tk.Frame(self.parent, container=True, highlightthickness=0, borderwidth=0)
        self.container.pack(fill="both", expand=True)
        handle = hex(self.container.winfo_id())
        try:
            command, directory = component_command(self.mode, ui=True)
            self.child = subprocess.Popen(
                [*command, handle], cwd=directory, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, RuntimeError) as error:
            self.container.destroy()
            self.container = None
            self.show_incident(error)
            return
        Thread(target=self.read, args=(self.child,), daemon=True).start()

    def emit(self, kind, value=None):
        self.host.events.put((self.name, kind, value))

    def read(self, child):
        with child.stdout:
            for line in child.stdout:
                try:
                    payload = json.loads(line)
                except ValueError:
                    payload = None
                if isinstance(payload, list) and len(payload) == 2:
                    self.emit(*payload)
                elif line.strip():
                    self.emit("diagnostic", line.strip())
        self.emit("exit", child.wait())

    def send(self, kind, value=None):
        if self.child is None:
            return False
        try:
            self.child.stdin.write(json.dumps([kind, value], ensure_ascii=True) + "\n")
            self.child.stdin.flush()
            return True
        except (OSError, ValueError):
            return False

    def selection(self):
        self.send("selection", [self.host.device_choice.get(), self.host.client.get()])

    def request(self, value):
        if not self.host.acquire(self.name, self.stop):
            item = diagnose("其他任务正在运行，请先停止该任务。", mode=self.name, code="SGS-106")
            self.send("bound", {"error": format_diagnostic(item)})
            return
        self.stopped, self.finished = Event(), Event()
        self.host.device_status.set("正在连接所选账号")
        Thread(target=self.bind, args=(value, self.host.device_choice.get(), self.host.client.get(),
                                       self.stopped, self.finished), daemon=True).start()

    def bind(self, options, emulator, client, stopped, finished):
        try:
            with exclusive_run(ROOT / "runs"):
                observe = options["observe"]
                # 关闭屯田的自动入口时，需要玩家自己把对应客户端留在安卓前台。
                bind_read_only = observe or not options["auto_entry"]
                def prepare_device(selected):
                    if self.mode != "fishing" or observe or stopped.is_set() or selected.name != "MuMu":
                        return
                    try:
                        changed = selected.ensure_fishing_keepalive_off()
                        message = "已关闭" if changed else "已核对关闭"
                        self.emit("notice", f"MuMu {selected.index} 号设备 · 应用保活{message}")
                    except (OSError, ValueError, RuntimeError, AttributeError) as error:
                        item = diagnose(error, mode=self.name, emulator="MuMu", code="SGS-201")
                        self.emit("incident", item)
                        self.emit("notice", format_diagnostic(item))

                connection, package = bind_client(emulator, client, device_wait(stopped), observe_only=bind_read_only,
                                                  selected=prepare_device)
                channel = next(name for name, value in CLIENTS.items() if value == package)
                self.emit("device", f"{connection.emulator.name} · {channel}")
                if not bind_read_only and not stopped.is_set():
                    prepare_activity(connection, package, stopped, lambda _line: None, fishing=self.mode == "fishing")
                response = {"error": "已停止"} if stopped.is_set() else target_options(connection, package)
                self.emit("bound", response)
                finished.wait()
        except Exception as error:
            message = "已停止" if stopped.is_set() else format_diagnostic(
                diagnose(error, mode=self.name, emulator=emulator))
            self.emit("bound", {"error": message})
            finished.wait()
        finally:
            self.emit("unlocked")

    def stop(self):
        if self.stopped:
            self.stopped.set()
        self.send("stop")

    def close(self):
        self.stop()
        self.send("close")

    def show_error(self, message):
        self.error = message
        self.info.configure(text=message)
        if not self.info.winfo_manager():
            self.info.pack(anchor="nw")
        self.retry_button.pack(anchor="nw", padx=10)

    def show_incident(self, error):
        item = diagnose(error, mode=self.name, code="SGS-401")
        self.host.note_incident(item)
        self.show_error(format_diagnostic(item))

    def handle(self, kind, value):
        if kind == "ready":
            self.info.pack_forget()
            self.retry_button.pack_forget()
            self.minimum = value["minimum"]
            self.window_handle = value["window"]
            self.selection()
            self.host.resize_for_tab()
        elif kind == "request":
            self.request(value)
        elif kind == "bound":
            if not self.send(kind, value) and self.finished:
                self.finished.set()
        elif kind == "device":
            self.host.device_status.set(value)
        elif kind == "notice":
            self.send(kind, value)
        elif kind == "incident":
            self.host.note_incident(value)
        elif kind == "cancel" and self.stopped:
            self.stopped.set()
        elif kind == "released" and self.finished:
            self.finished.set()
        elif kind == "unlocked":
            self.finished = self.stopped = None
            self.host.release(self.name)
        elif kind == "diagnostic" and self.minimum is None:
            self.error = value
        elif kind == "exit":
            if self.child:
                self.child.stdin.close()
                self.child = None
            if self.stopped:
                self.stopped.set()
            if self.finished:
                self.finished.set()
            self.minimum = self.window_handle = None
            if not self.host.closing:
                if self.container:
                    self.container.destroy()
                    self.container = None
                self.show_incident(f"{self.name}模块已退出（{value}）" + (f" · {self.error}" if self.error else ""))


def run_module(mode, options, stop, emit):
    command, project = component_command(mode)
    with subprocess.Popen(
        command, cwd=project,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    ) as child:
        child.stdin.write(json.dumps(options, ensure_ascii=False) + "\n")
        child.stdin.flush()

        complete = Event()
        ready = Event()

        def send_stop():
            while not complete.is_set():
                if not stop.wait(.1):
                    continue
                try:
                    child.stdin.write("stop\n")
                    child.stdin.flush()
                except (OSError, ValueError):
                    pass
                if not ready.wait(3) and not complete.is_set() and child.poll() is None:
                    child.terminate()
                return

        Thread(target=send_stop, daemon=True).start()
        reported_error = False
        try:
            for line in child.stdout:
                try:
                    message = json.loads(line)
                except ValueError:
                    message = None
                if isinstance(message, list) and len(message) == 2 and isinstance(message[0], str):
                    kind, value = message
                    if kind == "ready":
                        ready.set()
                    emit(kind, value)
                    reported_error |= kind == "error"
                elif line.strip():
                    emit("log", line.strip())
            if child.wait() and not reported_error and not stop.is_set():
                emit("error", f"执行器意外结束（退出码 {child.returncode}）")
        finally:
            # 释放等待停止指令的管道线程。
            complete.set()

