"""统一助手的钓鱼和屯田页签。"""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
from queue import Empty, Queue
import sys
from threading import Event, Lock, Thread
import tkinter as tk
from diagnostics import diagnose, format_diagnostic


class HostConnection:
    def __init__(self, root):
        self.root = root
        self.commands = Queue()
        self.responses = Queue()
        self.output_lock = Lock()
        self.disconnected = Event()
        Thread(target=self.listen, daemon=True).start()

    def send(self, kind, value=None):
        with self.output_lock:
            print(json.dumps([kind, value], ensure_ascii=True), flush=True)

    def listen(self):
        pending = b""
        try:
            while chunk := os.read(sys.stdin.fileno(), 4096):
                lines = (pending + chunk).split(b"\n")
                pending = lines.pop()
                for line in lines:
                    kind, value = json.loads(line)
                    (self.responses if kind == "bound" else self.commands).put((kind, value))
        except OSError:
            pass
        finally:
            self.disconnected.set()
            self.commands.put(("close", None))

    @contextmanager
    def bind(self, stop, *, observe, auto_entry=True):
        self.send("request", {"observe": observe, "auto_entry": auto_entry})
        abandoned = False
        try:
            while not self.disconnected.is_set():
                if stop.is_set() and not abandoned:
                    self.send("cancel")
                    abandoned = True
                try:
                    _, reply = self.responses.get(timeout=.1)
                except Empty:
                    continue
                if error := reply.get("error"):
                    if not stop.is_set():
                        raise RuntimeError(error)
                yield None if stop.is_set() else reply
                return
            yield None
        finally:
            if not self.disconnected.is_set():
                self.send("released")

    def update(self, app, mode):
        try:
            while True:
                kind, value = self.commands.get_nowait()
                if kind == "stop":
                    (app.stop if mode == "fishing" else app.stop_run)()
                elif kind == "close":
                    app.close()
                    return
                elif kind == "selection":
                    emulator, client = value
                    if mode == "fishing":
                        app.emulator_choice.set(emulator)
                    else:
                        app.target_label.set(f"共用目标　{emulator} / {client}")
                elif kind == "notice":
                    (app.append_log if mode == "fishing" else app.display)(value)
        except Empty:
            pass
        self.root.after(60, self.update, app, mode)


def fishing_app(root, link):
    from app import FishingApp
    from fishing import run

    def bound_run(stop, emit, **options):
        emulator = ""

        def event(kind, value):
            if kind == "error":
                item = diagnose(value, mode="钓鱼", emulator=emulator)
                link.send("incident", item)
                value = format_diagnostic(item)
            emit(kind, value)

        try:
            with link.bind(stop, observe=options["observe"]) as binding:
                if binding:
                    emulator = "MuMu" if binding["backend"] == "mumu" else "雷电"
                    options.update(backend=binding["backend"], adb_path=binding["adb_path"], binding=binding)
                    run(stop, event, **options)
        except Exception as error:
            if not getattr(stop, "abort_now", False):
                event("error", error)

    app = FishingApp(root, bound_run, desktop=False, embedded=True)
    root.bind("<F10>", lambda _event: app.start())
    root.bind("<F12>", lambda _event: app.stop())
    return app


def farm_app(root, link):
    from farm_app import FarmApp, configure_log, make_target, run_job

    def bound_run(stop, log, **options):
        emulator = ""
        try:
            with link.bind(stop, observe=options["observe_only"], auto_entry=options["auto_entry"]) as binding:
                if binding:
                    emulator = "MuMu" if binding["backend"] == "mumu" else "雷电"
                    target = make_target(binding["index"], binding["package"], binding["backend"])
                    target.verify_layout = False
                    options.update(adb_path=binding["adb_path"], target=target, background_run=True)
                    run_job(stop, log, **options)
        except Exception as error:
            if not stop.is_set():
                item = diagnose(error, mode="屯田", emulator=emulator)
                link.send("incident", item)
                raise RuntimeError(format_diagnostic(item)) from error

    app = FarmApp(root, configure_log(), None, auto_entry=True, embedded=True, job_runner=bound_run)
    app.toggle_controls(False)
    root.bind("<F8>", lambda _event: app.start_run())
    root.bind("<F9>", lambda _event: app.stop_run())
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fishing", "farm"))
    parser.add_argument("window")
    args = parser.parse_args()
    sys.path.insert(0, str(Path.cwd()))
    # 先加载视觉库再建立 Tk 窗口，避免原生 DLL 和窗口消息互等。
    if args.mode == "fishing":
        from catches import prepare_catch_recognition

        prepare_catch_recognition()
    else:
        import farm_app as _farm_app

    # 由 Tk 自己建立容器关系，避免重挂已映射的窗口破坏下拉框焦点。
    root = tk.Tk(use=args.window)
    link = HostConnection(root)
    app = fishing_app(root, link) if args.mode == "fishing" else farm_app(root, link)
    root.update_idletasks()
    minimum = (800, 540) if args.mode == "fishing" else (920, 704)
    link.send("ready", {"minimum": [max(minimum[0], root.winfo_reqwidth()), max(minimum[1], root.winfo_reqheight())],
                        "window": root.winfo_id()})
    root.after(60, link.update, app, args.mode)
    root.mainloop()


if __name__ == "__main__":
    main()
