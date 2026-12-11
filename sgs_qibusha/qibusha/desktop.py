"""桌面助手共用的设备绑定和计时控件。"""

import time
import tkinter as tk
from tkinter import ttk

from .adb import DeviceError
from .emulators import installed_emulators, select_connection
from .replay import Stopped


def device_wait(stopped):
    def wait(probe, timeout, description):
        deadline = time.monotonic() + timeout
        while not stopped.is_set():
            if result := probe():
                return result
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise DeviceError(f"等待超时（{description}）")
            stopped.wait(min(.5, remaining))
        raise Stopped("已停止")

    return wait


def bind_client(emulator_name, client_name, wait, *, observe_only=False, selected=None):
    connection, package = select_connection(installed_emulators(), emulator_name, client_name, wait,
                                            start_emulator=not observe_only, selected=selected)
    if observe_only:
        if connection.foreground() != package:
            raise DeviceError("请先在所选模拟器打开目标客户端")
    else:
        wait(lambda: True, 0, "启动客户端")
        connection.launch_client(package)
    return connection, package


def duration_text(seconds):
    if seconds is None:
        return "—"
    hours, remainder = divmod(max(0, int(seconds)), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"


def elapsed_card(parent, items):
    style = ttk.Style(parent)
    style.configure("Clock.TFrame", background="#E7EAF5")
    style.configure("ClockValue.TLabel", background="#E7EAF5", foreground="#242D47",
                    font=("Consolas", 14, "bold"), anchor="center")
    style.configure("ClockLabel.TLabel", background="#E7EAF5", foreground="#4C5872", anchor="center")
    card = ttk.Frame(parent, padding=(5, 6), style="Clock.TFrame")
    card.pack(side="right", anchor="n", padx=(8, 0))
    for column, (label, value) in enumerate(items):
        card.columnconfigure(column, uniform="clock", minsize=76)
        ttk.Label(card, text=label, anchor="center", style="ClockLabel.TLabel").grid(row=0, column=column, sticky="ew")
        ttk.Label(card, textvariable=value, anchor="center", style="ClockValue.TLabel").grid(row=1, column=column, sticky="ew")
    return card


def describe(widget, text):
    """鼠标停留后显示说明，移开、点击或控件销毁时关闭。"""
    pending = None
    popup = None

    def hide(_event=None):
        nonlocal pending, popup
        if pending is not None:
            widget.after_cancel(pending)
            pending = None
        if popup is not None:
            popup.destroy()
            popup = None

    def show():
        nonlocal pending, popup
        pending = None
        if popup is not None:
            return
        popup = tk.Toplevel(widget)
        popup.withdraw()
        popup.overrideredirect(True)
        popup.attributes("-topmost", True)
        tk.Label(popup, text=text, justify="left", wraplength=275, padx=8, pady=5,
                 background="#29344B", foreground="#FFFFFF", font=("Microsoft YaHei UI", 9)).pack()
        popup.update_idletasks()
        x = min(widget.winfo_rootx(), widget.winfo_screenwidth() - popup.winfo_reqwidth() - 6)
        y = widget.winfo_rooty() + widget.winfo_height() + 5
        if y + popup.winfo_reqheight() > widget.winfo_screenheight():
            y = widget.winfo_rooty() - popup.winfo_reqheight() - 5
        popup.geometry(f"{x:+d}{y:+d}")
        popup.deiconify()

    def schedule(_event):
        nonlocal pending
        hide()
        pending = widget.after(450, show)

    for event, callback in (("<Enter>", schedule), ("<Leave>", hide), ("<ButtonPress>", hide),
                            ("<Unmap>", hide), ("<Destroy>", hide)):
        widget.bind(event, callback, add="+")
    return widget
