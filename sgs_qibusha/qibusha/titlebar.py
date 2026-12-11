"""保留 Windows 窗口边框，在同一行提供鸣谢和窗口按钮。"""

import ctypes as ct
from ctypes import wintypes as wt
from tkinter import ttk

from .desktop import describe


def build_titlebar(root, credits, close):
    packed = root.pack_slaves()
    bar = ttk.Frame(root, padding=(10, 2))
    bar.pack(fill="x", before=packed[0] if packed else None)
    title = ttk.Label(bar, text="三国杀助手", style="Title.TLabel")
    title.pack(side="left", fill="x", expand=True)

    def maximize():
        root.state("normal" if root.state() == "zoomed" else "zoomed")

    for text, command, hint in (("×", close, "关闭"), ("□", maximize, "最大化或还原"),
                                ("−", root.iconify, "最小化"), ("鸣谢", credits, "查看开发者与交流群")):
        button = ttk.Button(bar, text=text, command=command, width=6 if text == "鸣谢" else 3)
        describe(button, hint).pack(side="right", padx=(2, 0))

    def use_native_frame():
        user32 = ct.WinDLL("user32", use_last_error=True)
        user32.GetParent.argtypes = [wt.HWND]
        user32.GetParent.restype = wt.HWND
        user32.GetWindowLongW.argtypes = [wt.HWND, ct.c_int]
        user32.GetWindowLongW.restype = ct.c_long
        user32.SetWindowLongW.argtypes = [wt.HWND, ct.c_int, ct.c_long]
        user32.SetWindowPos.argtypes = [wt.HWND, wt.HWND, ct.c_int, ct.c_int, ct.c_int, ct.c_int, wt.UINT]
        user32.SendMessageW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
        user32.SendMessageW.restype = ct.c_ssize_t
        hwnd = user32.GetParent(root.winfo_id())
        style = user32.GetWindowLongW(hwnd, -16)
        # 仅去掉系统标题条，保留任务栏、窗口状态和可缩放边框。
        user32.SetWindowLongW(hwnd, -16, style & ~0x00C00000)
        user32.SetWindowPos(hwnd, None, 0, 0, 0, 0, 0x0037)

        def drag(event):
            user32.ReleaseCapture()
            coordinates = (event.x_root & 0xFFFF) | ((event.y_root & 0xFFFF) << 16)
            user32.SendMessageW(hwnd, 0x00A1, 2, coordinates)

        for widget in bar, title:
            widget.bind("<ButtonPress-1>", drag)
            widget.bind("<Double-Button-1>", lambda _event: maximize())

    root.after_idle(use_native_frame)
    return bar
