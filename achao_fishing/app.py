"""阿超钓鱼助手的 Windows 控制台。界面线程负责显示，钓鱼逻辑在后台运行。"""

from __future__ import annotations

import ctypes
import csv
import queue
import sqlite3
import sys
import threading
import tkinter as tk
from zipfile import BadZipFile
from collections.abc import Callable
from ctypes import wintypes as wt
from datetime import datetime
from pathlib import Path
from time import monotonic
from tkinter import filedialog, messagebox, ttk

from catches import QUALITIES as QUALITY_ORDER
from catches import prepare_catch_recognition
from fishing import ControlSettings
from grounds import GROUND_NAMES


BACKGROUND = "#edf3f0"
PANEL = "#ffffff"
INK = "#163637"
MUTED = "#536e6c"
BORDER = "#dce8e2"
HEADER = "#e7eaf5"
ACCENT = "#087862"
ACCENT_HOVER = "#096653"
DANGER = "#a44640"
LOG_BACKGROUND = "#ffffff"
METRIC_BACKGROUND = "#f3f8f4"
ASSETS = Path(__file__).resolve().parent / "assets"

FONT = "Microsoft YaHei UI"
MAX_ROUNDS = 999
CURRENT_GROUND = "当前渔场"
QUALITY_COLORS = {
    "普通": INK, "稀有": "#16658a", "史诗": "#6a418f", "传奇": "#8a5018", "神话": "#9f3e56",
}
WINDOW_WIDTH, WINDOW_HEIGHT = 855, 660
VK_F10, VK_F12 = 0x79, 0x7B
Rect = tuple[int, int, int, int]


def duration_text(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    hours, remainder = divmod(max(0, int(seconds)), 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def rate_text(caught: int, casts: int) -> str:
    return f"{caught / casts:.1%}" if casts else "—"


def percent_text(fraction: float) -> str:
    return f"{100 * fraction:.6g}%"


def parse_percent(text: str, minimum: float, maximum: float) -> float:
    value = float(text.strip().replace("％", "%").removesuffix("%"))
    if not minimum <= value <= maximum:
        raise ValueError
    return value / 100


def quality_text(counts: dict[str, int], *, all_tiers=False) -> str:
    names = (*QUALITY_ORDER, *(name for name in counts if name not in QUALITY_ORDER))
    grades = [
        f"{name} {counts.get(name, 0)}" for name in names
        if (all_tiers and name in QUALITY_ORDER) or counts.get(name, 0)
    ]
    return "  ·  ".join(grades) if grades else "暂无鱼获"


def choose_slot(areas: list[Rect], game: Rect, minimum: tuple[int, int]):
    # 给标题栏、边框和游戏边缘留出空间，优先保留默认界面大小。
    left, top, right, bottom = game
    slots = []
    for x1, y1, x2, y2 in areas:
        if x2 <= left or x1 >= right or y2 <= top or y1 >= bottom:
            slots.append((x1, y1, x2, y2))
        else:
            slots.extend((
                (max(x1, right), y1, x2, y2),
                (x1, y1, min(x2, left), y2),
                (x1, max(y1, bottom), x2, y2),
                (x1, y1, x2, min(y2, top)),
            ))

    candidates = []
    for x1, y1, x2, y2 in slots:
        width = min(WINDOW_WIDTH, x2 - x1 - 32)
        height = min(WINDOW_HEIGHT, y2 - y1 - 66)
        if width < minimum[0] or height < minimum[1]:
            continue
        y = max(y1 + 16, min(top, y2 - height - 50))
        x = x2 - width - 16 if x2 <= left else x1 + 16
        distance = min(abs(x - right), abs(x + width - left)) + abs(y - top)
        candidates.append((width * height, -distance, x >= right, (width, height, x, y)))
    return max(candidates)[-1] if candidates else None


def side_geometry(minimum: tuple[int, int]):
    from capture import _Win32, _signature

    user = ctypes.WinDLL("user32", use_last_error=True)
    windows = _Win32()
    window_cb = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    get_rect = _signature(user, "GetWindowRect", wt.BOOL, wt.HWND, ctypes.POINTER(wt.RECT))
    games: list[Rect] = []

    @window_cb
    def find_game(hwnd, _data):
        if not windows.is_visible(hwnd) or windows.is_minimized(hwnd):
            return True
        rect = wt.RECT()
        if get_rect(hwnd, ctypes.byref(rect)) and rect.right - rect.left >= 480 and rect.bottom - rect.top >= 270:
            image = windows.process_path(windows.window_pid(hwnd))
            if image and image.name.lower() == "dnplayer.exe":
                games.append((rect.left, rect.top, rect.right, rect.bottom))
        return True

    _signature(user, "EnumWindows", wt.BOOL, window_cb, wt.LPARAM)(find_game, 0)
    if not games:
        return None

    class MonitorInfo(ctypes.Structure):
        _fields_ = [("size", wt.DWORD), ("monitor", wt.RECT), ("work", wt.RECT), ("flags", wt.DWORD)]

    monitor_cb = ctypes.WINFUNCTYPE(wt.BOOL, wt.HMONITOR, wt.HDC, ctypes.POINTER(wt.RECT), wt.LPARAM)
    get_monitor = _signature(
        user, "GetMonitorInfoW", wt.BOOL, wt.HMONITOR, ctypes.POINTER(MonitorInfo),
    )
    areas: list[Rect] = []

    @monitor_cb
    def add_work_area(monitor, _dc, _rect, _data):
        info = MonitorInfo()
        info.size = ctypes.sizeof(info)
        if get_monitor(monitor, ctypes.byref(info)):
            rect = info.work
            areas.append((rect.left, rect.top, rect.right, rect.bottom))
        return True

    _signature(
        user, "EnumDisplayMonitors", wt.BOOL, wt.HDC, ctypes.POINTER(wt.RECT), monitor_cb, wt.LPARAM,
    )(None, None, add_work_area, 0)
    return choose_slot(areas, games[0], minimum)


def hide_caption_icon(root: tk.Tk) -> Callable[[], None] | None:
    if sys.platform != "win32":
        return None

    from capture import _signature

    user = ctypes.WinDLL("user32", use_last_error=True)
    get_ancestor = _signature(user, "GetAncestor", wt.HWND, wt.HWND, wt.UINT)
    create_icon = _signature(
        user, "CreateIcon", wt.HICON, wt.HINSTANCE, ctypes.c_int, ctypes.c_int,
        wt.BYTE, wt.BYTE, wt.LPCSTR, wt.LPCSTR,
    )
    destroy_icon = _signature(user, "DestroyIcon", wt.BOOL, wt.HICON)
    send_message = _signature(user, "SendMessageW", ctypes.c_ssize_t, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)
    hwnd = get_ancestor(root.winfo_id(), 2)  # GA_ROOT，Tk 客户区外层的原生窗体。
    if not hwnd:
        return None

    # 清空图标会回退到 Tk 类图标，明确设置透明小图标可保留任务栏的大图标。
    blank_icon = create_icon(None, 16, 16, 1, 1, b"\xff" * 32, bytes(32))
    if not blank_icon:
        return None
    send_message(hwnd, 0x80, 0, blank_icon)  # WM_SETICON, ICON_SMALL
    return lambda: destroy_icon(blank_icon)


class DesktopShortcuts:
    """只处理 F10 和 F12 的按下、松开，避免长按触发多次。"""

    def __init__(self, emit):
        self.emit = emit
        self.held: set[int] = set()
        self.consumed: set[int] = set()
        self.handle = None

    def edge(self, key: int, down: bool, modified: bool = False) -> bool:
        if not down:
            self.held.discard(key)
            if key in self.consumed:
                self.consumed.remove(key)
                return True
            return False
        if key in self.held:
            return key in self.consumed
        self.held.add(key)
        if modified:
            return False
        self.consumed.add(key)
        self.emit("hotkey", key)
        return True

    def install(self) -> bool:
        from capture import _signature

        user = ctypes.WinDLL("user32", use_last_error=True)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        result = ctypes.c_ssize_t
        hook_callback = ctypes.WINFUNCTYPE(result, ctypes.c_int, wt.WPARAM, wt.LPARAM)
        call_next = _signature(user, "CallNextHookEx", result, wt.HHOOK, ctypes.c_int, wt.WPARAM, wt.LPARAM)
        key_state = _signature(user, "GetAsyncKeyState", ctypes.c_short, ctypes.c_int)
        self._unhook = _signature(user, "UnhookWindowsHookEx", wt.BOOL, wt.HHOOK)

        @hook_callback
        def callback(code, message, data):
            if code == 0 and message in (0x100, 0x101, 0x104, 0x105):
                key = ctypes.cast(data, ctypes.POINTER(wt.DWORD))[0]
                if key in (VK_F10, VK_F12):
                    down = message in (0x100, 0x104)
                    modified = down and any(key_state(mod) & 0x8000 for mod in (0x10, 0x11, 0x12, 0x5B, 0x5C))
                    if self.edge(key, down, modified):
                        return 1
            return call_next(self.handle, code, message, data)

        self._callback = callback
        module_handle = _signature(kernel, "GetModuleHandleW", wt.HMODULE, wt.LPCWSTR)(None)
        # F12 保留给调试器，RegisterHotKey 无法可靠注册。这里仅拦截两个功能键。
        install = _signature(user, "SetWindowsHookExW", wt.HHOOK, ctypes.c_int, hook_callback, wt.HINSTANCE, wt.DWORD)
        self.handle = install(13, self._callback, module_handle, 0)  # WH_KEYBOARD_LL
        return bool(self.handle)

    def close(self) -> None:
        if self.handle:
            self._unhook(self.handle)
            self.handle = None


class FishingApp:
    def __init__(self, root: tk.Tk, run: Callable[..., None], *, desktop: bool = True, history=None, embedded=False):
        self.root = root
        self.run = run
        self.embedded = embedded
        self.inbox: queue.SimpleQueue[tuple[str, object]] = queue.SimpleQueue()
        self.stop_signal: threading.Event | None = None
        self.closing = False
        self.shortcuts = None
        self.clock_base = 0.0
        self.clock_anchor: float | None = None
        self.pending_summary: dict | None = None
        self.detail_page: tk.Frame | None = None
        self.detail_view: str | None = None
        self.history_table: ttk.Treeview | None = None
        self.advanced_window: tk.Toplevel | None = None
        self.history_error = ""
        self.history = history

        self.emulator_choice = tk.StringVar(value="自动识别")
        self.round_limit = tk.StringVar(value="0")
        self.ground = tk.StringVar(value=CURRENT_GROUND)
        self.lift_delay = tk.StringVar(value="0")
        self.control_settings = ControlSettings()
        self.target_tension = tk.StringVar(value=percent_text(self.control_settings.tension_target))
        self.burst_minimum = tk.StringVar(value=percent_text(self.control_settings.burst_energy_min))
        self.meter_labels = {"tension": tk.StringVar(), "energy": tk.StringVar()}
        self.show_effective_controls(self.control_settings.tension_target, self.control_settings.burst_energy_min)
        self.adb_path = tk.StringVar()
        self.observe = tk.BooleanVar(value=False)
        self.stage = tk.StringVar(value="等待开始")
        self.counts = {
            key: tk.StringVar(value=value) for key, value in (
                ("attempts", "0"), ("caught", "0"), ("failed", "0"), ("rate", "—"),
            )
        }
        self.elapsed = tk.StringVar(value="00:00")
        self.average = tk.StringVar(value="—")
        self.current_quality = tk.StringVar(value="暂无鱼获")
        self.last_catch = tk.StringVar()
        self.lifetime_counts = {
            key: tk.StringVar(value=value) for key, value in (
                ("runs", "0"), ("casts", "0"), ("caught", "0"), ("rate", "—"),
            )
        }
        self.lifetime_quality = tk.StringVar(value=quality_text({}, all_tiers=True))
        self.history_message = tk.StringVar()
        self.meter_value = {
            key: tk.StringVar(value="—") for key in ("tension", "energy")
        }
        self.meters: dict[str, ttk.Progressbar] = {}
        self.controls: list[ttk.Widget] = []

        if not embedded:
            root.title("阿超钓鱼助手 v12 内测")
        root.configure(bg=BACKGROUND)
        root.option_add("*Font", (FONT, 10))
        self.header_icon = None
        try:
            self.header_icon = tk.PhotoImage(file=str(ASSETS / "dragon_fish.png"))
            axis = max(self.header_icon.width(), self.header_icon.height())
            if axis > 36:
                self.header_icon = self.header_icon.subsample((axis + 35) // 36)
            if not embedded:
                root.iconphoto(True, self.header_icon)
        except tk.TclError:
            pass
        if not embedded and sys.platform == "win32" and (icon_path := ASSETS / "dragon_fish.ico").is_file():
            try:
                root.iconbitmap(str(icon_path))
            except tk.TclError:
                pass

        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", lambda _event: self.stop())

        self.configure_theme()
        self.build()
        if self.history is None:
            from history import History

            try:
                self.history = History()
            except (OSError, sqlite3.Error) as error:
                self.history_error = str(error)
        self.refresh_history()
        root.update_idletasks()
        width = min(max(WINDOW_WIDTH, root.winfo_reqwidth()), root.winfo_screenwidth() - 30)
        height = min(max(WINDOW_HEIGHT, root.winfo_reqheight() + 12), root.winfo_screenheight() - 64)
        minimum = min(width, max(660, root.winfo_reqwidth())), min(height, root.winfo_reqheight())
        start_x = max(0, (root.winfo_screenwidth() - width) // 2)
        start_y = max(0, (root.winfo_screenheight() - height) // 2)

        if desktop and sys.platform == "win32":
            try:
                geometry = side_geometry(minimum)
                if geometry:
                    width, height, start_x, start_y = geometry
            except (OSError, ValueError):
                pass
            self.shortcuts = DesktopShortcuts(lambda kind, value: self.inbox.put((kind, value)))
            if not self.shortcuts.install():
                self.append_log("全局快捷键初始化失败。请使用窗口内的开始和停止按钮。")

        if not embedded:
            root.minsize(*minimum)
            # + 后的负数是虚拟桌面的绝对坐标，兼容位于主屏左边或上方的副屏。
            root.geometry(f"{width}x{height}+{start_x}+{start_y}")
        else:
            self.tools_menu.entryconfigure(1, state="disabled")
        root.after(45, self.poll)

    def configure_theme(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(
            "TEntry", fieldbackground="#f5f8f6", bordercolor=BORDER,
            foreground=INK, insertcolor=INK, padding=6,
        )
        style.configure(
            "TSpinbox", fieldbackground="#f5f8f6", bordercolor=BORDER,
            foreground=INK, arrowcolor=INK, background="#f5f8f6", padding=4,
        )
        style.configure("TCheckbutton", background=PANEL, foreground=INK, indicatorcolor=BORDER)
        style.map(
            "TCheckbutton", background=[("active", PANEL)],
            indicatorcolor=[("selected", ACCENT), ("!selected", PANEL)],
        )

        style.configure(
            "Primary.TButton", font=(FONT, 11, "bold"), padding=(18, 9),
            background=ACCENT, foreground=PANEL, bordercolor=ACCENT,
            lightcolor=ACCENT, darkcolor=ACCENT, focuscolor=ACCENT,
        )
        style.map(
            "Primary.TButton", background=[("disabled", "#bbd5ca"), ("active", ACCENT_HOVER)],
            foreground=[("disabled", "#45655d")],
        )
        style.configure(
            "TButton", padding=(10, 6), background="#f0f6f2",
            bordercolor=BORDER, foreground=INK, lightcolor=BORDER, darkcolor=BORDER,
        )
        style.map(
            "TButton", background=[("active", "#deeee5")],
            foreground=[("disabled", "#869492")],
        )
        style.configure(
            "Tools.TMenubutton", foreground="#33415e", background=HEADER,
            bordercolor="#c5ccdc", arrowcolor="#33415e", padding=(7, 3),
        )
        style.map("Tools.TMenubutton", background=[("active", "#d8deee")])
        style.configure("Treeview", rowheight=27, background=PANEL, fieldbackground=PANEL, foreground=INK)
        style.configure("Treeview.Heading", background=METRIC_BACKGROUND, foreground=INK, padding=(7, 5))
        for name, color in (("Tension", "#d18a42"), ("Energy", "#0c856c")):
            style.configure(
                f"{name}.Horizontal.TProgressbar",
                troughcolor="#edf2ef", bordercolor="#edf2ef",
                background=color, lightcolor=color, darkcolor=color, thickness=10,
            )
        style.configure(
            "Log.Vertical.TScrollbar", background="#d8deea", troughcolor="#f0f2f7",
            bordercolor="#d8deea", darkcolor="#d8deea", lightcolor="#d8deea", arrowcolor=INK,
        )

    @staticmethod
    def label(parent, text="", *, size=10, color=INK, background=PANEL, bold=False, anchor="w", **kwargs):
        return tk.Label(
            parent, text=text, fg=color, bg=background,
            font=(FONT, size, "bold" if bold else "normal"), anchor=anchor, **kwargs,
        )

    @staticmethod
    def panel(parent) -> tk.Frame:
        return tk.Frame(parent, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)

    def build(self) -> None:
        header = tk.Frame(self.root, bg=HEADER)
        header.pack(fill="x")
        title = tk.Frame(header, bg=HEADER)
        title.pack(side="left", padx=10, pady=3)
        if self.header_icon is not None:
            tk.Label(title, image=self.header_icon, bg=HEADER, bd=0).pack(side="left", padx=(0, 7))
        self.label(
            title, "阿超钓鱼助手", size=14, color="#253953", background=HEADER, bold=True,
        ).pack(side="left")

        content = tk.Frame(self.root, bg=BACKGROUND)
        content.pack(fill="both", expand=True, padx=9, pady=(8, 5))
        content.columnconfigure(1, weight=1)
        content.rowconfigure(0, weight=1)
        sidebar = tk.Frame(content, bg=BACKGROUND)
        sidebar.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        settings = self.panel(sidebar)
        settings.pack(fill="x")
        self.build_settings(settings)
        lifetime = self.panel(sidebar)
        lifetime.pack(fill="x", pady=(7, 0))
        self.build_lifetime(lifetime)

        self.right_pane = tk.Frame(content, bg=BACKGROUND)
        self.right_pane.grid(row=0, column=1, sticky="nsew")
        self.monitor = tk.Frame(self.right_pane, bg=BACKGROUND)
        self.monitor.pack(fill="both", expand=True)
        self.build_monitor(self.monitor)

        self.label(
            self.root,
            "F10 开始  ·  F12 停止  ·  保持模拟器停在阿超钓鱼界面",
            color=MUTED, background=BACKGROUND, size=9,
        ).pack(fill="x", padx=10, pady=(0, 4))

    def build_settings(self, panel: tk.Frame) -> None:
        body = tk.Frame(panel, bg=PANEL)
        body.pack(fill="both", expand=True, padx=10, pady=8)
        self.label(body, "运行设置", size=13, bold=True).pack(fill="x")

        if not self.embedded:
            self.label(body, "模拟器", bold=True).pack(anchor="w", pady=(6, 2))
            emulator = ttk.Combobox(body, textvariable=self.emulator_choice,
                                   values=("自动识别", "雷电", "MuMu"), state="readonly")
            emulator.pack(fill="x")
            self.controls.append(emulator)

        ground_row = tk.Frame(body, bg=PANEL)
        ground_row.pack(fill="x", pady=(6, 0))
        self.label(ground_row, "目标渔场", bold=True).pack(side="left", padx=(0, 6))
        ground = ttk.Combobox(
            ground_row, textvariable=self.ground, values=(CURRENT_GROUND, *GROUND_NAMES),
            state="readonly", height=10, width=14,
        )
        ground.pack(side="left", fill="x", expand=True)
        self.controls.append(ground)

        limits = tk.Frame(body, bg=PANEL)
        limits.pack(fill="x", pady=(6, 0))
        for column, (caption, variable, maximum, increment, hint) in enumerate((
            ("钓鱼轮数", self.round_limit, MAX_ROUNDS, 1, "0 钓至鱼饵用完"),
            ("提竿延迟（ms）", self.lift_delay, 500, 10, "0 自动，正数从提竿键出现计时"),
        )):
            limits.columnconfigure(column, weight=1, uniform="limits")
            pad = (0, 6) if column == 0 else (0, 0)
            self.label(limits, caption, bold=True, size=9).grid(row=0, column=column, sticky="w", pady=(0, 2))
            control = ttk.Spinbox(limits, from_=0, to=maximum, increment=increment, textvariable=variable, width=7)
            control.grid(row=1, column=column, sticky="ew", padx=pad)
            self.label(limits, hint, size=8, color=MUTED, wraplength=112, justify="left").grid(
                row=2, column=column, sticky="nw", pady=(2, 0), padx=pad,
            )

        tuning = tk.Frame(body, bg=PANEL)
        tuning.pack(fill="x", pady=(6, 0))
        for column, (caption, variable) in enumerate((
            ("目标张力", self.target_tension), ("爆发门槛", self.burst_minimum),
        )):
            tuning.columnconfigure(column, weight=1)
            self.label(tuning, caption, bold=True, size=9).grid(row=0, column=column, sticky="w", pady=(0, 3))
            entry = ttk.Entry(tuning, textvariable=variable, width=6, justify="center")
            entry.grid(row=1, column=column, sticky="ew", padx=(0, 5))
            entry.bind("<Return>", lambda _event: self.apply_control_settings())
        ttk.Button(tuning, text="重新设定", command=self.apply_control_settings).grid(row=1, column=2)
        self.tuning_notice = self.label(body, size=9, color=MUTED, wraplength=210, justify="left")

        self.mode_notice = self.label(body, "画面诊断已开启 · F10 开始识别，游戏由你操作", size=9,
                                      color=ACCENT, wraplength=200, justify="left")

        self.error = self.label(
            body, size=9, color=DANGER, wraplength=200, justify="left",
        )
        self.error.pack(fill="x", pady=(3, 0))

        buttons = tk.Frame(body, bg=PANEL)
        buttons.pack(fill="x", pady=(5, 0))
        self.start_button = ttk.Button(buttons, text="开始  F10", style="Primary.TButton", command=self.start)
        self.start_button.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.stop_button = ttk.Button(buttons, text="停止  F12", command=self.stop, state="disabled")
        self.stop_button.pack(side="right")

    def build_lifetime(self, panel: tk.Frame) -> None:
        body = tk.Frame(panel, bg=PANEL)
        body.pack(fill="x", padx=8, pady=5)
        heading = tk.Frame(body, bg=PANEL)
        heading.pack(fill="x")
        self.label(heading, "累计鱼获", size=12, bold=True).pack(side="left")
        self.history_button = ttk.Button(heading, text="查看历史", command=self.show_history)
        self.history_button.pack(side="right")
        totals = tk.Frame(body, bg=PANEL)
        totals.pack(fill="x", pady=(4, 2))
        for index, (title, key) in enumerate(
            (("运行次数", "runs"), ("总抛竿", "casts"), ("总钓获", "caught"), ("成功率", "rate"))
        ):
            row, column = divmod(index, 2)
            item = tk.Frame(totals, bg=METRIC_BACKGROUND)
            item.grid(row=row, column=column, sticky="ew", padx=(0, 4 if column == 0 else 0), pady=(0, 2))
            totals.columnconfigure(column, weight=1, uniform="lifetime")
            self.label(item, title, size=9, color=MUTED, background=METRIC_BACKGROUND).pack(
                side="left", padx=(4, 2), pady=1,
            )
            self.label(item, size=10, color=ACCENT if key == "caught" else INK,
                       background=METRIC_BACKGROUND, bold=True, textvariable=self.lifetime_counts[key]).pack(
                side="right", padx=6,
            )
        self.label(body, size=9, color=MUTED, textvariable=self.lifetime_quality, wraplength=210,
                   justify="left").pack(fill="x")

    def build_monitor(self, monitor: tk.Frame) -> None:
        overview = self.panel(monitor)
        overview.pack(fill="x")
        inlay = tk.Frame(overview, bg=PANEL)
        inlay.pack(fill="x", padx=10, pady=8)
        heading = tk.Frame(inlay, bg=PANEL)
        heading.pack(fill="x")
        self.label(heading, "本次统计", size=13, bold=True).pack(side="left")
        tools_button = ttk.Menubutton(heading, text="工具", style="Tools.TMenubutton")
        tools_button.pack(side="right")
        self.tools_menu = tk.Menu(tools_button, tearoff=False, font=(FONT, 10))
        self.tools_menu.add_checkbutton(
            label="画面诊断（只识别画面）", variable=self.observe, command=self.show_diagnostic_notice,
        )
        self.tools_menu.add_command(label="高级连接设置", command=self.show_advanced)
        tools_button.configure(menu=self.tools_menu)
        self.badge = self.label(heading, "待机", size=9, color="#33415e", background=HEADER,
                                bold=True, padx=8, pady=3, anchor="center")
        self.badge.pack(side="right", padx=(5, 6))
        timing = tk.Frame(inlay, bg=PANEL)
        timing.pack(fill="x", pady=(5, 7))
        for index, (title, counter) in enumerate((("总耗时", self.elapsed), ("平均每竿", self.average))):
            timing.columnconfigure(index, weight=1, uniform="timing")
            item = tk.Frame(timing, bg=METRIC_BACKGROUND)
            item.grid(row=0, column=index, sticky="ew", padx=(0, 5 if index == 0 else 0))
            self.label(item, title, size=9, color=MUTED, background=METRIC_BACKGROUND).pack(
                side="left", padx=10, pady=6,
            )
            self.label(item, size=12, bold=True, background=METRIC_BACKGROUND, textvariable=counter).pack(
                side="right", padx=10,
            )

        stage_row = tk.Frame(inlay, bg=PANEL)
        stage_row.pack(fill="x")
        self.label(stage_row, "当前状态", color=MUTED).pack(side="left")
        self.label(stage_row, size=11, bold=True, textvariable=self.stage, wraplength=415, justify="left").pack(
            side="left", padx=(10, 0),
        )

        stats = tk.Frame(inlay, bg=BORDER)
        stats.pack(fill="x", pady=(7, 0))
        for index, (title, key, value_color) in enumerate(
            (("抛竿", "attempts", INK), ("钓获", "caught", ACCENT), ("失败", "failed", DANGER),
             ("成功率", "rate", ACCENT))
        ):
            stats.columnconfigure(index, weight=1, uniform="stats")
            card = tk.Frame(stats, bg=METRIC_BACKGROUND)
            card.grid(row=0, column=index, sticky="nsew", padx=(0, int(index < 3)))
            self.label(
                card, title, size=9, color=MUTED, background=METRIC_BACKGROUND,
            ).pack(anchor="w", padx=12, pady=(7, 0))
            self.label(
                card, size=18, color=value_color, background=METRIC_BACKGROUND, bold=True,
                textvariable=self.counts[key],
            ).pack(anchor="w", padx=12, pady=(0, 6))

        grades = tk.Frame(inlay, bg=PANEL)
        self.grade_row = grades
        grades.pack(fill="x", pady=(7, 0))
        self.label(grades, "本次品质", size=9, color=MUTED).pack(side="left", padx=(0, 9))
        self.label(grades, size=9, bold=True, textvariable=self.current_quality, wraplength=402,
                   justify="left").pack(side="left", fill="x", expand=True)
        self.latest_label = self.label(inlay, size=9, color=ACCENT, textvariable=self.last_catch)

        for name, style in (("tension", "Tension"), ("energy", "Energy")):
            row = tk.Frame(inlay, bg=PANEL)
            row.pack(fill="x", pady=(9, 0))
            self.label(row, size=9, color=MUTED, textvariable=self.meter_labels[name]).pack(side="left", padx=(0, 7))
            self.label(
                row, size=9, color=MUTED, width=5, textvariable=self.meter_value[name],
            ).pack(side="right", padx=(7, 0))
            meter = ttk.Progressbar(row, maximum=100, style=f"{style}.Horizontal.TProgressbar")
            meter.pack(side="left", fill="x", expand=True)
            self.meters[name] = meter

        log_panel = self.panel(monitor)
        log_panel.pack(fill="both", expand=True, pady=(7, 0))
        self.label(log_panel, "运行记录", size=12, bold=True).pack(anchor="w", padx=9, pady=(6, 3))
        log_shell = tk.Frame(log_panel, bg=LOG_BACKGROUND, highlightbackground=BORDER, highlightthickness=1)
        log_shell.pack(fill="both", expand=True, padx=8, pady=(0, 7))
        scrollbar = ttk.Scrollbar(log_shell, orient="vertical", style="Log.Vertical.TScrollbar")
        scrollbar.pack(side="right", fill="y")
        self.log = tk.Text(
            log_shell, wrap="word", state="disabled", bg=LOG_BACKGROUND, fg="#161616",
            width=34, height=6, padx=7, pady=5, relief="flat", bd=0,
            font=(FONT, 9), yscrollcommand=scrollbar.set, spacing3=3,
        )
        self.log.pack(side="left", fill="both", expand=True)
        scrollbar.configure(command=self.log.yview)
        self.log.tag_configure("time", foreground="#536072")

    def show_diagnostic_notice(self) -> None:
        if self.observe.get():
            self.mode_notice.pack(fill="x", pady=(6, 1), before=self.error)
        else:
            self.mode_notice.pack_forget()

    def browse_adb(self, parent) -> None:
        selected = filedialog.askopenfilename(
            parent=parent, title="选择模拟器的 adb.exe",
            filetypes=[("ADB 程序", "adb.exe"), ("Windows 程序", "*.exe")],
        )
        if selected:
            self.adb_path.set(selected)

    def show_advanced(self) -> None:
        if self.advanced_window is not None and self.advanced_window.winfo_exists():
            self.advanced_window.lift()
            return
        window = tk.Toplevel(self.root, bg=PANEL)
        self.advanced_window = window
        window.title("高级连接设置")
        window.transient(self.root)
        window.resizable(False, False)
        body = tk.Frame(window, bg=PANEL, padx=19, pady=18)
        body.pack(fill="both")
        self.label(body, "ADB 连接", size=13, bold=True).pack(anchor="w")
        self.label(body, "ADB（Android 调试桥）用来确认模拟器内的客户端并发送触控。"
                   "留空会自动查找模拟器自带的 adb.exe。", wraplength=360, justify="left",
                   color=MUTED).pack(fill="x", pady=(5, 11))
        selection = tk.Frame(body, bg=PANEL)
        selection.pack(fill="x")
        ttk.Entry(selection, textvariable=self.adb_path, width=36).pack(side="left", fill="x", expand=True)
        ttk.Button(selection, text="浏览", command=lambda: self.browse_adb(window)).pack(side="right", padx=(7, 0))
        ttk.Button(body, text="完成", command=window.destroy).pack(anchor="e", pady=(13, 0))

    def refresh_history(self) -> None:
        if self.history is None:
            self.lifetime_quality.set("本地记录暂时不可用")
            self.history_message.set(self.history_error)
            return
        try:
            values = self.history.summary()
        except (OSError, sqlite3.Error) as error:
            self.lifetime_quality.set("本地记录暂时不可用")
            self.history_message.set(str(error))
            return
        for key in ("runs", "casts", "caught"):
            self.lifetime_counts[key].set(str(values.get(key, 0)))
        rate = values.get("success_rate")
        self.lifetime_counts["rate"].set(f"{rate:.1%}" if rate is not None else "—")
        self.lifetime_quality.set(quality_text(values.get("qualities") or {}, all_tiers=True))
        table = self.history_table
        if table is None or not table.winfo_exists():
            return
        table.delete(*table.get_children())
        rows = values.get("fish", ())
        for fish in rows:
            name = fish.get("name") or "未识别"
            grade = fish.get("quality") or "未识别"
            table.insert("", "end", values=(name, grade, fish["count"]), tags=(grade,))
        self.history_message.set("" if rows else "暂无鱼获记录。")

    def show_main(self) -> None:
        if self.detail_page is not None:
            self.detail_page.destroy()
            self.detail_page = None
            self.detail_view = None
            self.history_table = None
            self.monitor.pack(fill="both", expand=True)

    def open_detail(self, view: str) -> tk.Frame:
        if self.detail_page is not None:
            self.detail_page.destroy()
        else:
            self.monitor.pack_forget()
        self.history_table = None
        self.detail_view = view
        self.detail_page = self.panel(self.right_pane)
        self.detail_page.pack(fill="both", expand=True)
        return self.detail_page

    def show_history(self) -> None:
        if self.detail_view == "history":
            self.refresh_history()
            return
        page = self.open_detail("history")
        body = tk.Frame(page, bg=PANEL, padx=17, pady=13)
        body.pack(fill="both", expand=True)

        title_row = tk.Frame(body, bg=PANEL)
        title_row.pack(fill="x")
        self.label(title_row, "累计鱼获", size=18, bold=True).pack(side="left")
        ttk.Button(title_row, text="返回主界面", command=self.show_main).pack(side="right")
        totals = tk.Frame(body, bg=PANEL)
        totals.pack(fill="x", pady=(10, 6))
        for index, (title, key) in enumerate((
            ("运行次数", "runs"), ("总抛竿", "casts"), ("总钓获", "caught"), ("成功率", "rate"),
        )):
            row, column = divmod(index, 2)
            totals.columnconfigure(column, weight=1, uniform="history")
            card = tk.Frame(totals, bg=METRIC_BACKGROUND)
            card.grid(row=row, column=column, sticky="ew", padx=(0, 4 if column == 0 else 0), pady=(0, 4))
            self.label(card, title, size=9, color=MUTED, background=METRIC_BACKGROUND).pack(
                side="left", padx=8, pady=5,
            )
            self.label(card, size=10, bold=True, background=METRIC_BACKGROUND,
                       textvariable=self.lifetime_counts[key]).pack(side="right", padx=8)
        self.label(body, size=9, color=MUTED, textvariable=self.lifetime_quality, wraplength=355,
                   justify="left").pack(fill="x", pady=(0, 8))

        shell = tk.Frame(body, bg=PANEL)
        shell.pack(fill="both", expand=True)
        table = ttk.Treeview(shell, columns=("name", "quality", "count"), show="headings", selectmode="browse")
        self.history_table = table
        for key, title, width, anchor in (("name", "鱼名", 130, "w"), ("quality", "品质", 80, "center"),
                                          ("count", "数量", 68, "center")):
            table.heading(key, text=title, anchor=anchor)
            table.column(key, width=width, minwidth=62, anchor=anchor, stretch=key == "name")
        for quality, color in QUALITY_COLORS.items():
            table.tag_configure(quality, foreground=color)
        scrollbar = ttk.Scrollbar(shell, orient="vertical", command=table.yview)
        table.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        table.pack(side="left", fill="both", expand=True)
        footer = tk.Frame(body, bg=PANEL)
        footer.pack(fill="x", pady=(8, 0))
        for label, command in (("清除记录", self.clear_history), ("导入表格", self.import_history),
                               ("导出 Excel 可读表格", self.export_history)):
            ttk.Button(footer, text=label, command=command).pack(side="left", padx=(0, 5))
        self.label(body, size=9, color=MUTED, textvariable=self.history_message,
                   wraplength=355, justify="left").pack(fill="x", pady=(4, 0))
        self.refresh_history()

    def clear_history(self) -> None:
        if self.history is None:
            return
        if self.stop_signal is not None:
            self.history_message.set("请等待当前钓鱼任务结束后再清除记录。")
            return
        if not messagebox.askokcancel("确认清除累计鱼获", "确认清除本机累计鱼获和每竿记录？建议先导出备份。",
                                     icon="warning", parent=self.root, default="cancel"):
            return
        try:
            self.history.clear()
        except (OSError, sqlite3.Error) as error:
            self.history_message.set(f"清除失败 · {error}")
            return
        self.refresh_history()
        self.history_message.set("本机累计鱼获记录已清除。")

    def import_history(self) -> None:
        if self.history is None:
            return
        if self.stop_signal is not None:
            self.history_message.set("请等待当前钓鱼任务结束后再导入记录。")
            return
        source = filedialog.askopenfilename(parent=self.root, title="选择鱼获迁移表或渔获明细",
                                            filetypes=[("Excel 或 CSV 表格", ("*.xlsx", "*.csv"))])
        if not source:
            return
        try:
            added = self.history.import_csv(source)
        except (OSError, ValueError, TypeError, csv.Error, sqlite3.Error, BadZipFile) as error:
            self.history_message.set(f"导入失败 · {error}")
            return
        self.refresh_history()
        self.history_message.set(f"已导入 {added} 条结算记录。" if added else "表格里没有新增记录。")

    def export_history(self) -> None:
        if self.history is None:
            return
        directory = filedialog.askdirectory(parent=self.root, title="选择鱼获统计导出位置", mustexist=True)
        if not directory:
            return
        try:
            paths = self.history.export_csv(Path(directory))
        except (OSError, sqlite3.Error) as error:
            self.history_message.set(f"导出失败 · {error}")
            return
        if paths:
            self.history_message.set(f"已导出 {len(paths)} 个 Excel 可读文件 · {paths[0].parent}")

    def show_summary(self, values: dict) -> None:
        if self.root.state() == "iconic":
            self.root.deiconify()
        page = self.open_detail("summary")
        body = tk.Frame(page, bg=PANEL, padx=19, pady=16)
        body.pack(fill="both", expand=True)
        self.label(body, "已钓完", size=18, bold=True, color=ACCENT).pack(anchor="w")
        detail = values.get("detail") or "可用鱼饵已耗尽"
        self.label(body, detail, size=10, color=MUTED, wraplength=440, justify="left").pack(
            anchor="w", pady=(3, 12),
        )
        casts, caught, failed = (values.get(key, 0) for key in ("attempts", "caught", "failed"))
        self.label(body, f"抛竿 {casts}　钓获 {caught}　失败 {failed}　成功率 {rate_text(caught, casts)}",
                   bold=True, wraplength=355, justify="left").pack(anchor="w")
        elapsed = duration_text(values.get("elapsed_seconds", 0))
        average = duration_text(values.get("average_seconds"))
        self.label(body, f"总耗时 {elapsed}　平均每竿 {average}").pack(anchor="w", pady=(5, 8))
        self.label(body, quality_text(values.get("qualities") or {}), size=9, color=MUTED,
                   wraplength=440, justify="left").pack(fill="x")
        fish = values.get("species") or {}
        if fish:
            names = sorted(fish, key=lambda name: (-fish[name], name))
            details = "  ·  ".join(f"{name} ×{fish[name]}" for name in names[:8])
            if len(names) > 8:
                details += f"  ·  另有 {len(names) - 8} 种"
            self.label(body, details, size=9, wraplength=440, justify="left").pack(fill="x", pady=(5, 0))
        buttons = tk.Frame(body, bg=PANEL)
        buttons.pack(fill="x", pady=(12, 0))
        ttk.Button(buttons, text="返回主界面", command=self.show_main).pack(side="right")
        ttk.Button(buttons, text="查看鱼获历史", command=self.show_history).pack(side="right", padx=(0, 7))

    def show_effective_controls(self, tension_target: float, burst_energy_min: float) -> None:
        self.meter_labels["tension"].set(f"张力 · 目标 {percent_text(tension_target)}")
        self.meter_labels["energy"].set(f"爆发 · 门槛 {percent_text(burst_energy_min)}")

    def apply_control_settings(self) -> None:
        self.tuning_notice.pack(fill="x", pady=(3, 0), before=self.error)
        try:
            tension_target = parse_percent(self.target_tension.get(), 1, 95)
            burst_energy_min = parse_percent(self.burst_minimum.get(), 0, 100)
        except ValueError:
            self.tuning_notice.configure(text="张力填 1–95%，爆发门槛填 0–100%。", fg=DANGER)
            return

        # 源数据是只读对象，工作线程取最新对象时无需访问 Tk。
        self.control_settings = ControlSettings(tension_target=tension_target, burst_energy_min=burst_energy_min)
        self.target_tension.set(percent_text(tension_target))
        self.burst_minimum.set(percent_text(burst_energy_min))
        if self.stop_signal is None:
            self.show_effective_controls(tension_target, burst_energy_min)
        self.tuning_notice.configure(text="已确认", fg=ACCENT)

    def start(self) -> None:
        if self.stop_signal is not None:
            return

        try:
            limit = int(self.round_limit.get())
            lift_delay = int(self.lift_delay.get())
        except ValueError:
            self.error.configure(text="轮数和延迟需填写整数。")
            return
        if not 0 <= limit <= MAX_ROUNDS or not 0 <= lift_delay <= 500:
            self.error.configure(text=f"轮数填 0–{MAX_ROUNDS}，延迟填 0–500。")
            return

        self.error.configure(text="")
        stop = threading.Event()
        self.stop_signal = stop
        self.pending_summary = None
        self.show_main()
        if self.advanced_window is not None and self.advanced_window.winfo_exists():
            self.advanced_window.destroy()
        options = {
            "limit": limit,
            "backend": {"雷电": "ldplayer", "MuMu": "mumu"}.get(self.emulator_choice.get(), "auto"),
            "observe": self.observe.get(),
            "lift_delay": lift_delay,
            "adb_path": self.adb_path.get().strip().strip('"') or None,
            "ground": self.ground.get() if self.ground.get() in GROUND_NAMES else None,
            "control_provider": lambda: self.control_settings,
        }
        self.set_running(True)
        self.stage.set("连接模拟器")
        self.update_stats({"elapsed_seconds": 0.0})
        self.update_meters({})
        self.append_log("开始识别画面" if options["observe"] else "开始自动钓鱼")

        self.launch_worker(stop, options)

    def launch_worker(self, stop: threading.Event, options: dict) -> None:
        def worker() -> None:
            try:
                if not stop.is_set():
                    self.run(stop, lambda kind, value: self.inbox.put((kind, value)), **options)
            except Exception as error:
                self.inbox.put(("error", str(error) or type(error).__name__))
            finally:
                self.inbox.put(("done", stop.is_set()))

        threading.Thread(target=worker, name="fishing-worker", daemon=True).start()

    def set_running(self, running: bool) -> None:
        for control in self.controls:
            control.state(["disabled" if running else "!disabled"])
        self.start_button.state(["disabled" if running else "!disabled"])
        self.stop_button.state(["!disabled" if running else "disabled"])
        self.stop_button.configure(text="停止  F12")
        for index in ((0,) if self.embedded else (0, 1)):
            self.tools_menu.entryconfigure(index, state="disabled" if running else "normal")
        self.badge.configure(
            text="运行中" if running else "待机",
            background=ACCENT if running else HEADER,
            foreground=PANEL if running else "#33415e",
        )

    def stop(self) -> None:
        stop = self.stop_signal
        if stop is not None and not stop.is_set():
            stop.set()
            self.stop_button.state(["disabled"])
            self.stop_button.configure(text="停止中…")
            self.badge.configure(text="停止中…", background="#745830")
            self.append_log("正在停止，等待本竿结算并读取鱼获。")

    def close(self) -> None:
        self.closing = True
        if self.shortcuts:
            self.shortcuts.close()
        if self.stop_signal is None:
            self.root.destroy()
        else:
            self.stop_signal.abort_now = True
            self.stop_signal.set()

    def poll(self) -> None:
        for _ in range(180):
            try:
                kind, value = self.inbox.get_nowait()
            except queue.Empty:
                break
            if self.handle_event(kind, value):
                return
        self.refresh_clock()
        self.root.after(45, self.poll)

    def handle_event(self, kind: str, value: object) -> bool:
        if kind == "hotkey":
            if not self.closing:
                if value == VK_F10:
                    self.start()
                elif value == VK_F12:
                    self.stop()
        elif kind == "status":
            self.stage.set(str(value))
        elif kind == "log":
            self.append_log(str(value))
        elif kind == "stats":
            self.update_stats(value)
        elif kind == "history_changed":
            self.refresh_history()
        elif kind == "summary" and value.get("reason") == "bait_empty":
            self.update_stats(value)
            self.pending_summary = value
        elif kind == "meters":
            self.update_meters(value)
        elif kind == "controls":
            self.show_effective_controls(value["tension_target"], value["burst_energy_min"])
        elif kind == "error":
            message = str(value)
            code = message.split("]", 1)[0] + "]" if message.startswith("[SGS-") else ""
            self.stage.set(f"运行中断  {code}".strip())
            self.append_log(message)
            self.error.configure(text=f"{code}  排查方法见运行记录。".strip())
        elif kind == "done":
            self.stop_signal = None
            if self.closing:
                self.root.destroy()
                return True
            self.set_running(False)
            self.update_meters({})
            self.show_effective_controls(self.control_settings.tension_target, self.control_settings.burst_energy_min)
            summary, self.pending_summary = self.pending_summary, None
            self.clock_base = summary.get("elapsed_seconds", 0.0) if summary is not None else self.elapsed_seconds()
            self.clock_anchor = None
            self.refresh_clock()
            self.refresh_history()
            if summary is not None:
                self.stage.set(f"已钓完 · {summary.get('detail') or '可用鱼饵已耗尽'}")
                self.show_summary(summary)
            elif value and not str(self.error.cget("text")).startswith("[SGS-"):
                self.stage.set("已停止")
        return False

    def append_log(self, message: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", datetime.now().strftime("%H:%M:%S  "), ("time",))
        self.log.insert("end", message.rstrip() + "\n")
        lines = int(self.log.index("end-1c").split(".")[0])
        if lines > 360:
            self.log.delete("1.0", f"{lines - 330}.0")
        self.log.see("end")
        self.log.configure(state="disabled")

    def update_stats(self, values: dict) -> None:
        for key in ("attempts", "caught", "failed"):
            self.counts[key].set(str(values.get(key, 0)))
        self.counts["rate"].set(rate_text(values.get("caught", 0), values.get("attempts", 0)))
        if "elapsed_seconds" in values:
            self.clock_base = values["elapsed_seconds"] or 0.0
            self.clock_anchor = monotonic() if self.stop_signal is not None else None
            self.refresh_clock()
        self.average.set(duration_text(values.get("average_seconds")))
        self.current_quality.set(quality_text(values.get("qualities") or {}))
        latest = values.get("last_catch")
        if latest:
            name = latest.get("name") or "鱼名未识别"
            grade = latest.get("quality") or "品质未识别"
            self.last_catch.set(f"最近钓获 · {name} · {grade}")
            self.latest_label.pack(fill="x", pady=(3, 0), after=self.grade_row)
        else:
            self.last_catch.set("")
            self.latest_label.pack_forget()

    def elapsed_seconds(self) -> float:
        if self.clock_anchor is None:
            return self.clock_base
        return self.clock_base + monotonic() - self.clock_anchor

    def refresh_clock(self) -> None:
        display = duration_text(self.elapsed_seconds())
        if display != self.elapsed.get():
            self.elapsed.set(display)

    def update_meters(self, values: dict) -> None:
        for key, bar in self.meters.items():
            fraction = values.get(key)
            percent = min(100, max(0, float(fraction) * 100)) if fraction is not None else 0
            bar["value"] = percent
            self.meter_value[key].set(f"{percent:.0f}%" if fraction is not None else "—")


def main() -> None:
    from fishing import run

    prepare_catch_recognition()
    root = tk.Tk()
    root.withdraw()
    if "--self-test" in sys.argv[1:]:
        from types import SimpleNamespace

        fixture = SimpleNamespace(summary=lambda: {
            "runs": 3, "casts": 12, "caught": 9, "success_rate": .75,
            "qualities": {"稀有": 5, "史诗": 4},
            "fish": ({"name": "胭脂鱼", "quality": "稀有", "count": 5},),
        })
        app = FishingApp(root, run, desktop=False, history=fixture)
        app.handle_event("status", "收线")
        stats = {
            "attempts": 2, "caught": 1, "failed": 1, "elapsed_seconds": 62.4, "average_seconds": 24.8,
            "last_catch": {"name": "胭脂鱼", "quality": "稀有"}, "qualities": {"稀有": 1},
        }
        app.handle_event("stats", stats)
        app.handle_event("meters", {"tension": 0.72, "energy": 0.4})
        app.handle_event("log", "界面自检")
        root.update_idletasks()
        assert app.stage.get() == "收线"
        assert app.counts["caught"].get() == "1"
        assert app.counts["rate"].get() == "50.0%"
        assert app.elapsed.get() == "01:02" and app.average.get() == "00:24"
        assert app.current_quality.get() == "稀有 1" and "胭脂鱼" in app.last_catch.get()
        assert app.lifetime_counts["runs"].get() == "3" and app.lifetime_counts["rate"].get() == "75.0%"
        assert "史诗 4" in app.lifetime_quality.get()
        assert app.meter_value["tension"].get() == "72%"
        assert app.emulator_choice.get() == "自动识别"
        assert app.round_limit.get() == "0"
        assert app.ground.get() == CURRENT_GROUND
        assert "雷夏泽" in GROUND_NAMES and "屯田钓台" in GROUND_NAMES
        if (ASSETS / "dragon_fish.png").is_file():
            assert app.header_icon is not None
            assert max(app.header_icon.width(), app.header_icon.height()) <= 48
        app.handle_event("done", True)
        assert root.state() == "withdrawn"
        app.show_history()
        entries = app.history_table.get_children()
        assert len(entries) == 1 and app.history_table.item(entries[0], "values")[0] == "胭脂鱼"
        assert app.detail_view == "history" and app.detail_page.master is app.right_pane
        assert app.history_table.winfo_toplevel() is root
        app.show_main()
        assert app.detail_view is None and app.monitor.winfo_manager() == "pack"
        app.handle_event("summary", {**stats, "reason": "bait_empty"})
        assert app.detail_page is None
        app.handle_event("done", False)
        assert app.detail_view == "summary" and app.detail_page.master is app.right_pane
        assert app.stage.get() == "已钓完 · 可用鱼饵已耗尽"
        app.show_main()
        assert app.detail_view is None

        launch = {}
        app.launch_worker = lambda _stop, options: launch.update(options)
        app.emulator_choice.set("MuMu")
        app.start()
        assert launch["backend"] == "mumu"
        provider = launch["control_provider"]
        original_controls = provider()
        assert original_controls.tension_target == .90 and original_controls.burst_energy_min == .78
        app.target_tension.set("96%")
        app.apply_control_settings()
        assert provider() is original_controls
        app.target_tension.set("91.5％")
        app.burst_minimum.set("79")
        app.apply_control_settings()
        adjusted_controls = provider()
        assert adjusted_controls.tension_target == .915 and adjusted_controls.burst_energy_min == .79
        assert original_controls.tension_target == .90
        assert app.meter_labels["tension"].get() == "张力 · 目标 90%"
        app.handle_event("controls", {"tension_target": .88, "burst_energy_min": .79})
        assert app.meter_labels["tension"].get() == "张力 · 目标 88%"
        assert app.meter_labels["energy"].get() == "爆发 · 门槛 79%"
        app.apply_control_settings()
        assert provider() == adjusted_controls and provider() is not adjusted_controls
        app.handle_event("done", True)
        assert app.meter_labels["tension"].get() == "张力 · 目标 91.5%"
        events = []
        shortcuts = DesktopShortcuts(lambda kind, value: events.append((kind, value)))
        assert shortcuts.edge(VK_F10, True)
        assert shortcuts.edge(VK_F10, True)
        assert shortcuts.edge(VK_F10, False)
        assert shortcuts.edge(VK_F12, True)
        assert shortcuts.edge(VK_F12, False)
        assert events == [("hotkey", VK_F10), ("hotkey", VK_F12)]
        assert choose_slot([(0, 0, 3440, 1400)], (0, 0, 1960, 1120), (660, 615))[2] >= 1960
        assert choose_slot(
            [(-1600, 0, 0, 900), (0, 0, 1600, 900)], (0, 0, 1600, 900), (660, 615),
        )[2] < 0
        root.destroy()
        return

    app = FishingApp(root, run)
    root.deiconify()
    root.update_idletasks()
    release_caption_icon = hide_caption_icon(root)
    try:
        root.mainloop()
    finally:
        if app.shortcuts:
            app.shortcuts.close()
        if release_caption_icon is not None:
            release_caption_icon()


if __name__ == "__main__":
    main()
