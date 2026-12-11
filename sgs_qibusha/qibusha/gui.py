"""七步杀助手的关卡预览、实机回放与逐步监督界面。"""

from __future__ import annotations

import argparse
import base64
import os
import re
import time
import tkinter as tk
from io import BytesIO
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from tkinter import ttk

from PIL import Image, ImageChops, ImageDraw, ImageTk

from .__main__ import DATA, ROOT, configure, positive, settings_profile_applier
from .adb import Device, DeviceError, DeviceTransportError, HostMemoryPressure, exclusive_run
from .catalog import load_titles, read_json
from .failures import load_failures
from .game import Game
from .emulators import AUTO, CLIENTS, MuMuRecovery, connect_running, installed_emulators
from .desktop import bind_client, describe, device_wait, duration_text, elapsed_card
from .diagnostics import diagnose, format_diagnostic, record_diagnostic
from .recovery import LocalLDPlayer
from .replay import Replay, Stopped, _cyan_text_mask, _guard_variants
from .runner import Report, run
from .session import ClientSession, LoginRequired
from .timing import remaining_seconds, stage_estimates
from .vision import WindowsOcr


STATES = {
    "waiting": "等画面", "sent": "已发送", "skipped": "自动跳过", "checked": "已校验",
    "settled": "进入结算", "timeout": "等待超时", "stopped": "已停止", "uncertain": "待核对",
}
LIVE_PHASES = {
    "running": "实机同步中", "finished": "运行已结束", "held_at_stage": "保留现场",
    "stopped": "已停止", "failed": "实机运行中断", "cleared": "客户端已判胜",
    "error": "实机运行中断", "incomplete_scan": "关卡列表核对未完成",
}
LIVE_TERMINAL_PHASES = {"finished", "held_at_stage", "stopped", "failed", "cleared", "deferred",
                        "error", "incomplete_scan"}
GUARDS = {
    "battle_response_fresh_bar": "下一轮响应的红条尚未刷新",
    "battle_response_confirm_still_active": "上一轮响应的确定键仍亮着",
    "battle_plus": "局内战斗画面",
    "battle_idle": "出牌界面的结束出牌键",
    "battle_active_confirm": "亮起的确定键",
    "battle_disabled_confirm": "灰色确定键",
    "guide_cancel": "响应区的取消键",
    "battle_countdown": "出牌响应红条",
    "judgment_countdown": "判定窗口红条",
    "battle_recast": "亮起的重铸键",
    "kirin_skill_prompt": "麒麟弓发动提示",
    "kirin_mount_panel": "麒麟弓选马面板",
    "kirin_plus_one_present": "+1马栏有牌",
    "kirin_minus_one_present": "−1马栏有牌",
    "s52_qingnang_active": "亮起的青囊技能键",
    "battle_wait_nullification": "客户端等待其他角色响应无懈可击",
    "battle_trustee": "托管浮层消失",
    "battle_network_request": "客户端重连完成",
    "g47_gift_select": "遗计选牌提示的旧截图",
    "g47_gift_dk_ready": "遗计第2张方块K杀的旧牌面模板",
    "judgment_upper_confirm": "判定窗口的确定键",
    "judgment_upper_cancel": "判定窗口的取消键",
    "mvp": "赛后展示",
    "result_back": "结算返回键",
    "victory": "胜利标记",
}
HAND_SLOT_IN_LABEL = r"(?:第[0-9一二三四五六七八九十]+|首)槽(?:位)?"
HAND_SLOT_ACTION_LABEL = re.compile(
    rf"(选择|点击|使用|展示|把|将|点|选|弃|出|从){HAND_SLOT_IN_LABEL}"
)


def guard_name(key):
    if key in GUARDS:
        return GUARDS[key]
    if match := re.search(r"(?:^fixed_hand_ready_|__ready_slot_)(?:standard|compact|narrow)_(\d+)_(\d+)$", key):
        return f"第{match[1]}/{match[2]}槽可点击"
    if match := re.search(r"raised_(?:hand_)?slot_(?:(?:standard|compact|narrow)_)?(\d+)_(?:of_)?(\d+)$", key):
        return f"第{match[1]}/{match[2]}槽已抬起"
    for part, label in (
        ("harvest_pick_countdown", "五谷选牌红条"),
        ("harvest_response_countdown", "五谷询问红条"),
        ("picker_countdown", "选牌面板红条"),
        ("picker_progress", "选牌面板红条"),
        ("hand_slot_ready", "固定槽位可点击"),
        ("hand_slot_selected", "固定槽位已抬起"),
        ("_cyan", "短技能名"),
        ("unselected", "未选中的目标"), ("selected", "目标或手牌的选中状态"), ("raised", "抬起的手牌"),
        ("ready", "可用的指定手牌"), ("dying", "对应角色的求桃提示"),
        ("prompt", "当前操作提示"), ("title", "当前窗口标题"), ("dead", "指定角色的阵亡标记"),
        ("target", "指定角色位置"), ("option", "技能选项"), ("glow", "选中描边"),
    ):
        if part in key:
            return label
    return "本步骤的画面模板"


def coordinates(point, *, normalized=False):
    x, y = point
    if normalized:
        x, y = min(1919, round(x * 1920)), min(1079, round(y * 1080))
    return f"({x}, {y})"


def preview_input(action):
    def position(point):
        return coordinates(point, normalized=all(0 <= value <= 1 for value in point))

    tap = action.get("tap")
    if control := action.get("fixed_control"):
        return f"点击 {guard_name(control)} · {position(tap)}"
    if isinstance(tap, str):
        return f"点击 {guard_name(tap)}"
    if tap is not None:
        return f"点击 {position(tap)}"
    if swipe := action.get("swipe"):
        start = guard_name(swipe["start"]) if isinstance(swipe["start"], str) else position(swipe["start"])
        return f"拖拽 {start} → {position(swipe['end'])} · {swipe['milliseconds']}毫秒"
    return "识别状态并等待"


def action_display_label(action):
    label = action["label"]
    if (picker := action.get("fixed_picker_slot")) and picker["area"] == "hand":
        return f"{picker['slot']}/{picker['count']} · {label}"
    if picker and picker["area"] == "kirin_mount":
        mount = "+1马" if picker["slot"] == "plus_one" else "−1马"
        return f"麒麟弓 · {mount} · {label}"
    if picker and picker["area"] == "judgment":
        return f"判定区第{picker['slot']}槽 · {label}"
    fixed = action.get("fixed_hand_slot")
    position = fixed or action.get("recorded_hand_slot")
    if not position:
        return label
    slot, count = position.get("slot"), position.get("count")
    if type(slot) is not int or type(count) is not int or not 1 <= slot <= count:
        return label
    label, removed = HAND_SLOT_ACTION_LABEL.subn(
        lambda match: "" if match[1] == "从" else match[1], label, count=1
    )
    if not removed:
        label = re.sub(rf"^{HAND_SLOT_IN_LABEL}", "", label, count=1)
    source = "" if fixed else "录像预核 · "
    return f"{slot}/{count} · {source}{label}"


def milliseconds(value):
    return "" if value is None else f"{value:.0f} ms"


def step_explanation(state, step):
    if state == "waiting":
        if step.get("rescue"):
            reason = "等待本轮响应的红条出现或刷新，再核对可操作状态。"
        elif step.get("judgment") and not step.get("missing"):
            reason = "等待判定红条出现或刷新。"
        else:
            reason = "正在读取游戏画面。"
    else:
        reason = {
            "sent": "已向游戏发送输入，后续步骤会核对画面。",
            "skipped": "客户端已处理这一步，脚本按预置分支跳过触屏。",
            "checked": "画面校验完成。",
            "settled": "客户端已出现结算画面。",
            "timeout": "本步未发送输入，已保留现场。",
            "stopped": "已停止，保留当前画面。",
            "uncertain": "触屏返回异常，需核对当前画面。",
        }.get(state, "等待运行到本步骤。")
    return step.get("message") or reason


class TemplateComparison(ttk.Frame):
    """并排显示参与超时校验的参考区域和实机区域。"""

    def __init__(self, parent, *, height=150):
        super().__init__(parent)
        self.columnconfigure((0, 1), weight=1, uniform="comparison")
        self.sources = None
        self.photos = []
        self.pending = None
        self.highlight = tk.BooleanVar(self)
        self.caption = ttk.Label(self, style="Muted.TLabel", anchor="w")
        self.caption.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 5))
        self.reference_title = tk.StringVar(self, value="参考模板")
        self.canvases = []
        titles = ({"textvariable": self.reference_title}, {"text": "超时时的实机画面"})
        for column, title in enumerate(titles):
            ttk.Label(self, **title).grid(row=1, column=column, sticky="w")
            canvas = tk.Canvas(self, width=1, height=height, background="#182735", highlightthickness=0)
            canvas.grid(row=2, column=column, sticky="nsew", padx=(0, 5) if not column else (5, 0))
            canvas.bind("<Configure>", self.schedule_draw)
            self.canvases.append(canvas)
        self.rowconfigure(2, weight=1)
        ttk.Checkbutton(self, text="在右图标出差异", variable=self.highlight, command=self.schedule_draw).grid(
            row=3, column=0, columnspan=2, sticky="w", pady=(4, 0))

    def show(self, score):
        if score is getattr(self, "score", None):
            return
        self.score = score
        detail = score["comparison"]
        self.reference_title.set("官服实机参考" if detail.get("reference_capture") else "参考模板")
        self.sources = None
        images = []
        try:
            for key in ("reference", "observed"):
                with Image.open(BytesIO(base64.b64decode(detail[key]))) as image:
                    images.append(image.convert("RGB"))
        except (OSError, ValueError, KeyError):
            self.caption.configure(text="无法读取本步骤的对照图")
            for canvas in self.canvases:
                canvas.delete("all")
            return
        reference, observed = images
        if detail.get("cyan_only"):
            mask = ImageChops.difference(_cyan_text_mask(reference), _cyan_text_mask(observed))
        else:
            diff = ImageChops.difference(reference, observed)
            red, green, blue = diff.split()
            mask = ImageChops.lighter(red, ImageChops.lighter(green, blue)).point(lambda value: 190 if value >= 45 else 0)
        marked = Image.composite(Image.new("RGB", observed.size, "#FF4B58"), observed, mask)
        self.sources = reference, observed, marked
        left, top, right, bottom = detail["box"]
        width, height = detail["frame_size"]
        method = "青色字形" if detail.get("cyan_only") else "局部画面"
        self.caption.configure(text=f"{method}差异 {score['distance']:.4f} · 阈值 {score['limit']:.4f}"
                                    f" · 原图 {width}×{height}，比较范围 ({left}, {top})–({right}, {bottom})")
        self.schedule_draw()

    def schedule_draw(self, _event=None):
        if self.pending is None:
            self.pending = self.after_idle(self.draw)

    def draw(self):
        self.pending = None
        if not self.sources:
            return
        reference, observed, marked = self.sources
        self.photos = []
        for canvas, image in zip(self.canvases, (reference, marked if self.highlight.get() else observed)):
            width, height = canvas.winfo_width(), canvas.winfo_height()
            ratio = min(max(1, width - 12) / image.width, max(1, height - 12) / image.height)
            size = max(1, round(image.width * ratio)), max(1, round(image.height * ratio))
            resized = image.resize(size, Image.Resampling.LANCZOS if ratio < 1 else Image.Resampling.NEAREST)
            photo = ImageTk.PhotoImage(resized, master=self)
            self.photos.append(photo)
            canvas.delete("all")
            canvas.create_image(width // 2, height // 2, image=photo)


class Window:
    def __init__(self, root, initial_stage=None, report_path=None, live_directory=None, progress_log=None, *, parent=None, host=None):
        self.root = root
        self.parent = parent if parent is not None else root
        self.host = host
        self.library_width = 224
        self.progress_log = progress_log
        self.events = Queue()
        self.stopped = Event()
        self.worker = None
        self.checked_settings_binding = None
        self.paused_battle = None
        self.started = None
        self.directory = None
        self.report_stamp = None
        self.library_stamp = None
        self.library_pending = False
        self.closing = False
        self.recipes = {}
        self.viewing = None
        self.active_stage = None
        self.action_runs = {}
        self.images = {}
        self.photo = None
        self.comparison_scores = {}
        self.shown_snapshot = None
        self.live_path = live_directory / "live.json" if live_directory is not None else None
        self.live_stamp = None
        self.live = {}
        self.live_frame = None
        self.failure_rows = {}
        self.failure_window = None
        self.claim = tk.BooleanVar(value=True)
        self.client = host.client if host else tk.StringVar(value=AUTO)
        self.device_choice = host.device_choice if host else tk.StringVar(value=AUTO)
        self.device_status = host.device_status if host else tk.StringVar()
        self.restart = tk.BooleanVar(value=True)
        self.reconnect = tk.BooleanVar(value=False)
        self.check_settings = tk.BooleanVar(value=True)
        self.follow = tk.BooleanVar(value=True)
        self.filter = tk.StringVar()
        self.status = tk.StringVar(value="等待运行")
        self.coverage = tk.StringVar()
        self.progress = tk.StringVar(value="账号进度待连接")
        self.clock = tk.StringVar(value="00:00")
        self.average = tk.StringVar(value="—")
        self.eta = tk.StringVar(value="—")
        self.eta_plan = None
        self.estimates = {}
        self.timing_samples = {}
        self.stage_heading = tk.StringVar()
        self.stage_meta = tk.StringVar()
        self.current = tk.StringVar(value="尚未开始运行")
        self.step_heading = tk.StringVar()
        self.stage_time = tk.StringVar(value="")

        if not host:
            root.title("三国杀七步杀助手 · 实机监看" if self.live_path is not None else "三国杀七步杀助手 · 操作窗口")
            root.geometry("1020x720")
            root.minsize(860, 590)
            root.protocol("WM_DELETE_WINDOW", self.close)
        self.build()
        self.load_coverage(initial_stage)
        root.after(5000, self.check_library)
        if report_path is not None:
            self.load_report_preview(report_path)
        if self.live_path is not None:
            self.directory = live_directory
            self.start_button.configure(state="disabled")
            self.single_button.configure(state="disabled")
            self.open_button.configure(state="normal")
            self.status.set("等待实机进度。")
            self.current.set("尚未接收到实机动作")
        elif not host:
            self.refresh_devices()
        root.after(100, self.tick)

    def build_check_styles(self, style):
        self.check_images = []
        for tier, pink, check, outline in (
            ("Primary", "#C93272", "#FFFFFF", "#A83B70"),
            ("Secondary", "#F4AACD", "#74234D", "#AD708F"),
        ):
            boxes = []
            for selected in (False, True):
                image = Image.new("RGBA", (51, 51))
                drawing = ImageDraw.Draw(image)
                drawing.rectangle((3, 3, 47, 47), fill=pink if selected else "#FFFFFF",
                                  outline=outline, width=4)
                if selected:
                    drawing.line(((13, 25), (22, 34), (38, 16)), fill=check, width=6, joint="curve")
                boxes.append(ImageTk.PhotoImage(image.resize((17, 17), Image.Resampling.LANCZOS)))
            self.check_images.extend(boxes)
            element = f"Qibusha{tier}.indicator"
            style.element_create(element, "image", boxes[0], ("selected", boxes[1]), border=0, sticky="")
            style.layout(f"{tier}.TCheckbutton", [
                ("Checkbutton.padding", {"sticky": "nswe", "children": [
                    (element, {"side": "left", "sticky": ""}),
                    ("Checkbutton.focus", {"side": "left", "sticky": "w", "children": [
                        ("Checkbutton.label", {"sticky": "w"}),
                    ]}),
                ]}),
            ])

    def build(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        self.build_check_styles(style)
        style.configure(".", font=("Microsoft YaHei UI", 9), background="#F3F6FA", foreground="#172C43")
        style.configure("Title.TLabel", font=("Microsoft YaHei UI", 16, "bold"))
        style.configure("Section.TLabel", font=("Microsoft YaHei UI", 10, "bold"))
        style.configure("Muted.TLabel", foreground="#50677E")
        style.configure("Accent.TButton", background="#164F9A", foreground="white", padding=(11, 4))
        style.map("Accent.TButton", background=[("active", "#2465B8"), ("disabled", "#9EAEC1")])
        style.configure("Treeview", rowheight=23, background="#FFFFFF", fieldbackground="#FFFFFF")
        style.configure("Treeview.Heading", background="#E5EDF7", font=("Microsoft YaHei UI", 9, "bold"))
        style.map("Treeview", background=[("selected", "#D8E8FC")], foreground=[("selected", "#142E4B")])
        self.root.configure(background="#F3F6FA")

        pane = ttk.Frame(self.parent, padding=(10, 7))
        pane.pack(fill="both", expand=True)
        header = ttk.Frame(pane)
        header.pack(fill="x")
        settings = ttk.Frame(header)
        settings.pack(side="left", fill="x", expand=True)
        elapsed_card(header, (("总用时", self.clock), ("平均每关", self.average), ("预计剩余", self.eta)))
        indicators = ttk.Frame(settings)
        indicators.pack(fill="x", pady=(0, 4))
        ttk.Label(indicators, textvariable=self.coverage, style="Muted.TLabel").pack(side="left")
        ttk.Label(indicators, textvariable=self.progress, style="Muted.TLabel").pack(side="left", padx=10)

        controls = ttk.Frame(settings)
        controls.pack(fill="x")
        self.start_button = ttk.Button(controls, text="开始通关", style="Accent.TButton", command=self.start)
        self.start_button.pack(side="left")
        self.single_button = ttk.Button(controls, text="仅运行所选关", command=self.start_selected, state="disabled")
        self.single_button.pack(side="left", padx=(8, 0))
        self.stop_button = ttk.Button(controls, text="停止并保留现场", state="disabled", command=self.stop)
        self.stop_button.pack(side="left", padx=8)
        self.open_button = ttk.Button(controls, text="打开本次记录", state="disabled", command=self.open_report)
        self.open_button.pack(side="left")
        recovery = ttk.Frame(settings)
        recovery.pack(fill="x", pady=(4, 2))
        options = (
            ("通关后领奖", self.claim, "Primary", None, "全部通关后集中领取七步杀奖励。"),
            ("低内存时恢复模拟器", self.restart, "Primary", None, "内存不足时在本局结算后重启所选模拟器。"),
            ("断线重连", self.reconnect, "Primary", None, "断线或被顶号后尝试用已记住的账号恢复。关闭时停止运行。"),
            ("运行前检查游戏设置", self.check_settings, "Secondary", self.invalidate_settings_check,
             "首次运行时核对自动操作、背景和牌面。同一局保留现场后继续时复用已检查的设置。"),
        )
        for label, variable, tier, command, hint in options:
            control = ttk.Checkbutton(recovery, text=label, variable=variable, command=command,
                                      style=f"{tier}.TCheckbutton")
            describe(control, hint).pack(side="left", padx=(0, 7))
        self.library_toggle = ttk.Button(recovery, text="收起关卡总览", command=self.toggle_library)
        self.library_toggle.pack(side="left", padx=(4, 0))
        if not self.host:
            binding = ttk.Frame(pane)
            binding.pack(fill="x", pady=(3, 4))
            ttk.Label(binding, text="模拟器").pack(side="left")
            self.device_selector = ttk.Combobox(binding, textvariable=self.device_choice,
                                                state="readonly", width=10, values=(AUTO, "雷电", "MuMu"))
            self.device_selector.pack(side="left", padx=(5, 8))
            describe(self.device_selector, "自动识别已打开三国杀的模拟器。指定后可启动对应的模拟器。")
            ttk.Label(binding, text="客户端").pack(side="left")
            self.client_selector = ttk.Combobox(binding, state="readonly", width=10,
                                               values=(AUTO, *CLIENTS), textvariable=self.client)
            self.client_selector.pack(side="left", padx=(5, 8))
            describe(self.client_selector, "自动识别当前三国杀渠道，也可以指定官方版、九游或 OPPO。")
            self.device_refresh_button = ttk.Button(binding, text="刷新设备", command=self.refresh_devices)
            self.device_refresh_button.pack(side="left")
            ttk.Label(binding, textvariable=self.device_status, style="Muted.TLabel").pack(side="left", padx=8)
        ttk.Label(pane, textvariable=self.status, wraplength=970, anchor="w", style="Muted.TLabel").pack(
            fill="x", pady=(3, 6),
        )

        body = self.body = ttk.Frame(pane)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, minsize=self.library_width)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)
        library = self.library_panel = ttk.Frame(body, padding=(0, 0, 8, 0))
        library.grid(row=0, column=0, sticky="nsew")
        ttk.Label(library, text="关卡总览", style="Section.TLabel").pack(anchor="w")
        search = ttk.Frame(library)
        search.pack(fill="x", pady=(6, 8))
        ttk.Label(search, text="关号或名称").pack(side="left")
        ttk.Entry(search, textvariable=self.filter, width=12).pack(side="left", fill="x", expand=True, padx=(7, 0))
        self.library = self.make_tree(library, (
            ("stage", "关号", 38), ("title", "关卡", 111), ("estimate", "预估秒", 55),
        ), expand_column="title")
        self.library.bind("<<TreeviewSelect>>", self.select_stage)
        self.filter.trace_add("write", lambda *_: self.refresh_library())

        board = ttk.Frame(body)
        board.grid(row=0, column=1, sticky="nsew")
        stage_bar = ttk.Frame(board)
        stage_bar.pack(fill="x")
        ttk.Label(stage_bar, textvariable=self.stage_heading, style="Section.TLabel").pack(side="left")
        ttk.Label(stage_bar, textvariable=self.stage_meta, style="Muted.TLabel").pack(side="left", padx=10)
        follow = ttk.Checkbutton(stage_bar, text="跟随当前关卡", variable=self.follow, command=self.show_current,
                                 style="Secondary.TCheckbutton")
        describe(follow, "自动显示正在运行的关卡和步骤。关闭后可自行浏览其他关卡。").pack(side="right")
        ttk.Label(board, textvariable=self.current, anchor="w", style="Muted.TLabel").pack(fill="x", pady=(5, 7))
        results = ttk.Frame(board)
        results.pack(side="bottom", fill="x")
        summary_bar = ttk.Frame(results)
        summary_bar.pack(fill="x", pady=(4, 5))
        ttk.Label(summary_bar, text="本次关卡记录", style="Section.TLabel").pack(side="left")
        ttk.Label(summary_bar, textvariable=self.stage_time, style="Muted.TLabel").pack(side="right")
        self.table = self.make_tree(results, (
            ("stage", "关号", 44), ("title", "名称", 123), ("state", "结果", 138), ("seconds", "用时（秒）", 78),
        ), expand_column="title", height=2, expand=False)
        self.table.bind("<<TreeviewSelect>>", self.select_report_stage)
        self.steps = self.make_tree(board, (
            ("step", "步骤", 43), ("action", "操作", 228), ("state", "状态", 73),
            ("elapsed", "画面等待", 70), ("interval", "助手间隔", 70),
        ), expand_column="action", height=5)
        for key, tint in (("waiting", "#FFF4DA"), ("sent", "#E8F6EF"), ("timeout", "#FCE9E9"),
                          ("uncertain", "#FCE9E9"), ("skipped", "#EFF2F7"), ("settled", "#E8F6EF")):
            self.steps.tag_configure(key, background=tint)
        self.steps.bind("<<TreeviewSelect>>", lambda *_: self.show_step())

        detail = ttk.Frame(board, padding=(0, 10, 0, 6))
        detail.pack(fill="x")
        detail.columnconfigure(0, weight=1)
        detail_header = ttk.Frame(detail)
        detail_header.grid(row=0, column=0, sticky="ew")
        self.step_title = ttk.Label(detail_header, textvariable=self.step_heading, style="Section.TLabel")
        self.step_title.pack(side="left", fill="x", expand=True)
        self.copy_button = ttk.Button(detail_header, text="复制步骤详情", command=self.copy_step)
        self.copy_button.pack(side="right", padx=(8, 0))
        detail_text = ttk.Frame(detail)
        detail_text.grid(row=1, column=0, sticky="nsew", pady=(6, 0))
        self.details = tk.Text(detail_text, height=6, wrap="word", padx=9, pady=8, borderwidth=0,
                               background="#FFFFFF", foreground="#223A54", font=("Microsoft YaHei UI", 9),
                               state="disabled")
        scroll = ttk.Scrollbar(detail_text, command=self.details.yview)
        self.details.configure(yscrollcommand=scroll.set)
        self.details.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        detail_header.bind("<Configure>", self.wrap_step_title)
        self.frame_preview = ttk.Label(detail)
        self.frame_preview.grid(row=0, column=1, rowspan=2, sticky="ne", padx=(10, 0))
        self.frame_preview.grid_remove()
        self.frame_caption = ttk.Label(detail, style="Muted.TLabel")
        self.frame_caption.grid(row=2, column=1, sticky="ne", padx=(10, 0))
        self.frame_caption.grid_remove()

        self.comparison_panel = ttk.Frame(board, padding=(0, 2, 0, 4))
        options = ttk.Frame(self.comparison_panel)
        options.pack(fill="x", pady=(0, 5))
        ttk.Label(options, text="未匹配区域", style="Section.TLabel").pack(side="left")
        self.comparison_picker = ttk.Combobox(options, state="readonly", width=34)
        self.comparison_picker.pack(side="left", fill="x", expand=True, padx=8)
        self.comparison_picker.bind("<<ComboboxSelected>>", lambda *_: self.show_comparison())
        ttk.Button(options, text="放大对照", command=lambda: self.show_comparison(enlarge=True)).pack(side="right")
        self.comparison = TemplateComparison(self.comparison_panel)
        self.comparison.pack(fill="both", expand=True)

        self.set_details("选择任意关卡和步骤，可查看点击点位与画面条件。")

    def toggle_library(self):
        visible = self.library_panel.winfo_manager() == "grid"
        if visible:
            self.library_panel.grid_remove()
        else:
            self.library_panel.grid()
        self.body.columnconfigure(0, minsize=0 if visible else self.library_width)
        self.library_toggle.configure(text="展开关卡总览" if visible else "收起关卡总览")

    @staticmethod
    def make_tree(parent, columns, *, expand_column, height=9, expand=True):
        container = ttk.Frame(parent)
        container.pack(fill="both" if expand else "x", expand=expand)
        tree = ttk.Treeview(container, columns=tuple(row[0] for row in columns), show="headings",
                            height=height, selectmode="browse")
        for key, label, width in columns:
            tree.heading(key, text=label, anchor="w" if key == expand_column else "center")
            tree.column(key, width=width, stretch=key == expand_column, anchor="w" if key == expand_column else "center")
        bar = ttk.Scrollbar(container, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=bar.set)
        tree.pack(side="left", fill="both", expand=True)
        bar.pack(side="right", fill="y")
        return tree

    def load_coverage(self, initial_stage):
        try:
            stamp = self.catalog_stamp()
            _, recipes = configure()
            total = read_json(DATA / "source_index.json")["stage_count"]
        except (ValueError, OSError) as error:
            self.start_button.configure(state="disabled")
            self.status.set(str(error))
            return
        self.apply_coverage(recipes, total, stamp, initial_stage)

    def apply_coverage(self, recipes, total, stamp, initial_stage):
        self.recipes = recipes
        timing_path = DATA / "stage_durations.json"
        try:
            self.timing_samples = read_json(timing_path).get("stages", {})
        except (OSError, ValueError):
            pass
        self.estimates = stage_estimates(recipes, self.timing_samples)
        self.library_stamp = stamp
        self.coverage.set(f"已编入 {len(recipes)}/{total} 关")
        self.refresh_library()
        if self.progress_log is not None:
            self.progress_log.write_text(f"{os.getpid()}\n{self.coverage.get()}\n", encoding="utf-8")
        chosen = initial_stage if initial_stage in self.recipes else min(self.recipes, default=None)
        if chosen is not None:
            self.display_stage(chosen)

    @staticmethod
    def catalog_stamp():
        files = [DATA / name for name in ("source_index.json", "rehearsed.json", "hand_slots.json", "stage_durations.json",
                                          "profile.json", "entry_ui.json")]
        files.extend(sorted((DATA / "recipes").glob("*.json")))
        return tuple((path.name, path.stat().st_mtime_ns) for path in files if path.is_file())

    def check_library(self):
        if self.closing:
            return
        if not self.library_pending:
            self.library_pending = True
            Thread(target=self.read_library, args=(self.library_stamp,), daemon=True).start()
        self.root.after(5000, self.check_library)

    def read_library(self, previous_stamp):
        update = None
        try:
            stamp = self.catalog_stamp()
            if stamp != previous_stamp:
                _, recipes = configure()
                total = read_json(DATA / "source_index.json")["stage_count"]
                update = recipes, total, stamp
        except (ValueError, OSError):
            # 发布中的文件可能短暂被替换，保留已加载的配方，下一轮再读。
            pass
        self.events.put(("coverage", update))

    def refresh_library(self):
        searched = self.filter.get().strip().casefold()
        self.library.delete(*self.library.get_children())
        for stage, recipe in sorted(self.recipes.items()):
            if searched and (not str(stage).startswith(searched) if searched.isdecimal()
                             else searched not in recipe.title.casefold()):
                continue
            estimate = f"{self.estimates[stage]:.0f}" if str(stage) in self.timing_samples else f"约{self.estimates[stage]:.0f}"
            self.library.insert("", "end", iid=str(stage), values=(stage, recipe.title, estimate))
        if self.viewing is not None and self.library.exists(str(self.viewing)):
            self.library.selection_set(str(self.viewing))

    def select_stage(self, _event=None):
        selection = self.library.selection()
        if selection and self.viewing != int(selection[0]):
            self.follow.set(False)
            self.display_stage(int(selection[0]))

    def select_report_stage(self, _event=None):
        selection = self.table.selection()
        if selection and int(selection[0]) in self.recipes:
            self.follow.set(False)
            self.display_stage(int(selection[0]))

    def show_current(self):
        if self.follow.get() and self.active_stage in self.recipes:
            self.display_stage(self.active_stage)

    def read_failures(self):
        self.events.put(("failures", load_failures(ROOT / "runs")))

    def show_failures(self):
        if self.failure_window is not None and self.failure_window.winfo_exists():
            self.failure_window.lift()
            return
        window = self.failure_window = tk.Toplevel(self.root)
        Thread(target=self.read_failures, daemon=True).start()
        window.title("七步杀历史异常记录")
        window.geometry("1000x630")
        window.minsize(790, 540)
        body = ttk.Frame(window, padding=14)
        body.pack(fill="both", expand=True)
        bar = ttk.Frame(body)
        bar.pack(fill="x", pady=(0, 8))
        filter_value = tk.StringVar(value="待处理优先")
        choice = ttk.Combobox(bar, textvariable=filter_value, state="readonly", width=13,
                              values=("待处理优先", "全部", "待复核", "后续已通过", "中断"))
        choice.pack(side="left")
        count = ttk.Label(bar)
        count.pack(side="left", padx=10)
        rows = self.make_tree(body, (
            ("stage", "关号", 55), ("title", "关名", 110), ("status", "最新复核状态", 116),
            ("failures", "失败次数", 76), ("interruptions", "中断次数", 76),
            ("time", "最近异常时间", 146), ("action", "当时卡住的步骤", 294),
        ), expand_column="action", height=9)
        detail = tk.Text(body, height=8, wrap="word", padx=9, pady=8, state="disabled")
        detail.pack(fill="x", pady=(10, 6))
        links = ttk.Frame(body)
        links.pack(fill="x")

        def chosen():
            selected = rows.selection()
            return self.failure_rows.get(int(selected[0])) if selected else None

        def open_attachment(name):
            row = chosen()
            if row and row.get(name):
                try:
                    os.startfile(row[name])
                except OSError:
                    pass

        open_report = ttk.Button(links, text="打开异常报告", command=lambda: open_attachment("report_path"))
        open_report.pack(side="left")
        open_image = ttk.Button(links, text="打开当时画面", command=lambda: open_attachment("screenshot_path"))
        open_image.pack(side="left", padx=8)
        open_cleared = ttk.Button(links, text="打开后续通关报告",
                                  command=lambda: open_attachment("cleared_report_path"))
        open_cleared.pack(side="left")

        def show_detail(_event=None):
            row = chosen()
            detail.configure(state="normal")
            detail.delete("1.0", "end")
            if row:
                lines = [f"第{row['stage']}关 · {row['title']} · {row['status']}",
                         f"历史累计  失败 {row['count']} 次 · 中断 {row.get('interruption_count', 0)} 次"]
                if row.get("cleared_report_path"):
                    lines.append("最近一次异常之后已有实机通关报告。")
                if row.get("action"):
                    lines.append(f"卡点  {row['action']}")
                lines.append(f"当时原因  {row.get('detail') or '报告未记录具体原因'}")
                if row.get("timestamp_source") == "run_started":
                    lines.append("列表时间来自该次运行的启动时间。")
                if missing := row.get("missing"):
                    lines.append("未匹配  " + "、".join(f"{guard_name(key)}（{key}）" for key in missing))
                detail.insert("1.0", "\n".join(lines))
            detail.configure(state="disabled")
            open_report.configure(state="normal" if row and row.get("report_path") else "disabled")
            open_image.configure(state="normal" if row and row.get("screenshot_path") else "disabled")
            open_cleared.configure(state="normal" if row and row.get("cleared_report_path") else "disabled")

        def refresh(_event=None):
            rows.delete(*rows.get_children())
            selection = filter_value.get()
            all_rows = list(self.failure_rows.values())
            counts = {status: sum(row["status"] == status for row in all_rows)
                      for status in ("待复核", "中断", "后续已通过")}
            values = [row for row in all_rows if selection in ("待处理优先", "全部", row["status"])]
            if selection == "待处理优先":
                values.sort(key=lambda row: row["status"] == "后续已通过")
            count.configure(text=f"显示 {len(values)} 关 · 待复核 {counts['待复核']} · 中断 {counts['中断']}"
                                 f" · 后续已通过 {counts['后续已通过']}")
            for row in values:
                stamp = str(row.get("timestamp") or "").replace("T", " ")[:19]
                rows.insert("", "end", iid=str(row["stage"]),
                            values=(row["stage"], row["title"], row["status"], row["count"],
                                    row.get("interruption_count", 0), stamp, row.get("action") or ""))
            items = rows.get_children()
            if items:
                rows.selection_set(items[0])
            show_detail()

        self.refresh_failures_window = refresh
        choice.bind("<<ComboboxSelected>>", refresh)
        rows.bind("<<TreeviewSelect>>", show_detail)
        ttk.Button(links, text="重新读取日志", command=lambda: Thread(
            target=self.read_failures, daemon=True,
        ).start()).pack(side="right")
        refresh()

    def actions_for(self, stage):
        preset = self.recipes[stage].actions
        if self.live and stage == self.live.get("stage"):
            running = self.live["actions"]
            if len(running) != len(preset):
                return running
            return [
                {**action, "recorded_hand_slot": source["recorded_hand_slot"]}
                if (action["label"] == source["label"] and source.get("recorded_hand_slot")
                    and not (action.get("fixed_hand_slot") or action.get("recorded_hand_slot")))
                else action
                for action, source in zip(running, preset)
            ]
        return preset

    def display_stage(self, stage):
        self.viewing = stage
        recipe = self.recipes[stage]
        key = str(stage)
        if self.library.exists(key):
            self.library.selection_set(key)
            self.library.see(key)
        self.stage_heading.set(f"第{stage}关  {recipe.title}")
        actions = self.actions_for(stage)
        live = bool(self.live and stage == self.live.get("stage"))
        skill_label = f" · 技能库 {'、'.join(recipe.skills)}" if recipe.skills else ""
        self.stage_meta.set(f"{len(actions)} 步{skill_label}")
        self.single_button.configure(state="normal" if self.can_start() else "disabled")
        self.steps.delete(*self.steps.get_children())
        start = self.live.get("start_index", 1) if live else 1
        for index, action in enumerate(actions, 1):
            state = "续跑前" if index < start else "待执行"
            self.steps.insert("", "end", iid=str(index), values=(index, action_display_label(action), state, "", ""))
        for index, state in self.action_runs.get(stage, {}).items():
            self.render_step(index, state)
        current = self.action_runs.get(stage, {})
        if actions:
            index = max(current, default=min(start, len(actions)))
            self.steps.selection_set(str(index))
            self.steps.see(str(index))
            if index <= 6:
                self.steps.yview_moveto(0)
            self.show_step()

    def load_report_preview(self, report_path):
        try:
            report = read_json(report_path)
        except (ValueError, OSError) as error:
            self.status.set(str(error))
            return
        self.directory = report_path.parent
        self.open_button.configure(state="normal")
        for row in report.get("stages", []):
            stage = row["stage"]
            recipe = self.recipes.get(stage)
            if recipe is None:
                continue
            details = self.action_runs.setdefault(stage, {})
            positions = {action["capture"]: index for index, action in enumerate(recipe.actions, 1) if action.get("capture")}
            for offset, timing in enumerate(row.get("battle_timing", {}).get("actions", ()), 1):
                index = positions.get(timing.get("capture"))
                if index is None:
                    label = timing.get("label")
                    if offset <= len(recipe.actions) and recipe.actions[offset - 1]["label"] == label:
                        index = offset
                    else:
                        matches = [i for i, action in enumerate(recipe.actions, 1) if action["label"] == label]
                        if len(matches) != 1:
                            continue
                        index = matches[0]
                state = "checked"
                if timing.get("skipped"):
                    state = "skipped"
                elif timing.get("ended_before_input"):
                    state = "settled"
                elif timing.get("blocking_conditions"):
                    state = "timeout"
                elif timing.get("input"):
                    state = "sent"
                missing = tuple(dict.fromkeys(
                    key for group in timing.get("guard_diagnostics", {}).get("expect", ()) for key in group
                ))
                details[index] = {"state": state, "elapsed_ms": timing.get("validation_wait_ms"),
                                  "interval_ms": timing.get("input_interval_ms"),
                                  "assistant_interval_ms": timing.get("assistant_interval_ms"),
                                  "client_wait_ms": timing.get("client_wait_ms"),
                                  "previous_input_duration_ms": timing.get("previous_input_duration_ms"),
                                  "assistant_after_input_ms": timing.get("assistant_after_input_ms"),
                                  "input_ms": timing.get("input_duration_ms"),
                                  "missing": missing or timing.get("blocking_conditions"),
                                  "failed_templates": timing.get("failed_templates", {}),
                                  "auxiliary_missing": timing.get("auxiliary_missing"),
                                  "settle_ms": timing.get("applied_settle_ms"),
                                  "countdown": timing.get("response_countdown", {}).get("at_timeout")}
                details[index].update({key: timing[key] for key in ("frame_checks", "capture_ms", "guard_ms") if key in timing})
                if timing.get("input_points"):
                    details[index].update(operation=timing["input"], points=timing["input_points"],
                                          trigger=("rescue_countdown" if timing.get("rescue_countdown") else
                                                   timing.get("judgment_trigger", timing.get("execution_source"))))
        if report.get("held_stage") in self.recipes:
            self.active_stage = report["held_stage"]
            matched = self.action_runs.get(self.active_stage, {})
            name = report.get("held_screenshot") or f"stage_{self.active_stage:03d}_last.png"
            if matched:
                try:
                    with Image.open(self.directory / Path(name).name) as saved:
                        screenshot = saved.convert("RGB")
                    screenshot.thumbnail((270, 152))
                    self.images[self.active_stage, max(matched)] = screenshot
                except OSError:
                    pass
            self.display_stage(self.active_stage)
        elif self.viewing in self.action_runs:
            self.display_stage(self.viewing)
            self.current.set(f"第{self.viewing}关 · 已载入实机步骤记录")
        self.status.set("已打开实机记录供核对，当前没有运行任务。")
        self.update_table()

    def on_step(self, event):
        if self.active_stage not in self.recipes:
            return
        index = event["index"]
        actions = self.actions_for(self.active_stage)
        if not 1 <= index <= len(actions) or event["state"] not in STATES:
            return
        steps = self.action_runs.setdefault(self.active_stage, {})
        snapshot = event.pop("frame", None)
        if snapshot is not None:
            # 每步只保留诊断缩略图，运行线程继续按原帧校验。
            snapshot = snapshot.copy()
            snapshot.thumbnail((270, 152))
            self.images[self.active_stage, index] = snapshot
        if previous := steps.get(index):
            event = {**(previous if event["state"] == "waiting" else {}), **event}
        steps[index] = event
        label = action_display_label(actions[index - 1])
        self.current.set(f"当前 第{self.active_stage}关 · 第{index}步 · {STATES[event['state']]} · {label}")
        if self.viewing != self.active_stage:
            return
        self.render_step(index, event)
        if self.follow.get():
            self.steps.selection_set(str(index))
            self.steps.see(str(index))
        if self.steps.selection() == (str(index),):
            self.show_step()

    def render_step(self, index, event):
        key = str(index)
        if not self.steps.exists(key):
            return
        label = action_display_label(self.actions_for(self.viewing)[index - 1])
        state = event["state"]
        self.steps.item(key, values=(index, label, STATES[state], milliseconds(event.get("elapsed_ms")),
                                     milliseconds(event.get("assistant_interval_ms"))), tags=(state,))

    def wrap_step_title(self, event):
        # 允许长操作在较窄窗口里换行。
        self.step_title.configure(wraplength=max(220, event.width - self.copy_button.winfo_reqwidth() - 10))

    def update_comparisons(self, scores):
        available = {key: score for key, score in scores.items() if score.get("comparison")}
        if not available:
            if self.comparison_scores:
                self.comparison_panel.pack_forget()
                self.comparison_scores = {}
                self.steps.configure(height=5)
                self.details.configure(height=6)
                self.table.configure(height=2)
            return
        if available != self.comparison_scores:
            self.comparison_scores = available
            labels = [f"{guard_name(key)} · {key}" for key in available]
            self.comparison_picker.configure(values=labels)
            self.comparison_picker.current(0)
        if not self.comparison_panel.winfo_manager():
            self.comparison_panel.pack(fill="x")
            self.steps.configure(height=3)
            self.details.configure(height=4)
            self.table.configure(height=1)
        self.show_comparison()

    def show_comparison(self, *, enlarge=False):
        index = self.comparison_picker.current()
        if not 0 <= index < len(self.comparison_scores):
            return
        key, score = list(self.comparison_scores.items())[index]
        if not enlarge:
            self.comparison.show(score)
            return
        dialog = tk.Toplevel(self.root)
        dialog.title(f"第{self.viewing}关 · {self.step_heading.get()} · {guard_name(key)}")
        dialog.transient(self.root)
        dialog.geometry(f"{min(1400, self.root.winfo_screenwidth() - 80)}x470")
        dialog.minsize(660, 300)
        dialog.bind("<Escape>", lambda *_: dialog.destroy())
        viewer = TemplateComparison(dialog, height=300)
        viewer.pack(fill="both", expand=True, padx=16, pady=12)
        viewer.show(score)

    def show_step(self):
        picked = self.steps.selection()
        if not picked or self.viewing not in self.recipes:
            return
        index = int(picked[0])
        action = self.actions_for(self.viewing)[index - 1]
        state = self.action_runs.get(self.viewing, {}).get(index, {})
        self.step_heading.set(f"{index}  {action_display_label(action)}")
        lines = [step_explanation(state.get("state"), state), f"预置输入  {preview_input(action)}"]
        if position := action.get("fixed_hand_slot"):
            lines.append(f"固定槽位  {position['slot']}/{position['count']}")
        elif position := action.get("fixed_picker_slot"):
            if position["area"] == "hand":
                lines.append(f"选牌面板手牌区  {position['slot']}/{position['count']}")
            elif position["area"] == "judgment":
                lines.append(f"选牌面板判定区  第{position['slot']}槽")
            else:
                gear = {"weapon": "武器", "armor": "防具", "plus_one": "+1马", "minus_one": "−1马"}
                panel = "麒麟弓坐骑区" if position["area"] == "kirin_mount" else "装备区"
                lines.append(f"{panel}  {gear[position['slot']]}")
        elif position := action.get("recorded_hand_slot"):
            count, slot = position["count"], position["slot"]
            if count is not None and slot is not None:
                lines.append(f"预核槽位  {slot}/{count} · 从左第{slot}张 · {position['card']} · {position['players']}人")
            else:
                lines.append(f"预核牌面  {position['card']} · 手牌槽位待复核")
            if count is not None and count > 6:
                names = {"standard": "标准压叠", "compact": "紧凑压叠", "narrow": "窄幅压叠"}
                layout = names.get(position.get("layout"), "实机布局待复核")
                lines.append(f"手牌布局  {layout}")
            if note := position.get("note"):
                lines.append(f"预核备注  {note}")
        if state.get("operation") == "tap":
            lines.append(f"实际输入  点击 {coordinates(state['points'][0])}")
        elif state.get("operation") == "swipe":
            start, end, duration = state["points"]
            lines.append(f"实际输入  拖拽 {coordinates(start)} → {coordinates(end)} · {duration}毫秒")
        if state.get("input_ms") is not None:
            source = {"countdown": "红条触发", "rescue_countdown": "红条触发",
                      "slot_geometry": "固定槽位", "local_card": "局部牌面补充"}.get(state.get("trigger"))
            lines.append(f"发送用时 {milliseconds(state['input_ms'])}" + (f" · {source}" if source else ""))
        if state.get("interval_ms") is not None:
            interval = f"相邻输入总间隔 {milliseconds(state['interval_ms'])}"
            if state.get("client_wait_ms") is not None:
                interval += f" · 扣除客户端等待 {milliseconds(state['client_wait_ms'])}"
            lines.append(interval)
        if state.get("assistant_after_input_ms") is not None:
            lines.append(f"上一笔发送 {milliseconds(state['previous_input_duration_ms'])} · "
                         f"发送结束后助手耗时 {milliseconds(state['assistant_after_input_ms'])}")
        if state.get("settle_ms"):
            lines.append(f"输入后预留过场 {milliseconds(state['settle_ms'])}")
        if state.get("frame_checks"):
            lines.append(f"轮询 {state['frame_checks']} 帧 · 截屏 {milliseconds(state['capture_ms'])}"
                         f" · 校验 {milliseconds(state['guard_ms'])}")
        template_scores = state.get("failed_templates") or {}
        if missing := state.get("missing"):
            heading = "超时原因" if state.get("state") == "timeout" else "正在等待"
            for key in missing:
                reason = f"{guard_name(key)}未匹配（{key}）"
                if score := template_scores.get(key):
                    reason += f"，画面差异 {score['distance']:.4f}，阈值 {score['limit']:.4f}"
                    if score.get("comparison"):
                        reason += "，可在下方查看对照图"
                lines.append(f"{heading}  {reason}")
        if countdown := state.get("countdown"):
            suffix = "，仍在等上述条件" if missing and not action.get("rescue_countdown") else ""
            lines.append(f"红条已识别 · {countdown.get('fill_percent', 0)}%{suffix}")
        if action.get("auxiliary"):
            names = dict.fromkeys("手牌状态截图" if any(part in key for part in ("raised", "ready", "lifting"))
                                  else guard_name(key) for key in action["auxiliary"])
            lines.append("辅助截图（可选）  " + "、".join(names))
        if auxiliary_missing := state.get("auxiliary_missing"):
            lines.append("辅助模板未匹配，本步已发送  " + "、".join(auxiliary_missing))
        if state.get("state") in (None, "waiting", "timeout"):
            if action.get("rescue_countdown"):
                condition = "新一轮红条 + 可用取消键" if action["rescue_countdown"] == "next" else "红条出现 + 可用取消键"
                lines.append("执行条件  " + condition)
            else:
                groups = [action.get("expect", []), *_guard_variants(action.get("expect_any"))]
                groups = [list(dict.fromkeys(guard_name(name) for name in group)) for group in groups]
                lines.append("执行条件  " + "  或  ".join(" + ".join(group) for group in groups))
        self.set_details("\n".join(lines))
        self.update_comparisons(template_scores)
        live_frame = self.live.get("stage") in (None, self.viewing) and self.live_frame is not None
        snapshot = self.live_frame if live_frame else self.images.get((self.viewing, index))
        if snapshot is not None:
            compact = bool(self.comparison_scores)
            if (self.shown_snapshot is None or self.shown_snapshot[0] is not snapshot
                    or self.shown_snapshot[1] != compact):
                self.shown_snapshot = (snapshot, compact)
                preview = snapshot.copy()
                if compact:
                    preview.thumbnail((230, 130), Image.Resampling.LANCZOS)
                self.photo = ImageTk.PhotoImage(preview, master=self.root)
                self.frame_preview.configure(image=self.photo)
            self.frame_preview.grid()
            if live_frame:
                frame_time = (self.live.get("frame_time") or "")[11:23]
                frame_index = self.live.get("frame_index")
                context = f"第{frame_index}步观察" if frame_index else "实机最新画面"
                self.frame_caption.configure(text=f"{context}  {frame_time}")
                self.frame_caption.grid()
            else:
                self.frame_caption.grid_remove()
        else:
            self.frame_preview.configure(image="")
            self.frame_preview.grid_remove()
            self.frame_caption.grid_remove()
            self.photo = None
            self.shown_snapshot = None

    def set_details(self, content):
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        self.details.insert("1.0", content)
        self.details.configure(state="disabled")

    def copy_step(self):
        if self.steps.selection():
            content = "\n".join((self.stage_heading.get(), self.step_heading.get(),
                                  self.details.get("1.0", "end-1c")))
            self.root.clipboard_clear()
            self.root.clipboard_append(content)

    def start_selected(self):
        if self.viewing is not None:
            self.start(self.viewing)

    def can_start(self):
        return not self.worker and not (self.host and self.host.owner) and bool(self.recipes) and (
            self.live_path is None or self.live.get("phase") in LIVE_TERMINAL_PHASES
        )

    def invalidate_settings_check(self):
        self.checked_settings_binding = None

    def refresh_devices(self):
        self.device_refresh_button.configure(state="disabled")
        self.device_status.set("正在查询在线设备")

        def discover():
            try:
                emulators = installed_emulators()
                summary = "已找到 " + "、".join(emulators) if emulators else "未找到雷电或 MuMu"
            except DeviceError as error:
                summary = str(error)
            self.events.put(("devices", summary))

        Thread(target=discover, daemon=True).start()

    def start(self, stage=None):
        if not self.can_start():
            return
        if self.live_path is not None:
            self.live_path = None
            self.live_frame = None
            self.live.clear()
            self.root.title("三国杀七步杀助手 · 操作窗口")
        if self.host and not self.host.acquire("七步杀", self.stop):
            return
        self.stopped.clear()
        self.clock.set("00:00")
        self.started = time.monotonic()
        self.directory = None
        self.report_stamp = None
        self.active_stage = None
        self.action_runs.clear()
        self.images.clear()
        self.progress.set("账号进度待连接")
        self.stage_time.set("")
        self.average.set("—")
        self.eta_plan = None
        self.eta.set("—")
        self.current.set("正在定位关卡")
        self.status.set("正在识别七步杀关卡列表")
        self.follow.set(True)
        if self.viewing is not None:
            self.display_stage(self.viewing)
        self.start_button.configure(state="disabled")
        self.single_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        if not self.host:
            self.client_selector.configure(state="disabled")
            self.device_selector.configure(state="disabled")
            self.device_refresh_button.configure(state="disabled")
        self.status.set("正在连接所选模拟器和客户端")
        self.open_button.configure(state="disabled")
        self.table.delete(*self.table.get_children())
        self.worker = Thread(
            target=self.run, args=(stage, self.claim.get(), self.restart.get(), self.reconnect.get(),
                                   self.check_settings.get(), self.client.get(), self.device_choice.get()),
            daemon=True,
        )
        self.worker.start()

    def stop(self):
        self.stopped.set()
        self.status.set("正在停止，保留当前游戏画面。")
        self.stop_button.configure(state="disabled")

    def run(self, stage, claim, restart, reconnect, check_settings, client_name, emulator_name):
        try:
            with exclusive_run(ROOT / "runs"):
                self.run_bound(stage, claim, restart, reconnect, check_settings, client_name, emulator_name)
        except Stopped:
            self.events.put(("status", "已停止"))
        except Exception as error:
            self.events.put(("incident", diagnose(error, mode="七步杀", emulator=emulator_name,
                                                   step=f"第 {stage} 关" if stage else None)))
        finally:
            self.events.put(("done", None))

    def run_bound(self, stage, claim, restart, reconnect, check_settings, client_name, emulator_name):
        wait = device_wait(self.stopped)
        connection, package = bind_client(emulator_name, client_name, wait)
        emulator = connection.emulator
        client = next(name for name, value in CLIENTS.items() if value == package)
        self.events.put(("binding", f"{emulator.name} · {client}"))
        notify = lambda message: self.events.put(("status", message))
        session = ClientSession(package, client, reconnect)
        locators, recipes = configure()
        apply_game_profile = settings_profile_applier() if check_settings else None
        if not check_settings:
            self.checked_settings_binding = None
        titles = load_titles(DATA, recipes)
        replay = None
        recovery = None
        if restart:
            if emulator.name == "雷电":
                recovery = LocalLDPlayer(self.stopped, adb=emulator.adb, serial=connection.serial,
                                         package=package, reconnect=reconnect)
            else:
                recovery = MuMuRecovery(emulator, package, wait,
                                        lambda game, settled: LocalLDPlayer._wait_game_entry(
                                            game, None, settled_stage=settled, allow_relogin=reconnect,
                                        ))

        def make_game():
            nonlocal replay
            active = connect_running(emulator)
            if active is None:
                raise DeviceTransportError(f"{emulator.name}已离线")
            device = Device(emulator.adb, active.serial, package=package, transport_id=active.transport_id)
            replay = Replay(device, WindowsOcr(), self.stopped, notify=notify, reconnect=reconnect,
                            observe=lambda step: self.events.put(("step", step)))
            return Game(replay, locators, titles=titles, allow_battle_exit=False)

        def settings_binding(game):
            device = game.replay.device
            return emulator.name, device.serial, device.package, device.boot_id

        def apply_profile(game):
            self.checked_settings_binding = None
            apply_game_profile(game)
            self.checked_settings_binding = settings_binding(game)
            report.info["settings_boot_id"] = game.replay.device.boot_id

        report = Report(ROOT / "runs", started_clock=self.started)
        report.info["target_device"] = {"emulator": emulator.name, "serial": connection.serial, "package": package}
        report.info["reconnect_enabled"] = reconnect
        report.info["settings_check_enabled"] = check_settings
        report.save()
        self.events.put(("directory", report.directory))
        try:
            run(
                None, recipes, report, stage=stage, limit=1 if stage is not None else None,
                claim=claim and stage is None, notify=notify, make_game=make_game, recovery=recovery,
                apply_profile=apply_profile if check_settings else None,
                settings_valid=lambda game: self.checked_settings_binding == settings_binding(game),
                paused_battle=lambda game: (
                    self.paused_battle if self.paused_battle and
                    self.paused_battle["binding"] == settings_binding(game) else None
                ),
                session=session, on_stage_started=lambda number: self.events.put(("stage", number)),
                hold_on_failure=True,
            )
            self.paused_battle = None
            if saved := report.info.get("paused_battle"):
                active = replay.device
                self.paused_battle = {
                    **saved, "binding": (emulator.name, active.serial, active.package, active.boot_id),
                    "actions": recipes[saved["stage"]].actions,
                }
            phase = report.info["phase"]
            if phase in ("held_at_stage", "incomplete_scan"):
                held = report.info.get("held_stage")
                detail = report.rows.get(held, {}).get("detail") or "未确认全部关卡"
                item = diagnose(detail, mode="七步杀", emulator=emulator.name,
                                code="SGS-301" if held else "SGS-302", step=f"第 {held} 关" if held else None)
                report.info["diagnostic"] = item
                report.save()
                self.events.put(("incident", item))
        except Exception as error:
            report.info["diagnostic"] = diagnose(error, mode="七步杀", emulator=emulator.name,
                                                 step=f"第 {stage} 关" if stage else None)
            report.save()
            if not isinstance(error, (HostMemoryPressure, LoginRequired)) and replay is not None and replay.last_screen:
                replay.last_screen.frame.image.save(report.directory / "last_screen.png")
            raise
        finally:
            if replay is not None:
                replay.device.close()

    def tick(self):
        try:
            for _ in range(180):
                action, value = self.events.get_nowait()
                if action == "directory":
                    self.directory = value
                    self.open_button.configure(state="normal")
                elif action == "status":
                    text = re.sub(r"^总耗时 [\d.]+ 秒，", "", value)
                    self.status.set(text)
                elif action == "incident":
                    if self.host:
                        self.host.note_incident(value)
                    else:
                        record_diagnostic(value)
                    self.status.set(format_diagnostic(value).splitlines()[0])
                elif action == "devices":
                    if not self.worker:
                        self.device_status.set(value)
                        self.device_refresh_button.configure(state="normal")
                elif action == "binding":
                    self.device_status.set(value)
                elif action == "stage":
                    self.active_stage = value
                    self.action_runs[value] = {}
                    self.images.clear()
                    self.current.set(f"正在进入第{value}关并核对关号")
                    self.show_current()
                elif action == "step":
                    self.on_step(value)
                elif action == "coverage":
                    self.library_pending = False
                    if value is not None:
                        self.apply_coverage(*value, self.viewing)
                elif action == "failures":
                    self.failure_rows = {row["stage"]: row for row in value}
                    if self.failure_window is not None and self.failure_window.winfo_exists():
                        self.refresh_failures_window()
                elif action == "done":
                    self.worker = None
                    self.start_button.configure(state="normal")
                    self.single_button.configure(state="normal" if self.viewing else "disabled")
                    self.stop_button.configure(state="disabled")
                    if self.host:
                        self.host.release("七步杀")
                    else:
                        self.client_selector.configure(state="readonly")
                        self.device_selector.configure(state="readonly")
                        self.device_refresh_button.configure(state="normal")
                    self.update_table()
        except Empty:
            pass
        if self.started is not None and self.worker:
            self.clock.set(duration_text(time.monotonic() - self.started))
        self.update_live()
        self.update_table()
        if self.eta_plan is not None:
            seconds = remaining_seconds(self.eta_plan, self.estimates, time.time())
            self.eta.set(duration_text(seconds))
        if self.closing and self.worker is None:
            self.root.destroy()
        else:
            self.root.after(100, self.tick)

    def update_live(self):
        if self.live_path is None:
            return
        try:
            stamp = self.live_path.stat().st_mtime_ns
            if stamp == self.live_stamp:
                return
            live = read_json(self.live_path)
            if live.get("schema") != 1:
                return
        except (OSError, ValueError):
            return
        self.live_stamp = stamp
        previous, self.live = self.live, live
        if live.get("run_id") != previous.get("run_id"):
            self.directory = self.live_path.parent
            if report_directory := live.get("report_directory"):
                directory = Path(report_directory).resolve()
                if directory.is_relative_to((ROOT / "runs").resolve()):
                    self.directory = directory
            self.report_stamp = None
            self.table.delete(*self.table.get_children())
            self.average.set("—")
            self.stage_time.set("")
            self.eta_plan = None
            self.eta.set("—")
        phase = live["phase"]
        self.start_button.configure(state="normal" if self.can_start() else "disabled")
        self.single_button.configure(state="normal" if self.viewing and self.can_start() else "disabled")
        message = live.get("message") or ""
        updated = (live.get("updated_at") or "")[11:19]
        self.status.set(" · ".join(filter(None, (LIVE_PHASES.get(phase, phase), message, updated))))
        if (elapsed := live.get("elapsed_seconds")) is not None:
            self.clock.set(duration_text(elapsed))
        if progress := live.get("progress"):
            self.progress.set(f"账号通关 {progress['cleared']} / {progress['total']} 关")
        stage = live.get("stage")
        changed_plan = (live.get("run_id"), stage, live.get("stage_revision")) != (
            previous.get("run_id"), previous.get("stage"), previous.get("stage_revision"),
        )
        if changed_plan:
            self.live_frame = None
        if changed_plan or live.get("frame_time") != previous.get("frame_time"):
            frame = live.get("frame")
            if frame:
                try:
                    with Image.open(BytesIO(base64.b64decode(frame))) as image:
                        self.live_frame = image.convert("RGB")
                    self.live_frame.thumbnail((405, 228))
                except (OSError, ValueError):
                    self.live_frame = None
        if stage not in self.recipes:
            self.active_stage = None
            self.current.set("等待进入关卡，步骤区保留当前预览")
            self.show_step()
            return
        if changed_plan:
            self.active_stage = stage
            self.action_runs[stage] = {}
            self.current.set(f"实机第{stage}关 · 从第{live.get('start_index', 1)}步开始")
            if self.follow.get() or self.viewing == stage:
                self.display_stage(stage)
        prior_steps = {} if changed_plan else previous.get("steps", {})
        for key, step in live.get("steps", {}).items():
            if step != prior_steps.get(key):
                self.on_step(dict(step))
        if self.viewing == stage and self.live_frame is not None:
            self.show_step()

    def update_table(self):
        if self.directory is None:
            return
        path = self.directory / "report.json"
        try:
            stamp = path.stat().st_mtime_ns
            if stamp == self.report_stamp:
                if not self.worker and self.started is not None:
                    self.clock.set(duration_text(self.finished_elapsed))
                return
            result = read_json(path)
        except (OSError, ValueError):
            return
        self.report_stamp = stamp
        self.eta_plan = result.get("estimated_run") if result.get("phase") == "running" else None
        if self.eta_plan is None:
            self.eta.set("—")
        self.finished_elapsed = result["elapsed_seconds"]
        progress = result["ending_progress"] or result["starting_progress"]
        if progress:
            added = 0 if result["ending_progress"] else result["counts"]["cleared"]
            self.progress.set(f"账号通关 {progress['cleared']} / {progress['total']} 关")
            if not result["ending_progress"] and added:
                self.progress.set(f"账号通关 {progress['cleared'] + added} / {progress['total']} 关")
        if (seconds := result.get("recorded_stage_seconds")) is not None:
            self.stage_time.set(f"已记录关卡用时 {seconds:.1f} 秒")
        completed = [row["seconds"] for row in result["stages"]
                     if row["status"] == "cleared" and row["seconds"] is not None]
        self.average.set(duration_text(sum(completed) / len(completed) if completed else None))
        statuses = {
            "cleared": "已通关", "no_recipe": "跳过 · 缺少可执行解法", "failed": "异常",
            "deferred": "延后 · 等待手动设置", "interrupted": "已停止", "unconfirmed": "进行中",
        }
        for row in result["stages"]:
            key = str(row["stage"])
            status = "运行中断 · 待重试" if row.get("retry_after_recovery") else statuses.get(row["status"], row["status"])
            if row["stage"] == result.get("held_stage"):
                status = "保留现场 · 待校对"
            values = (row["stage"], row["title"], status, row["seconds"] if row["seconds"] is not None else "")
            if self.table.exists(key):
                self.table.item(key, values=values)
            else:
                self.table.insert("", "end", iid=key, values=values)
                self.table.see(key)
            if not self.live_path and row["stage"] == self.active_stage and status != "进行中":
                self.current.set(f"第{key}关 · {status}" + (f" · {row['detail']}" if row["detail"] else ""))
        if not self.worker:
            self.clock.set(duration_text(self.finished_elapsed))

    def open_report(self):
        if self.directory:
            os.startfile(self.directory)

    def close(self):
        self.closing = True
        self.stopped.set()
        if self.worker is None:
            self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-stage", type=positive, help="打开后预览指定关卡")
    parser.add_argument("--report", type=Path, help="打开一次已保存的实机报告供核对")
    parser.add_argument("--follow-run", type=Path, help="实时跟随指定实机运行目录")
    parser.add_argument("--progress-log", type=Path, help="记录当前窗口显示的配方库进度")
    parser.add_argument("--show-failures", action="store_true", help="启动时显示历史失败")
    run_mode = parser.add_mutually_exclusive_group()
    run_mode.add_argument("--run-stage", type=positive, help="启动窗口并执行指定关的预置解法")
    run_mode.add_argument("--run", action="store_true", help="启动窗口并依次执行未通关关卡")
    parser.add_argument("--emulator", choices=(AUTO, "雷电", "MuMu"), default=AUTO, help="初始模拟器")
    parser.add_argument("--client", choices=(AUTO, *CLIENTS), default=AUTO, help="初始客户端")
    parser.add_argument("--reconnect", action="store_true", help="启用断线重连")
    parser.add_argument("--skip-settings", action="store_true", help="沿用现有游戏设置")
    args = parser.parse_args()
    if args.follow_run is not None and (args.report is not None or args.run_stage is not None or args.run):
        parser.error("--follow-run 需单独使用，支持通过 --preview-stage 指定初始关卡")
    root = tk.Tk()
    window = Window(root, initial_stage=args.run_stage or args.preview_stage, report_path=args.report,
                    live_directory=args.follow_run, progress_log=args.progress_log)
    window.device_choice.set(args.emulator)
    window.client.set(args.client)
    window.reconnect.set(args.reconnect)
    window.check_settings.set(not args.skip_settings)
    if args.show_failures:
        root.after(150, window.show_failures)
    if args.run_stage is not None:
        if args.run_stage not in window.recipes:
            parser.error(f"第{args.run_stage}关没有已内置的解法")
        root.after(150, lambda: window.start(args.run_stage))
    elif args.run:
        root.after(150, window.start)
    root.mainloop()


if __name__ == "__main__":
    main()
