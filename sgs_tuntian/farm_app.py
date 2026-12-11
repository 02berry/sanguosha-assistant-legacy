"""运行三国杀屯田助手，提供限次试跑、连续运行、仅识别与停止入口。"""

from __future__ import annotations

import argparse
import base64
import ctypes
import hashlib
import logging
import os
import sys
from contextlib import contextmanager, nullcontext
from ctypes import wintypes as wt
from functools import lru_cache
from logging.handlers import RotatingFileHandler
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread, Timer

from capture import CaptureError, Emulator, FarmTarget, OPPO_PACKAGE, TargetMismatch, _signature
from shortcuts import DesktopShortcuts, VK_F8, VK_F9
from farm_release import APP_VERSION


APP_DIR = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
APP_TITLE = f"三国杀屯田助手 V{APP_VERSION} 后台版"
LOG_PATH = APP_DIR / "logs" / "屯田助手.log"
OBSERVE = "读取当前地图"
SMOKE = "当前视角试跑一轮"
CONTINUOUS = "当前视角连续"
WHEAT_FARM = "纯刷小麦（全田）"
COMPREHENSIVE = "综合经营（升级与设施）"
CONTINUOUS_TASKS = ("wheat_farm", "farm_all")
SERVICES = {
    "布告栏交付与领奖": "bulletin",
    "全田播种＋工坊畜养": "fill_farm",
    "工坊巡检": "workshop",
    "畜养巡检": "livestock",
    "驿站收装与领奖": "station",
    "果园播收": "orchard",
    "商城每日免费品": "daily_shop",
}
SCREEN_NAMES = {
    "map": "屯田地图",
    "seed": "播种工具",
    "sickle": "收割工具",
    "warehouse": "仓库",
    "warehouse_selected": "仓库入口",
    "warehouse_upgrade": "仓库升级",
    "book_notice": "书帖提示",
    "idle_disconnect": "挂机断线",
    "level_up": "屯田升级奖励",
    "sale": "出售确认",
    "full": "仓库已满",
}
BG, SURFACE = "#edf1ed", "#ffffff"
HEADER, INK, MUTED = "#19362d", "#20362e", "#50685d"
ACCENT, BOLD_ACCENT = "#24654c", "#194e39"
BORDER, PREVIEW = "#d7e2d8", "#e3ebe4"
FONT = "Microsoft YaHei UI"


def configure_log(path=None):
    logger = logging.getLogger("tuntian")
    if logger.handlers:
        return logger
    local = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    path = Path(path).resolve() if path is not None else LOG_PATH
    for destination in (path, local / "SanguoshaTuntian" / "屯田助手.log"):
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            handler = RotatingFileHandler(
                destination, maxBytes=1024 * 1024, backupCount=2, encoding="utf-8",
            )
            break
        except OSError:
            if destination != path:
                raise
    handler.setFormatter(logging.Formatter(f"%(asctime)s  [V{APP_VERSION}] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


@contextmanager
def named_instance(name):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = _signature(kernel, "CreateMutexW", wt.HANDLE, wt.LPVOID, wt.BOOL, wt.LPCWSTR)
    close = _signature(kernel, "CloseHandle", wt.BOOL, wt.HANDLE)
    ctypes.set_last_error(0)
    handle = create(None, False, name)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        yield ctypes.get_last_error() != 183  # ERROR_ALREADY_EXISTS
    finally:
        close(handle)


@contextmanager
def active_game_control(log):
    """只在发触摸的运行期间互斥，并阻止 Windows 因闲置而休眠。"""
    with named_instance(r"Local\SanguoshaTuntianController") as acquired:
        if not acquired:
            raise RuntimeError("另一份屯田助手已在运行，请先停止它。")
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        execution_state = _signature(kernel, "SetThreadExecutionState", wt.DWORD, wt.DWORD)
        continuous = 0x80000000  # ES_CONTINUOUS
        awake = execution_state(continuous | 0x00000001)  # ES_SYSTEM_REQUIRED
        if not awake:
            log("Windows 未接受防休眠请求，按当前电源设置运行。")
        try:
            yield
        finally:
            if awake:
                execution_state(continuous)


def capture_preview(emulator, stop):
    from farm_vision import FarmVision

    for attempt in range(7):
        try:
            frame = emulator.frame().copy()
            break
        except CaptureError:
            if attempt == 6:
                raise
            if stop.wait(0.3):
                return None
    view = FarmVision().inspect(frame)
    return render_preview(frame, view)


@lru_cache(maxsize=1)
def _preview_vision():
    from farm_vision import FarmVision

    return FarmVision()


def render_preview(frame, view):
    import cv2

    preview_source = frame
    frame = frame.copy()
    for groups, color in ((view.ready, (45, 171, 239)), (view.growing, (82, 177, 45)),
                          (view.empty, (221, 121, 47))):
        for point in groups:
            cv2.circle(frame, point, 7, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, point, 5, color, -1, cv2.LINE_AA)
    warehouse = view.controls.get("warehouse")
    if warehouse:
        x, y = warehouse
        cv2.rectangle(frame, (x - 11, y - 11), (x + 11, y + 11), (255, 255, 255), 3)
        cv2.rectangle(frame, (x - 11, y - 11), (x + 11, y + 11), (150, 61, 144), 2)
    frame = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)
    encoded, png = cv2.imencode(".png", frame)
    if not encoded:
        raise RuntimeError("当前画面无法生成预览。")
    title = SCREEN_NAMES.get(view.screen, "正在识别")
    detail = (
        f"成熟 {len(view.ready)}　生长中 {len(view.growing)}　空地 {len(view.empty)}"
        f"　仓库{'已识别' if warehouse else '未识别'}"
        if view.screen == "map" else "回到屯田地图后可以查看地块与仓库位置。"
    )
    if view.screen == "unknown":
        from farm_bulletin import inspect_bulletin
        # 设施有自己的状态识别器，预览沿用巡检里面的图标和栏位定义。
        from farm_workshop import inspect_workshop
        from farm_station import station_state
        from farm_livestock import inspect_pen
        original = preview_source
        board = inspect_bulletin(original, detail=False)
        workshop = inspect_workshop(original) if board is None else None
        if board:
            title = "布告栏"
            detail = f"{sum(item.state == 'ready' for item in board.tasks)} 张任务可交付"
        elif workshop:
            title = "工坊"
            detail = f"待收 {len(workshop.products)} 盘　队列空格 {len(workshop.boxes)} 个"
        elif station_state(original):
            title, detail = "驿站", "正在核对任务与装车状态。"
        else:
            pen = inspect_pen(_preview_vision(), original)
            if pen:
                title = {"sheep": "羊圈", "horse": "马厩", "chicken": "鸡舍"}.get(pen.key[0], "畜养")
                detail = f"可收 {len(pen.ready)} 格　待喂 {len(pen.bowls)} 碗　饲料 {pen.stock if pen.stock is not None else '待读取'}"
    return base64.b64encode(png.tobytes()).decode("ascii"), title, detail


def run_job(stop, log, *, cycles, observe_only, adb_path=None, task=None, preview=None, auto_entry=False,
            counts=None, telemetry_db=None, field_trace=None, field_evidence_dir=None, feedback=None,
            capture_android=False, background_run=False, target=None, pass_status=None, pass_states=None,
            leave_after=False):
    from farm_logic import _Stopped
    from farm_recovery_actions import ManualReconnectRequired, ReconnectStarted, RecoveryActions

    if stop.is_set():
        return
    with nullcontext() if observe_only else active_game_control(log):
        attempts = 0
        recovery_actions = RecoveryActions()
        service_history = {} if task in CONTINUOUS_TASKS else None
        watchdog = None
        if (service_history is not None and auto_entry and not observe_only
                and (target is None or target.backend == "ldplayer")):
            from farm_watchdog import RecoveryWatchdog

            watchdog = RecoveryWatchdog(adb_path, background_run=background_run, binding=target)
        while not stop.is_set():
            try:
                return _run_connected(stop, log, cycles=cycles, observe_only=observe_only,
                                      adb_path=adb_path, task=task, preview=preview,
                                      auto_entry=auto_entry, recovering=attempts > 0,
                                      service_history=service_history, counts=counts, watchdog=watchdog,
                                      recovery_actions=recovery_actions, telemetry_db=telemetry_db,
                                      field_trace=field_trace, field_evidence_dir=field_evidence_dir, feedback=feedback,
                                      capture_android=capture_android, background_run=background_run, target=target,
                                      pass_status=pass_status, pass_states=pass_states, leave_after=leave_after)
            except _Stopped:
                return
            except ManualReconnectRequired as error:
                raise RuntimeError(str(error)) from error
            except ReconnectStarted:
                # 链路恢复后以新会话重读画面，丢弃旧工具条和地块坐标。
                attempts = max(1, attempts)
                if stop.wait(3):
                    return
            except (RuntimeError, OSError) as error:
                if task not in CONTINUOUS_TASKS:
                    raise
                attempts += 1
                if watchdog is not None:
                    try:
                        if watchdog.recover(stop, log, error, attempts):
                            attempts = 0
                            continue
                    except (RuntimeError, OSError) as recovery_error:
                        log(f"雷电恢复尚未完成。{recovery_error}")
                delay = min(60, 4 * attempts)
                log(f"本轮已释放触点，{delay}秒后重新识别并恢复。{error}")
                if stop.wait(delay):
                    return


def _run_connected(stop, log, *, cycles, observe_only, adb_path, task, preview, auto_entry, recovering,
                   service_history=None, counts=None, watchdog=None, recovery_actions=None,
                   telemetry_db=None, field_trace=None, field_evidence_dir=None, feedback=None,
                   capture_android=False, background_run=False, target=None, pass_status=None, pass_states=None,
                   leave_after=False):
    emulator = Emulator(adb_path=adb_path, read_only=observe_only, capture_android=capture_android,
                        background_run=background_run, target=target)
    try:
        if target is not None and target.profile is not None and target.profile.account:
            emulator.account_profile = target.profile
        emulator.auto_entry = auto_entry and not observe_only
        emulator.recovery_actions = recovery_actions
        if watchdog is not None:
            watchdog.bind(emulator)
            emulator.watchdog = watchdog
        emulator.on_crop_counts = counts
        emulator.on_pass_status = pass_status
        emulator.on_pass_states = pass_states
        log(emulator.description)
        if preview is not None and not observe_only:
            emulator.on_farm_frame = lambda frame, view: preview(render_preview(frame, view))
        if recovering or task is not None:
            from farm_recovery import restore_session
            from farm_growth import growth_scene
            try:
                growth_ready = False
                if task == "farm_all" and (target is None or not target.verify_layout):
                    from farm_vision import FarmVision

                    vision = FarmVision()
                    for delay in (0, .27, .42):
                        if stop.wait(delay):
                            return
                        frame = emulator.frame()
                        first_view = vision.inspect(frame)
                        growth_ready = growth_scene(frame, first_view, vision)
                        if growth_ready or first_view.screen == "map":
                            break
                    emulator.growth_ready = growth_ready
                if not growth_ready:
                    restore_session(emulator, stop, log, allow_entry=auto_entry)
            except RuntimeError as error:
                from farm_watchdog import FrozenGame

                if not auto_entry or isinstance(error, FrozenGame):
                    raise
                from farm_entry import ensure_tuntian

                if not ensure_tuntian(emulator, stop, log, startup_timeout=35):
                    return
        elif auto_entry and not observe_only:
            from farm_entry import ensure_tuntian

            if not ensure_tuntian(emulator, stop, log):
                return
        from farm_target_profile import use_profile, verify_mature_map

        profile = (verify_mature_map(emulator, stop, log, target)
                   if target is not None and target.verify_layout and not observe_only else None)
        if profile is not None and field_trace is None:
            field_trace = profile.folder / "field_trace_v22.jsonl"
        if observe_only and preview is not None:
            data = capture_preview(emulator, stop)
            if data is not None:
                preview(data)
                log(f"{data[1]} · {data[2]}")
        elif task in ("daily_enter_map", "daily_pass_status", "daily_pass_claim"):
            from farm_logic import FarmSession
            from farm_pass import sync_passes

            session = FarmSession(emulator, stop, log)
            view = session.expect(lambda current: current.screen == "map", "未确认屯田主地图。", timeout=5)
            if task != "daily_enter_map":
                sync_passes(session, view, claim=task == "daily_pass_claim", force_check=True)
        elif task is not None:
            from farm_services import run_service

            with use_profile(profile):
                run_service(emulator, stop, log, task, service_history=service_history, telemetry_db=telemetry_db,
                            field_trace=field_trace, field_evidence_dir=field_evidence_dir, feedback=feedback)
        else:
            from farm_logic import run

            with use_profile(profile):
                run(emulator, stop, log, cycles=cycles, observe_only=observe_only)
        if leave_after and not stop.is_set():
            from farm_logic import FarmSession

            session = FarmSession(emulator, stop, log)
            if session.inspect().screen == "map":
                point = session.vision._find(session.last_frame, "map_back", (883, 11, 951, 67), .85)
                if not point:
                    log("未确认屯田地图返回按钮，保留当前画面。")
                else:
                    session.tap(point)
    finally:
        try:
            emulator.touch_up()
        except CaptureError as error:
            log(f"释放触点时连接报告异常。{error}")
        finally:
            emulator.close()


def run_console(args, logger):
    stop = Event()

    def log(message):
        logger.info(message)
        print(message, flush=True)

    log(f"日志保存于 {logger.handlers[0].baseFilename}")
    feedback = None
    if args.field_feedback_dir is not None:
        from farm_v23_feedback import RoundSampler

        feedback = RoundSampler(args.field_feedback_dir, log)
    limiter = None
    if args.session_seconds:
        def time_limit():
            log(f"达到本次{args.session_seconds}秒运行时限，结束当前控制。")
            stop.set()

        limiter = Timer(args.session_seconds, time_limit)
        limiter.daemon = True
        limiter.start()

    def listen_for_stop():
        user = ctypes.WinDLL("user32", use_last_error=True)
        key_state = _signature(user, "GetAsyncKeyState", ctypes.c_short, ctypes.c_int)
        previous = bool(key_state(VK_F9) & 0x8000)
        while not stop.wait(.04):
            down = bool(key_state(VK_F9) & 0x8000)
            if down and not previous:
                log("收到F9停止信号。")
                stop.set()
                return
            previous = down

    if not args.observe:
        Thread(target=listen_for_stop, daemon=True).start()
    try:
        run_job(
            stop,
            log,
            cycles=args.cycles,
            observe_only=args.observe,
            adb_path=args.adb,
            task=args.task,
            auto_entry=args.auto_entry,
            telemetry_db=args.telemetry_db,
            field_trace=args.field_trace,
            field_evidence_dir=args.field_evidence_dir,
            feedback=feedback,
            capture_android=args.capture_android,
            background_run=args.background,
            target=make_target(args.ld_index, args.game_package, args.emulator),
        )
    except KeyboardInterrupt:
        stop.set()
        log("已停止。")
    except (RuntimeError, OSError, TargetMismatch) as error:
        log(f"已停止。{error}")
        return 1
    except Exception as error:
        logger.exception("程序运行异常")
        log(f"已停止。{error}")
        return 1
    finally:
        stop.set()
        if limiter is not None:
            limiter.cancel()
        if feedback is not None:
            try:
                feedback.finish()
            except (ValueError, RuntimeError, OSError) as error:
                logger.exception("取样整理失败")
                log(f"取样整理失败。{error}")
    return 0


def check_runtime(logger):
    """校验打包后的运行依赖和快速触摸资源，全程不连接模拟器。"""
    try:
        from tkinter import Tk
        from windows_capture import WindowsCapture

        import json
        from farm_atlas import Atlas
        from farm_entry import EntryVision
        from farm_field_layout import FieldAtlas, regions
        from farm_native_raster import _scaled
        from farm_station import _cargo_assets
        from farm_world_ledger import WorldLedger
        from farm_fields import _PLOTS
        from farm_harvest import harvest_batch
        from farm_calendar_reward import _template as calendar_template
        from farm_interruptions import REQUIRED_TEMPLATES, _template
        from farm_bulletin import _board_digits, run_bulletin
        from farm_bulletin_value import value_policy, verified_sale_prices
        from farm_capacity import land_capacity
        from farm_v22_demand import live_production_usage
        from farm_livestock import run_livestock
        from farm_native_ocr import OcrEngine, available as crop_ocr_available
        from farm_orchard import run_orchard
        from farm_orchard_shop import _asset as shop_asset
        from farm_orchard_sowing import run_orchard_sowing
        from farm_workshop import run_workshop
        from farm_inventory import _glyphs
        from farm_logic import run
        from farm_mumu import active_instance
        from farm_pass import _template as pass_template, sync_passes
        from farm_telemetry import Telemetry, export_csv
        from farm_v2_supply import inventory_policy
        from farm_rounds import run_rounds
        from farm_services import run_service
        from farm_vision import FarmVision
        from touch import _SERVER_SHA256, _VERSION

        if not all(callable(item) for item in (Tk, WindowsCapture, run, run_service, run_rounds, Telemetry, export_csv,
                                               harvest_batch, run_livestock, run_orchard, run_orchard_sowing,
                                               run_workshop, run_bulletin, live_production_usage,
                                               active_instance, sync_passes)):
            raise RuntimeError("屯田运行模块缺失。")
        inventory_policy()
        value_policy()
        if len(verified_sale_prices()) < 6 or not all(_board_digits("reward").values()):
            raise RuntimeError("布告报价或奖励数字资源不完整。")
        if sum(section["total"] for section in land_capacity().values()) != 158:
            raise RuntimeError("账号产能与地图登记未对齐。")
        if OcrEngine is None:
            raise RuntimeError("作物品名 OCR 运行模块缺失。")
        logger.info("Windows 中文作物识别已加载" if crop_ocr_available()
                    else "当前系统未加载 Windows 中文识别语言")
        assets = Path(__file__).with_name("assets")
        jar = assets / f"scrcpy-server-v{_VERSION}"
        if hashlib.sha256(jar.read_bytes()).hexdigest() != _SERVER_SHA256:
            raise RuntimeError("快速触摸组件校验失败。")
        templates = FarmVision().templates
        if not templates or any(image is None for image in templates.values()):
            raise RuntimeError("屯田识别资源缺失或无法解析。")
        if any(pass_template(name) is None for name in (
            "entry", "week", "month", "claimed", "sickle", "seed_label", "seed_check", "seed_dot",
        )):
            raise RuntimeError("周卡月卡与一键播收识别资源缺失。")
        zones = json.loads(_PLOTS.read_text(encoding="utf-8"))
        if any(not zones.get(zone) for zone in ("upper", "strip", "lower")):
            raise RuntimeError("三区地块标定缺失。")
        if not Atlas().references or not FieldAtlas().references:
            raise RuntimeError("屯田地图参考帧缺失。")
        if [len(region.plots) for region in regions()] != [96, 37] or len(WorldLedger().geometry) != 158:
            raise RuntimeError("V2世界田格登记数量与验收布局不一致。")
        if any(_scaled(name, .65) is None for name in (
            "ordinary_sickle", "peach_seed", "dragon_seed", "horse_bottle", "horse_pen_title",
            "ctl_map_station", "ctl_map_bulletin", "ctl_board_refresh",
            "seed_wheat", "seed_rice", "seed_soy", "seed_cane", "seed_corn", "seed_pumpkin",
        )):
            raise RuntimeError("透明原图识别模板不完整。")
        if any(shop_asset(f"orchard_daily_{name}") is None for name in (
            "free_word", "speed_free_word", "confirm_free", "confirm_limit_one", "speed_confirm"
        )):
            raise RuntimeError("商城每日免费品识别资源缺失。")
        cargo, counts = _cargo_assets()
        if not cargo or not counts or any(image is None for _, image in counts):
            raise RuntimeError("驿站货物图集不完整。")
        if not EntryVision().templates:
            raise RuntimeError("活动入口识别资源缺失。")
        if any(
            _template(name) is None
            for name in REQUIRED_TEMPLATES
        ):
            raise RuntimeError("挂机断线或升级奖励识别资源缺失。")
        if any(calendar_template(name) is None for name in ("icon", "caption")):
            raise RuntimeError("四时册历识别资源缺失。")
        if any(not all(_glyphs(style).values()) for style in ("stock", "flat")):
            raise RuntimeError("仓库数字识别资源不完整。")
    except Exception:
        logger.exception("运行包自检失败")
        return 1
    logger.info("运行包自检通过")
    return 0


class FarmApp:
    def __init__(self, root, logger, adb_path, *, auto_entry=False, capture_android=False, background_run=True,
                 field_trace=None, field_evidence_dir=None, ld_index=None, game_package=None, backend="ldplayer",
                 job_runner=run_job, embedded=False):
        import tkinter as tk
        from tkinter import ttk

        self.root = root
        self.logger = logger
        self.job_runner = job_runner
        self.embedded = embedded
        self.adb_path = adb_path
        self.capture_android = capture_android
        self.field_trace = field_trace
        self.field_evidence_dir = field_evidence_dir
        self.events = Queue()
        self.stop = None
        self.closing = False
        self.mode = tk.StringVar(value=COMPREHENSIVE)
        self.service = tk.StringVar(value=next(iter(SERVICES)))
        self.auto_entry = tk.BooleanVar(value=auto_entry)
        self.background_run = tk.BooleanVar(value=background_run)
        self.ld_index = ld_index
        self.game_package = game_package
        self.backend = backend
        self.last_control_target = None
        self.target_label = tk.StringVar()
        self.update_target_label()
        self.stage = tk.StringVar(value="在指定模拟器中打开屯田，或勾选从大厅自动进入。")
        self.crop_summary = tk.StringVar(value="")
        self.pass_summary = tk.StringVar(value="")
        self.crop_counts = [0, 0]
        self.map_name = tk.StringVar(value="地图预览")
        self.map_detail = tk.StringVar(value="查看当前地图并核对田块和仓库。")
        self.map_legend = tk.StringVar(value="")
        self.preview_photo = None
        if not embedded:
            root.title(APP_TITLE)
            root.geometry("920x704")
        root.configure(background=BG)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        self.configure_theme(ttk.Style(root))

        header = tk.Frame(root, background=HEADER, padx=22, pady=15)
        header.grid(row=0, column=0, sticky="ew")
        tk.Label(
            header, text=APP_TITLE, font=(FONT, 19, "bold"),
            background=HEADER, foreground="#ffffff",
        ).pack(side="left")
        self.badge = tk.Label(
            header, text="待机", font=(FONT, 10, "bold"), padx=9, pady=3,
            background="#dce9de", foreground=HEADER,
        )
        self.badge.pack(side="right")

        content = tk.Frame(root, background=BG, padx=18, pady=14)
        content.grid(row=1, column=0, sticky="nsew")
        content.columnconfigure(0, weight=1, minsize=512)
        content.columnconfigure(1, weight=1, minsize=268)
        content.rowconfigure(1, weight=1)
        self.build_preview(content)
        self.build_controls(content)
        self.build_report(content)
        root.update_idletasks()
        if not embedded:
            root.minsize(max(850, root.winfo_reqwidth()), root.winfo_reqheight())

        self.shortcuts = DesktopShortcuts(self.emit, allowed=self.allow_hotkey,
                                          consume=lambda key: not self.specified_target())
        root.bind("<F8>", lambda event: self.start_run() if self.specified_target() else None)
        if not embedded and not self.shortcuts.install():
            self.display("全局快捷键不可用，可以使用界面上的开始和停止按钮。")
        root.after(55, self.poll)

    @staticmethod
    def configure_theme(style):
        style.theme_use("clam")
        style.configure("TButton", background="#ecf2ed", foreground=INK,
                        bordercolor=BORDER, font=(FONT, 10), padding=(8, 5))
        style.map("TButton", background=[("active", "#dce8dd"), ("disabled", "#f0f3ef")],
                  foreground=[("disabled", "#7a8b81")])
        style.configure("Primary.TButton", background=ACCENT, foreground="#ffffff",
                        bordercolor=ACCENT, font=(FONT, 10, "bold"))
        style.map(
            "Primary.TButton", background=[("disabled", "#d9e3da"), ("active", BOLD_ACCENT)],
            foreground=[("disabled", "#657b6b")],
        )
        style.configure("TCombobox", fieldbackground=SURFACE, foreground=INK,
                        bordercolor=BORDER, background="#ecf2ed", padding=(5, 4), font=(FONT, 10))
        style.map("TCombobox", fieldbackground=[("readonly", SURFACE), ("disabled", "#edf1ed")])

    @staticmethod
    def card(parent, **kwargs):
        import tkinter as tk

        return tk.Frame(parent, background=SURFACE, highlightthickness=1,
                        highlightbackground=BORDER, padx=13, pady=10, **kwargs)

    def build_preview(self, content):
        import tkinter as tk
        from tkinter import ttk

        card = self.card(content)
        card.grid(row=0, column=0, sticky="nsew", padx=(0, 12), pady=(0, 12))
        top = tk.Frame(card, background=SURFACE)
        top.pack(fill="x", pady=(0, 7))
        tk.Label(top, textvariable=self.map_name, background=SURFACE, foreground=INK,
                 font=(FONT, 12, "bold")).pack(side="left")
        self.preview_button = ttk.Button(top, text="查看当前地图", command=self.start_preview)
        self.preview_button.pack(side="right")
        self.preview_canvas = tk.Canvas(card, width=480, height=270, background=PREVIEW, highlightthickness=0)
        self.preview_canvas.pack()
        self.preview_canvas.create_text(
            240, 135, text="尚未读取模拟器画面", fill=MUTED, font=(FONT, 12),
        )
        tk.Label(card, textvariable=self.map_detail, background=SURFACE, foreground=MUTED,
                 font=(FONT, 9)).pack(anchor="w", pady=(8, 0))
        tk.Label(card, textvariable=self.map_legend, background=SURFACE, foreground=MUTED,
                 font=(FONT, 9)).pack(anchor="w")

    def build_controls(self, content):
        import tkinter as tk
        from tkinter import ttk

        card = self.card(content)
        card.grid(row=0, column=1, sticky="nsew", pady=(0, 12))
        card.columnconfigure(0, weight=1)

        tk.Label(card, text="持续运行", background=SURFACE, foreground=INK,
                 font=(FONT, 12, "bold")).grid(row=0, column=0, sticky="w", pady=(2, 7))
        self.mode_control = ttk.Combobox(
            card, textvariable=self.mode, state="readonly", values=(WHEAT_FARM, COMPREHENSIVE), width=22,
        )
        self.mode_control.grid(row=1, column=0, sticky="ew")
        buttons = tk.Frame(card, background=SURFACE)
        buttons.grid(row=2, column=0, sticky="ew", pady=(6, 11))
        buttons.columnconfigure((0, 1), weight=1)
        self.start_button = ttk.Button(
            buttons, text="开始  F8", style="Primary.TButton", command=self.start_run,
        )
        self.start_button.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.stop_button = ttk.Button(buttons, text="停止  F9", command=self.stop_run, state="disabled")
        self.stop_button.grid(row=0, column=1, sticky="ew")

        ttk.Separator(card).grid(row=3, column=0, sticky="ew", pady=(2, 10))
        tk.Label(card, text="单次任务", background=SURFACE, foreground=INK,
                 font=(FONT, 12, "bold")).grid(row=4, column=0, sticky="w", pady=(0, 6))
        self.service_control = ttk.Combobox(
            card, textvariable=self.service, state="readonly", values=tuple(SERVICES), width=14,
        )
        self.service_control.grid(row=5, column=0, sticky="ew")
        self.service_button = ttk.Button(card, text="执行一次", command=self.start_service)
        self.service_button.grid(row=6, column=0, sticky="ew", pady=(6, 9))

        self.entry_control = tk.Checkbutton(
            card, text="自动打开游戏并恢复屯田", variable=self.auto_entry, background=SURFACE,
            foreground=INK, activebackground=SURFACE, selectcolor=PREVIEW, font=(FONT, 9),
            highlightthickness=0, borderwidth=0,
        )
        self.entry_control.grid(row=7, column=0, sticky="w")
        self.background_control = tk.Checkbutton(
            card, text="后台运行（模拟器可最小化）", variable=self.background_run, background=SURFACE,
            foreground=INK, activebackground=SURFACE, selectcolor=PREVIEW, font=(FONT, 9),
            highlightthickness=0, borderwidth=0,
        )
        self.background_control.grid(row=8, column=0, sticky="w")
        self.target_button = ttk.Button(card, textvariable=self.target_label, command=self.edit_target)
        self.target_button.grid(row=9, column=0, sticky="ew", pady=(3, 0))
        tk.Label(card, textvariable=self.stage, background=SURFACE, foreground=MUTED,
                 font=(FONT, 9), justify="left", wraplength=263).grid(row=10, column=0, sticky="w", pady=(3, 0))
        tk.Label(card, textvariable=self.crop_summary, background=SURFACE, foreground=INK,
                 font=(FONT, 10, "bold")).grid(row=11, column=0, sticky="w", pady=(4, 0))
        tk.Label(card, textvariable=self.pass_summary, background=SURFACE, foreground=MUTED,
                 font=(FONT, 9), justify="left", wraplength=263).grid(row=12, column=0, sticky="w")
        if self.specified_target():
            self.background_control.configure(state="disabled")

    def build_report(self, content):
        import tkinter as tk
        from tkinter import ttk

        card = self.card(content)
        card.grid(row=1, column=0, columnspan=2, sticky="nsew")
        card.columnconfigure(0, weight=1)
        card.rowconfigure(1, weight=1)
        bar = tk.Frame(card, background=SURFACE)
        bar.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 5))
        tk.Label(bar, text="运行记录", background=SURFACE, foreground=INK,
                 font=(FONT, 12, "bold")).pack(side="left")
        ttk.Button(bar, text="日志目录", command=self.open_logs).pack(side="right")
        ttk.Button(bar, text="导出经营CSV", command=self.export_economy).pack(side="right", padx=(0, 8))
        self.report = tk.Text(
            card, wrap="word", state="disabled", height=6, padx=8, pady=6, borderwidth=0,
            background="#f3f6f3", foreground=INK, font=(FONT, 9), highlightthickness=0,
        )
        self.report.grid(row=1, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(card, command=self.report.yview)
        scrollbar.grid(row=1, column=1, sticky="ns")
        self.report.configure(yscrollcommand=scrollbar.set)

    def open_logs(self):
        try:
            os.startfile(str(Path(self.logger.handlers[0].baseFilename).parent))
        except OSError as error:
            self.display(f"未能打开日志目录。{error}")

    def export_economy(self):
        from tkinter import filedialog
        from farm_target_profile import use_profile
        from farm_telemetry import default_database

        profile = None
        if self.specified_target():
            target = self.last_control_target
            profile = target.profile if target else None
            if profile is None or not profile.registered:
                self.display("核对指定实例的田位并运行后，可导出该次经营记录。")
                return
        with use_profile(profile):
            database = default_database()

        destination = filedialog.askdirectory(parent=self.root, title="选择经营CSV保存目录")
        if not destination:
            return

        def export():
            from sqlite3 import Error
            from farm_telemetry import export_csv

            try:
                export_csv(Path(destination), database=database)
                self.emit("log", f"经营CSV已导出至 {destination}")
            except (OSError, Error) as error:
                self.emit("log", f"经营CSV导出失败。{error}")

        Thread(target=export, name="farm-export", daemon=True).start()

    def specified_target(self):
        return self.backend == "mumu" or self.ld_index is not None or self.game_package is not None

    def update_target_label(self):
        index = "单实例" if self.ld_index is None else f"索引 {self.ld_index}"
        channel = "OPPO" if self.game_package == OPPO_PACKAGE else self.game_package or "当前客户端"
        simulator = "MuMu" if self.backend == "mumu" else "雷电"
        self.target_label.set(f"连接设置 · {simulator} · {index} · {channel}")
        if self.specified_target():
            self.background_run.set(True)

    def edit_target(self):
        import tkinter as tk
        from tkinter import messagebox, ttk

        dialog = tk.Toplevel(self.root)
        dialog.title("屯田连接设置")
        dialog.transient(self.root)
        dialog.resizable(False, False)
        panel = ttk.Frame(dialog, padding=14)
        panel.pack(fill="both", expand=True)
        ttk.Label(panel, text="模拟器").pack(anchor="w")
        simulator = tk.StringVar(value="MuMu" if self.backend == "mumu" else "雷电")
        ttk.Combobox(panel, textvariable=simulator, values=("雷电", "MuMu"), state="readonly").pack(fill="x", pady=(3, 8))
        ttk.Label(panel, text="设备索引（从 0 开始，留空自动选唯一实例）").pack(anchor="w")
        number = tk.StringVar(value="" if self.ld_index is None else str(self.ld_index))
        ttk.Entry(panel, textvariable=number).pack(fill="x", pady=(3, 8))
        ttk.Label(panel, text="目标客户端（可填写完整包名）").pack(anchor="w")
        channel = tk.StringVar(value="OPPO" if self.game_package == OPPO_PACKAGE else self.game_package or "当前客户端")
        ttk.Combobox(panel, textvariable=channel, values=("当前客户端", "OPPO")).pack(fill="x", pady=(3, 8))
        ttk.Label(panel, text="操作仅发送给选中的模拟器与客户端。\nF8 在助手窗口内启动，F9 可随时停止。").pack(anchor="w")

        def save():
            try:
                backend = "mumu" if simulator.get() == "MuMu" else "ldplayer"
                target = make_target(number.get(), channel.get(), backend)
            except ValueError as error:
                messagebox.showerror("连接设置", str(error), parent=dialog)
                return
            self.ld_index = target.index if target else None
            self.game_package = target.package if target else None
            self.backend = backend
            self.last_control_target = None
            self.update_target_label()
            self.toggle_controls(False)
            dialog.destroy()

        ttk.Button(panel, text="确定", command=save).pack(anchor="e", pady=(8, 0))
        dialog.update_idletasks()
        dialog.geometry(f"+{self.root.winfo_rootx() + (self.root.winfo_width() - dialog.winfo_width()) // 2}"
                        f"+{self.root.winfo_rooty() + (self.root.winfo_height() - dialog.winfo_height()) // 2}")
        dialog.grab_set()

    def allow_hotkey(self, key):
        if key == VK_F8 and self.specified_target():
            return False
        return not self.closing and (self.stop is None if key == VK_F8 else self.stop is not None)

    def emit(self, kind, value):
        self.events.put((kind, value))

    def display(self, message):
        self.logger.info(message)
        if self.stop is not None:
            self.stage.set(message if len(message) <= 100 else f"{message[:97]}…")
        self.report.configure(state="normal")
        self.report.insert("end", f"{message}\n")
        if int(self.report.index("end-1c").split(".")[0]) > 550:
            self.report.delete("1.0", "51.0")
        self.report.see("end")
        self.report.configure(state="disabled")

    def start_run(self):
        mode = self.mode.get()
        self.start_job(mode, task="wheat_farm" if mode == WHEAT_FARM else "farm_all")

    def start_preview(self):
        self.start_job(OBSERVE, observe_only=True)

    def start_service(self):
        name = self.service.get()
        self.start_job(name, task=SERVICES[name])

    def toggle_controls(self, busy):
        state = "disabled" if busy else "normal"
        for button in (self.start_button, self.service_button, self.preview_button, self.target_button):
            button.configure(state=state)
        for combobox in (self.mode_control, self.service_control):
            combobox.configure(state="disabled" if busy else "readonly")
        self.entry_control.configure(state=state)
        self.background_control.configure(state="disabled" if busy or self.specified_target() or self.embedded else "normal")
        if self.embedded:
            self.target_button.configure(state="disabled")
        self.stop_button.configure(state="normal" if busy else "disabled")

    def start_job(self, label, *, cycles=None, observe_only=False, task=None):
        if self.stop is not None or self.closing:
            return
        stop = self.stop = Event()
        self.crop_counts = [0, 0]
        self.crop_summary.set("已收割 0 块次　已播种 0 块次" if task in CONTINUOUS_TASKS else "")
        self.pass_summary.set("")
        auto_entry = self.auto_entry.get()
        background_run = self.background_run.get()
        target = make_target(self.ld_index, self.game_package, self.backend)
        if not observe_only:
            self.last_control_target = target
        self.toggle_controls(True)
        self.badge.configure(text="正在读取" if observe_only else "运行中", background="#92cbb1")
        self.display(f"开始{label}。")

        def worker():
            failure = None
            try:
                self.job_runner(
                    stop,
                    lambda line: self.emit("log", line),
                    cycles=cycles,
                    observe_only=observe_only,
                    adb_path=self.adb_path,
                    task=task,
                    preview=lambda data: self.emit("preview", data),
                    counts=lambda h, s: self.emit("counts", (h, s)),
                    pass_status=lambda status: self.emit("passes", status),
                    auto_entry=auto_entry,
                    capture_android=self.capture_android,
                    background_run=background_run,
                    target=target,
                    field_trace=self.field_trace,
                    field_evidence_dir=self.field_evidence_dir,
                )
            except (RuntimeError, OSError, TargetMismatch) as error:
                failure = str(error) or type(error).__name__
            except Exception as error:
                self.logger.exception("程序运行异常")
                failure = str(error) or type(error).__name__
            finally:
                self.emit("done", failure)

        Thread(target=worker, name="tuntian-worker", daemon=True).start()

    def stop_run(self):
        if self.stop is not None and not self.stop.is_set():
            self.stop.set()
            self.badge.configure(text="停止中", background="#efcf99")
            self.stop_button.configure(state="disabled")
            self.display("正在结束当前操作。")

    def close(self):
        self.closing = True
        self.shortcuts.close()
        if self.stop is None:
            self.root.destroy()
        else:
            self.stop_run()

    def show_preview(self, data):
        import tkinter as tk

        image, title, detail = data
        self.preview_photo = tk.PhotoImage(data=image, format="png")
        self.preview_canvas.delete("all")
        self.preview_canvas.create_image(0, 0, anchor="nw", image=self.preview_photo)
        self.map_name.set(title)
        self.map_detail.set(detail)
        self.map_legend.set("橙色成熟　绿色生长　蓝色空地　紫框仓库" if title == SCREEN_NAMES["map"] else "")

    def poll(self):
        for _ in range(100):
            try:
                kind, value = self.events.get_nowait()
            except Empty:
                break
            if kind == "log":
                self.display(value)
            elif kind == "counts":
                self.crop_counts[0] += value[0]
                self.crop_counts[1] += value[1]
                self.crop_summary.set(f"已收割 {self.crop_counts[0]} 块次　已播种 {self.crop_counts[1]} 块次")
            elif kind == "passes":
                self.pass_summary.set(value)
            elif kind == "preview":
                self.show_preview(value)
            elif kind == "hotkey":
                if value == VK_F8:
                    self.start_run()
                elif value == VK_F9:
                    self.stop_run()
            elif kind == "done":
                stopped = self.stop.is_set()
                self.stop = None
                if value:
                    self.stage.set(value)
                    self.display(f"已停止。{value}")
                    self.badge.configure(text="异常停止", background="#f3ccbe")
                else:
                    status = "已停止" if stopped else "已完成"
                    self.display(status)
                    self.badge.configure(text=status, background="#dce9de")
                if self.closing:
                    self.root.destroy()
                    return
                self.toggle_controls(False)
        self.root.after(55, self.poll)


def make_target(index, package, backend="ldplayer"):
    if isinstance(index, str):
        value = index.strip()
        if value and not (value.isascii() and value.isdecimal()):
            raise ValueError("请填写模拟器的非负整数索引。")
        index = int(value) if value else None
    package = (package or "").strip()
    if package in ("", "当前客户端"):
        package = None
    elif package.upper() == "OPPO":
        package = OPPO_PACKAGE
    if backend == "mumu":
        return FarmTarget(index, package, backend=backend, verify_layout=False)
    return FarmTarget(index, package) if index is not None or package else None


def main():
    parser = argparse.ArgumentParser(description=APP_TITLE)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--observe", action="store_true", help="只识别并记录画面状态")
    modes.add_argument("--cycles", type=int, metavar="N", help="执行指定轮数后退出")
    modes.add_argument("--continuous", action="store_true", help="持续执行，使用 Ctrl+C 停止")
    modes.add_argument("--task", choices=(*SERVICES.values(), *CONTINUOUS_TASKS), help="运行指定屯田任务")
    modes.add_argument("--self-test", action="store_true", help="检查运行组件与资源")
    modes.add_argument("--export-csv", type=Path, metavar="DIR", help="导出本机持久经营事件和布告CSV")
    parser.add_argument("--telemetry-db", type=Path, help="指定服务和导出的SQLite文件")
    parser.add_argument("--session-seconds", type=int, help="限制命令行任务运行秒数")
    parser.add_argument("--field-trace", type=Path, help="指定农田动作和移镜JSONL")
    parser.add_argument("--field-evidence-dir", type=Path, help="指定农田叠加图证据目录")
    parser.add_argument("--field-feedback-dir", type=Path, help="到时暂停实机后生成田格人工校对截图")
    parser.add_argument("--log-file", type=Path, help="指定本次运行日志文件")
    parser.add_argument("--adb", metavar="PATH", help="可选，指定模拟器目录里的 adb.exe")
    parser.add_argument("--emulator", choices=("ldplayer", "mumu"), default="ldplayer", help="选择雷电或 MuMu")
    parser.add_argument("--ld-index", type=int, metavar="N", help="指定已运行模拟器的索引（从 0 开始），仅操作该实例")
    parser.add_argument("--game-package", metavar="PACKAGE", help="锁定三国杀完整包名，可填 OPPO")
    parser.add_argument("--capture-android", action="store_true", help="从安卓直取截图")
    parser.add_argument("--background", action="store_true", help="直接在安卓内截图和触控，模拟器可最小化")
    parser.add_argument("--auto-entry", action="store_true", help="从已识别的游戏大厅或活动场进入屯田")
    parser.add_argument("--start-wheat", action="store_true", help="打开可视化主界面并立即启动刷小麦模式")
    modes.add_argument("--start-comprehensive", action="store_true", help="打开可视化界面并启动综合经营")
    args = parser.parse_args()
    try:
        target = make_target(args.ld_index, args.game_package, args.emulator)
    except ValueError as error:
        parser.error(str(error))
    if args.cycles is not None and args.cycles < 1:
        parser.error("--cycles 需填写正整数")
    if args.session_seconds is not None and not (args.session_seconds > 0 and args.task is not None):
        parser.error("--session-seconds 需填写正整数并指定 --task")
    if args.field_feedback_dir is not None and not (args.task == "wheat_farm" and args.session_seconds):
        parser.error("--field-feedback-dir 需指定有时限的纯麦模式")
    logger = configure_log(args.log_file)
    from farm_release import build_record, snapshot_source

    frozen = getattr(sys, "frozen", False)
    record = build_record() if frozen else snapshot_source()
    if record is not None:
        label = "构建源码指纹" if frozen else "当前源码指纹"
        logger.info(f"{label} {record['tree_sha256']}。")
    if args.self_test:
        return check_runtime(logger)
    if args.export_csv is not None:
        from farm_telemetry import export_csv

        export_csv(args.export_csv, database=args.telemetry_db)
        logger.info(f"经营CSV已导出至 {args.export_csv}")
        return 0
    if args.observe or args.cycles is not None or args.continuous or args.task:
        return run_console(args, logger)

    import tkinter as tk
    from tkinter import messagebox

    with named_instance(r"Local\SanguoshaTuntianWindow") as acquired:
        root = tk.Tk()
        if not acquired:
            root.withdraw()
            messagebox.showinfo(APP_TITLE, "已有一个屯田助手窗口打开。", parent=root)
            root.destroy()
            return 0
        app = FarmApp(root, logger, args.adb, auto_entry=True, capture_android=args.capture_android,
                      field_trace=args.field_trace, field_evidence_dir=args.field_evidence_dir,
                      ld_index=target.index if target else None, game_package=target.package if target else None,
                      backend=args.emulator)
        if args.start_wheat:
            app.mode.set(WHEAT_FARM)
        if args.start_wheat or args.start_comprehensive:
            root.after(500, app.start_run)
        root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
