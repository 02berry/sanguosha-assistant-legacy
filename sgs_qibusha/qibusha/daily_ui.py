"""日常页的账号体检、逐账号选项与任务结果。"""

from datetime import datetime
from threading import Event, Thread
import tkinter as tk
from tkinter import ttk

from .__main__ import ROOT
from .adb import exclusive_run
from .daily import AccountStore, BAITS, DEFAULT_TASKS, FARM_BAITS, TASKS, game_date, open_daily_game
from .desktop import bind_client, describe, device_wait
from .diagnostics import diagnose, format_diagnostic
from .embedded import run_module, target_options
from .emulators import CLIENTS
from .health_timeline import HealthTimeline
from .home_daily import HOUSE_SEEDS
from .replay import ReplayError, Stopped


class DailyPage:
    def __init__(self, host, parent):
        self.host = host
        self.store = AccountStore()
        self.stopped = None
        self.player = None
        self.profile = {}
        self.restoring = False
        self.identity = tk.StringVar(value="请先在上方选择模拟器和客户端，再体检账号。")
        self.info = tk.StringVar()
        self.status = tk.StringVar(value="等待开始")
        self.flags = {key: tk.BooleanVar(value=task.default) for key, task in TASKS.items()}
        self.bait_flags = {key: tk.BooleanVar(value=False) for key in BAITS}
        self.farm_bait_flags = {key: tk.BooleanVar(value=False) for key in FARM_BAITS}
        self.dou_limit = tk.StringVar(value="6")
        self.seed = tk.StringVar(value="保留游戏现有设置")
        self.controls = []

        frame = ttk.Frame(parent, padding=(10, 6))
        frame.pack(fill="both", expand=True)
        head = ttk.Frame(frame)
        head.pack(fill="x", pady=(0, 5))
        self.inspect_button = ttk.Button(head, text="体检账号", command=lambda: self.start(inspect=True))
        self.inspect_button.pack(side="left", padx=(0, 6))
        self.copy_button = ttk.Button(head, text="复制玩家 ID", command=self.copy_id, state="disabled")
        self.copy_button.pack(side="left", padx=(0, 6))
        ttk.Label(head, textvariable=self.identity, style="Section.TLabel").pack(side="left", padx=5)
        self.timeline = HealthTimeline(frame)
        self.timeline.pack(fill="x", pady=(0, 4))
        ttk.Label(frame, textvariable=self.info, style="Muted.TLabel", wraplength=790).pack(anchor="w")
        self.settings_frame = ttk.Frame(frame)
        self.settings_frame.pack(fill="x", pady=6)
        groups = {}
        for key, task in TASKS.items():
            if task.group not in groups:
                index = len(groups)
                group = groups[task.group] = ttk.LabelFrame(self.settings_frame, text=task.group, padding=(7, 4))
                group.grid(row=index // 4, column=index % 4, padx=(0, 6), pady=(0, 4), sticky="nsew")
                self.settings_frame.columnconfigure(index % 4, weight=1)
            checkbox = ttk.Checkbutton(groups[task.group], text=task.title, variable=self.flags[key],
                                       style="Primary.TCheckbutton" if task.default else "Secondary.TCheckbutton",
                                       command=self.option_changed)
            describe(checkbox, task.detail).pack(anchor="w")
            self.controls.append((checkbox, "normal"))
            if key == "dou_exchange":
                row = ttk.Frame(groups[task.group])
                row.pack(anchor="w", pady=(2, 0))
                ttk.Label(row, text="每日次数").pack(side="left", padx=(0, 4))
                entry = ttk.Spinbox(row, from_=1, to=6, width=4, textvariable=self.dou_limit, command=self.save_choices)
                describe(entry, "填 1–6，计入今天已手动兑换的次数。只在勾选金票兑换时生效。").pack(side="left")
                entry.bind("<FocusOut>", lambda _event: self.save_choices())
                self.controls.append((entry, "normal"))

        seed_row = ttk.Frame(frame)
        seed_row.pack(fill="x", pady=(0, 4))
        ttk.Label(seed_row, text="家园播种").pack(side="left", padx=(2, 8))
        self.seed_box = ttk.Combobox(seed_row, textvariable=self.seed, values=("保留游戏现有设置", *HOUSE_SEEDS),
                                     width=17, state="readonly")
        describe(self.seed_box, "使用体检确认的家园种子选项。未确认时保留游戏当前设置。").pack(side="left")
        self.seed_box.bind("<<ComboboxSelected>>", lambda _event: self.save_choices())
        self.controls.append((self.seed_box, "readonly"))

        self.bait_row = ttk.Frame(frame)
        ttk.Label(self.bait_row, text="兑换鱼饵").grid(row=0, column=0, padx=(2, 7), sticky="w")
        for index, (name, price) in enumerate(BAITS.items()):
            option = ttk.Checkbutton(self.bait_row, text=f"{name} {price}", variable=self.bait_flags[name],
                                     style="Secondary.TCheckbutton", command=self.save_choices)
            describe(option, f"选中后可用鱼币兑换 {name}，单项报价 {price} 鱼币。").grid(
                row=index // 6, column=index % 6 + 1, padx=(0, 7), sticky="w")
            self.controls.append((option, "normal"))

        self.farm_bait_row = ttk.Frame(frame)
        ttk.Label(self.farm_bait_row, text="屯田铃铛兑换鱼饵").pack(side="left", padx=(2, 7))
        for name, flag in self.farm_bait_flags.items():
            option = ttk.Checkbutton(self.farm_bait_row, text=name, variable=flag,
                                     style="Secondary.TCheckbutton", command=self.save_choices)
            describe(option, f"勾选后尝试在屯田铃铛商店兑换 {name}，已售罄或铃铛不足时跳过。").pack(side="left", padx=4)
            self.controls.append((option, "normal"))

        self.actions = ttk.Frame(frame)
        self.actions.pack(fill="x", pady=(2, 5))
        self.start_button = ttk.Button(self.actions, text="执行已选日常", style="Accent.TButton", command=self.start)
        self.start_button.pack(side="left", padx=(0, 6))
        self.stop_button = ttk.Button(self.actions, text="停止", state="disabled", command=self.stop)
        self.stop_button.pack(side="left", padx=(0, 7))
        ttk.Button(self.actions, text="恢复推荐选项", command=self.defaults).pack(side="left", padx=(0, 8))
        ttk.Label(self.actions, textvariable=self.status, style="Muted.TLabel").pack(side="left", padx=5)

        self.log = tk.Text(frame, width=66, height=6, padx=8, pady=5, state="disabled", wrap="word", borderwidth=0,
                           background="white", foreground="#253752", font=("Microsoft YaHei UI", 9))
        self.log.pack(fill="both", expand=True)

    def append(self, line):
        self.log.configure(state="normal")
        self.log.insert("end", f"{datetime.now():%H:%M:%S}  {line}\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def update_baits(self):
        if self.flags["fish_exchange"].get():
            self.bait_row.pack(fill="x", pady=(0, 4), before=self.actions)
        else:
            self.bait_row.pack_forget()
        if self.flags["farm_bait"].get():
            self.farm_bait_row.pack(fill="x", pady=(0, 4), before=self.actions)
        else:
            self.farm_bait_row.pack_forget()

    def option_changed(self):
        self.update_baits()
        self.save_choices()

    def save_choices(self):
        if self.player and not self.restoring and self.stopped is None:
            try:
                self.profile = self.store.update(self.player, preferences=self.selected())
            except (OSError, ValueError) as error:
                self.append(str(error))

    def selected(self):
        limit = self.dou_limit.get().strip()
        return {"revision": 2, "tasks": [name for name, flag in self.flags.items() if flag.get()],
                "baits": [name for name, flag in self.bait_flags.items() if flag.get()],
                "farm_baits": [name for name, flag in self.farm_bait_flags.items() if flag.get()],
                "dou_limit": int(limit) if limit in "123456" and len(limit) == 1 else None, "seed": self.seed.get()}

    def restore(self, preferences):
        self.restoring = True
        tasks = set(preferences.get("tasks", DEFAULT_TASKS))
        if preferences.get("revision", 1) < 2:
            tasks.update(("quiz", "online_gift"))
            if "war_bait" in tasks:
                tasks.add("farm_bait")
        for key, flag in self.flags.items():
            flag.set(key in tasks)
        for key, flag in self.bait_flags.items():
            flag.set(key in preferences.get("baits", ()))
        for key, flag in self.farm_bait_flags.items():
            flag.set(key in preferences.get("farm_baits", ()))
        self.dou_limit.set(str(preferences.get("dou_limit") or 6))
        self.seed.set(preferences.get("seed", "保留游戏现有设置"))
        self.restoring = False
        self.update_baits()

    def defaults(self):
        if self.stopped is None:
            self.restore({})
            self.save_choices()

    def selection_changed(self):
        if self.stopped is None:
            self.player = None
            self.profile = {}
            self.identity.set("所选设备或渠道已变更，请重新体检账号。")
            self.info.set("")
            self.timeline.update_profile({})
            self.copy_button.configure(state="disabled")
            self.restore({})

    def copy_id(self):
        if self.player:
            self.host.root.clipboard_clear()
            self.host.root.clipboard_append(self.player)
            self.status.set("已复制玩家 ID")

    def set_busy(self, owner):
        self.inspect_button.configure(state="disabled" if owner else "normal")
        self.start_button.configure(state="disabled" if owner else "normal")
        for widget, state in self.controls:
            widget.configure(state="disabled" if owner == "日常" else state)

    def start(self, *, inspect=False):
        choices = self.selected()
        if not inspect and "dou_exchange" in choices["tasks"] and choices["dou_limit"] is None:
            self.status.set("欢乐豆每日次数请填 1–6")
            return
        if not inspect and not choices["tasks"]:
            self.status.set("请先勾选要运行的日常")
            return
        if not self.host.acquire("日常", self.stop):
            return
        self.stopped = Event()
        self.stop_button.configure(state="normal")
        self.status.set("正在体检" if inspect else "正在核对账号")
        self.append("开始账号体检" if inspect else "开始执行已选日常")
        args = (inspect, self.host.device_choice.get(), self.host.client.get(), self.stopped,
                self.player, choices)
        Thread(target=self.run, args=args, daemon=True).start()

    def stop(self):
        if self.stopped:
            self.stopped.set()
            self.stop_button.configure(state="disabled")
            self.status.set("正在停止")

    def emit(self, kind, value):
        self.host.events.put(("日常", kind, value))

    def run(self, inspect, emulator, client, stopped, expected, choices):
        game = None
        status = "体检完成" if inspect else "日常已结束"
        try:
            with exclusive_run(ROOT / "runs"):
                connection, package = bind_client(emulator, client, device_wait(stopped))
                channel = next(key for key, value in CLIENTS.items() if value == package)
                self.emit("device", f"{connection.emulator.name} · {channel}")
                game = open_daily_game(connection, package, stopped, lambda line: self.emit("log", line))
                # 体检阶段只读取和切换页面。实际任务核对 ID 后再领取可见奖励。
                game.initial_signin(claim=False)
                player = game.account()
                if expected and expected != player and not inspect:
                    raise ReplayError("账号已切换，请先体检当前玩家再执行所选日常")
                if inspect:
                    self.check(game, player, connection, package, stopped, channel)
                else:
                    self.store.update(player, channel=channel, preferences=choices)
                    if count := self.execute(game, player, connection, package, stopped, choices):
                        status = f"日常已结束 · {count} 项待复核"
                self.emit("profile", (player, self.store.get(player), inspect))
        except Stopped:
            status = "已停止"
        except Exception as error:
            fault = self.daily_error(error, emulator)
            status = f"运行中断 · {fault['code']}"
        finally:
            if game is not None:
                game.replay.device.close()
            self.emit("done", status)

    def daily_error(self, error, emulator, step=None):
        fault = diagnose(error, mode="日常", emulator=emulator, step=step)
        self.emit("incident", fault)
        self.emit("log", format_diagnostic(fault))
        return fault

    def check(self, game, player, connection, package, stop, channel):
        self.emit("log", "已核对玩家 ID")
        fields = {"channel": channel}
        checks = {"passes": ("周卡与月卡", lambda: game.passes(claim=False)[0]),
                  "seven": ("七步杀进度", game.seven_progress)}
        for key, method_name, label in (("fish_period", "fishing_period", "阿超钓鱼档期"),
                                        ("home", "home_profile", "家园小小人物")):
            if method := getattr(game, method_name, None):
                checks[key] = (label, method)
        for key, (label, method) in checks.items():
            try:
                fields[key] = method()
                self.emit("log", f"已检查 {label}" if fields[key] is not None else f"{label}尚未识别")
            except ReplayError as error:
                if isinstance(error, Stopped):
                    raise
                self.emit("log", f"{label}尚未确认。{error}")
        try:
            if cards := self.farm_task(game, connection, package, stop, "daily_pass_status"):
                fields["farm_passes"] = cards
        except ReplayError as error:
            if isinstance(error, Stopped):
                raise
            self.emit("log", f"屯田周月卡尚未确认。{error}")
        self.store.update(player, **fields)

    def execute(self, game, player, connection, package, stop, choices):
        handlers = {
            "signin": game.signin, "free": game.free_offers, "login": game.login_reward,
            "tree": game.tree, "passes": lambda: self.claim_passes(game, player),
            "farm_free": lambda: self.farm_task(game, connection, package, stop, "daily_shop") or "免费品流程已结束",
            "farm_pass": lambda: self.claim_farm_passes(game, player, connection, package, stop),
            "farm_bait": lambda: self.exchange_farm_bait(game, connection, package, stop, choices),
        }
        fishing = self.store.get(player).get("fish_period")
        failures = 0
        for key in choices["tasks"]:
            game.replay.check_stop()
            if key not in TASKS:
                continue
            title = TASKS[key].title
            if key.startswith("fish_") and fishing:
                today = game_date().isoformat()
                if today > fishing["through"]:
                    fishing = None
                    try:
                        fishing = game.fishing_period()
                        self.store.update(player, fish_period=fishing)
                    except ReplayError as error:
                        if isinstance(error, Stopped):
                            raise
                        self.emit("log", f"钓鱼新档期未确认。{error}")
                if fishing and not fishing["from"] <= today <= fishing["through"]:
                    self.emit("log", f"{title} · 登记档期外，已跳过")
                    continue
            if key == "fish_exchange" and not choices["baits"]:
                self.emit("log", f"{title} · 未勾选鱼饵")
                continue
            if key == "farm_bait" and not choices.get("farm_baits"):
                self.emit("log", f"{title} · 未勾选屯田鱼饵")
                continue
            action = handlers.get(key)
            if action is None and (method := getattr(game, key, None)):
                action = lambda: method(choices) if key in ("fish_exchange", "home_harvest", "dou_exchange") else method()
            if action is None:
                self.emit("log", f"{title} · 等待补齐实机操作")
                continue
            try:
                self.emit("log", f"正在处理 {title}")
                self.emit("log", f"{title} · {action()}")
            except ReplayError as error:
                if isinstance(error, Stopped):
                    raise
                failures += 1
                self.daily_error(error, connection.emulator.name, title)
        return failures

    def claim_passes(self, game, player):
        cards, count = game.passes(claim=True, cached=self.store.get(player).get("passes"))
        self.store.update(player, passes=cards)
        return f"已处理 {count} 张可领取的卡"

    def farm_task(self, game, connection, package, stop, task, *, leave_after=True):
        # 原屯田入口也能从已打开的地图继续，连续执行屯田任务时沿用地图。
        errors = []
        states = {}

        def log(kind, value):
            if kind == "error":
                errors.append(value)
            if kind in ("log", "error"):
                self.emit("log", value)
            if kind == "passes":
                states.update(value)

        target = target_options(connection, package)
        run_module("farm", {"adb_path": target["adb_path"], "backend": target["backend"],
                            "binding": target, "task": task, "observe_only": False, "leave_after": leave_after}, stop, log)
        game.replay.check_stop()
        if errors:
            raise ReplayError(errors[-1])
        if leave_after:
            game.lobby()
        return states

    def exchange_farm_bait(self, game, connection, package, stop, choices):
        self.farm_task(game, connection, package, stop, "daily_enter_map", leave_after=False)
        return game.farm_bait(choices)

    def claim_farm_passes(self, game, player, connection, package, stop):
        if states := self.farm_task(game, connection, package, stop, "daily_pass_claim"):
            self.store.update(player, farm_passes=states)
            return "已核对屯田周月卡"
        return "尚未确认屯田周月卡入口"

    def show_profile(self, player, profile, restore):
        self.player, self.profile = player, profile
        self.copy_button.configure(state="normal")
        self.identity.set(f"玩家 ID ····{player[-4:]}　{profile.get('channel', '')}")
        if restore:
            self.restore(profile.get("preferences", {}))
        self.timeline.update_profile(profile)
        items = []
        if home := profile.get("home"):
            items.append(home.get("description", "家园已识别"))
            for partner in home.get("partners", ()):
                level = partner.get("level")
                crop = partner.get("crop") or ("已满级" if level == 10 else "材料待确认")
                items.append(f"{partner['name']} {level if level is not None else '待核对'}级 · {crop}")
            self.seed_box.configure(values=("保留游戏现有设置", *home.get("seeds", HOUSE_SEEDS)))
        self.info.set("　·　".join(items))

    def handle(self, kind, value):
        if kind == "device":
            self.host.device_status.set(value)
        elif kind == "log":
            self.append(value)
        elif kind == "profile":
            self.show_profile(*value)
        elif kind == "incident":
            self.host.note_incident(value)
        elif kind == "done":
            self.stopped = None
            self.stop_button.configure(state="disabled")
            self.status.set(value)
            self.host.release("日常")
