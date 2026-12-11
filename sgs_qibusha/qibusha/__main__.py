"""七步杀助手命令行入口。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from threading import Event

from .adb import DEFAULT_PACKAGE, JIUYOU_PACKAGE, Device, DeviceError, HostMemoryPressure, exclusive_run
from .catalog import RehearsedRecipe, count_transcripts, load_recipes, load_titles, read_json
from .game import Game
from .live import LiveRun
from .recovery import LOCAL_LDPLAYER_INDEX, LocalLDPlayer
from .replay import Replay, ReplayError, load_locators
from .runner import Report, run
from .session import JiuyouSession, LoginRequired
from .vision import VisionError, WindowsOcr


APP_FILES = Path(__file__).resolve().parent.parent
DATA = APP_FILES / "data"
ROOT = (Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "SanguoshaAssistant"
        if getattr(sys, "frozen", False) else APP_FILES)


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("请输入正整数")
    return number


def configure():
    locators = load_locators(read_json(DATA / "profile.json") | read_json(DATA / "entry_ui.json"), DATA)
    return locators, load_recipes(DATA, locators)


def settings_profile_applier():
    try:
        from .settings import apply_run_profile
    except ModuleNotFoundError as error:
        if error.name != f"{__package__}.settings":
            raise
        raise ReplayError("自动设置尚未配置，请先使用普通通关流程。") from error
    return apply_run_profile


class LiveGame(Game):
    def __init__(self, *args, live=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.live = live

    def leave_victory(self, *, direct):
        departure = super().leave_victory(direct=direct)
        if self.live is not None and self.replay.last_screen is not None:
            self.live.frame(self.replay.last_screen.frame.image)
        return departure


def finish_live_run(live, report, replay, error=None):
    if live is None:
        return
    phase = "error" if error is not None else report.info["phase"]
    if phase in ("error", "stopped", "held_at_stage") and replay is not None and replay.last_screen is not None:
        live.frame(replay.last_screen.frame.image)
    if phase == "held_at_stage":
        number = report.info["held_stage"]
        message = f"第 {number} 关停在当前画面，{report.rows[number]['detail']}"
    elif phase == "error":
        message = str(error) if error is not None else report.info.get("error", "运行异常")
    elif phase == "stopped":
        message = "已停止"
    else:
        cleared = sum(row["status"] == "cleared" for row in report.rows.values())
        if phase == "incomplete_scan":
            message = f"列表扫描未完成，本次通关 {cleared} 关"
        else:
            message = f"本次运行结束，通关 {cleared} 关"
    live.finish(phase, message)


def main(argv=None):
    parser = argparse.ArgumentParser(description="三国杀移动版七步杀助手")
    parser.add_argument("mode", choices=("inspect", "catalog", "run"))
    parser.add_argument("--adb", type=Path)
    parser.add_argument("--serial")
    parser.add_argument("--package", default=DEFAULT_PACKAGE)
    parser.add_argument(
        "--ldplayer-index", type=int, choices=(LOCAL_LDPLAYER_INDEX,),
        help="启用本机雷电 0 号实例的低内存自动恢复",
    )
    parser.add_argument("--stage", type=positive)
    parser.add_argument("--limit", type=positive)
    parser.add_argument("--no-claim", action="store_true", help="全部通关后也不领取奖励")
    parser.add_argument("--live", action="store_true", help="在本次记录目录写入可供界面跟随的实时进度")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "runs")
    args = parser.parse_args(argv)
    if args.ldplayer_index is not None and args.mode != "run":
        parser.error("--ldplayer-index 仅适用于 run")
    if args.live and args.mode != "run":
        parser.error("--live 仅适用于 run")
    try:
        apply_profile = settings_profile_applier() if args.mode == "run" else None
        locators, recipes = configure()
        if args.mode == "catalog":
            index = read_json(DATA / "source_index.json")
            print(json.dumps({
                "stage_count": index["stage_count"],
                "indexed_stages": sum(bool(sources) for sources in index["stages"].values()),
                "transcribed_stages": count_transcripts(DATA),
                "replay_ready": [{"stage": stage, "title": recipe.title} for stage, recipe in recipes.items()
                                 if not isinstance(recipe, RehearsedRecipe)],
                "offline_rehearsed": [{"stage": stage, "title": recipe.title} for stage, recipe in recipes.items()
                                      if isinstance(recipe, RehearsedRecipe)],
            }, ensure_ascii=False, indent=2))
            return 0
        ocr = WindowsOcr()
        if not ocr.available():
            raise VisionError("本机 Windows 缺少简体中文 OCR 环境。")
        stopped = Event()
        titles = load_titles(DATA, recipes)
        recovery = None
        if args.ldplayer_index is not None:
            recovery = LocalLDPlayer(
                stopped, adb=args.adb, serial=args.serial, index=args.ldplayer_index, package=args.package,
            )
        replay = None
        live = None

        def notify(message):
            print(message, flush=True)
            if live is not None:
                live.status(message)

        def stage_started(number):
            recipe = recipes[number]
            live.stage(number, recipe.title, recipe.actions)

        def observe(event):
            # 输入已经发送，此处共享本次校验使用的截图。
            if event["state"] == "sent" and replay.last_screen is not None:
                event = {**event, "frame": replay.last_screen.frame.image}
            live.step(event)

        def make_game():
            nonlocal replay
            device = Device(
                recovery.adb if recovery else args.adb,
                recovery.serial if recovery else args.serial,
                package=args.package, read_only=args.mode == "inspect",
            )
            replay = Replay(device, ocr, stopped, notify=notify, observe=observe if live is not None else None)
            return LiveGame(replay, locators, titles=titles, allow_battle_exit=False, live=live)

        if args.mode == "inspect":
            print(json.dumps(make_game().inspect(), ensure_ascii=False, indent=2))
            return 0
        with exclusive_run(ROOT / "runs"):
            report = Report(args.report_dir)
            if args.live:
                live = LiveRun(report.directory)
            failure = None
            try:
                notify(f"记录目录 {report.directory}")
                run(
                    None, recipes, report, stage=args.stage, limit=args.limit, claim=not args.no_claim,
                    make_game=make_game, recovery=recovery, apply_profile=apply_profile,
                    notify=notify,
                    session=JiuyouSession() if args.package == JIUYOU_PACKAGE else None,
                    on_stage_started=stage_started if live is not None else None,
                    hold_on_failure=True,
                )
            except KeyboardInterrupt:
                stopped.set()
                report.info["phase"] = "stopped"
                report.save()
                notify("已停止")
                return 130
            except Exception as error:
                failure = error
                if not isinstance(error, (HostMemoryPressure, LoginRequired)) and replay is not None and replay.last_screen:
                    replay.last_screen.frame.image.save(report.directory / "last_screen.png")
                raise
            finally:
                try:
                    finish_live_run(live, report, replay, failure)
                finally:
                    if replay is not None:
                        replay.device.close()
        return 0 if report.info["phase"] == "finished" else 2
    except (ValueError, DeviceError, OSError, ReplayError, VisionError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
