"""活动场的共用入口及各玩法的分流。"""

from .__main__ import DATA
from .adb import Device
from .catalog import read_json
from .daily import DailyGame
from .game import ENTRY_PROMPTS, Game
from .replay import Replay, ScreenTimeout, load_locators
from .vision import VisionError, WindowsOcr, normalize_text


def _label(game, screen, label):
    try:
        lines = game.replay.ocr.read(screen.frame, scale=1.15)
    except VisionError:
        return None
    points = {line.center for line in lines if normalize_text(line.text) == label}
    return next(iter(points)) if len(points) == 1 else None


def _enter_fishing(game, screen, *, activity):
    # 两级入口的文字只有在活动场或闲趣百市页面上才可以用于点击。
    market = _label(game, screen, "闲趣百市")
    fish = _label(game, screen, "阿超钓鱼")
    if market and fish:
        game.replay.tap(fish)
    elif activity and market:
        game.replay.tap(market)
        try:
            point = game.replay.wait(lambda current: _label(game, current, "阿超钓鱼"),
                                     timeout=5, description="闲趣百市的阿超钓鱼入口")
        except ScreenTimeout:
            return
        game.replay.tap(point)


def prepare_activity(connection, package, stop, log, *, fishing=False):
    """关闭共用弹窗，确认大厅后打开活动场，再交给玩法自己的入口识别。"""
    device = Device(connection.emulator.adb, connection.serial, package=package,
                    transport_id=connection.transport_id)
    try:
        replay = Replay(device, WindowsOcr(), stop, notify=log, reconnect=False)
        locators = load_locators(read_json(DATA / "profile.json") | read_json(DATA / "entry_ui.json"), DATA)
        game = Game(replay, locators, allow_battle_exit=False)

        if fishing:
            daily = DailyGame(replay, locators | load_locators(read_json(DATA / "daily_ui.json"), DATA),
                              allow_battle_exit=False)
            candidate = replay.screen()
            if daily.ready(candidate) or any(daily.hit(candidate, key) for key in
                                            ("daily_market_heading", "daily_fish_home", "daily_fish_cast")):
                daily.enter_fishing(for_daily=False)
                return

        def activity_frame(current):
            return (game.hit(current, "activity_qibusha") or _label(game, current, "闲趣百市")
                    or _label(game, current, "屯田"))

        screen = replay.screen()
        if any(game.hit(screen, name) for name in ENTRY_PROMPTS):
            log("关闭已识别的游戏入口弹窗")
            screen = game._dismiss_entry_prompts(screen, accept=activity_frame)
        activity = bool(game.hit(screen, "activity_qibusha"))
        if game.hit(screen, "lobby_activity"):
            log("从大厅打开活动场")
            try:
                screen = game.advance_entry(screen, "lobby_activity", activity_frame, "活动场入口")
                activity = True
            except ScreenTimeout:
                screen = replay.last_screen
        if fishing:
            _enter_fishing(game, screen, activity=activity)
    finally:
        device.close()
