"""核对七步杀实机回放统一使用的游戏选项和牌桌外观。"""

from functools import lru_cache
from pathlib import Path

from .adb import DEFAULT_PACKAGE
from .catalog import read_json
from .game import ENTRY_PROMPTS, region
from .replay import ReplayError, load_locators
from .vision import normalize_text

REPLAY_PROFILE = "video"
REPLAY_OPTIONS = (("auto_select", True), ("skip_unplayable", False), ("auto_skill", False))


@lru_cache(maxsize=1)
def _controls():
    directory = Path(__file__).resolve().parent.parent / "data"
    return load_locators(read_json(directory / "settings_ui.json"), directory)


def apply_run_profile(game):
    return apply_profile(game, standardize_appearance=True)


def battle_settings_open(screen):
    controls = _controls()
    return bool(screen.match(controls["battle_settings_context"]) and any(
        screen.match(controls[name]) for name in (
            "system_title", "game_title", "personal_active", "personal_active_red", "background_dialog", "card_face_dialog",
        )
    ))


def _label(replay, screen, names, area):
    for scale in (1.7, 2.1):
        points = [line.center for line in replay.ocr.read(screen.frame, area, scale=scale)
                  if normalize_text(line.text) in names]
        if len(points) == 1:
            return points[0]
    return None


def _mark_selected(screen, label_point, box):
    x, y = label_point
    width, height = screen.frame.size
    left, top, right, bottom = box
    area = (x / width + left / 1920, y / height + top / 1080,
            x / width + right / 1920, y / height + bottom / 1080)
    return bool(screen.match({"region": area, "green_button": .045}))


def _apply_appearance(game, screen, hit, *, in_battle=False):
    replay = game.replay

    def wait_for(control, description):
        return replay.wait(lambda frame: frame if hit(frame, control) else None, description=description)

    def scroll(frame, start, end):
        replay.device.swipe(game.point(frame, *start), game.point(frame, *end), 375)
        replay.delay(.35)
        return replay.screen()

    def find_scroll(frame, name, scope, names, area, start, end, attempts=5, reverse=False):
        for _ in range(attempts):
            if not hit(frame, scope):
                raise ReplayError(f"查找{name}时设置页面已变化")
            if point := _label(replay, frame, names, area):
                return frame, point
            frame = scroll(frame, start, end)
        if reverse:
            return find_scroll(frame, name, scope, names, area, end, start, attempts)
        raise ReplayError(f"未找到可核对的{name}")

    if not (point := hit(screen, "personal_tab")):
        raise ReplayError("没有找到个性化设置")
    replay.tap(point)
    screen = wait_for("personal_active", "个性化设置")
    labels = region(493, 180, 719, 846)

    def open_row(frame, name, names, start, end, destination):
        frame, (_, y) = find_scroll(frame, name, "personal_active", names, labels, start, end, reverse=True)
        replay.tap((game.point(frame, 1365, 0)[0], y + round(frame.frame.size[1] * .062)))
        return wait_for(destination, name)

    screen = open_row(screen, "牌局背景", {"牌局背景", "牌居背景"}, (1258, 320), (1258, 846), "background_dialog")
    def background_switch(frame):
        if not hit(frame, "background_dialog"):
            return None
        for name in ("background_auto_off", "background_auto_on"):
            if hit(frame, name):
                return frame, name
        if in_battle and hit(frame, "background_my_active") and hit(frame, "background_auto_absent"):
            return frame, "absent"
        return None

    screen, auto_mode = replay.wait(background_switch, initial=screen, timeout=3,
                                    description="核对按模式切换背景的开关")
    if auto_mode == "background_auto_on":
        replay.tap(game.point(screen, 1518, 869))
        screen = wait_for("background_auto_off", "关闭按模式自动切换背景")
    if not hit(screen, "background_my_active"):
        if not (point := hit(screen, "background_my_tab")):
            raise ReplayError("无法核对已拥有的背景列表")
        replay.tap(point)
        screen = wait_for("background_my_active", "已拥有的牌局背景")
    screen, classic = find_scroll(screen, "经典再现背景", "background_dialog", {"经典再现"},
                                  region(352, 302, 1576, 813), (1080, 755), (1080, 345))
    classic_check = (-64, -158, 64, -50)
    if not _mark_selected(screen, classic, classic_check):
        replay.tap((classic[0], classic[1] - round(screen.frame.size[1] * .081)))
        screen = replay.wait(lambda frame: frame if hit(frame, "background_dialog")
                             and _mark_selected(frame, classic, classic_check) else None,
                             description="确认已选择经典再现")
    replay.tap(game.point(screen, 1765, 159))
    screen = wait_for("personal_active", "返回个性化设置")

    screen = open_row(screen, "牌面设置", {"牌面", "爿卑面"}, (1258, 777), (1258, 546), "card_face_dialog")
    screen, standard = find_scroll(screen, "标准牌面", "card_face_dialog", {"标准牌面"},
                                    region(510, 685, 1410, 758), (670, 550), (1240, 550), attempts=3)
    standard_check = (-13, -132, 105, -48)
    if not _mark_selected(screen, standard, standard_check):
        replay.tap((standard[0], standard[1] - round(screen.frame.size[1] * .171)))
        screen = replay.wait(lambda frame: frame if hit(frame, "card_face_dialog")
                             and _mark_selected(frame, standard, standard_check) else None,
                             description="确认已选择标准牌面")
    replay.tap(game.point(screen, 1765, 159))
    return wait_for("personal_active", "确认个性化设置")


def apply_profile(game, *, standardize_appearance=False):
    controls = _controls()
    replay = game.replay

    def hit(screen, name):
        if name not in controls:
            return game.hit(screen, name)
        hits = screen.match(controls[name])
        if not hits and name == "personal_active":
            hits = screen.match(controls["personal_active_red"])
        return hits[0].center if len(hits) == 1 else None

    def page(screen):
        pages = ("game_title", "system_title", "lobby_settings", "lobby_activity",
                 "list_search", "activity_qibusha", "reward_header", "start")
        if standardize_appearance:
            pages = ("background_dialog", "card_face_dialog", "personal_active", *pages)
        pages += ("battle_settings", "battle_plus")
        for name in pages:
            if hit(screen, name):
                return name
        return None

    def interrupted(frame):
        return any(game.hit(frame, name) for name in ENTRY_PROMPTS)

    def await_screen(ready, description):
        destination = replay.wait(
            lambda frame: frame if interrupted(frame) or ready(frame) else None,
            timeout=12, interval=0.10, description=description,
        )
        return game._dismiss_entry_prompts(destination, accept=ready)

    screen = replay.screen()
    if (standardize_appearance and replay.device.package == DEFAULT_PACKAGE
            and any(hit(screen, name) for name in ("official_announcement", "official_start_game",
                                                    "official_login_fields", "official_relogin_prompt"))):
        from .recovery import LocalLDPlayer

        policy = {} if getattr(replay, "reconnect", True) else {"allow_relogin": False}
        LocalLDPlayer._wait_game_entry(game, None, preserve_battle=True, **policy)
        screen = replay.last_screen
    screen = game._dismiss_entry_prompts(screen)
    if game.hit(screen, "result_back") and any(game.hit(screen, name) for name in ("victory", "defeat")):
        game.return_to_list(initial=screen)
        screen = replay.last_screen
    in_battle = any(hit(screen, name) for name in ("battle_plus", "battle_settings", "battle_settings_context"))
    return_page = "battle_plus" if in_battle else "lobby_activity"
    transitions = {
        "reward_header": (None, "list_search"),
        "start": ("detail_back", "list_search"),
        "list_search": ("detail_back", "activity_qibusha"),
        "activity_qibusha": ("detail_back", "lobby_activity"),
        "lobby_activity": ("lobby_plus", "lobby_settings"),
        "lobby_settings": ("lobby_settings", "system_title"),
        "system_title": ("game_tab", "game_title"),
        "battle_plus": ("battle_plus", "battle_settings"),
        "battle_settings": ("battle_settings", "system_title"),
    }
    if standardize_appearance:
        # 恢复时可能已经停在某个设置子页，逐层返回到游戏选项后再核对整套设置。
        transitions.update({"personal_active": ("game_tab", "game_title"),
                            "background_dialog": (None, "personal_active"),
                            "card_face_dialog": (None, "personal_active")})
    for _ in range(len(transitions) + len(ENTRY_PROMPTS)):
        current = page(screen)
        if current == "game_title":
            break
        if current not in transitions:
            raise ReplayError("设置入口未识别，请核对大厅或七步杀页面")
        button, destination = transitions[current]
        if button:
            # 退回活动场时卡片先出现，右上返回按钮会晚几帧才可用。
            point = hit(screen, button)
            if not point:
                screen = await_screen(
                    lambda frame: page(frame) == current and hit(frame, button),
                    f"设置导航按钮 {button}",
                )
                point = hit(screen, button) if page(screen) == current else None
                if not point:
                    continue
        elif current in ("background_dialog", "card_face_dialog"):
            point = game.point(screen, 1765, 159)
        else:
            point = game.point(screen, 1630, 209)
        replay.tap(point)
        allowed = (destination, "game_title") if current in ("lobby_settings", "battle_settings") else (destination,)
        screen = await_screen(lambda frame: page(frame) in allowed, f"进入设置页面 {destination}")
    if not hit(screen, "game_title"):
        raise ReplayError("游戏设置未打开")

    for name, enabled in REPLAY_OPTIONS:
        wanted = name + ("_on" if enabled else "_off")
        opposite = name + ("_off" if enabled else "_on")
        if hit(screen, wanted):
            continue
        point = hit(screen, opposite)
        if not point:
            raise ReplayError(f"无法核对游戏选项 {name} 的勾选状态")
        replay.tap(point)
        screen = replay.wait(
            lambda frame: frame if hit(frame, "game_title") and hit(frame, wanted) else None,
            interval=0.08, description=f"核对游戏选项 {name}",
        )
    if standardize_appearance:
        screen = _apply_appearance(game, screen, hit, in_battle=in_battle)
    replay.tap(game.point(screen, 1606, 174))
    screen = await_screen(lambda frame: page(frame) == return_page, "关闭游戏设置")
    if page(screen) != return_page:
        raise ReplayError("游戏设置关闭后的界面未识别")
