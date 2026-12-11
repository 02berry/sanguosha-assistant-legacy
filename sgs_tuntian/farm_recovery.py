"""在一次连接中断后，退出已经辨认的农场面板并回到地图。"""
import cv2
import numpy as np

from capture import _GAME_PACKAGE
from farm_camera import dismiss_field_tool
from farm_daily_chests import map_account
from farm_entry import EntryVision, ensure_tuntian
from farm_livestock import inspect_pen, pen_open_control
from farm_logic import FarmSession
from farm_orchard_shop import _shop, close_orchard_shop, moon_quote
from farm_orchard_sowing import inspect_orchard_tray, _leave_tray
from farm_station import dismiss_station_purchase, station_purchase_cancel, station_state
from farm_wheat_debuff import close_debuff_panel
from farm_workshop import inspect_workshop, workshop_shortage
from farm_yield_meter import _correlate


_GRASS_POINTS = ((736, 265), (736, 330), (824, 236), (624, 163))


def _hidden_hud_grass(vision, frame, package):
    """核实屯田头像、钱币、经验塔和裸田，寻找菜单和工具均消失后的空草地。"""
    if frame is None or frame.shape != (540, 960, 3) or not _GAME_PACKAGE.fullmatch(package or ""):
        return None
    account = map_account(frame, package)
    if (account is None or _correlate(frame, "coin", (506, 10, 553, 52)) < .91
            or _correlate(frame, "tower", (91, 38, 124, 77)) < .93):
        return None
    if (vision._find(frame, "map_back", (883, 20, 950, 60), .82)
            or vision._find(frame, "map_shop", (620, 452, 680, 506), .90)
            or vision._find(frame, "map_edit", (525, 469, 590, 520), .88)):
        return None
    plots = tuple(sorted(vision._empty_plots(frame)))
    if len(plots) < 12:
        return None
    for x, y in _GRASS_POINTS:
        hsv = cv2.cvtColor(frame[y-15:y+16, x-15:x+16], cv2.COLOR_BGR2HSV)
        grass = cv2.inRange(hsv, (34, 138, 170), (45, 183, 231))
        if np.all(grass) and hsv.std(axis=(0, 1)).max() <= 5.5:
            return account, plots, (x, y)
    return None


def _restore_hidden_hud(session, view, frame):
    """当前游戏的两帧同一地景成立时，用一个原生触点退出卡住的隐藏菜单。"""
    if view.screen != "unknown":
        return False
    emulator = session.emulator
    package = getattr(emulator, "_package", None)
    first = _hidden_hud_grass(session.vision, frame, package)
    if first is None or getattr(session.recovery_actions, "hidden_hud_attempt", None) == first:
        return False
    session.wait(.62)
    after = session.inspect()
    if after.screen == "map":
        session.recovery_actions.hidden_hud_attempt = None
        return True
    if (after.screen != "unknown" or getattr(emulator, "_package", None) != package
            or _hidden_hud_grass(session.vision, session.last_frame, package) != first
            or np.mean(cv2.absdiff(frame[145:446:5, 25:937:5],
                                   session.last_frame[145:446:5, 25:937:5]).max(axis=2) > 12) > .004):
        return False
    point = first[-1]
    session.wait(0)
    emulator._validate_input()
    position = emulator._coords(*point)
    session.recovery_actions.hidden_hud_attempt = first
    session.log("已核实同一屯田画面的菜单隐藏，点一次空草地恢复操作界面。")
    emulator._note_input()
    # 这类卡住出现在快速触控后，复用已实测可恢复的安卓原生点按。
    emulator._android("input", "tap", *map(str, position), timeout=3.0)
    session.expect(lambda current: current.screen == "map" and map_account(session.last_frame, package) == first[0],
                   "空草地唤回后未确认原屯田地图。", timeout=3.0)
    session.recovery_actions.hidden_hud_attempt = None
    return True


def restore_session(emulator, stop, log, *, allow_entry):
    session = FarmSession(emulator, stop, log, bootstrapping=True)
    view = session.expect(lambda _: True, "未能读取雷电画面。", timeout=5)
    from farm_bulletin import _board_outline, _free_refresh_quote, _goals, _match

    if (goals := _goals(session.last_frame)) is not None:
        session.tap(goals[0])
        view = session.expect(lambda _: _board_outline(session.last_frame) is not None
                              or station_state(session.last_frame) is not None, "等待关闭目标奖励。")
    if _free_refresh_quote(session.last_frame) is not None:
        cancel = _match(session.last_frame, "free_cancel", (328, 320, 461, 372), .94)
        session.tap(cancel)
        view = session.expect(lambda _: _board_outline(session.last_frame) is not None, "等待关闭刷新预览。")
    if (board := _board_outline(session.last_frame)) is not None:
        session.tap(board)
        session.expect(lambda each: each.screen == "map", "等待离开布告栏。")
        return
    if view.screen == "map":
        session.recovery_actions.hidden_hud_attempt = None
        close_debuff_panel(session, view)
        return
    if view.screen == "full":
        return
    if view.screen in ("seed", "sickle"):
        dismiss_field_tool(session, view)
        return
    frame = session.last_frame
    from farm_pass import panel_kind

    if panel_kind(frame) is not None:
        session.tap((860, 94))
        session.expect(lambda each: each.screen == "map", "等待关闭周卡月卡面板。")
        return
    if (management := pen_open_control(session.vision, frame)) is not None:
        session.log("识别到羊圈管理浮层，打开已核实的畜养按钮以关闭浮层。")
        session.tap(management)
        session.expect(lambda _: inspect_pen(session.vision, session.last_frame) is not None,
                       "畜养浮层未进入已知面板，暂停恢复。", timeout=3)
        session.tap((825, 136))
    elif view.screen in ("warehouse", "sale", "warehouse_upgrade", "building_upgrade"):
        session.tap_control(view, "close", "未核对到面板关闭按钮。")
    elif view.screen == "warehouse_selected":
        session.tap_control(view, "warehouse_open", "未核对到仓库入口按钮。")
        warehouse = session.expect(lambda each: each.screen == "warehouse", "等待仓库面板。")
        session.tap_control(warehouse, "close", "未核对到仓库关闭按钮。")
    elif (quote := moon_quote(frame)) is not None:
        session.tap(quote.close)
        session.expect(lambda _: _shop(session.last_frame) is not None, "等待关闭种子报价。")
        close_orchard_shop(session)
        return
    elif _shop(frame):
        close_orchard_shop(session)
        return
    elif inspect_orchard_tray(frame) is not None:
        _leave_tray(session)
        return
    elif station_purchase_cancel(frame) is not None:
        dismiss_station_purchase(session)
        session.tap((883, 75))
    elif (shortage := workshop_shortage(frame)) is not None:
        session.tap(shortage)
        view = session.expect(lambda each: each.screen == "map" or inspect_workshop(session.last_frame) is not None,
                              "离开原料购买提示后等待工坊。")
        if view.screen == "map":
            return
        session.tap(inspect_workshop(session.last_frame).close)
    elif (panel := inspect_workshop(frame)) is not None:
        session.tap(panel.close)
    elif inspect_pen(session.vision, frame) is not None:
        session.tap((825, 136))
    elif station_state(frame) is not None:
        session.tap((883, 75))
    elif allow_entry and _restore_hidden_hud(session, view, frame):
        return
    elif allow_entry and EntryVision().inspect(frame)[0] in ("活动场", "大厅", "开始游戏", "开屏公告"):
        ensure_tuntian(emulator, stop, log)
        return
    else:
        raise RuntimeError("还未识别到可以继续的农场或已知面板，等待画面变化。")
    session.expect(lambda each: each.screen in ("map", "full"), "关闭面板后等待屯田地图。")

