"""在会话间共享已核实弹窗的操作记录和相机回场冷却。"""

from math import ceil
from time import monotonic


_PANEL_MESSAGES = {
    "level_up": "已识别屯田升级奖励，点击确认。",
    "wheat_slow_event": "已识别砸到脚了的减益事件，关闭弹窗后继续屯田。",
    "build_catalog": "已识别建造面板，点击右上角退出。",
    "farm_ranking": "已识别功名录，点击右上角退出。",
    "farm_fate": "已识别天命阁，点击右上角退出。",
}
INTERRUPTION_SCREENS = frozenset(("idle_disconnect", *_PANEL_MESSAGES))
_NAVIGATION_REENTRY_SECONDS = 120


class ReconnectStarted(Exception):
    """重连后重新读取入口和业务状态。"""


class ManualReconnectRequired(Exception):
    """自动恢复关闭时，由玩家处理已识别的断线窗口。"""


class RecoveryActions:
    def __init__(self):
        self._candidate = None
        self._last_action = {}
        self._last_navigation_reentry = None
        self.last_crop_slow_event = None
        self.calendar_attempt = None

    def clear_candidate(self):
        self._candidate = None

    def confirm_interruption(self, kind, point, emulator, stop, log, *, allow_reconnect):
        """同一个顶层弹窗连续两帧出现时，只操作识别到的按钮。"""
        current = kind, point
        if self._candidate != current:
            self._candidate = current
            return 0
        if point is None or stop.is_set():
            return 0
        disconnect = kind == "idle_disconnect"
        if disconnect and not allow_reconnect:
            raise ManualReconnectRequired("已识别到断线提示，请在游戏中点「重新连接」后再开始。")

        now = monotonic()
        previous = self._last_action.get(kind)
        cooldown = 75 if disconnect else 20 if kind == "level_up" else 6
        if previous is not None and now - previous < cooldown:
            return 0
        self._last_action[kind] = now
        self.clear_candidate()
        if disconnect:
            log("已识别挂机断线提示，点击「重新连接」，等待游戏恢复。")
        else:
            log(_PANEL_MESSAGES[kind])
        emulator.tap(*point)
        if kind == "wheat_slow_event":
            self.last_crop_slow_event = now
        return 14 if disconnect else 3

    def reserve_navigation_reentry(self):
        """只限制用于找回镜头的退场，真实断线和入口导航按画面恢复。"""
        now = monotonic()
        if self._last_navigation_reentry is not None:
            remaining = _NAVIGATION_REENTRY_SECONDS - (now - self._last_navigation_reentry)
            if remaining > 0:
                raise RuntimeError(f"镜头回场冷却还有{ceil(remaining)}秒，留在屯田复查。")
        self._last_navigation_reentry = now


def for_emulator(emulator):
    actions = getattr(emulator, "recovery_actions", None)
    if actions is None:
        actions = emulator.recovery_actions = RecoveryActions()
    return actions

