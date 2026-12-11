"""九游已记住账号的掉线识别、登录与对局恢复。"""

from dataclasses import dataclass
import time

from .adb import JIUYOU_PACKAGE
from .game import GAME_ENTRY_ANCHORS
from .replay import BattleDefeat, ReplayError, Stopped
from .vision import normalize_text


class SessionExpired(RuntimeError):
    """中断战斗指令，回到登录流程。"""

    interrupted_stage = None


class LoginRequired(ReplayError):
    """需要玩家在九游登录页完成验证。"""


@dataclass(frozen=True)
class LoginScreen:
    kind: str
    button: tuple | None = None


def classify_login(lines):
    """按钮必须唯一，弹窗说明和按钮须同时出现。仅在九游恢复时进行 OCR。"""
    items = [(normalize_text(line.text), line.center) for line in lines]
    full = "".join(text for text, _ in items).replace("登陆", "登录")

    def button(*labels):
        hits = [point for text, point in items if text in labels]
        return hits[0] if len(hits) == 1 else None

    if any(t in full for t in ("请输入验证码", "输入短信验证码", "请输入密码", "滑动验证",
                              "拖动滑块", "请选择登录账号", "选择登录账号", "请完成实名认证")):
        return LoginScreen("manual")
    kicked = any(t in full for t in ("异地登录", "在其他设备登录", "在其它设备登录",
                                     "在另一台设备登录", "在其他地方登录", "在别处登录",
                                     "在其他设备上登录", "账号已被顶下线", "登录状态已失效",
                                     "连接已断开", "与服务器断开连接"))
    if kicked:
        return LoginScreen("disconnect", button("重新登录", "重新连接", "重新登陆", "返回登录", "确定", "确认"))
    remembered = any(t in full for t in ("上次登录", "最近登录", "当前账号", "欢迎回来", "已登录账号"))
    if remembered:
        if point := button("进入游戏", "开始游戏", "进入三国杀"):
            return LoginScreen("start", point)
        if point := button("一键登录", "快速登录", "立即登录", "登录", "继续登录"):
            return LoginScreen("saved_login", point)
    return None


class JiuyouSession:
    @property
    def client(self):
        return "九游"

    def matches_client(self, game):
        return game.replay.device.package == JIUYOU_PACKAGE

    def locate(self, game, screen):
        if not self.matches_client(game):
            return None
        return classify_login(game.replay.ocr.read(screen.frame, scale=0.85))

    def interrupted(self, game):
        screen = game.replay.last_screen
        return screen is not None and self.locate(game, screen) is not None

    def enter(self, game, interrupted_stage=None, *, settled_stage=None):
        if not self.matches_client(game):
            raise ReplayError(f"登录恢复需要{self.client}客户端在前台")
        last_click = None
        clicked_at = 0.
        repeats = 0

        def next_state(screen):
            state = self.locate(game, screen)
            if state:
                if state.kind == "manual":
                    raise LoginRequired(f"{self.client}要求验证身份或选择账号，请在模拟器完成后再启动助手")
                if state.button:
                    return state
                return None
            if game.hit(screen, "result_back") and (
                game.hit(screen, "victory") or (settled_stage is not None and game.hit(screen, "defeat"))
            ):
                if settled_stage is not None and game._intro_stage(screen, mvp=True) != settled_stage:
                    raise ReplayError("九游重启后无法核对本局结算关号")
                return LoginScreen("victory")
            if game.hit(screen, "battle_plus"):
                return LoginScreen("battle")
            for name in GAME_ENTRY_ANCHORS:
                if game.hit(screen, name):
                    return LoginScreen("ready")
            if game.hit(screen, "start") and game.hit(screen, "detail_back"):
                return LoginScreen("ready")
            if game.hit(screen, "official_announcement"):
                return LoginScreen("announcement", game.point(screen, 170, 500))
            if (game.hit(screen, "official_saved_account") or last_click == "saved_login") and (
                point := game.hit(screen, "official_start_game")
            ):
                return LoginScreen("start", point)
            return None

        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            state = game.replay.wait(next_state, timeout=max(0.1, deadline - time.monotonic()),
                                     interval=0.65, description="九游记住的账号登录或游戏大厅")
            if state.kind == "ready":
                return
            if state.kind == "victory":
                game.return_to_list()
                return
            if state.kind == "battle":
                if settled_stage is not None:
                    game.await_battle(settled_stage)
                    try:
                        game._finish_battle()
                    except BattleDefeat:
                        pass
                    game.return_to_list()
                    return
                if interrupted_stage is None:
                    raise ReplayError("九游恢复后出现对局，缺少可核对的中断关号")
                game.await_battle(interrupted_stage)
                if getattr(self, "preserve_battle", False):
                    return "battle"
                game.recover()
                return
            now = time.monotonic()
            if state.kind == last_click and (now - clicked_at < 8 or repeats >= 2):
                game.replay.delay(0.7)
                continue
            repeats = repeats + 1 if last_click == state.kind else 1
            game.replay.tap(state.button)
            last_click, clicked_at = state.kind, now
            game.replay.delay(0.8)
        raise ReplayError(f"{self.client}登录页等待超时，请核对当前提示")

    def restore(self, game, report, interrupted_stage, notify):
        events = report.info.setdefault("session_relogins", [])
        event = {"attempt": len(events) + 1, "stage": interrupted_stage, "status": "running"}
        events.append(event)
        report.info["phase"] = "reconnecting"
        report.save()
        started = time.monotonic()
        try:
            notify(f"{self.client}登录已中断，正在恢复已记住的账号")
            previous = getattr(self, "last_restored", None)
            if previous is not None and started - previous < 60:
                game.replay.delay(max(0, 10 - (started - previous)))
            destination = self.enter(game, interrupted_stage)
            self.last_restored = time.monotonic()
            event["status"] = "resumed"
            report.info["phase"] = "running"
            return destination
        except BaseException:
            event["status"] = "interrupted"
            raise
        finally:
            event["seconds"] = round(time.monotonic() - started, 3)
            report.save()


class ClientSession(JiuyouSession):
    """客户端选择与断线处理分开，只有显式开启才提交重新登录。"""

    preserve_battle = True

    def __init__(self, package, client, reconnect=False):
        self.package, self._client, self.reconnect = package, client, reconnect

    @property
    def client(self):
        return self._client

    def matches_client(self, game):
        return game.replay.device.package == self.package

    def locate(self, game, screen):
        if not self.matches_client(game):
            return None
        if game.hit(screen, "official_relogin_prompt"):
            return LoginScreen("disconnect", game.hit(screen, "official_relogin_button"))
        return super().locate(game, screen)

    def restore(self, game, report, interrupted_stage, notify):
        if not self.reconnect:
            report.info["disconnect_stage"] = interrupted_stage
            raise Stopped("游戏断线或登录失效，助手已停止")
        return super().restore(game, report, interrupted_stage, notify)
