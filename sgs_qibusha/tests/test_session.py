"""用九游掉线与登录页面的文字样本验证按钮选择和恢复流程。"""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call

from qibusha.adb import JIUYOU_PACKAGE
from qibusha.session import JiuyouSession, LoginRequired, classify_login


def lines(*labels):
    return [SimpleNamespace(text=text, center=(100, 100 + 40 * i)) for i, text in enumerate(labels)]


class JiuyouTests(unittest.TestCase):
    def game(self, pages):
        game = Mock()
        game.replay.device.package = JIUYOU_PACKAGE
        screens = iter(SimpleNamespace(frame=lines(*labels), flags=flags) for labels, flags in pages)
        game.replay.ocr.read.side_effect = lambda frame, **kw: frame
        game.hit.side_effect = lambda screen, name: screen.flags.get(name)
        game.replay.wait.side_effect = lambda fn, **kw: fn(next(screens))
        return game

    def test_kick_then_saved_login_then_recovers_identified_battle(self):
        game = self.game([
            (["您的账号已在其他设备登录", "确定"], {}),
            (["九游", "上次登录", "快速登录"], {}),
            ([], {"official_start_game": (900, 600)}),
            ([], {"battle_plus": (50, 20)}),
        ])
        JiuyouSession().enter(game, 45)
        self.assertEqual(game.replay.tap.call_args_list, [call((100, 140)), call((100, 180)), call((900, 600))])
        game.await_battle.assert_called_once_with(45)
        game.recover.assert_called_once_with()

    def test_kick_message_without_unique_button_has_no_touch_target(self):
        state = classify_login(lines("账号已在其他设备登录", "确定", "确认"))
        self.assertEqual((state.kind, state.button), ("disconnect", None))
        self.assertIsNone(classify_login(lines("是否发动奸雄", "确定", "取消")))
        self.assertIsNone(classify_login(lines("快速登录", "切换账号")))

    def test_verification_screen_never_submits_and_different_package_is_ignored(self):
        game = self.game([(["上次登录", "请输入验证码", "一键登录"], {})])
        with self.assertRaises(LoginRequired):
            JiuyouSession().enter(game)
        game.replay.tap.assert_not_called()
        game.replay.device.package = "com.bf.sgs.hdexp"
        self.assertIsNone(JiuyouSession().locate(game, Mock()))

    def test_repeated_screen_does_not_immediately_double_tap(self):
        page = (["异地登录", "重新登录"], {})
        game = self.game([page, page, ([], {"list_search": (60, 45)})])
        JiuyouSession().enter(game)
        game.replay.tap.assert_called_once_with((100, 140))
