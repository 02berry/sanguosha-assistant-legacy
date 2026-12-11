"""账号体检、本地账号档案和日常任务的界面操作。"""

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from unicodedata import normalize

from PIL import Image, ImageChops, ImageStat

from .__main__ import DATA
from .adb import Device
from .catalog import read_json
from .daily_tree import find_ingots
from .game import ENTRY_PROMPTS, Game, region
from .home_daily import HOUSE_SEEDS, donate, field_markers, locate_rice, number, soil_plots, sow, storage_full, visit_partners
from .replay import Replay, ReplayError, ScreenTimeout, load_locators
from .vision import WindowsOcr, normalize_text


@dataclass(frozen=True)
class Task:
    title: str
    group: str
    detail: str
    default: bool = False


TASKS = {
    "signin": Task("签到和累计奖励", "账号", "领取今日签到和亮绿色的累计奖励，跳过补签。", True),
    "passes": Task("周卡和月卡", "账号", "已激活时领取，记录有效期。", True),
    "free": Task("每日特惠免费礼包", "账号", "仅在每日特惠的免费礼包页领取。", True),
    "online_gift": Task("在线礼包", "账号", "大厅右上角出现在线礼包红点时领取。", True),
    "login": Task("成长 · 每日登录", "成长", "领取成长任务里的每日登录奖励。", True),
    "tree": Task("元宝树", "成长", "免费浇水后领取树上的元宝。", True),
    "quiz": Task("那年今日 · 铜宝箱", "成长", "完成当前题目并领取任务奖励。", True),
    "home_harvest": Task("家园收获和播种", "家园", "按家园的小小人物状态选择手动或自动收获，按所选种子播种。"),
    "home_bless": Task("家园免费祈福", "家园", "仅使用当日免费祈福。"),
    "home_visit": Task("家园拜访点赞", "家园", "点赞前三位可拜访的好友，每天最多三次。"),
    "fish_bait": Task("钓鱼每日 10 个鱼饵", "钓鱼", "在阿超钓鱼开放期间领取每日鱼饵。", True),
    "fish_touch": Task("鱼宫摸鱼", "钓鱼", "只摸仍能领取的鱼，累计最多五次。"),
    "fish_exchange": Task("集市兑换鱼饵", "钓鱼", "只兑换下面勾选的鱼饵，从低价开始，用完鱼币便停止。"),
    "war_salary": Task("征战天下俸禄", "征战天下", "领取可见的每日俸禄。"),
    "war_sweep": Task("最新章节速战", "征战天下", "每关最多三次，跳过商店。"),
    "farm_free": Task("屯田商城免费品", "屯田", "执行原屯田助手已验证的两个免费品领取流程。"),
    "farm_pass": Task("屯田周卡和月卡", "屯田", "只有已激活且可领取时才操作。"),
    "farm_bait": Task("铃铛兑换鱼饵", "屯田", "只兑换勾选的鱼饵。"),
    "dou_exchange": Task("金票兑换欢乐豆", "斗地主", "选中后才兑换，每日最多六次，金票不足停止。"),
}
BAITS = {"蚯蚓": 220, "红薯块": 250, "玉米粒": 250, "爆米花": 250, "橘子": 300, "桑葚": 500, "酒": 500,
         "红虫": 600, "泡泡球鱼饵": 600, "桃": 600, "山海图": 1000, "美人鱼饵": 1000}
BAIT_ICONS = dict(zip(BAITS, ("worm", "yam", "corn", "popcorn", "orange", "mulberry", "wine", "bloodworm",
                             "bubble", "peach", "map", "siren")))
FARM_BAITS = ("蚯蚓", "红薯块", "玉米粒", "桑葚")
FARM_BAIT_CARDS = dict(zip(FARM_BAITS, ((1109, 293), (1413, 293), (504, 632), (806, 632))))
DEFAULT_TASKS = tuple(key for key, task in TASKS.items() if task.default)


def game_date():
    return datetime.now(timezone(timedelta(hours=8))).date()


class AccountStore:
    def __init__(self, path=None):
        local = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        self.path = Path(path) if path else local / "SanguoshaAssistant" / "daily_accounts.json"

    def all(self):
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        if not isinstance(value, dict):
            raise ValueError("账号档案格式不正确")
        return value

    def get(self, player):
        return self.all().get(player, {})

    def update(self, player, **fields):
        if not re.fullmatch(r"\d{6,15}", player, re.ASCII):
            raise ValueError("缺少已核实的玩家 ID")
        data = self.all()
        profile = {**data.get(player, {}), **fields}
        data[player] = profile
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent, delete=False) as output:
                temp = Path(output.name)
                json.dump(data, output, ensure_ascii=False, indent=2)
            os.replace(temp, self.path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
        return profile


def pass_record(days, today=None):
    checked = today or game_date()
    return {"days": days, "checked": checked.isoformat(),
            "expires_on": (checked + timedelta(days=days)).isoformat() if days is not None else None}


def event_period(text, reference=None):
    """读取月日范围，能处理跨年的活动档期。"""
    text = normalize("NFKC", text)
    match = re.search(r"(\d{1,2})\s*[.月/·:]\s*(\d{1,2})\s*日?\s*[-~—–至到一]+\s*"
                      r"(\d{1,2})\s*[.月/·:]\s*(\d{1,2})", text)
    if match is None:
        return None
    month, day, last_month, last_day = map(int, match.groups())
    today = reference or game_date()
    dates = []
    for year in range(today.year - 1, today.year + 2):
        try:
            first = date(year, month, day)
            last = date(year + ((last_month, last_day) < (month, day)), last_month, last_day)
        except ValueError:
            continue
        distance = (first - today).days if today < first else (today - last).days if today > last else 0
        dates.append((distance, first, last))
    if dates:
        _, first, last = min(dates)
        return {"from": first.isoformat(), "through": last.isoformat(), "open": first <= today <= last}
    return None


def read_id(ocr, frame):
    tally = {}
    roi = region(612, 309, 1190, 368)
    for scale, contrast in ((1, False), (1.4, False), (1.7, True)):
        rows = ocr.read(frame, roi, scale=scale, contrast=contrast)
        value = re.sub(r"\s+", "", "".join(line.text for line in rows))
        # 已核对账号信息页的玩家 ID 专用行，避开确认码、文明分和账号注销。
        match = re.search(r"(?:[I|l1Ｉ」]D|玩家旧|家旧)[：:]*([0-9]{6,15})(?!\d)", value, re.I)
        if match:
            tally[match[1]] = tally.get(match[1], 0) + 1
    preferred = [value for value, count in tally.items() if count >= 2]
    return preferred[0] if len(preferred) == 1 else None


class DailyGame(Game):
    def hit(self, screen, name):
        base_hit = super().hit
        if name == "daily_lobby" and any(base_hit(screen, key) for key in ENTRY_PROMPTS):
            return None
        if name == "daily_open_pass":
            point = super().hit(screen, "daily_open_pass_shifted")
            if point is not None:
                return point
        if name == "daily_open_activity":
            if point := super().hit(screen, "lobby_activity"):
                return point
        if name == "daily_open_war" and super().hit(screen, "lobby_new_ranked"):
            if super().hit(screen, "lobby_activity_new"):
                return self.point(screen, 1597, 558)
        if name == "daily_open_dou" and super().hit(screen, "lobby_new_ranked"):
            if super().hit(screen, "lobby_activity_new"):
                return self.point(screen, 1219, 806)
        point = super().hit(screen, name)
        if point is not None:
            return point
        if name == "daily_lobby":
            base_hit = super().hit
            plus = base_hit(screen, "daily_plus")
            if plus and base_hit(screen, "lobby_new_ranked") and base_hit(screen, "lobby_new_classic_mode"):
                return plus
            witnesses = sum(bool(base_hit(screen, key)) for key in (
                "daily_open_home", "daily_open_growth", "daily_lobby_alt", "daily_open_pass", "daily_open_dou",
            ))
            return plus if plus and witnesses >= 2 else None
        if name == "daily_event_fish_heading":
            return super().hit(screen, "daily_event_fish_loading")
        if name in ("daily_activity", "daily_activity_back"):
            if super().hit(screen, "activity_hub_crown"):
                return super().hit(screen, "activity_hub_back")
        if name == "daily_free_heading":
            return super().hit(screen, "daily_free_page_logo")
        coordinates = {"daily_open_activity": (1276, 815), "daily_open_war": (1578, 815),
                       "daily_open_dou": (1463, 461), "daily_open_home": (71, 675),
                       "daily_open_growth": (930, 1018), "daily_open_deals": (1230, 1018)}
        if name in coordinates and self.ready(screen):
            return self.point(screen, *coordinates[name])
        return None

    def ready(self, screen):
        return self.hit(screen, "daily_lobby")

    def match(self, name, *, required=True):
        screen = self.replay.screen()
        point = self.hit(screen, name)
        if point is None and required:
            raise ReplayError(f"画面未确认（{name}）")
        return point

    def click(self, name):
        self.replay.tap(self.match(name))

    def screen_for(self, anchor, *, timeout=5):
        return self.replay.wait(lambda screen: screen if self.hit(screen, anchor) else None,
                                timeout=timeout, description=anchor)

    def goto(self, anchor, target):
        self.click(anchor)
        return self.screen_for(target)

    def point_on(self, screen, x, y):
        self.replay.tap(self.point(screen, x, y))

    def lines(self, screen, bounds, *, scale=1.25, contrast=False):
        return self.replay.ocr.read(screen.frame, region(*bounds), scale=scale, contrast=contrast)

    def exact(self, screen, bounds, *terms):
        names = {normalize_text(term) for term in terms}
        return [row.center for row in self.lines(screen, bounds) if normalize_text(row.text) in names]

    def action(self, screen, bounds, *terms, required=True):
        buttons = self.exact(screen, bounds, *terms)
        if len(buttons) == 1:
            self.replay.tap(buttons[0])
            return True
        if required:
            raise ReplayError(f"未确认唯一的{'／'.join(terms)}按钮")
        return False

    def back(self, target=None, *, screen=None):
        if screen is None:
            screen = self.replay.screen()
        point = self.hit(screen, "daily_back") or self.hit(screen, "daily_activity_back")
        if point is None and (self.hit(screen, "daily_deals") or self.hit(screen, "daily_event_fish_heading")):
            point = self.point(screen, 1855, 68)
        if not point:
            raise ReplayError("未确认当前页面的返回按钮")
        self.replay.tap(point)
        self.replay.delay(.45)
        return self.screen_for(target) if target else self.replay.screen()

    def initial_signin(self, *, claim):
        screen = self.replay.screen()
        if point := self.hit(screen, "daily_oppo_start_notice"):
            self.replay.tap(point)
            screen = self.screen_for("daily_oppo_start_button", timeout=15)
        if point := self.hit(screen, "daily_official_start_button") or self.hit(screen, "daily_oppo_start_button"):
            self.replay.tap(point)
            screen = self.replay.wait(
                lambda frame: frame if (self.ready(frame) or self.hit(frame, "daily_signin_heading")
                                        or any(self.hit(frame, name) for name in ENTRY_PROMPTS)) else None,
                timeout=28, description="登录后的大厅、签到或活动弹窗",
            )
        if self.hit(screen, "daily_signin") or self.hit(screen, "daily_signin_heading"):
            if claim:
                self.signin(on_open_page=True)
            else:
                self.back()
        elif any(self.hit(screen, key) for key in ENTRY_PROMPTS):
            self._dismiss_entry_prompts(screen, accept=self.ready)

    def lobby(self):
        screen = self.replay.screen()
        for _ in range(5):
            if any(self.hit(screen, key) for key in ENTRY_PROMPTS):
                screen = self._dismiss_entry_prompts(screen, accept=self.ready)
            if self.ready(screen):
                return screen
            if point := self.hit(screen, "daily_tree_exit_prompt"):
                self.replay.tap(point)
                self.replay.delay(.5)
                screen = self.replay.screen()
                continue
            if (point := self.hit(screen, "daily_plus_close")) and self.hit(screen, "daily_open_settings"):
                self.replay.tap(point)
                return self.screen_for("daily_lobby")
            if self.hit(screen, "daily_back") or self.hit(screen, "daily_activity_back"):
                screen = self.back(screen=screen)
            for _ in range(4):
                if self.ready(screen):
                    return screen
                if any(self.hit(screen, key) for key in ("daily_back", "daily_activity_back", "daily_plus_close",
                                                         "daily_tree_exit_prompt", *ENTRY_PROMPTS)):
                    break
                self.replay.delay(.23)
                screen = self.replay.screen()
        raise ReplayError("请让游戏回到大厅后重试日常")

    def account(self):
        self.lobby()
        self.goto("daily_plus", "daily_plus_panel")
        self.goto("daily_open_settings", "daily_settings_account_tab")
        screen = self.goto("daily_settings_account_tab", "daily_account_heading")
        player = read_id(self.replay.ocr, screen.frame)
        self.point_on(screen, 1860, 155)
        self.screen_for("daily_lobby")
        if player is None:
            raise ReplayError("未能两次一致读出玩家 ID，请检查账号信息页")
        return player

    def signin(self, *, on_open_page=False):
        if not on_open_page:
            self.lobby()
            self.goto("daily_plus", "daily_plus_panel")
            self.goto("daily_open_signin", "daily_signin_heading")
        screen = self.screen_for("daily_signin_heading")
        claimed = 0
        point = self.hit(screen, "daily_signin_button")
        if point is None and self._green(screen, region(373, 815, 657, 907), .08):
            buttons = self.exact(screen, (415, 810, 638, 912), "签到")
            if len(buttons) == 1:
                point = buttons[0]
        if point:
            self.replay.tap(point)
            claimed += 1
            self.replay.delay(.6)
            screen = self.replay.screen()
            if not self.hit(screen, "daily_signin_heading"):
                screen = self.dismiss_reward("daily_signin_heading")
        for upper, lower in ((323, 403), (583, 661), (845, 932)):
            if self.action(screen, (1065, upper, 1292, lower), "领取", required=False):
                claimed += 1
                self.replay.delay(.45)
                screen = self.dismiss_reward("daily_signin_heading")
        self.back()
        return f"签到／累计奖励已处理 {claimed} 项" if claimed else "签到和累计奖励暂无可领取，已跳过"

    def dismiss_reward(self, anchor):
        screen = self.replay.screen()
        if self.hit(screen, anchor):
            return screen
        if self.hit(screen, "daily_receipt"):
            self.point_on(screen, 961, 900)
        return self.screen_for(anchor, timeout=3)

    def close_shortage(self, screen):
        """余额不足时只关闭已认出的提示；同时出现两个按钮时选取消。"""
        area = (418, 267, 1502, 838)
        text = "".join(normalize_text(row.text) for row in self.lines(screen, area))
        if not any(mark in text for mark in ("不足", "不够", "次数已用完", "达到兑换上限", "已达到上限")):
            return False
        options = ("取消", "确定", "关闭")
        for label in options:
            if self.action(screen, (475, 511, 1445, 878), label, required=False):
                self.replay.delay(.4)
                return True
        raise ReplayError("识别到数量不足，但未确认提示框的关闭按钮")

    def online_gift(self):
        screen = self.lobby()
        point = self.hit(screen, "daily_online_gift")
        patch = screen.frame.crop(region(1882, 15, 1911, 43)).convert("RGB")
        has_badge = sum(r > 95 and r > g * 1.6 and g > b * 1.2 for r, g, b in patch.getdata()) > patch.width * patch.height * .26
        if not (point and has_badge):
            return "无可领红点，已跳过"
        self.replay.tap(point)
        self.replay.delay(.6)
        self.dismiss_reward("daily_lobby")
        return "已处理在线礼包"

    def passes(self, *, claim, cached=None):
        self.lobby()
        screen = self.goto("daily_open_pass", "daily_month_tab")
        observed = {}
        count = 0
        for key, anchor in (("month", None), ("week", "daily_week_tab")):
            if anchor:
                screen = self.goto(anchor, "daily_week_tab_active")
            record = (cached or {}).get(key, {})
            if not claim or (record.get("expires_on") or "") <= game_date().isoformat():
                days = None
                for scale in (1.2, 1.65, 2):
                    lines = self.lines(screen, (679, 950, 1195, 1018), scale=scale)
                    text = "".join(line.text.replace(" ", "") for line in lines)
                    if match := re.search(r"有效期[：:]?(\d{1,5})天", text):
                        days = int(match[1])
                        break
                record = pass_record(days)
            observed[key] = record
            if claim and (record.get("expires_on") or "") > game_date().isoformat():
                if self.action(screen, (768, 852, 1049, 938), "领取", required=False):
                    count += 1
                    self.replay.delay(.55)
                    screen = self.dismiss_reward("daily_week_tab_active" if anchor else "daily_month_tab")
        self.back("daily_lobby")
        return observed, count

    def free_offers(self):
        self.lobby()
        screen = self.goto("daily_open_deals", "daily_deals")
        if not self.hit(screen, "daily_free_heading"):
            for _ in range(2):
                self.point_on(screen, 93, 493)
                try:
                    screen = self.screen_for("daily_free_tab_label", timeout=2)
                    break
                except ScreenTimeout:
                    screen = self.screen_for("daily_deals")
            else:
                raise ReplayError("未看到每日特惠的免费礼包入口")
            screen = self.goto("daily_free_tab_label", "daily_free_heading")
        count = 0
        previous = None
        for _ in range(80):
            buttons = self.exact(screen, (1638, 327, 1885, 963), "领取")
            if buttons:
                self.replay.tap(min(buttons, key=lambda p: p[1]))
                self.replay.delay(.55)
                updated = self.dismiss_reward("daily_free_heading")
                if screen.frame.crop(region(1638, 327, 1885, 963)).tobytes() == updated.frame.crop(
                    region(1638, 327, 1885, 963)
                ).tobytes():
                    raise ReplayError("免费礼包点击后状态未变化，保留页面")
                screen = updated
                count += 1
                continue
            body = screen.frame.crop(region(1220, 274, 1512, 927)).tobytes()
            if body == previous:
                break
            previous = body
            self.replay.device.swipe(self.point(screen, 1510, 908), self.point(screen, 1510, 407), 450)
            self.replay.delay(.48)
            screen = self.screen_for("daily_free_heading")
        self.back("daily_lobby")
        return f"已领取 {count} 个免费礼包" if count else "当前礼包已领或未开放，已跳过"

    def enter_growth(self, *, main=False):
        self.lobby()
        screen = self.goto("daily_open_growth", "daily_growth")
        if main and not self.hit(screen, "daily_growth_activity_heading"):
            self.point_on(screen, 220, 353)
            self.screen_for("daily_growth_activity_heading", timeout=4)
        self.replay.delay(.4)
        return self.replay.screen()

    def login_reward(self):
        screen = self.enter_growth(main=True)
        row = self.growth_row(screen, "login")
        claimed = row is not None and self.claim_growth(screen, row)
        self.back("daily_lobby")
        return "已处理每日登录奖励" if claimed else "每日登录暂无可领取，已跳过"

    def growth_row(self, screen, task):
        if not self.hit(screen, "daily_growth_activity_heading"):
            return None
        template = self.locators[f"daily_growth_{task}_title"]["template"].convert("RGB")
        matches = []
        for y in range(330, 875, 3):
            patch = screen.frame.crop(region(897, y, 1098, y + 45)).resize(template.size)
            error = sum(ImageStat.Stat(ImageChops.difference(template, patch)).mean) / (3 * 255)
            if error <= .106:
                matches.append((error, y + 53))
        return min(matches)[1] if matches else None

    def claim_growth(self, screen, y):
        template = self.locators["daily_growth_login_claim"]["template"].convert("RGB")
        patch = screen.frame.crop(region(1441, y-39, 1631, y+41)).resize(template.size)
        error = sum(ImageStat.Stat(ImageChops.difference(template, patch)).mean) / (3 * 255)
        if error <= .08:
            self.point_on(screen, 1538, y)
        elif not self.action(screen, (1411, y - 48, 1675, y + 48), "领取", required=False):
            return False
        self.replay.delay(.55)
        self.dismiss_reward("daily_growth")
        return True

    def tree(self):
        screen = self.replay.screen()
        if not self.hit(screen, "daily_tree_screen"):
            self.enter_growth()
            self.goto("daily_growth_rewards", "daily_tree_row")
            screen = self.goto("daily_tree_row", "daily_tree_screen")
        if self.tree_finished(screen):
            self.lobby()
            return "今日元宝已摘完，已跳过"
        point = self.hit(screen, "daily_tree_water_small") or self.hit(screen, "daily_tree_water")
        if point is None:
            labels = self.exact(screen, (100, 73, 590, 300), "浇水")
            point = labels[0] if len(labels) == 1 else None
        if point:
            self.replay.tap(point)
            self.replay.delay(1.55)
        count = 0
        misses = 0
        attempted = []
        finished = False
        for _ in range(24):
            screen = self.replay.screen()
            if self.hit(screen, "daily_tree_done"):
                finished = True
                break
            for x, y, _score in find_ingots(screen.frame.image, DATA / "ui" / "daily"):
                if all((x - px)**2 + (y - py)**2 > 45**2 for px, py in attempted):
                    self.point_on(screen, x, y)
                    attempted.append((x, y))
                    count += 1
                    misses = 0
                    self.replay.delay(.28)
                    break
            else:
                if self.tree_finished(screen):
                    finished = True
                    break
                misses += 1
                if misses >= 5:
                    break
                self.replay.delay(.30)
        self.lobby()
        if finished:
            return f"已摘完今日元宝，点击 {count} 个" if count else "今日元宝已摘完，已跳过"
        if count:
            raise ReplayError(f"点击了 {count} 个元宝，未确认全部摘完，已回到大厅")
        return "暂无可确认的元宝，已回到大厅"

    def tree_finished(self, screen):
        if self.hit(screen, "daily_tree_done"):
            return True
        title = "".join(normalize_text(row.text) for row in self.lines(screen, (596, 430, 1324, 487)))
        return "明天再来" in title and "摘完" in title

    def quiz(self):
        screen = self.enter_growth(main=True)
        y = self.growth_row(screen, "quiz")
        if y is None:
            self.lobby()
            return "铜宝箱任务未显示，已跳过"
        bounds = (1411, y - 48, 1675, y + 48)
        if self.exact(screen, bounds, "已领取", "任务完成", "已完成"):
            self.lobby()
            return "铜宝箱已领取，已跳过"
        if self.claim_growth(screen, y):
            self.back("daily_lobby")
            return "已领取铜宝箱"
        if not self.action(screen, bounds, "前往", required=False):
            self.back("daily_lobby")
            return "铜宝箱暂无可领取或可答题，已跳过"
        screen = self.screen_for("daily_quiz_panel")
        for marker in ("daily_quiz_first", "daily_quiz_second"):
            if not self.hit(screen, marker):
                raise ReplayError("题号未确认，保留答题页面")
            # 当前已核对实际的左右两项版式。题目切换后重新读，不重放上一题的坐标。
            answers = []
            for box, letter, x in (((921, 604, 1030, 662), "A", 1055),
                                    ((1348, 604, 1472, 662), "B", 1506)):
                candidates = self.lines(screen, box, scale=1.55)
                if self.hit(screen, f"daily_quiz_option_{letter.lower()}") or any(
                    re.match(rf"{letter}\b|{letter}[.．、:]", row.text.strip(), re.I) for row in candidates
                ):
                    answers.append(x)
            if len(answers) != 2:
                raise ReplayError("当前选项版式未确认，保留答题页面")
            expected = "daily_quiz_second" if marker.endswith("first") else "daily_growth"
            for x in answers:
                self.point_on(screen, x, 635)
                try:
                    screen = self.screen_for(expected, timeout=4)
                    if expected == "daily_growth" and self.hit(screen, "daily_quiz_panel"):
                        raise ScreenTimeout("仍处于答题画面")
                    break
                except ScreenTimeout:
                    screen = self.screen_for(marker, timeout=2)
            else:
                raise ReplayError("题目没有进入下一步")
        y = self.growth_row(screen, "quiz")
        if y is not None and self.claim_growth(screen, y):
            self.back("daily_lobby")
            return "已完成答题并领取铜宝箱"
        self.back("daily_lobby")
        return "已完成答题，领取按钮尚未确认"

    def enter_home(self):
        self.lobby()
        self.click("daily_open_home")
        self.house_auto_receipt = False
        self.house_auto_crops = set()
        screen = self.replay.wait(lambda s: s if (self.hit(s, "daily_home_base")
                                                  or self.hit(s, "daily_home_harvest_notice")) else None,
                                  timeout=9, description="进入家园或甄姬收获通知")
        if point := self.hit(screen, "daily_home_harvest_notice"):
            self.house_auto_receipt = True
            summary = "".join(normalize_text(row.text) for row in self.lines(screen, (624, 346, 1323, 695)))
            self.house_auto_crops = {crop for crop in HOUSE_SEEDS if crop in summary}
            self.replay.tap(point)
            screen = self.screen_for("daily_home_base")
        return screen

    def home_profile(self):
        self.enter_home()
        partners = visit_partners(self, read_offers=True)
        deployed = next((item["placed"] for item in partners if item["name"] == "小小甄姬"), None)
        self.back("daily_home_base")
        self.back("daily_lobby")
        label = {True: "小小甄姬已放置", False: "小小甄姬未放置", None: "小小甄姬状态未确认"}[deployed]
        return {"zhenji": deployed, "description": label, "partners": partners, "seeds": tuple(HOUSE_SEEDS)}

    def farm_bait(self, choices):
        self.screen_for("daily_farm_map_shop", timeout=8)
        self.goto("daily_farm_map_shop", "daily_farm_shop")
        screen = self.goto("daily_farm_shop_bells", "daily_farm_bell_heading")
        outcomes = []
        for name in choices["farm_baits"]:
            if name not in FARM_BAIT_CARDS:
                continue
            suffix = BAIT_ICONS[name]
            x, y = FARM_BAIT_CARDS[name]
            if not self.hit(screen, "daily_farm_bait_" + suffix):
                outcomes.append(f"{name}未确认")
                continue
            sold = self.hit(screen, "daily_farm_sold_" + suffix)
            if sold or self.exact(screen, (x-131, y+182, x+129, y+259), "已售罄", "已售"):
                outcomes.append(f"{name}已售罄")
                continue
            price = number(self, screen, (x-20, y+190, x+109, y+267), approximate=True)
            balance = number(self, screen, (1495, 32, 1593, 90))
            if price is None or balance is None or price == 0:
                outcomes.append(f"{name}报价或铃铛余额未确认")
                continue
            if balance < price:
                outcomes.append(f"{name}铃铛不足")
                continue
            price_anchor = self.locators["daily_farm_bell_price"]["template"]
            patch = screen.frame.crop(region(x-49, y+213, x+6, y+257)).resize(price_anchor.size)
            if sum(ImageStat.Stat(ImageChops.difference(price_anchor, patch)).mean) > 85:
                outcomes.append(f"{name}付款币种未确认")
                continue
            self.point_on(screen, x, y+237)
            self.replay.delay(.6)
            changed = self.replay.screen()
            if self.close_shortage(changed):
                outcomes.append(f"{name}数量不足提示已关闭")
                screen = self.screen_for("daily_farm_bell_heading")
                continue
            if not self.hit(changed, "daily_farm_bell_heading"):
                detail = "".join(normalize_text(row.text) for row in self.lines(changed, (437, 276, 1491, 787)))
                if name in detail and str(price) in detail and "铃铛" in detail:
                    self.action(changed, (535, 580, 1400, 897), "确定", "确认兑换", required=False)
            screen = self.dismiss_reward("daily_farm_bell_heading")
            after = number(self, screen, (1495, 32, 1593, 90))
            if after != balance - price:
                outcomes.append(f"{name}未确认扣减，停止本次屯田兑换")
                break
            outcomes.append(f"{name}已兑换")
        self.goto("daily_farm_shop_close", "daily_farm_map_shop")
        self.click("daily_farm_map_back")
        self.lobby()
        return "；".join(outcomes) or "无勾选项"

    def home_harvest(self, choices):
        screen = self.enter_home()
        auto_receipt = self.house_auto_receipt
        auto_crops = set(self.house_auto_crops)
        donated = {}
        captured = []
        if storage_full(self, screen):
            donated = donate(self)
            if donated:
                self.back("daily_lobby")
                screen = self.enter_home()
                auto_receipt |= self.house_auto_receipt
                auto_crops.update(self.house_auto_crops)
            else:
                screen = self.screen_for("daily_home_base")
        screen, markers = locate_rice(self, screen)
        for _ in range(2):
            shortage = False
            for x, y in markers:
                self.point_on(screen, x, y)
                self.replay.delay(.31)
                screen = self.screen_for("daily_home_base")
                if storage_full(self, screen):
                    shortage = True
                    break
                if not any((x-px)**2 + (y-py)**2 < 22**2 for px, py in field_markers(self, screen)):
                    captured.append((x, y))
            if not shortage:
                break
            more = donate(self)
            if not more:
                break
            for name, quantity in more.items():
                donated[name] = donated.get(name, 0) + quantity
            self.back("daily_lobby")
            screen = self.enter_home()
            auto_receipt |= self.house_auto_receipt
            auto_crops.update(self.house_auto_crops)
            screen, markers = locate_rice(self, screen)
        plots = soil_plots(self, screen) or [(x + 5, y + 97) for x, y in captured]
        crop = choices.get("seed")
        if crop not in HOUSE_SEEDS:
            if captured:
                auto_crops.add("水稻")
            crop = next(iter(auto_crops)) if len(auto_crops) == 1 else None
        planted, short_seed = sow(self, screen, plots, crop) if crop and plots else (0, False)
        detail = "、".join(f"{name} {quantity}" for name, quantity in donated.items()) or "无新增赠送"
        self.back("daily_lobby")
        return (f"{detail}；手动收割 {len(captured)} 块" + ("，收到甄姬自动收获通知" if auto_receipt else "")
                + (f"；播种 {crop} {planted} 块" if planted else "；无可确认的新增播种")
                + ("，已关闭种子不足提示" if short_seed else ""))

    def home_bless(self):
        self.enter_home()
        screen = self.goto("daily_home_bless_button", "daily_home_bless_heading")
        button = self.hit(screen, "daily_home_free_bless")
        if button and self.exact(screen, (1474, 851, 1833, 981), "免费祈福"):
            self.replay.tap(button)
            self.replay.delay(.55)
        self.back("daily_home_base")
        self.back("daily_lobby")
        return "免费祈福已检查"

    def home_visit(self):
        self.enter_home()
        screen = self.goto("daily_home_visit_button", "daily_home_visit_list")
        count = 0
        for anchor in ("daily_home_visit_first", "daily_home_visit_second", "daily_home_visit_third"):
            quota = "".join(row.text.replace(" ", "") for row in self.lines(screen, (641, 141, 963, 192)))
            if re.search(r"0[/／]3", quota) or not self.hit(screen, anchor):
                break
            self.replay.tap(self.hit(screen, anchor))
            screen = self.screen_for("daily_home_like")
            self.replay.tap(self.hit(screen, "daily_home_like"))
            self.replay.delay(.65)
            count += 1
            screen = self.back("daily_home_visit_list")
        self.back("daily_home_base")
        self.back("daily_lobby")
        return f"已拜访并点赞 {count} 位好友"

    def seven_progress(self):
        self.lobby()
        screen = self.goto("daily_open_activity", "daily_activity")
        if self.hit(screen, "daily_open_seven"):
            self.goto("daily_open_seven", "list_search")
        else:
            self._enter_list()
        progress = self.progress()
        self.lobby()
        return progress

    def fishing_period(self):
        self.lobby()
        screen = self.goto("daily_open_deals", "daily_deals")
        events = self.hit(screen, "daily_events_tab")
        if events is None:
            labels = self.exact(screen, (20, 231, 178, 305), "限时活动")
            events = labels[0] if len(labels) == 1 else self.point(screen, 94, 246)
        self.replay.tap(events)
        self.replay.delay(.45)
        period = None
        for _ in range(7):
            screen = self.screen_for("daily_deals")
            if self.hit(screen, "daily_event_fish_heading"):
                period = self.read_fishing_period(screen)
                break
            rows = self.lines(screen, (209, 147, 469, 1000), scale=1.05)
            labels = {"阿超钓鱼", "阿起钓鱼", "阿勺鱼", "阝勺鱼", "屯田钓清欢", "屯田钓黄欢", "屯田钓欢"}
            row = next((line.center for line in rows if normalize_text(line.text) in labels), None)
            if row:
                self.replay.tap(row)
                self.replay.delay(.6)
                try:
                    screen = self.screen_for("daily_event_fish_heading", timeout=4)
                except ScreenTimeout:
                    break
                period = self.read_fishing_period(screen)
                break
            self.replay.device.swipe(self.point(screen, 388, 940), self.point(screen, 388, 340), 440)
            self.replay.delay(.58)
        if period is not None:
            self.screen_for("daily_back", timeout=12)
        self.back("daily_lobby")
        return period

    def read_fishing_period(self, screen):
        for scale in (1.2, 1.55, 1.95):
            lines = self.lines(screen, (1010, 922, 1557, 995), scale=scale)
            if period := event_period(" ".join(line.text for line in lines)):
                return period
        return None

    def market_tile(self, screen):
        locator = self.locators["daily_activity_market"]
        left, top, right, lower = locator["region"]
        width, height = round((right - left) * 960), round((lower - top) * 540)
        y = round(top * 540)
        image = screen.frame.image.resize((960, 540), Image.Resampling.BILINEAR)
        pattern = locator["template"].resize((width, height), Image.Resampling.BILINEAR)
        score = min((sum(ImageStat.Stat(ImageChops.difference(
            pattern, image.crop((x, y, x + width, y + height)))).mean) / (3 * 255), x)
                    for x in range(28, 932 - width, 3))
        if score[0] <= .095:
            return screen.frame.point(((score[1] + width / 2) / 960, 550 / 1080))
        return None

    def enter_fishing(self, *, for_daily=True):
        screen = self.replay.screen()
        if self.fish_resource_offer(screen):
            screen = self.download_fishing_resources(screen)
        if self.hit(screen, "daily_fish_cast"):
            if not for_daily:
                return screen
            return self.goto("daily_fish_back_cast", "daily_fish_home")
        if self.hit(screen, "daily_fish_home"):
            return screen
        if not self.hit(screen, "daily_market_heading"):
            self.lobby()
            screen = self.goto("daily_open_activity", "daily_activity")
            for _ in range(5):
                if point := self.market_tile(screen):
                    self.replay.tap(point)
                    self.screen_for("daily_market_heading")
                    break
                if not (self.hit(screen, "daily_activity") or self.hit(screen, "daily_back")):
                    raise ReplayError("活动场翻页后未能确认页面")
                self.replay.device.swipe(self.point(screen, 1410, 510), self.point(screen, 753, 510), 570)
                self.replay.delay(.85)
                screen = self.replay.screen()
            else:
                self.enter_home()
                self.goto("daily_home_market", "daily_market_heading")
        self.click("daily_market_fish")
        screen = self.replay.wait(lambda frame: frame if (self.hit(frame, "daily_fish_cast")
                                                           or self.hit(frame, "daily_fish_home")
                                                           or self.fish_resource_offer(frame)) else None,
                                  description="进入阿超钓鱼")
        if self.fish_resource_offer(screen):
            screen = self.download_fishing_resources(screen)
            if self.hit(screen, "daily_market_heading"):
                self.click("daily_market_fish")
                screen = self.replay.wait(lambda frame: frame if (self.hit(frame, "daily_fish_cast")
                                                                   or self.hit(frame, "daily_fish_home")) else None,
                                          description="下载后进入阿超钓鱼")
        if for_daily and self.hit(screen, "daily_fish_cast"):
            return self.goto("daily_fish_back_cast", "daily_fish_home")
        return screen

    def fish_resource_offer(self, screen):
        return self.hit(screen, "daily_fish_resource_title") and self.hit(screen, "daily_fish_resource_row")

    def download_fishing_resources(self, screen):
        if point := self.hit(screen, "daily_fish_resource_button"):
            self.replay.tap(point)
            self.replay.notify("正在下载官服钓鱼玩法资源")
        try:
            return self.replay.wait(
                lambda frame: frame if not self.fish_resource_offer(frame) and any(
                    self.hit(frame, name) for name in ("daily_fish_cast", "daily_fish_home", "daily_market_heading")
                ) else None, timeout=52, interval=.6, description="钓鱼资源下载完成")
        except ScreenTimeout:
            current = self.replay.screen()
            if self.fish_resource_offer(current) and (dismiss := self.hit(current, "daily_fish_resource_dismiss")):
                self.replay.tap(dismiss)
            raise

    def leave_fishing(self):
        self.goto("daily_fish_back_cast", "daily_market_heading")
        self.back()
        self.lobby()

    def fish_bait(self):
        screen = self.enter_fishing()
        button = None if self.hit(screen, "daily_fish_bait_claimed") else self.hit(screen, "daily_fish_chest")
        if button:
            self.replay.tap(button)
            self.replay.delay(.7)
            self.dismiss_reward("daily_fish_home")
            screen = self.screen_for("daily_fish_bait_claimed", timeout=4)
        claimed = self.hit(screen, "daily_fish_bait_claimed")
        self.leave_fishing()
        return "每日十鱼饵显示已领取" if claimed else "未显示可操作的每日鱼饵宝箱"

    def fish_touch_quota(self, screen):
        for bounds, scale, contrast in (((38, 1005, 484, 1055), 1.35, False),
                                        ((371, 1005, 471, 1062), 2.1, True),
                                        ((371, 1005, 471, 1062), 2.65, False)):
            lines = self.lines(screen, bounds, scale=scale, contrast=contrast)
            text = "".join(row.text.replace(" ", "") for row in lines)
            if match := re.search(r"([0-5])\s*[/／]\s*5", text):
                return int(match[1])
        readings = []
        for scale in (1.3, 2.1, 2.7):
            rows = self.lines(screen, (381, 1004, 449, 1059), scale=scale, contrast=True)
            for row in rows:
                if row.box[0] <= self.point(screen, 406, 1026)[0] and re.fullmatch(r"[0-5]", row.text.strip()):
                    readings.append(int(row.text.strip()))
        if len(readings) >= 2 and len(set(readings)) == 1:
            return readings[0]
        return None

    def touchable_fish(self, screen):
        tags = ((895, 150), (1210, 181), (1670, 183), (763, 391), (1068, 470), (1414, 408),
                (1763, 405), (856, 685), (1257, 689), (1605, 658))
        for x, y in tags:
            lines = self.lines(screen, (x - 67, y - 24, x + 61, y + 28), scale=2)
            text = "".join(row.text.replace(" ", "") for row in lines)
            if re.search(r"[xX×][1-9]\d{1,4}", text):
                return self.point(screen, x, y + 86)
        return None

    def fish_touch(self):
        self.enter_fishing()
        screen = self.goto("daily_fish_palace_button", "daily_fish_palace")
        quota = self.fish_touch_quota(screen)
        if quota is None:
            raise ReplayError("鱼宫剩余摸鱼次数未读清")
        count = 0
        for index in range(1, 6):
            if quota <= 0:
                break
            self.goto("daily_fish_visit_button", "daily_fish_visit_list")
            screen = self.goto(f"daily_fish_visit_{index}", "daily_fish_palace")
            while quota > 0:
                point = self.touchable_fish(screen)
                if point is None:
                    break
                self.replay.tap(point)
                self.screen_for("daily_fish_touch_dialog")
                self.click("daily_fish_touch_confirm")
                self.replay.delay(.65)
                screen = self.replay.screen()
                if self.hit(screen, "daily_fish_touch_dialog"):
                    self.point_on(screen, 1012, 897)
                    self.replay.delay(.35)
                screen = self.dismiss_reward("daily_fish_palace")
                remaining = self.fish_touch_quota(screen)
                if remaining is None or remaining >= quota:
                    raise ReplayError("摸鱼次数未减少，保留鱼宫现场")
                count += quota - remaining
                quota = remaining
            self.goto("daily_fish_own_button", "daily_fish_palace")
        self.goto("daily_fish_back_cast", "daily_fish_home")
        self.leave_fishing()
        return f"累计摸鱼 {count} 次"

    def locate_bait(self, screen, name):
        return self.vertical_match(screen, f"daily_bait_{BAIT_ICONS[name]}", 125, 419, .08)

    def vertical_match(self, screen, name, first_y, last_y, threshold):
        locator = self.locators[name]
        left, top, right, lower = locator["region"]
        width, height = round((right - left) * 960), round((lower - top) * 540)
        x = round(left * 960)
        image = screen.frame.image.resize((960, 540), Image.Resampling.BILINEAR)
        pattern = locator["template"].resize((width, height), Image.Resampling.BILINEAR)
        score, y = min((sum(ImageStat.Stat(ImageChops.difference(
            pattern, image.crop((x, y, x + width, y + height)))).mean) / (3 * 255), y)
                       for y in range(first_y, last_y, 2))
        if score < threshold:
            return (round((left + right) * 960), 2*y + height)
        return None

    def fish_balance(self, screen):
        values = set()
        for scale in (1.2, 1.7):
            lines = self.lines(screen, (1351, 78, 1493, 128), scale=scale)
            for row in lines:
                if value := re.fullmatch(r"\d{1,8}", normalize_text(row.text)):
                    values.add(int(value[0]))
        return next(iter(values)) if len(values) == 1 else None

    def fish_price_matches(self, screen, x, y, name):
        price = BAITS[name]
        price_text = "".join(row.text.strip() for row in self.lines(
            screen, (x - 13, y + 134, x + 87, min(y + 190, 984)), scale=2.1, contrast=True))
        if re.search(rf"(?<!\d){price}(?!\d)", price_text):
            return True
        icon = self.locators[f"daily_bait_{BAIT_ICONS[name]}"]["region"]
        bill = self.locators[f"daily_bait_bill_{BAIT_ICONS[name]}"]
        pattern = bill["template"]
        shift = y - round((icon[1] + icon[3]) * 540)
        left = round(bill["region"][0] * 1920)
        top = round(bill["region"][1] * 1080) + shift
        for offset in (-5, -3, -1, 0, 1, 3, 5):
            patch = screen.frame.crop(region(left, top + offset, left + pattern.width,
                                             top + offset + pattern.height)).resize(pattern.size)
            if sum(ImageStat.Stat(ImageChops.difference(pattern, patch)).mean) < 46:
                return True
        return False

    def fish_exchange(self, choices):
        self.enter_fishing()
        screen = self.goto("daily_fish_fair_button", "daily_fish_fair")
        completed = []
        exhausted = False
        for name in sorted((name for name in choices["baits"] if name in BAITS), key=BAITS.get):
            price = BAITS[name]
            for _ in range(4):
                position = self.locate_bait(screen, name)
                if position is not None and position[1] + 165 <= 975:
                    break
                start = self.point(screen, 947, 869)
                self.replay.device.swipe(start, self.point(screen, 947, 606), 450)
                self.replay.delay(.55)
                screen = self.screen_for("daily_fish_fair")
            else:
                raise ReplayError(f"鱼饵 {name} 未确认所在商品格")
            before = self.fish_balance(screen)
            if before is None:
                raise ReplayError("鱼币余额未确认")
            if before < price:
                exhausted = True
                break
            x, y = position
            offer = "".join(row.text.replace(" ", "") for row in self.lines(
                screen, (x - 107, y + 66, x + 115, min(y + 188, 981)), scale=1.6))
            if re.search(r"0[/／]1", offer):
                continue
            if not re.search(r"1[/／]1", offer) or not self.fish_price_matches(screen, x, y, name):
                raise ReplayError(f"{name}的今日额度或鱼币报价未确认")
            self.point_on(screen, x, y + 158)
            self.replay.delay(.6)
            changed = self.replay.screen()
            if self.close_shortage(changed):
                exhausted = True
                break
            if self.fish_balance(changed) != before - price:
                detail = "".join(normalize_text(row.text) for row in self.lines(changed, (455, 275, 1463, 800)))
                confirmation = self.exact(changed, (473, 590, 1481, 916), "确定", "确认兑换")
                if name in detail and str(price) in detail and len(confirmation) == 1:
                    self.replay.tap(confirmation[0])
                    self.replay.delay(.65)
                changed = self.dismiss_reward("daily_fish_fair")
            if self.fish_balance(changed) != before - price:
                raise ReplayError(f"{name}兑换后的余额变化未确认，已停止后续兑换")
            screen = changed
            completed.append(name)
        self.goto("daily_fish_back_cast", "daily_fish_home")
        self.leave_fishing()
        summary = "已兑换 " + "、".join(completed) if completed else "本次无新增兑换"
        return summary + ("，鱼币不足" if exhausted else "")

    def enter_war(self):
        self.lobby()
        return self.goto("daily_open_war", "daily_war_map")

    def war_salary(self):
        screen = self.enter_war()
        paid = self.action(screen, (0, 71, 410, 302), "每日俸禄", "俸禄", required=False)
        if paid:
            self.replay.delay(.6)
            self.dismiss_reward("daily_war_map")
        self.back("daily_lobby")
        return "已处理每日俸禄" if paid else "当前未显示可领取的俸禄"

    def war_sweep(self):
        self.enter_war()
        self.goto("daily_war_tasks_button", "daily_war_tasks")
        screen = self.goto("daily_war_fast_button", "daily_war_sweep_heading")
        if not self.hit(screen, "daily_war_sweep_latest"):
            raise ReplayError("默认选中的最新章节未确认，保留速战页面")
        count = 0
        previous = None
        for _ in range(18):
            quotas = self.war_rows(screen)
            if not quotas:
                content = screen.frame.crop(region(640, 230, 1310, 878)).tobytes()
                if content == previous:
                    break
                previous = content
                self.replay.device.swipe(self.point(screen, 1321, 842), self.point(screen, 1321, 405), 460)
                self.replay.delay(.55)
                screen = self.screen_for("daily_war_sweep_heading")
                continue
            for y, remaining in quotas:
                for _ in range(remaining):
                    if (stamina := self.war_stamina(screen)) is None:
                        raise ReplayError("速战体力未确认")
                    if stamina < 10:
                        self.leave_war_sweep()
                        return f"已速战 {count} 次，体力不足"
                    if not self.war_sweep_button(screen, y):
                        raise ReplayError("只允许点击已核对消耗 10 体力的速战按钮")
                    self.point_on(screen, 1527, y + 56)
                    self.replay.delay(.55)
                    screen = self.dismiss_reward("daily_war_sweep_heading")
                    if self.war_stamina(screen) != stamina - 10:
                        raise ReplayError("速战后的体力未确认扣除，保留现场")
                    count += 1
        self.leave_war_sweep()
        return f"最新章节共速战 {count} 次"

    def war_rows(self, screen):
        entries = []
        for line in self.lines(screen, (1395, 232, 1606, 883), scale=1.5):
            if match := re.search(r"([1-3])\s*[/／]\s*3", line.text):
                y = round(line.center[1] / screen.frame.size[1] * 1080)
                if y + 75 <= 898:
                    entries.append((y, int(match[1])))
        return sorted(entries)

    def war_stamina(self, screen):
        for line in self.lines(screen, (1156, 20, 1257, 72), scale=1.65, contrast=True):
            if count := re.fullmatch(r"\d{1,5}", normalize_text(line.text)):
                return int(count[0])
        return None

    def war_sweep_button(self, screen, row_y):
        pattern = self.locators["daily_war_sweep_cost"]["template"]
        for dy in (-5, 0, 5):
            patch = screen.frame.crop(region(1390, row_y + 27 + dy, 1496, row_y + 78 + dy)).resize(pattern.size)
            if sum(ImageStat.Stat(ImageChops.difference(pattern, patch)).mean) < 54:
                return True
        return False

    def leave_war_sweep(self):
        self.screen_for("daily_war_sweep_heading")
        self.back("daily_war_tasks")
        self.back("daily_war_map")
        self.back("daily_lobby")

    def dou_exchange(self, choices):
        limit = choices.get("dou_limit", 6)
        if type(limit) is not int or not 1 <= limit <= 6:
            raise ValueError("欢乐豆每日次数须为 1–6")
        self.lobby()
        self.goto("daily_open_dou", "daily_dou_lobby")
        screen = self.goto("daily_dou_store_button", "daily_dou_store")
        count = 0
        why = "已达到设定的每日次数"
        for _ in range(limit):
            if not self.hit(screen, "daily_dou_beans"):
                raise ReplayError("欢乐豆商品未确认")
            quota = "".join(row.text.replace(" ", "") for row in self.lines(
                screen, (709, 258, 770, 285), scale=2.3))
            available = re.search(r"([0-6])[/／]6", quota)
            if not available:
                raise ReplayError("欢乐豆今日兑换次数未读清")
            if 6 - int(available[1]) >= limit:
                break
            tickets = self.dou_tickets(screen)
            if tickets is None:
                raise ReplayError("金票余额未读清")
            if tickets < 1000:
                why = "金票不足"
                break
            self.click("daily_dou_cost")
            self.replay.delay(.55)
            screen = self.replay.screen()
            if self.close_shortage(screen):
                why = "兑换额度或金票不足"
                break
            if self.dou_tickets(screen) != tickets - 1000:
                detail = "".join(normalize_text(row.text) for row in self.lines(screen, (451, 270, 1470, 827)))
                buttons = self.exact(screen, (491, 554, 1422, 934), "确定", "确认兑换")
                if "欢乐豆" in detail and "1000" in detail and len(buttons) == 1:
                    self.replay.tap(buttons[0])
                    self.replay.delay(.55)
                screen = self.dismiss_reward("daily_dou_store")
            if self.dou_tickets(screen) != tickets - 1000:
                raise ReplayError("金票扣减未确认，已停止后续兑换")
            count += 1
        self.back("daily_dou_lobby")
        self.back("daily_lobby")
        return f"共兑换 {count} 次欢乐豆" if count else f"{why}，已跳过"

    def dou_tickets(self, screen):
        readings = []
        for scale in (1.65, 2.3, 2.9):
            rows = self.lines(screen, (1087, 28, 1220, 69), scale=scale)
            for row in rows:
                text = normalize_text(row.text).translate(str.maketrans({"j": "1", "l": "1", "i": "1"}))
                if value := re.fullmatch(r"\d{1,9}", text):
                    readings.append(int(value[0]))
        if len(readings) >= 2 and len(set(readings)) == 1:
            return readings[0]
        return None


def open_daily_game(connection, package, stopped, log):
    device = Device(connection.emulator.adb, connection.serial, package=package, transport_id=connection.transport_id)
    try:
        locators = load_locators(read_json(DATA / "profile.json") | read_json(DATA / "entry_ui.json")
                                 | read_json(DATA / "daily_ui.json"), DATA)
        return DailyGame(Replay(device, WindowsOcr(), stopped, notify=log, reconnect=False), locators,
                         allow_battle_exit=False)
    except Exception:
        device.close()
        raise
