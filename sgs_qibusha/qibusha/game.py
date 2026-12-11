"""识别七步杀界面，处理列表、对局和进度奖励。"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from itertools import groupby

from PIL import ImageEnhance, ImageOps

from .catalog import RehearsedRecipe
from .replay import BattleDefeat, ReplayError, RetryStage, Screen, ScreenTimeout, result_back_hits
from .vision import Frame, WindowsOcr, normalize_text


def region(left, top, right, bottom):
    return (left / 1920, top / 1080, right / 1920, bottom / 1080)


BATTLE_NUMBER_REGION = region(48, 3, 400, 56)
ENTRY_PROMPTS = {
    "daily_signin": "daily_signin_back",
    "first_match_offer": "first_match_later",
    "event_signin_offer": "daily_signin_back",
    "caozhi_promotion": "daily_signin_back",
    "caozhi_portrait_offer": "daily_signin_back",
    "return_campaign": "daily_signin_back",
    "return_campaign_generals": "return_campaign_generals_back",
    "year_end_benefit_offer": "daily_signin_back",
}
GAME_ENTRY_ANCHORS = ("lobby_activity", "lobby_qibusha_shortcut", "activity_qibusha",
                      "list_search", "reward_header", *ENTRY_PROMPTS)


@dataclass(frozen=True)
class Card:
    stage: int
    title: str
    center: tuple[int, int]


class Game:
    def __init__(self, replay, locators, *, titles=None, allow_battle_exit=True):
        self.replay = replay
        self.locators = locators
        self.titles = titles or {}
        self.total = None
        self._scan_floor = 1
        self._single_search = None
        self.en = WindowsOcr("en-US")
        self.allow_battle_exit = allow_battle_exit

    def hit(self, screen, name):
        if name == "lobby_activity":
            for layout in ("new", "classic"):
                if self.hit(screen, f"lobby_{layout}_ranked"):
                    if point := self.hit(screen, f"lobby_activity_{layout}"):
                        return point
        elif name == "activity_qibusha":
            if self.hit(screen, "activity_hub_back"):
                if point := self.hit(screen, "activity_seven_second"):
                    return point
        if name == "result_back":
            hits = result_back_hits(screen, self.locators)
        else:
            hits = screen.match(self.locators[name]) if name in self.locators else ()
            if not hits and name == "official_announcement" and "official_announcement_top" in self.locators:
                hits = screen.match(self.locators["official_announcement_top"])
            if not hits and name == "list_cleared_tab" and (compact := self.locators.get("list_cleared_tab_compact")):
                hits = screen.match(compact)
        return hits[0].center if len(hits) == 1 else None

    def find(self, name, timeout=8):
        return self.replay.wait(lambda screen: self.hit(screen, name), timeout=timeout, description=name)

    def point(self, screen, x, y):
        return screen.frame.point((x / 1920, y / 1080))

    def _list(self, screen):
        return self.hit(screen, "list_search")

    def _list_ready(self, screen):
        return self._list(screen) and any(self.hit(screen, tab) for tab in (
            "list_all_tab", "list_cleared_tab", "list_filter_text", "list_today_tab",
        ))

    def _filter(self, screen):
        return self._green(screen, region(481, 178, 507, 204), 0.10)

    def _green(self, screen, box, floor):
        patch = screen.frame.crop(box)
        green = sum(g > r + 28 and g > b + 25 for r, g, b in patch.get_flattened_data())
        return green > patch.width * patch.height * floor

    def _progress(self, screen):
        if not self._list(screen):
            return None
        # 横向留出三位已通关数字，纵向只取进度行，避免下一行背景误入识别。
        crops = (region(658, 117, 836, 155), region(667, 116, 790, 162), region(665, 116, 792, 162))
        for roi in crops:
            for ocr in (self.en, self.replay.ocr):
                if not ocr.available():
                    continue
                for line in ocr.read(screen.frame, roi, scale=1.35):
                    plain = line.text.replace(" ", "").replace("O", "0").replace("o", "0")
                    match = re.fullmatch(r"(\d+)[/／](\d+)", plain)
                    if not match:
                        continue
                    done, total = map(int, match.groups())
                    if total and 0 <= done <= total <= 9999 and self.total in (None, total):
                        return {"cleared": done, "total": total}
        return None

    def progress(self):
        return self.replay.wait(self._progress, description="七步杀通关进度")

    def _dismiss_entry_prompts(self, screen, *, accept=None):
        for _ in ENTRY_PROMPTS:
            panel = next((name for name in ENTRY_PROMPTS if self.hit(screen, name)), None)
            if panel is None:
                break
            point = self.hit(screen, ENTRY_PROMPTS[panel])
            if not point:
                raise ReplayError("游戏入口提示的返回按钮未识别")
            self.replay.tap(point)
            if panel == "return_campaign_generals":
                self.replay.notify("已关闭「体验全新武将」回归活动弹窗")
            self.replay.delay(0.55)

            def next_entry(current):
                if not self.hit(current, panel) and (
                    any(self.hit(current, name) for name in (*GAME_ENTRY_ANCHORS, "start"))
                    or (accept is not None and accept(current))
                ):
                    return current
                return None

            screen = self.replay.wait(next_entry, timeout=12, description="关闭提示后返回游戏入口")
        return screen

    def advance_entry(self, screen, anchor, accept, description, *, dismiss=True):
        """只从当前可见入口发起点击，并等待目标页面或下一张已知弹窗。"""
        point = self.hit(screen, anchor)
        if point is None:
            return screen
        self.replay.tap(point)

        def arrived(current):
            if accept(current) or any(self.hit(current, name) for name in ENTRY_PROMPTS):
                return current
            return None

        screen = self.replay.wait(arrived, timeout=12, description=description)
        return self._dismiss_entry_prompts(screen, accept=accept) if dismiss else screen

    def _enter_list(self):
        def entry(current):
            if any(self.hit(current, name) for name in GAME_ENTRY_ANCHORS):
                return current
            if self.hit(current, "detail_back") and self.hit(current, "start"):
                return current
            if self.hit(current, "result_back") and any(
                self.hit(current, result) for result in ("victory", "defeat")
            ):
                return current
            return None

        # 启动角色大厅时，推送弹窗与大厅之间可能短暂出现一帧无控件画面。
        screen = entry(self.replay.screen()) or self.replay.wait(
            entry, timeout=8, description="七步杀大厅入口或关卡列表",
        )
        screen = self._dismiss_entry_prompts(screen)
        if self._list(screen):
            return screen
        if self.hit(screen, "result_back") and any(self.hit(screen, result) for result in ("victory", "defeat")):
            self.return_to_list(initial=screen)
            return self.replay.last_screen
        if self.hit(screen, "reward_header"):
            self.replay.tap(self.point(screen, 1630, 209))
            self.find("list_search")
            return self.replay.last_screen
        for anchor, next_anchor in (
            ("lobby_qibusha_shortcut", "list_search"),
            ("lobby_activity", "activity_qibusha"),
            ("activity_qibusha", "list_search"),
            ("detail_back", "list_search"),
        ):
            for _ in range(2):
                point = self.hit(screen, anchor)
                if not point or (anchor == "detail_back" and not self.hit(screen, "start")):
                    break
                screen = self.advance_entry(screen, anchor, lambda current: self.hit(current, next_anchor),
                                            next_anchor)
                if self._list(screen):
                    return screen
                if self.hit(screen, next_anchor):
                    break
        raise ReplayError("找不到七步杀大厅入口或关卡列表")

    def _reopen_mode(self):
        self.replay.tap(self.find("detail_back"))
        self.replay.tap(self.find("activity_qibusha"))
        self.find("list_search_empty")
        return self.replay.last_screen

    def _ensure_filtered(self, screen):
        if not self._all_tab(screen):
            hits = self.replay.ocr.find(screen.frame, ("全部",), region(47, 184, 322, 466), scale=1.4, exact=True)
            if len(hits) != 1:
                raise ReplayError("找不到关卡列表的「全部」标签")
            self.replay.tap(hits[0].center)
            screen = self.replay.wait(lambda frame: frame if self._all_tab(frame) else None,
                                      description="全部关卡", interval=0.06, paced=True)
        progress = self._progress(screen) if not self.hit(screen, "list_filter_text") else None
        if progress and progress["cleared"] == progress["total"]:
            return
        if not self._filter(screen):
            if not self.hit(screen, "list_filter_text"):
                raise ReplayError("找不到「只显示未通关」复选框")
            self.replay.tap(self.point(screen, 501, 192))
            self.replay.wait(
                lambda frame: True if self._list(frame) and self._filter(frame) else None,
                description="只显示未通关", interval=0.06, paced=True,
            )

    def _all_tab(self, screen):
        if not self._list(screen):
            return False
        # 活动页少一个标签时「已通关」会移动到原「全部」的行。只核对全部页专属的进度或筛选项。
        return bool(self.hit(screen, "list_filter_text") or self._progress(screen))

    def open_completed_tab(self, screen):
        if self.hit(screen, "list_cleared_tab"):
            return screen
        hits = self.replay.ocr.find(screen.frame, ("已通关",), region(47, 330, 322, 615), scale=1.4, exact=True)
        if len(hits) == 1:
            point = hits[0].center
        elif (progress := self._progress(screen)) and progress["cleared"] == progress["total"]:
            point = self.point(screen, 180, 400)
        else:
            raise ReplayError("找不到「已通关」标签")
        self.replay.tap(point)
        self.find("list_cleared_tab")
        return self.replay.last_screen

    def _searched_card(self, screen, stage):
        if not self.hit(screen, "list_search_clear"):
            return None
        cards = self._cards(screen, search=True) or ()
        if len(cards) != 1 or cards[0].stage != stage:
            return None
        # 搜索页第一张卡右上角的绿色斜条是已通关标记。
        if not self._filter(screen) and self._green(screen, region(785, 243, 836, 286), .22):
            return None
        return cards

    def completed_search_card(self, screen, stage):
        """由搜索结果首卡的独立关号和已通关斜标核对重玩目标。"""
        if not (self._list(screen) and self.hit(screen, "list_cleared_tab")
                and self.hit(screen, "list_search_clear") and self._green(screen, region(785, 243, 836, 286), .22)):
            return None
        number = self._number(screen, region(645, 319, 731, 371), scale=1.35)
        if number is None:
            # 个位关号的留白会干扰单独读数字，复查首张卡的完整「关卡」一行。
            cards = self._cards(screen, completed=True, search=True)
            if cards and len(cards) == 1 and cards[0].stage == stage:
                x, y = cards[0].center
                left, top = self.point(screen, 397, 237)
                right, bottom = self.point(screen, 863, 500)
                if left < x < right and top < y < bottom:
                    return cards[0]
            return None
        return Card(stage, self.titles.get(stage, ""), self.point(screen, 631, 377)) if number == stage else None

    def prepare(self, *, first_requested=None, single=False):
        self._scan_floor = 1
        self._single_search = None
        screen = self._enter_list()
        # 此客户端勾选未通关会清掉精确搜索结果。单关已有唯一未完成的结果时直接使用。
        if single and first_requested is not None and self._searched_card(screen, first_requested):
            progress = self.progress()
            self.total = progress["total"]
            self._single_search = first_requested
            return progress
        if self.hit(screen, "list_search_clear") or not self.hit(screen, "list_search_empty"):
            screen = self._reopen_mode()
        self._ensure_filtered(screen)
        progress = self.progress()
        self.total = progress["total"]
        cards = self._cards(self.replay.last_screen)
        if cards and first_requested is not None and cards[0].stage <= first_requested:
            # 精确选择的一批已在本页或更后，不需要先向上翻再原路翻回来。
            return progress
        if cards and first_requested is not None and cards[0].stage > first_requested:
            # 游戏重选未通关会回到最前一页，免去从后段逐屏往回滑动。
            toggle = self.point(self.replay.last_screen, 501, 192)
            self.replay.tap(toggle)
            unfiltered = self.replay.wait(
                lambda frame: frame if self._list(frame) and not self._filter(frame) else None,
                description="刷新未通关列表", interval=0.06,
            )
            self._ensure_filtered(unfiltered)
            return self.progress()
        if cards and cards[0].stage > progress["cleared"] + 7:
            self._ensure_filtered(self._reopen_mode())
        # 重选「全部」可能保留上次位置。直接滑回顶部后从最小关号开始。
        self._scroll_to_top()
        return self.progress()

    def inspect(self):
        screen = self.replay.screen()
        progress = self._progress(screen)
        if not progress:
            raise ReplayError("请在游戏内打开七步杀列表再使用只读检查")
        self.total = progress["total"]
        return {
            "progress": progress,
            "all_tab": bool(self.hit(screen, "list_all_tab")),
            "unfinished_only": self._filter(screen),
            "search_is_empty": bool(self.hit(screen, "list_search_empty")),
            "visible_stages": [card.stage for card in (self._cards(screen) or ())],
        }

    def _cards(self, screen, *, completed=False, search=False):
        if not self._list(screen):
            return None
        if completed and not self.hit(screen, "list_cleared_tab"):
            return None
        if not completed and (not self._all_tab(screen) or (not search and not self._filter(screen))):
            return None
        roi = region(397, 237, 1846, 1043)
        lines = self.replay.ocr.read(screen.frame, roi, scale=1.35)
        width, height = screen.frame.size
        columns = (631, 1121, 1611)
        minimum = 1 if completed else self._scan_floor
        cells = {}
        rows = []

        def detect(items):
            for line in items:
                match = re.fullmatch(r"关卡(\d{1,4})", normalize_text(line.text))
                if not match:
                    continue
                words = [word for word in line.words if normalize_text(word.text)] or [line]
                x = (min(word.box[0] for word in words) + max(word.box[2] for word in words)) / 2
                y = sum(word.center[1] for word in words) / len(words)
                col = min(columns, key=lambda anchor: abs(x / width - anchor / 1920))
                stage = int(match[1])
                if abs(x / width - col / 1920) >= 0.035 or not 0 < stage <= (self.total or 9999):
                    continue
                yield col, y * 1080 / height, stage

        for col, y, stage in detect(lines):
            row = next((row for row in rows if abs(y - row) <= 22), None)
            if row is None:
                rows.append(y)
                row = y
            cells[row, col] = stage

        if not rows:
            # 两三张卡时 OCR 会把「关卡」和数字拆成两行，固定行中心供局部复查。
            rows.extend((349, 652))
        for y in tuple(rows):
            for displacement in (-605, -302.5, 302.5, 605):
                estimated = y + displacement
                if 263 < estimated < 1019 and all(abs(estimated - row) > 22 for row in rows):
                    rows.append(estimated)

        ordered = [(row, col) for row in sorted(rows) for col in columns]
        values = [cells[cell] for cell in ordered if cell in cells]
        ordered_ok = completed or values == sorted(set(values))
        for y, col in ordered:
            if ordered_ok and cells.get((y, col), 0) >= minimum:
                continue
            roi = region(col - 111, max(237, y - 25), col + 112, min(1044, y + 27))
            variants = []
            for scale in (1.6, 2.1):
                cropped = self.replay.ocr.read(screen.frame, roi, scale=scale)
                variants.extend(stage for _, _, stage in detect(cropped) if stage >= minimum)
            if not variants and any(normalize_text(line.text).startswith("关") for line in cropped):
                digits = region(col + 20, y - 19, col + 89, y + 19)
                reads = [self._number(screen, digits, scale=scale) for scale in (1.65, 2.05)]
                if reads[0] == reads[1] and reads[0] and minimum <= reads[0] <= (self.total or 9999):
                    variants = reads
            if variants:
                cells[y, col] = max(set(variants), key=lambda stage: (variants.count(stage), len(str(stage))))

        cards = []
        seen = set()
        for y, col in ordered:
            stage = cells.get((y, col), 0)
            if stage < minimum or stage in seen:
                continue
            if not completed:
                if cards and stage <= cards[-1].stage:
                    continue
                following = [cells.get(cell, 0) for cell in ordered if cell > (y, col)]
                if sum(0 < number < stage for number in following) >= 2:
                    continue
            seen.add(stage)
            cards.append(Card(stage, self.titles.get(stage, ""), (
                round(col * width / 1920),
                min(round((y + 28) * height / 1080), height - 40),
            )))
        return tuple(cards)

    def page(self):
        if self._single_search is not None:
            return self.replay.wait(lambda screen: self._searched_card(screen, self._single_search),
                                    description=f"核对第{self._single_search}关的搜索卡面")

        def recognized(screen):
            cards = self._cards(screen)
            if cards:
                return cards
            progress = self._progress(screen)
            if progress and progress["cleared"] == progress["total"]:
                return ()
            return None

        return self.replay.wait(recognized, description="勾选后的未通关关卡")

    def _swipe(self, screen, x, start_y, end_y, ms=520):
        self.replay.check_stop()
        self.replay.device.swipe(self.point(screen, x, start_y), self.point(screen, x, end_y), ms)

    def _scroll_to_top(self, *, completed=False):
        previous = None
        stationary_swipes = 0
        for _ in range(185):
            screen = self.replay.screen()
            cards = self._cards(screen, completed=completed)
            if not cards:
                return False
            first = (cards[0].stage, cards[0].center[1])
            stationary = previous and first[0] == previous[0] and abs(first[1] - previous[1]) <= 18
            stationary_swipes = stationary_swipes + 1 if stationary else 0
            # 列表刚返回时，第一下滑动可能被界面过渡吞掉。
            if (not completed and first[0] == 1) or stationary_swipes >= 2:
                return True
            previous = first
            self._swipe(screen, 1250, 405, 955)
            self.replay.delay(0.55)
        raise ReplayError("无法确认未通关列表顶部")

    def advance(self, *, toward=None):
        now = self.page()
        if not now:
            return False
        before = {card.stage: card.center[1] for card in now}
        max_before = max(before)
        self._scan_floor = min(before)
        if toward is not None and toward != getattr(self, "_slow_until", None) and toward - max_before >= 9:
            # 定向批跑只需确保没有越过下一指定关，可以一次滑过多行。
            self._swipe(self.replay.last_screen, 1250, 957, 301, 460)
            self.replay.delay(0.45)
            after = self.page()
            if after and after[0].stage <= toward and after[-1].stage > max_before:
                return True
            if after and after[0].stage > toward:
                self._scan_floor = 1
                self._scroll_to_top()
                # 未知密度的列表有可能一次越过指定关；本轮回到逐行定位。
                self._slow_until = toward
                return True
        for _ in range(2):
            self._swipe(self.replay.last_screen, 1250, 893, 578, 665)
            self.replay.delay(0.6)
            after = self.page()
            if after and after[0].stage > max_before:
                # 如果两页没有重叠，退回半行把中间的卡片补回可见范围。
                self._swipe(self.replay.last_screen, 1250, 535, 682, 600)
                self.replay.delay(0.6)
                after = self.page()
            moved_up = [before[card.stage] - card.center[1] for card in after if card.stage in before]
            if any(card.stage > max_before for card in after) or any(shift > 35 for shift in moved_up):
                return True
        return False

    def _number(self, screen, roi, *, scale=1.6):
        for ocr in (self.replay.ocr, self.en):
            if not ocr.available():
                continue
            for line in ocr.read(screen.frame, roi, scale=scale):
                match = re.fullmatch(r"(?:残[局居]序号)?(\d{1,4})", normalize_text(line.text))
                if match:
                    return int(match[1])
        return None

    def _detail_number(self, screen):
        # 详情的数字可单独读取。少数三位数在放大后会粘连，原倍率能保留字形。
        digits = region(721, 228, 829, 282)
        for scale in (1.6, 1.0):
            actual = self._number(screen, digits, scale=scale)
            if actual is not None:
                return actual
        return self._number(screen, region(505, 216, 854, 287))

    def enter_battle(self, stage, *, completed=False):
        verified = None
        if completed:
            screen = self.replay.screen()
            verified = self.completed_search_card(screen, stage)
            if verified is None:
                entries = self._cards(screen, completed=True)
        else:
            entries = self.page()
        if verified is None:
            verified = next((entry for entry in entries or () if entry.stage == stage), None)
        if verified is None:
            raise ReplayError("点击前关号离开可见范围")
        self.replay.tap(verified.center)

        def detail(screen):
            start = self.hit(screen, "start")
            if start is None:
                return None
            actual = self._detail_number(screen)
            if actual is not None and actual != stage:
                raise ReplayError(f"关卡详情显示第 {actual} 关，预期第 {stage} 关")
            return start if actual == stage else None

        self.replay.tap(self.replay.wait(detail, description=f"第 {stage} 关详情"))
        self.await_battle(stage, accept_intro=True)

    def play(self, card, recipe, *, already_entered=False, resume_at=0):
        rehearsed = isinstance(recipe, RehearsedRecipe)
        try:
            locators = recipe.battle_locators(self.locators) if rehearsed else recipe.locators
        except (OSError, ValueError) as error:
            raise ReplayError(f"第{card.stage}关的点击素材读取失败：{error}") from error
        previous_timings = []
        for attempt in range(1, recipe.max_attempts + 1):
            if not already_entered:
                self.enter_battle(card.stage)
            try:
                if resume_at:
                    self.replay.perform(recipe.actions, locators, battle_only=rehearsed, resume_at=resume_at)
                elif rehearsed:
                    self.replay.perform(recipe.actions, locators, battle_only=True)
                else:
                    self.replay.perform(recipe.actions, locators)
                self._finish_battle()
                return
            except RetryStage:
                if attempt == recipe.max_attempts or not (recipe.retry_actions or self.allow_battle_exit):
                    raise
                resume_at = 0
            finally:
                if recipe.max_attempts > 1:
                    previous_timings.extend(
                        {**timing, "attempt": attempt} for timing in self.replay.action_timings
                    )
                    self.replay.action_timings = previous_timings
            self.replay.notify(f"第 {card.stage} 关当前分支失败，重新挑战（{attempt + 1}/{recipe.max_attempts}）")
            if recipe.retry_actions:
                try:
                    self.replay.perform(recipe.retry_actions, locators, battle_only=True)
                    self._finish_battle()
                except BattleDefeat:
                    self._start_settled_retry(card.stage)
                    already_entered = True
                else:
                    return
                finally:
                    previous_timings.extend({**timing, "attempt": attempt, "settling_for_retry": True}
                                            for timing in self.replay.action_timings)
                    self.replay.action_timings = previous_timings
            else:
                self.recover()
                already_entered = False

    def _start_settled_retry(self, stage):
        def retry_button(screen):
            if not (self.hit(screen, "defeat") and self.hit(screen, "result_back")):
                return None
            if self._intro_stage(screen, mvp=True) != stage:
                return None
            hits = self.replay.ocr.find(screen.frame, ("再战",), region(990, 756, 1312, 856), scale=1.6, exact=True)
            return hits[0].center if len(hits) == 1 else None

        point = self.replay.wait(retry_button, initial=self.replay.last_screen, timeout=6,
                                 description=f"核对第{stage}关结算后的再战按钮", paced=True)
        self.replay.tap(point)
        self.await_battle(stage, accept_intro=True)

    def finish_if_result_visible(self, stage):
        # 超时后先看一眼新画面，避免把刚进入的胜利结算当作回放失败。
        screen = self.replay.last_screen
        if screen is None or not (self.hit(screen, "result_back") or self.hit(screen, "mvp")):
            screen = self.replay.screen()
        if not (self.hit(screen, "result_back") or self.hit(screen, "mvp")):
            return False
        self._finish_battle()
        return True

    def _finish_battle(self):
        mvp_clicks = 0
        frames_since_click = 2

        def result(screen):
            nonlocal mvp_clicks, frames_since_click
            if "battle_network_request" in self.locators and self.replay.handle_battle_reconnect(screen, self.locators):
                return None
            if self.hit(screen, "result_back"):
                if self.hit(screen, "victory"):
                    return True
                if self.hit(screen, "defeat"):
                    raise BattleDefeat("客户端结算显示失败")
            if self.hit(screen, "mvp"):
                if frames_since_click >= 2 and mvp_clicks < 4:
                    self.replay.tap(self.point(screen, 957, 890))
                    mvp_clicks += 1
                    frames_since_click = 0
                else:
                    frames_since_click += 1
            return None

        # 多目标连续击杀的客户端动画会继续播放，结算凭实际胜负画面确认。
        self.replay.wait(result, timeout=35, description="等待七步杀赛后结算", interval=0.06,
                         initial=self.replay.last_screen, paced=True)

    def _intro_stage(self, screen, *, mvp=False):
        # 胜利条件遮罩压暗左上角关号，只在该面板的核对路径提亮局部。
        header = screen.frame.crop(BATTLE_NUMBER_REGION)
        if mvp:
            contrast = ImageOps.autocontrast(header.convert("L"), cutoff=1).convert("RGB")
            actual = self._number(Screen(Frame(contrast), self.replay.ocr), None, scale=1.5)
            if actual is not None:
                return actual
        bright = ImageEnhance.Brightness(header).enhance(1.5)
        actual = self._number(Screen(Frame(bright), self.replay.ocr), None)
        if actual is not None:
            return actual
        # 顶部滚动公告可能压过整行 OCR，退回到左上角单独的数字区域。
        digits = screen.frame.crop(region(238, 6, 368, 52)).convert("L")
        digits = ImageOps.autocontrast(digits).convert("RGB")
        return self._number(Screen(Frame(digits), self.replay.ocr), None, scale=2.1)

    def _battle_stage(self, screen):
        maximum = self.total or 9999
        actual = self._number(screen, BATTLE_NUMBER_REGION)
        if actual is not None and 1 <= actual <= maximum:
            return actual
        # 浅色牌桌上的关号有深色描边，二值化局部数字可保留笔画并略去背景。
        digits = ImageOps.autocontrast(screen.frame.crop(region(266, 10, 345, 43)).convert("L"), cutoff=1)
        digits = ImageOps.expand(digits.point(lambda value: 0 if value < 100 else 255), 14, fill=255)
        actual = self._number(Screen(Frame(digits.convert("RGB")), self.replay.ocr), None)
        return actual if actual is not None and 1 <= actual <= maximum else None

    def next_uncleared(self, stage):
        """用胜利结算的下一关按钮继续，并在发送关内操作前核对新关号。"""
        screen = self.replay.last_screen
        if screen is None or not self.hit(screen, "victory") or not self.hit(screen, "result_back"):
            return None
        point = self.hit(screen, "result_next_unfinished")
        if point is None:
            return None
        self.replay.tap(point)
        return self.await_next_uncleared(stage)

    def leave_victory(self, *, direct):
        """在已识别的胜利帧上点击，报告和截图发布在触屏后执行。"""
        screen = self.replay.last_screen
        if screen is None or not self.hit(screen, "victory"):
            raise ReplayError("离开结算前未识别到胜利画面")
        control = "result_next_unfinished" if direct and self.hit(screen, "result_next_unfinished") else "result_back"
        point = self.hit(screen, control)
        if point is None:
            raise ReplayError("胜利结算的离开按钮未识别")
        elapsed_ms = round((time.perf_counter() - screen.captured_at) * 1000, 1)
        self.replay.tap(point)
        return {"control": control, "frame_to_tap_ms": elapsed_ms}

    def await_next_uncleared(self, stage):
        attempts = {"start": 0, "intro": 0}
        last_control = None
        frames_since_click = 0
        next_attempts = 1
        still_on_result = 0
        returned = False

        def next_battle(current):
            nonlocal last_control, frames_since_click, next_attempts, still_on_result, returned
            back = self.hit(current, "result_back")
            if back and self.hit(current, "victory"):
                still_on_result += 1
                if not returned and still_on_result >= 3:
                    point = self.hit(current, "result_next_unfinished")
                    if point and next_attempts < 3:
                        self.replay.tap(point)
                        next_attempts += 1
                    else:
                        self.replay.tap(back)
                        returned = True
                    still_on_result = 0
                return None
            for control in attempts:
                if point := self.hit(current, control):
                    if attempts[control] < 3 and (control != last_control or frames_since_click >= 2):
                        self.replay.tap(point)
                        attempts[control] += 1
                        last_control = control
                        frames_since_click = 0
                    else:
                        frames_since_click += 1
                    return None
            # 第70关详情的右上部分曾误命中搜索样本。先处理真实开始键和胜利条件面板。
            if self._list_ready(current):
                return 0
            if not self.hit(current, "battle_plus") or back:
                return None
            actual = self._battle_stage(current)
            if actual is None or actual <= stage or (self.total is not None and actual > self.total):
                return None
            return actual

        return self.replay.wait(next_battle, timeout=16, description=f"核对第{stage}关后的下一关",
                                interval=0.06, paced=True) or None

    def await_battle(self, stage, *, accept_intro=False):
        idle_since = None
        mismatched_number = None

        def battle(screen):
            nonlocal idle_since, mismatched_number
            if "battle_network_request" in self.locators and self.replay.handle_battle_reconnect(screen, self.locators):
                return None
            if accept_intro and (point := self.hit(screen, "intro")):
                actual = self._intro_stage(screen)
                if actual is None:
                    return None
                if actual != stage:
                    raise ReplayError(f"胜利条件显示第 {actual} 关，预期第 {stage} 关")
                return ("intro", point)
            if not self.hit(screen, "battle_plus"):
                idle_since = None
                mismatched_number = None
                return None
            if accept_intro and not any(self.hit(screen, name) for name in (
                "battle_idle", "battle_active_confirm", "battle_disabled_confirm",
            )):
                # 第68关曾先渲染加号和关号，再显示胜利条件面板。
                now = time.monotonic()
                if idle_since is None:
                    idle_since = now
                if now - idle_since < 0.6:
                    return None
            actual = self._battle_stage(screen)
            if actual == stage:
                return "battle", None
            if actual is not None and actual == mismatched_number:
                raise ReplayError(f"连续读到局内第 {actual} 关，预期第 {stage} 关")
            # 单帧错读保留现场再取一帧，等读到正确关号才放行。
            mismatched_number = actual
            return None

        state, point = self.replay.wait(battle, timeout=18, interval=0.06, description=f"第 {stage} 关开局")
        if state == "intro":
            self.replay.tap(point)
            self.await_battle(stage)

    def return_to_list(self, *, initial=None, after_result_back=False, resume_after=None):
        self._single_search = None
        last_control = "result_back" if after_result_back else None
        frames_since_click = 0
        attempts = int(after_result_back)

        def next_screen(screen):
            nonlocal last_control, frames_since_click, attempts
            if self._list_ready(screen) and not self.hit(screen, "start"):
                return screen
            for control in ("result_back", "detail_back"):
                if control == "detail_back" and not self.hit(screen, "start"):
                    continue
                if point := self.hit(screen, control):
                    if attempts < 5 and (control != last_control or frames_since_click >= 2):
                        self.replay.tap(point)
                        last_control = control
                        frames_since_click = 0
                        attempts += 1
                    else:
                        frames_since_click += 1
                    break
            return None

        screen = self.replay.wait(next_screen, timeout=12, description="返回未通关列表",
                                  initial=initial, interval=0.06, paced=True)
        self._scan_floor = 1
        self._ensure_filtered(screen)
        if resume_after is not None:
            cards = self.page()
            if cards and cards[0].stage > resume_after + 1 and not self._scroll_to_top():
                raise ReplayError(f"当前列表从第{cards[0].stage}关开始，未核实第{resume_after + 1}关起的顺序")
        elif self.hit(screen, "list_today_tab"):
            self._scroll_to_top()

    def recover(self):
        screen = self.replay.screen()
        if not self.allow_battle_exit and any(self.hit(screen, name) for name in ("intro", "battle_plus")):
            raise ReplayError("已保留当前对局，等待校对")
        if self.hit(screen, "intro"):
            stage = self._intro_stage(screen)
            if stage is None or not 1 <= stage <= (self.total or 9999):
                raise ReplayError("恢复时无法核对胜利条件面板上的关号")
            self.await_battle(stage, accept_intro=True)
            screen = self.replay.last_screen
        if point := self.hit(screen, "battle_plus"):
            self.replay.tap(point)
            self.replay.tap(self.find("battle_exit"))
            self.replay.tap(self.find("battle_exit_confirm"))
        self.return_to_list()

    @staticmethod
    def _individual_reward_badge(screen, x, y):
        if not 20 <= y <= 1060:
            return False
        patch = screen.frame.crop(region(x - 18, y - 20, x + 18, y + 20))
        orange = sum(
            r >= 180 and 50 <= g <= 150 and b <= 80 and r - g >= 60 and g - b >= 25
            for r, g, b in patch.get_flattened_data()
        )
        return orange >= patch.width * patch.height * 0.26

    def _card_has_reward(self, screen, card):
        width, height = screen.frame.size
        x = card.center[0] * 1920 / width + 222
        y = card.center[1] * 1080 / height - 126
        return self._individual_reward_badge(screen, x, y)

    def claim_individual(self, stages, *, pending_only=False):
        pending = set(stages)
        if not pending:
            return {}
        screen = self.replay.screen()
        if not self._list(screen):
            raise ReplayError("请先返回七步杀列表后领取破局犒赏")
        self.open_completed_tab(screen)
        self._scroll_to_top(completed=True)
        result = {}
        signatures = set()
        find_badges = pending_only
        while pending:
            try:
                cards = self.replay.wait(
                    lambda current: self._cards(current, completed=True) or None,
                    description="已通关列表",
                )
            except ScreenTimeout:
                screen = self.replay.last_screen
                if not screen or not self._list(screen) or not self.hit(screen, "list_cleared_tab"):
                    raise
                # 停在两行之间时，关号可能被边缘裁掉。轻滑后再读同一片列表。
                self._swipe(screen, 1250, 524, 590, 180)
                cards = self.replay.wait(
                    lambda current: self._cards(current, completed=True) or None,
                    description="轻滑后核对已通关列表",
                )
            screen = self.replay.last_screen
            card = next(
                (card for card in cards if card.stage in pending and (
                    not find_badges or self._card_has_reward(screen, card)
                )),
                None,
            )
            if card:
                pending.remove(card.stage)
                self.replay.notify(f"正在核对第{card.stage}关的通关奖励")
                self.replay.tap(card.center)
                self.find("start")
                detail = self.replay.last_screen
                stage = self._detail_number(detail)
                if stage == card.stage:
                    result[card.stage] = self._claim_chests()
                else:
                    result[card.stage] = {"status": "detail_mismatch"}
                self.replay.tap(self.find("detail_back"))
                self.find("list_cleared_tab")
                continue
            signature = tuple(card.stage for card in cards)
            if not signature or signature in signatures:
                if find_badges and self._completed_reward_badge(screen):
                    # 页签还有待领奖标记时，回到顶部逐关核对，处理未识别的卡片标记。
                    find_badges = False
                    signatures.clear()
                    self._scroll_to_top(completed=True)
                    continue
                break
            signatures.add(signature)
            self._swipe(screen, 1250, 898, 497)
            self.replay.delay(0.7)
        screen = self.replay.screen()
        if not pending_only or self._completed_reward_badge(screen):
            result.update((stage, {"status": "missing_from_completed_tab"}) for stage in sorted(pending))
        self._ensure_filtered(screen)
        return result

    def _completed_reward_badge(self, screen):
        anchor = self.locators.get("list_cleared_tab_compact")
        compact = anchor and screen.match(anchor)
        if not compact and not self.hit(screen, "list_today_tab") and (progress := self._progress(screen)):
            compact = progress["cleared"] == progress["total"]
        y = 363 if compact else 515
        return self._individual_reward_badge(screen, 316, y)

    def _claim_chests(self):
        chest_locations = (
            ("detail_reward_nightmare", "破局犒赏", 1489),
            ("detail_reward_nightmare_bonus", "惊喜犒赏", 1669),
        )
        screen = self.replay.last_screen
        is_nightmare = (
            self.hit(screen, "detail_reward_nightmare")
            or self.hit(screen, "detail_reward_nightmare_bonus")
            or self._green(screen, region(1456, 175, 1524, 228), 0.11)
        )
        if not is_nightmare:
            chest_locations = (("detail_reward", "破局犒赏", 1669),)
        results = {}
        for anchor, label, x in chest_locations:
            mark = region(x - 33, 175, x + 35, 228)
            screen = self.replay.screen()
            if self._green(screen, mark, 0.11):
                results[label] = "already_claimed"
                continue
            if not self.hit(screen, anchor):
                results[label] = "not_found"
                continue
            self.replay.tap(self.point(screen, x, 205))
            try:
                self.replay.wait(
                    lambda current: True if self._green(current, mark, 0.11) else None,
                    timeout=4, description=f"核对{label}领取结果",
                )
            except ReplayError as error:
                if self.replay.stopped.is_set():
                    raise
                results[label] = str(error)
            else:
                results[label] = "claimed"
        return results

    def _gold_reward_centers(self, screen):
        strip = region(1335, 224, 1370, 906)
        left, top, right, _ = screen.frame.box(strip)
        patch = screen.frame.crop(strip)
        pixels = patch.get_flattened_data()
        bars = []
        for y in range(patch.height):
            row = pixels[y * patch.width:(y + 1) * patch.width]
            gold = sum(r > 145 and r - g > 33 and g - b > 33 for r, g, b in row)
            bars.append(gold >= (right - left) * 0.72)
        height = screen.frame.size[1]
        for active, entries in groupby(enumerate(bars), key=lambda entry: entry[1]):
            run = list(entries)
            if active and 41 <= len(run) * 1080 / height <= 91:
                row_y = (top + (run[0][0] + run[-1][0]) / 2) * 1080 / height
                yield self.point(screen, 1417, row_y)

    def claim(self):
        if not self.hit(self.replay.screen(), "reward_header"):
            self.replay.tap(self.find("list_rewards"))
            self.find("reward_header")
        seen = set()
        claimed = 0
        reward_status = region(1285, 225, 1540, 907)
        for _ in range(100):
            screen = self.replay.screen()
            if not self.hit(screen, "reward_header"):
                raise ReplayError("累计奖励页未显示")
            lines = self.replay.ocr.read(screen.frame, reward_status, scale=1.8)
            buttons = tuple((normalize_text(line.text), line.center) for line in lines)
            options = sorted(
                (point for label, point in buttons if label in ("领取", "可领取")),
                key=lambda point: point[1],
            )
            if not options:
                options = list(self._gold_reward_centers(screen))
            if options:
                point = options[0]
                self.replay.tap(point)
                self.replay.delay(0.8)
                def received(current):
                    if not self.hit(current, "reward_header"):
                        return None
                    stamp = self.locators.get("milestone_received")
                    if stamp:
                        left, top, right, bottom = stamp["region"]
                        offset = point[1] / current.frame.size[1] - 304 / 1080
                        if 0 <= top + offset < bottom + offset <= 1 and current.match({
                            **stamp, "region": (left, top + offset, right, bottom + offset),
                        }):
                            return True
                    row_y = point[1] * 1080 / current.frame.size[1]
                    top, bottom = max(223, row_y - 38), min(907, row_y + 34)
                    if bottom - top > 20 and sum(
                        self._green(current, region(x - 30, top, x + 35, bottom), .10)
                        for x in (780, 930, 1085)
                    ) >= 2:
                        return True
                    for scale in (1.8, 1.1):
                        lines = self.replay.ocr.read(current.frame, reward_status, scale=scale)
                        if any(normalize_text(line.text) in ("已领取", "已完成")
                               and abs(line.center[1] - point[1]) < 35 * current.frame.size[1] / 1080
                               for line in lines):
                            return True
                    return None

                self.replay.wait(received, timeout=4, description="核对累计奖励领取结果")
                claimed += 1
                continue
            # 进度门槛递增，看到首个未达成就无需继续向下寻找。
            if any(label == "未达成" for label, _ in buttons):
                break
            rows = self.replay.ocr.read(screen.frame, region(381, 225, 682, 907))
            signature = tuple(normalize_text(row.text) for row in rows)
            if not signature:
                raise ReplayError("无法识别累计奖励条目")
            if signature in seen:
                break
            seen.add(signature)
            self._swipe(screen, 1150, 835, 489)
            self.replay.delay(0.55)
        self.replay.tap(self.point(self.replay.last_screen, 1630, 209))
        self.find("list_search")
        return {"milestones_claimed": claimed}
