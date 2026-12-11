"""阿超钓鱼的界面状态机与实时张力控制。"""
import sqlite3
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter as monotonic
from time import sleep

import cv2

from capture import CaptureError, Emulator
from catches import identify_catch
from evolution import observe_evolution
from grounds import GroundNavigator
from history import History
from strike import observe_strike
from vision import ASSETS, BAIT, REEL, STICK, Vision


DEFAULT_TENSION = .90
FALLBACK_TENSION = .85
DEFAULT_BURST_ENERGY_MIN = .78
REEL_BUILD_HOLD = 2.50
REEL_FINE_BAND = .09
REEL_PULSE_MIN = .040
REEL_PULSE_MAX = .115
REEL_PERIOD_FAST = .095
REEL_PERIOD_SLOW = .135
REEL_RELEASE_PAUSE = .036
REEL_FLICKER_PAUSE = .090
EVOLUTION_SAMPLE_INTERVAL = .055
EVOLUTION_VISIBILITY = {"active": .55, "success": .32, "failure": .32}
RESULT_SETTLE_DELAY = .25
CATCH_SAMPLE_INTERVAL = .09
CATCH_LAST_SAMPLE_LEAD = .075
LIFT_LEAD_FAST = .068
READY_CONFIRM_DELAY = .20
CAST_RETRY_DELAY = 2.65
BAIT_EXHAUSTED = "可用鱼饵已耗尽"
BAIT_UNAVAILABLE = "鱼饵列表已检查完，未找到可用鱼饵"
UNIDENTIFIED = "未识别"


@dataclass(frozen=True)
class ControlSettings:
    tension_target: float = DEFAULT_TENSION
    burst_energy_min: float = DEFAULT_BURST_ENERGY_MIN

    def __post_init__(self):
        if not .01 <= self.tension_target <= .95:
            raise ValueError("张力目标须在 1%–95% 之间。")
        if not 0. <= self.burst_energy_min <= 1.:
            raise ValueError("爆发最低能量须在 0%–100% 之间。")


@dataclass
class ReelControl:
    target: float
    held_since: float | None = None
    released_at: float = 0.0
    sample_at: float = 0.0
    sample_value: float | None = None
    rise: float = .45
    rise_at: float = 0.0
    rise_value: float | None = None
    pressed_for: float = REEL_BUILD_HOLD
    rest_for: float = REEL_RELEASE_PAUSE
    flicker_until: float = 0.0

    def sample(self, now, tension):
        previous = self.sample_value
        flicker = (previous is not None and now - self.sample_at < .16
                   and previous > .77 and tension < previous - .11)
        self.sample_value, self.sample_at = tension, now
        if flicker:
            self.flicker_until = now + REEL_FLICKER_PAUSE
        if self.held_since is not None and self.pressed_for == REEL_BUILD_HOLD and not flicker:
            if self.rise_value is None:
                self.rise_at, self.rise_value = now, tension
            elif (elapsed := now - self.rise_at) >= .10:
                # 进度条按游戏节奏刷新，跨约一个刻度估算长按斜率。
                change = (tension - self.rise_value) / elapsed
                if elapsed <= .30 and .10 <= change <= 1.8:
                    self.rise = .72 * self.rise + .28 * change
                self.rise_at, self.rise_value = now, tension
        return flicker

    @property
    def cutoff(self):
        # 视线张力上升越快，越早松手，为画面与游戏处理留出余量。
        lead = min(.063, max(.020, self.rise * .055 + .007))
        return max(self.target * .50, self.target - lead)

    @property
    def build_to(self):
        return max(self.cutoff * .55, min(self.target - REEL_FINE_BAND, self.cutoff))

    def schedule_press(self, tension):
        if tension < self.build_to:
            self.pressed_for = REEL_BUILD_HOLD
            self.rest_for = REEL_RELEASE_PAUSE
            return
        # 缺口越小，点按越短，两次点按之间留给进度条的刷新时间越长。
        room = self.cutoff - tension
        self.pressed_for = min(REEL_PULSE_MAX, max(REEL_PULSE_MIN, .85 * room / self.rise))
        scale = max(0., min(1., 1. - room / .055))
        period = REEL_PERIOD_FAST + (REEL_PERIOD_SLOW - REEL_PERIOD_FAST) * scale
        self.rest_for = max(REEL_RELEASE_PAUSE, period - self.pressed_for)


class Session:
    def __init__(self, emulator, stop, emit, limit, observe, lift_delay, *, ground=None,
                 started=None, history=None, run_id=None, controls=None):
        self.emulator = emulator
        self.stop = stop
        self.emit = emit
        self.limit = limit
        self.observe = observe
        self.prefer_native_cast = getattr(emulator, "prefer_native_cast", False) is True
        self.lift_delay = lift_delay / 1000
        self.vision = Vision()
        self.ground_nav = GroundNavigator(ground) if ground and not observe else None
        self.attempts_before_ground = 0
        self.stats = {"attempts": 0, "caught": 0, "failed": 0}
        self.started = monotonic() if started is None else started
        self.last_stats = 0.
        self.settled_seconds = 0.
        self.qualities = Counter()
        self.species = Counter()
        self.last_catch = None
        self.pending_catch_until = None
        self.next_catch_sample = 0.
        self.catch_drain_extended = False
        self.history = history
        self.run_id = run_id
        self.status = ""
        self.last_known = monotonic()
        self.last_meter = 0.
        self.action = ""
        self.action_time = 0.
        self.scene = ""
        self.scene_since = 0.
        self.scene_actions = 0
        self.ready_candidate = None
        self.cast_departed = False
        self.cast_hidden_since = None
        self.in_round = False
        self.round_start = 0.
        self.round_warned = False
        self.controls = ControlSettings() if controls is None else controls
        self.tension_target = self.controls.tension_target
        self.reset_round()
        self.bait_open = False
        self.bait_page = None
        self.bait_scrolls = 0
        self.bait_unchanged = 0
        self.bait_switches = 0
        self.report_controls()

    def report_controls(self):
        self.emit("controls", {
            "tension_target": self.tension_target,
            "burst_energy_min": self.controls.burst_energy_min,
        })

    def apply_controls(self, controls: ControlSettings):
        if controls is self.controls:
            return
        lowered = controls.tension_target < self.tension_target
        self.controls = controls
        self.tension_target = controls.tension_target
        self.reel.target = self.tension_target
        self.report_controls()
        if lowered:
            self.release_reel()

    def reset_strike(self):
        self.strike_sequence = ()
        self.strike_candidate = None
        self.strike_seen = 0.
        self.strike_progress = None
        self.strike_pending = None
        self.strike_retries = 0

    def reset_round(self):
        self.tier = None
        self.lift_start = None
        self.lift_count = 0
        # 窗口更新的节奏略有抖动，多取几帧有效位置让针速估计更稳定。
        self.needle = deque(maxlen=8)
        self.lift_band = None
        self.last_direction = 0
        self.direction_since = 0.
        self.last_swing = 0.
        self.last_burst = 0.
        self.burst_latched = False
        self.burst_attempts = 0
        self.burst_launch_energy = 0.
        self.low_energy_since = None
        self.evolution_stage = None
        self.evolution_expires = 0.
        self.evolution_scan_at = 0.
        self.evolution_candidate = None
        self.evolution_candidate_at = 0.
        self.last_reel = 0.
        self.reel = ReelControl(self.tension_target)
        self.reset_strike()

    def set_status(self, text):
        if text != self.status:
            self.status = text
            self.emit("status", text)

    def note(self, text):
        self.emit("log", text)

    def snapshot(self, now):
        settled = self.stats["caught"] + self.stats["failed"]
        return {
            **self.stats,
            "attempts": settled,
            "pending": int(self.in_round),
            "elapsed_seconds": max(0., now - self.started),
            "average_seconds": self.settled_seconds / settled if settled else None,
            "qualities": {key: value for key, value in self.qualities.items() if value},
            "species": {key: value for key, value in self.species.items() if value},
            "last_catch": self.last_catch.copy() if self.last_catch else None,
        }

    def report_stats(self, now):
        self.last_stats = now
        self.emit("stats", self.snapshot(now))

    def save_history(self, method, *args, **kwargs):
        if self.history is None:
            return
        try:
            changed = getattr(self.history, method)(self.run_id, *args, **kwargs)
        except (sqlite3.Error, OSError) as error:
            self.note(f"本地历史写入失败，本次统计仍会显示。{error}")
            self.history = None
        else:
            if changed:
                self.emit("history_changed", None)

    def reached_limit(self):
        return self.limit and self.stats["attempts"] - self.attempts_before_ground >= self.limit

    def ready_to_stop(self):
        return self.stop.is_set() and (
            getattr(self.stop, "abort_now", False) or self.observe
            or not (self.in_round or self.pending_catch_until is not None)
        )

    def can_input(self):
        return not self.observe and not getattr(self.stop, "abort_now", False) and (
            not self.stop.is_set() or self.in_round
        )

    def select_ground(self, now, frame):
        navigator = self.ground_nav
        self.set_status(f"确认渔场 · {navigator.target}")
        action = navigator.step(frame, now)
        if action.kind == "error":
            return action.message
        if action.kind == "done":
            self.ground_nav = None
            self.attempts_before_ground = self.stats["attempts"]
            self.scene_actions = 0
            self.note(f"已确认目标渔场 · {navigator.target}")
        if action.kind in ("tap", "swipe"):
            paging = action.kind == "swipe"
            if self.gesture(
                "切换渔场", action.point, action.end if paging else None,
                hold=530 if paging else 55, native=paging,
            ) and action.message:
                self.note(action.message)

    def meters(self, now, tension=None, energy=None):
        if now - self.last_meter >= .12:
            self.last_meter = now
            self.emit("meters", {"tension": tension, "energy": energy})

    def release_reel(self):
        if self.reel.held_since is None:
            return
        self.reel.held_since = None
        self.reel.rise_value = None
        self.reel.released_at = monotonic()
        self.emulator.touch_up()

    def gesture(self, label, point, end=None, hold=55, *, native=False):
        self.release_reel()
        if not self.can_input():
            return False
        swipe = self.emulator.native_swipe if native else self.emulator.swipe
        swipe(*point, *(end or point), hold)
        self.action = label
        self.action_time = monotonic()
        self.scene_actions += 1
        return True

    def enter(self, scene, now):
        self.last_known = now
        if scene == self.scene:
            return
        if self.scene == "result" and self.pending_catch_until is not None:
            self.finish_catch()
        self.scene = scene
        self.scene_since = now
        self.scene_actions = 0
        if scene != "strike":
            self.reset_strike()

    def start_round(self, now):
        self.in_round = True
        self.round_start = now
        self.round_warned = False
        self.reset_round()
        self.cast_departed = False
        self.cast_hidden_since = None
        self.stats["attempts"] += 1
        self.save_history("record_cast", self.stats["attempts"])
        self.report_stats(now)
        self.note(f"第 {self.stats['attempts']} 竿开始")

    def settle_round(self, now, caught):
        if not self.in_round:
            return
        self.in_round = False
        self.stats["caught" if caught else "failed"] += 1
        duration = max(0., now - self.round_start)
        self.settled_seconds += duration
        if caught:
            self.last_catch = {"name": None, "quality": None}
            self.species[UNIDENTIFIED] += 1
            self.qualities[UNIDENTIFIED] += 1
            self.pending_catch_until = self.scene_since + RESULT_SETTLE_DELAY
            self.next_catch_sample = now
            self.catch_drain_extended = False
        self.save_history("settle_cast", self.stats["attempts"], caught=caught, duration_s=duration)
        self.report_stats(now)

    def update_catch(self, now):
        if self.pending_catch_until is None:
            return
        if self.stop.is_set() and not self.catch_drain_extended and not all(self.last_catch.values()):
            self.pending_catch_until = max(self.pending_catch_until, now + .9)
            self.catch_drain_extended = True
        remaining = self.pending_catch_until - now
        if remaining <= 0:
            self.finish_catch()
            return
        # 临近下一竿时保留已经确认的结果，不再启动一轮鱼图搜索。
        if now >= self.next_catch_sample and remaining >= CATCH_LAST_SAMPLE_LEAD:
            self.next_catch_sample = now + CATCH_SAMPLE_INTERVAL
            identity = identify_catch(self.vision.frame, self.vision.assets)
            changed = False
            for key, value, counts in (
                ("name", identity.name, self.species), ("quality", identity.quality, self.qualities),
            ):
                if value and self.last_catch[key] is None:
                    self.last_catch[key] = value
                    counts[UNIDENTIFIED] -= 1
                    counts[value] += 1
                    changed = True
            if changed:
                self.save_history("update_identity", self.stats["attempts"], **self.last_catch)
                self.report_stats(now)
        if all(self.last_catch.values()):
            self.finish_catch()

    def finish_catch(self):
        self.pending_catch_until = None
        name = self.last_catch["name"] or "鱼名未识别"
        quality = self.last_catch["quality"] or "品质未识别"
        self.note(f"渔获 · {quality} {name}")
        if self.history is not None and not all(self.last_catch.values()) and self.vision.retry():
            frame = self.vision.frame
            folder = self.history.path.parent / "未识别鱼获"
            try:
                folder.mkdir(exist_ok=True)
                if sum(1 for _ in folder.glob("*.png")) < 24:
                    # 保存必要的结算区，方便按鱼册核对鱼名和品质。
                    ok, data = cv2.imencode(".png", frame[66:421, :720])
                    if ok:
                        path = folder / f"{self.run_id}-{self.stats['attempts']}.png"
                        path.write_bytes(data.tobytes())
            except (OSError, cv2.error) as error:
                self.note(f"未识别鱼获截图未保存 · {error}")

    def abandon_round(self, now, reason):
        if not self.in_round:
            return
        self.in_round = False
        self.report_stats(now)
        self.note(reason)

    def cast(self, now):
        self.set_status("准备抛竿")
        if self.observe or now - self.scene_since < .18 or now - self.action_time < .35:
            return
        retry = False
        if self.in_round and self.action == "抛竿" and self.scene_actions:
            if self.cast_departed:
                self.abandon_round(now, "抛竿后回到准备界面，本竿无结算")
            elif now - self.action_time < CAST_RETRY_DELAY:
                return
            elif self.scene_actions >= 2:
                return "抛竿未得到游戏确认，请检查鱼饵或游戏提示"
            else:
                retry = True
        elif self.in_round:
            self.abandon_round(now, "画面已回到抛竿，本竿无结算")
        if self.reached_limit() and not self.in_round:
            return "已完成设定竿数"
        empty = self.vision.empty_bait()
        if self.bait_open and self.action in ("选择鱼饵", "关闭鱼饵"):
            self.bait_open = False
            self.bait_switches = self.bait_switches + 1 if empty else 0
        if empty:
            if self.bait_switches > 4:
                return "多次换饵后仍无法抛竿，请检查渔场消耗倍率"
            if self.gesture("打开鱼饵", BAIT):
                self.bait_open = True
                self.bait_page = None
                self.bait_scrolls = 0
                self.bait_unchanged = 0
                self.note("打开鱼饵列表检查可用库存")
            return
        if self.gesture("抛竿", REEL, (REEL[0], 295), 155, native=self.prefer_native_cast or retry):
            self.bait_open = False
            if not self.in_round:
                self.start_round(now)
            elif retry:
                self.note("仍确认停在抛竿界面，用兼容滑动重试同一竿")

    def bait(self, now):
        self.set_status("检查鱼饵库存")
        if self.observe or now - self.scene_since < .2 or now - self.action_time < .30:
            return
        if not self.bait_open:
            self.bait_open = True
            self.bait_page = None
            self.bait_scrolls = 0
            self.bait_unchanged = 0
        choices = self.vision.stocked_baits()
        if choices:
            if self.action == "选择鱼饵" and now - self.action_time < .85:
                return
            if self.action == "选择鱼饵" and self.scene_actions >= 3:
                return "鱼饵菜单切换后持续未关闭，请检查界面"
            if self.gesture("选择鱼饵", choices[0]):
                self.note("已选择列表中第一种可用鱼饵")
            return
        if self.vision.no_bait_choices():
            return BAIT_EXHAUSTED
        if not self.bait_switches and self.vision.selected_bait() is not None:
            if self.action == "关闭鱼饵" and now - self.action_time < .75:
                return
            if self.scene_actions >= 3:
                return "鱼饵列表未能关闭，请检查游戏提示"
            if self.gesture("关闭鱼饵", (697, 270)):
                self.note("检测到正在使用的鱼饵，返回抛竿确认库存")
            return
        if now - self.action_time < .55:
            return
        page = self.vision.bait_page()
        if self.bait_page is not None and cv2.norm(page, self.bait_page, cv2.NORM_L1) / page.size < 2.0:
            self.bait_unchanged += 1
        else:
            self.bait_unchanged = 0
        if self.bait_unchanged >= 2 or self.bait_scrolls >= 10:
            return BAIT_UNAVAILABLE
        if self.gesture("翻看鱼饵", (480, 400), (480, 158), 235):
            self.bait_page = page
            self.bait_scrolls += 1

    def lift_position(self, now):
        cursor, center, half_span = self.vision.lift_timing()
        if cursor is None:
            return None
        if center is not None and (self.lift_band is None or abs(cursor - center) > half_span + 8):
            # 指针接近红条边缘后可能遮住端点，沿用接近前量到的边界。
            self.lift_band = center, half_span
        if self.needle and now - self.needle[-1][0] > .105:
            self.needle.clear()
        if not self.needle or cursor != self.needle[-1][1]:
            if len(self.needle) >= 2:
                previous_delta = self.needle[-1][1] - self.needle[-2][1]
                if (cursor - self.needle[-1][1]) * previous_delta < 0:
                    self.needle.clear()
            self.needle.append((now, cursor))
        if self.lift_band is None or len(self.needle) < 2:
            return None
        earlier, earlier_cursor = self.needle[0]
        observed_at, observed_cursor = self.needle[-1]
        age = now - observed_at
        duration = observed_at - earlier
        if age > .044 or duration < .015:
            return None
        speed = (observed_cursor - earlier_cursor) / duration
        if not 140 < abs(speed) < 540:
            return None
        center, half_span = self.lift_band
        lead = LIFT_LEAD_FAST if self.emulator.fast_touch else .13
        projected = observed_cursor + speed * (lead + age)
        position = (projected - center + half_span) / (2 * half_span)
        # 首程从上向下，进入红区上段即可提竿。折返时等指针也回到上段。
        return position if .20 <= position <= (.57 if speed > 0 else .40) else None

    def lift(self, now):
        self.set_status("提竿 · 等待指针")
        if self.observe:
            return
        if not self.in_round:
            self.start_round(now)
        if self.lift_start is None:
            self.lift_start = now
        elapsed = now - self.lift_start
        if elapsed < .22 or (self.lift_count and now - self.action_time < .60):
            return
        aim = None if self.lift_delay else self.lift_position(now)
        go = elapsed >= max(.22, self.lift_delay) if self.lift_delay else aim is not None or elapsed >= 2.45
        if go and self.lift_count < 2 and self.gesture("提竿", REEL, hold=42):
            self.lift_count += 1
            self.note(f"提竿 · 预测落点在红区自上 {aim:.0%}" if aim is not None else "提竿 · 按时提起")

    def fast_reel(self, now, tension):
        reel = self.reel
        flicker = reel.sample(now, tension)
        if reel.held_since is not None:
            ceiling = reel.build_to if reel.pressed_for == REEL_BUILD_HOLD else reel.cutoff
            if flicker or tension >= ceiling or now - reel.held_since >= reel.pressed_for:
                self.release_reel()
            return
        if not self.can_input() or now < max(reel.released_at + reel.rest_for, reel.flicker_until):
            return
        if tension <= max(0., reel.cutoff - .007):
            reel.schedule_press(tension)
            self.emulator.touch_down(*REEL)
            reel.held_since = monotonic()

    def lower_tension(self, reason):
        if self.tension_target > FALLBACK_TENSION:
            self.tension_target = FALLBACK_TENSION
            self.reel.target = FALLBACK_TENSION
            self.report_controls()
            self.note(f"{reason}，本次运行的张力目标降至 85%")

    def track_evolution(self, now):
        if now >= self.evolution_expires:
            self.evolution_stage = None
        if now - self.evolution_scan_at < EVOLUTION_SAMPLE_INTERVAL:
            return
        self.evolution_scan_at = now
        observation = observe_evolution(self.vision.frame, self.vision.assets)
        stage = observation.stage
        if stage is None:
            self.evolution_candidate = None
            return
        if stage == self.evolution_stage:
            self.evolution_expires = now + EVOLUTION_VISIBILITY[stage]
            self.evolution_candidate = None
            return
        if (stage, observation.label) != self.evolution_candidate:
            self.evolution_candidate = stage, observation.label
            self.evolution_candidate_at = now
            return
        # 首次看到进化字样先保留爆发，再用连续画面确认可输出。
        if stage == "active" and now - self.evolution_candidate_at < .10:
            return
        self.evolution_stage = stage
        self.evolution_expires = now + EVOLUTION_VISIBILITY[stage]
        self.evolution_candidate = None
        if stage == "active":
            self.note(f"进入进化输出窗口 · {observation.label}")
        elif stage == "success":
            self.note(f"进化成功 · {observation.label}")
        else:
            self.note(observation.label)

    def fight(self, now, tension, energy):
        self.meters(now, tension, energy)
        if not self.in_round and not self.observe:
            self.start_round(now)
        if tension >= .955 and not self.observe:
            self.release_reel()
            self.lower_tension("检测到张力接近断线区")
        self.track_evolution(now)
        if self.observe:
            self.set_status("观察收线 · 进化进行中" if self.evolution_stage == "active" else "观察收线")
            return
        if self.handle_burst(now, tension, energy):
            return
        if self.evolution_stage == "active":
            self.set_status("进化进行中 · 收线输出")
        else:
            self.set_status(f"收线 · 张力目标 {self.tension_target:.0%}")
        direction = self.vision.direction()
        if direction != self.last_direction:
            self.last_direction = direction
            self.direction_since = now
        if direction and self.direction_since and now - self.direction_since >= .022 and now - self.last_swing >= .76:
            if self.gesture("摆竿", STICK, (STICK[0] + direction * 107, STICK[1]), 117):
                self.direction_since = 0.
                self.last_swing = now
                self.note("向左摆竿" if direction < 0 else "向右摆竿")
            return
        if self.emulator.fast_touch:
            self.fast_reel(now, tension)
        elif now - self.last_reel >= .13 and tension < (cap := min(.835, self.tension_target)):
            # 兼容通道逐条启动 Android input，使用保守的有限时长收线。
            hold = round(min(815, 95 + (cap - tension) * 1160))
            if self.gesture("收线", REEL, hold=hold):
                self.last_reel = now

    def handle_burst(self, now, tension, energy):
        energy_ready = energy >= self.controls.burst_energy_min
        # 首次触发按能量门槛执行；施放后的能量回落只用于解除锁定。
        if self.burst_latched and (not energy_ready or energy <= self.burst_launch_energy - .08):
            if self.low_energy_since is None:
                self.low_energy_since = now
            if now - self.low_energy_since >= .16:
                self.burst_latched = False
                self.burst_attempts = 0
            else:
                return False
        else:
            self.low_energy_since = None
        if not energy_ready or tension >= .955:
            return False

        candidate_stage = self.evolution_candidate[0] if self.evolution_candidate else None
        active = self.evolution_stage == "active"
        confirming = not active and candidate_stage == "active"
        ending = active and candidate_stage in ("success", "failure")
        if confirming or ending:
            return False
        retry = self.burst_latched
        if retry and (self.burst_attempts >= 3 or now - self.last_burst < 1.6 or not self.vision.burst()):
            return False
        if self.gesture("爆发", REEL, (REEL[0], 282), 205, native=retry):
            self.last_burst = now
            self.burst_latched = True
            self.burst_attempts += 1
            self.burst_launch_energy = energy
            self.set_status("进化进行中 · 爆发" if active else "爆发")
            self.note(f"能量 {energy:.0%} · 门槛 {self.controls.burst_energy_min:.0%} · "
                      f"{'补拉爆发' if retry else '上滑爆发'}")
            return True
        return False

    def strike(self, now, observation):
        self.set_status("终结一击")
        if self.observe:
            return
        if not self.in_round:
            self.start_round(now)
        sequence, progress = observation.sequence, observation.progress
        if not sequence or progress is None:
            self.strike_candidate = None
            return
        candidate = sequence, progress
        if candidate != self.strike_candidate:
            self.strike_candidate = candidate
            self.strike_seen = now
            return
        if now - self.strike_seen < .019:
            return
        if sequence != self.strike_sequence or progress != self.strike_progress:
            if sequence == self.strike_sequence and self.strike_progress is not None and progress < self.strike_progress:
                self.note("终结顺序已重置，重新按当前提示")
            self.strike_sequence = sequence
            self.strike_progress = progress
            self.strike_pending = None
            self.strike_retries = 0
        if progress >= len(sequence) or (observation.remaining is not None and observation.remaining < .025):
            return
        if self.strike_pending is not None and now - self.strike_pending < .25:
            return
        if self.strike_retries >= 3:
            return
        point = observation.pads.get(sequence[progress])
        if point and self.gesture("终结按键", point, hold=27):
            if progress == 0 and self.strike_pending is None:
                self.note(f"识别到 {len(sequence)} 个终结按键")
            if progress == len(sequence) - 1 and self.strike_pending is None:
                self.note("已输入终结最后一键，等待游戏反馈")
            self.strike_pending = monotonic()
            self.strike_retries += 1

    def result(self, now, retry, *, continue_fishing=True):
        self.set_status("渔获结算")
        point, caught = retry
        if self.in_round:
            self.settle_round(now, caught)
            reason = "上鱼成功" if caught else self.vision.lost() or "本竿未钓获"
            self.note(reason)
            if reason == "鱼线断了":
                self.lower_tension("检测到鱼线断裂")
        if caught:
            self.update_catch(now)
        elif self.pending_catch_until is not None and now >= self.pending_catch_until:
            self.finish_catch()
        if self.pending_catch_until is not None:
            return
        if self.observe or not continue_fishing or self.stop.is_set():
            return
        if self.reached_limit():
            return "已完成设定竿数"
        if now >= self.scene_since + RESULT_SETTLE_DELAY and now - self.action_time >= .9:
            if self.scene_actions >= 4:
                return "结算画面多次点击后仍未切换，请检查游戏提示"
            self.gesture("再钓一次", point)

    def confirm_ready(self, button, now):
        # 动画期间可能闪回上一张画面。准备界面需连续成立，且须收到新帧。
        frame = self.vision.frame
        previous = self.ready_candidate
        if previous is None or previous[0] != button:
            self.ready_candidate = (button, now, frame)
            return False
        return frame is not previous[2] and now - previous[1] >= READY_CONFIRM_DELAY

    def unrecognized(self, now, *, during_cast=False):
        if self.in_round and self.scene == "cast" and self.lift_start is None and now - self.round_start <= 19:
            if during_cast:
                if self.cast_hidden_since is None:
                    self.cast_hidden_since = now
                self.cast_departed |= now - self.cast_hidden_since >= .22
            self.set_status("等待咬钩")
            if self.tier is None and (tier := self.vision.tier()) is not None:
                self.tier = tier
                self.cast_departed = True
                self.note(f"咬钩提示：{tier} 个感叹号")
        elif now - self.last_known > 1.6:
            self.set_status("等待钓鱼画面恢复")
        if not self.observe and now - self.last_known >= 36:
            return "钓鱼界面持续无法确认，请检查游戏窗口或弹窗"

    def step(self, now, frame):
        # 长时间未结算时等待游戏自己的超时画面，避免在未知界面继续触摸。
        if self.in_round and not self.observe and now - self.round_start > 155:
            self.release_reel()
            if not self.round_warned:
                self.round_warned = True
                self.note("单竿超过预计时长，等待游戏结算")
        v = self.vision
        v.inspect(frame)
        tension, energy = v.bars()
        if tension is not None and v.main_button(("reel",)):
            self.ready_candidate = None
            prior_scene = self.scene
            self.enter("fight", now)
            if prior_scene == "strike":
                self.note("已返回收线，继续消耗鱼的体力")
            if self.round_warned:
                if now - self.round_start >= 175:
                    return "单竿持续未结算，请检查游戏倒计时"
                return
            return self.fight(now, tension, energy)
        self.release_reel()
        if self.in_round or self.observe or self.scene in ("strike", ""):
            strike = observe_strike(frame, ASSETS)
            if strike.present:
                self.ready_candidate = None
                self.enter("strike", now)
                self.meters(now)
                return self.strike(now, strike)
        if v.bait_menu():
            self.ready_candidate = None
            if self.ground_nav and not self.in_round:
                return self.select_ground(now, frame)
            self.enter("bait", now)
            self.meters(now)
            return self.bait(now)
        if (retry := v.retry()) is not None:
            self.ready_candidate = None
            self.enter("result", now)
            self.meters(now)
            if self.ground_nav:
                self.result(now, retry, continue_fishing=False)
                if self.pending_catch_until is not None:
                    return
                return self.select_ground(now, frame)
            return self.result(now, retry)
        button = v.main_button(("lift", "cast", "start"))
        if button and v.activity():
            self.cast_hidden_since = None
            if button == "lift":
                self.ready_candidate = None
            else:
                if button == "start" and self.in_round:
                    # 主页还须有钓场定位图标，避免在抛竿转场误判返回。
                    if v.find("ground_home_pin", (703, 282, 757, 332), 1).score < .70:
                        self.ready_candidate = None
                        return self.unrecognized(now)
                    if self.action == "抛竿" and now - self.action_time < 1.55:
                        return self.unrecognized(now)
                if (self.in_round or not self.scene) and not self.confirm_ready(button, now):
                    return self.unrecognized(now)
            self.enter(button, now)
            self.meters(now)
            if button == "lift":
                return self.lift(now)
            if self.ground_nav:
                if self.in_round:
                    self.abandon_round(now, "画面已返回准备阶段，本竿无结算")
                return self.select_ground(now, frame)
            if button == "cast":
                return self.cast(now)
            self.set_status("阿超钓鱼 · 开始界面")
            if self.in_round:
                self.abandon_round(now, "游戏返回钓鱼主页，本竿无结算")
            if self.reached_limit():
                return "已完成设定竿数"
            if self.scene_actions >= 4 and now - self.action_time > 1.0:
                return "开始钓鱼后画面未切换，请检查游戏提示"
            if self.scene_actions < 4 and now - self.action_time > .9:
                self.gesture("开始钓鱼", REEL)
            return
        self.ready_candidate = None
        if self.ground_nav and not self.in_round:
            return self.select_ground(now, frame)
        return self.unrecognized(now, during_cast=True)


def run(stop, emit, *, limit, observe, lift_delay, adb_path, ground=None, backend="auto",
        control_provider: Callable[[], ControlSettings] | None = None, binding=None):
    """GUI 工作线程入口。手势、帧分析和会话状态均在该线程处理。"""
    started = monotonic()
    emit("status", "正在连接模拟器")
    emulator = (Emulator(adb_path, backend=backend) if binding is None else
                Emulator(adb_path, backend=backend, binding=binding))
    history, run_id = None, None
    if not observe and not stop.is_set():
        try:
            history = History()
            run_id = history.begin_run(ground=ground, client=emulator._package)
            emit("history_changed", None)
        except (sqlite3.Error, OSError) as error:
            emit("log", f"本地历史无法打开，本次统计仍会显示。{error}")
            history = None
    session = Session(emulator, stop, emit, limit, observe, lift_delay, ground=ground,
                      started=started, history=history, run_id=run_id,
                      controls=control_provider() if control_provider is not None else None)
    session.note(emulator.description)
    session.note("高速触控已连接" if emulator.fast_touch else "兼容触控已连接 · 收线使用较低张力")
    if session.prefer_native_cast and not observe:
        session.note("MuMu 抛竿使用 Android 系统滑动")
    session.report_stats(monotonic())
    interrupted = None
    last_error = ""
    terminal = "手动停止"
    try:
        while not session.ready_to_stop():
            try:
                if control_provider is not None:
                    session.apply_controls(control_provider())
                frame = emulator.frame()
                if interrupted is not None:
                    session.note("画面已恢复，继续当前钓鱼流程")
                    interrupted = None
                    last_error = ""
                result = session.step(monotonic(), frame)
                if result:
                    terminal = result
                    session.set_status(result)
                    if result in (BAIT_EXHAUSTED, BAIT_UNAVAILABLE, "已完成设定竿数"):
                        session.note(result)
                    else:
                        emit("error", result)
                    return
            except CaptureError as error:
                try:
                    session.release_reel()
                except CaptureError:
                    pass
                if str(error).startswith("[SGS-202]"):
                    raise
                now = monotonic()
                if interrupted is None:
                    interrupted = now
                    session.strike_candidate = None
                    session.evolution_candidate = None
                if str(error) != last_error:
                    last_error = str(error)
                    session.note(last_error)
                if now - interrupted >= 32:
                    raise
                session.set_status("暂停触控 · 等待画面恢复")
                if stop.is_set():
                    sleep(.22)
                else:
                    stop.wait(.22)
            now = monotonic()
            if now - session.last_stats >= .5:
                session.report_stats(now)
            if stop.is_set():
                sleep(.012)
            else:
                stop.wait(.003)
        session.set_status("已停止")
    except Exception:
        terminal = "运行异常中断"
        raise
    finally:
        ended = monotonic()
        session.report_stats(ended)
        session.save_history("finish_run", duration_s=max(0., ended - started), reason=terminal)
        try:
            session.release_reel()
        finally:
            emulator.close()
        if terminal in (BAIT_EXHAUSTED, BAIT_UNAVAILABLE) and not stop.is_set():
            emit("summary", {**session.snapshot(ended), "reason": "bait_empty", "detail": terminal})
