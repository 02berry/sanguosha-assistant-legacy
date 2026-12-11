"""根据雷电画面循环收割和播种小麦，仓满时只处理已核对的小麦。"""

from __future__ import annotations

from datetime import datetime
from math import hypot
from collections import deque
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from capture import CaptureError
from farm_vision import FarmVision
from farm_recovery_actions import INTERRUPTION_SCREENS, ReconnectStarted, for_emulator
from farm_camera import seek


# 小麦实际操作进度由画面确认。时间只用于安排复查和发现卡住的这一轮。
POLL_SECONDS = 2.0
WHEAT_STALL_SECONDS = 7 * 60
VIEW_TIMEOUT = 6.0
POINT_TOLERANCE = 13
MAX_SALES_PER_HARVEST = 3
_DRAG_PRESS_SECONDS = 0.12
_DRAG_MOVE_SECONDS = 0.018
_DRAG_LAND_SECONDS = 0.055
_PLOT_MOVE_SECONDS = 0.013
_PLOT_LAND_SECONDS = 0.036
_PLOT_FIRST_LAND = 0.075
_PLOT_HOLD_LIMIT = 4.45


def _waypoints(start, target, steps):
    for index in range(1, steps + 1):
        fraction = index / steps
        yield tuple(round(a + (b - a) * fraction) for a, b in zip(start, target))


class _Stopped(Exception):
    """已收到停止信号。"""


class FarmSession:
    def __init__(self, emulator, stop, log, *, bootstrapping=False):
        self.emulator = emulator
        profile = getattr(emulator, "account_profile", None)
        if profile is not None:
            self.telemetry_account = profile.account
        self.stop = stop
        self.log = log
        self.vision = FarmVision()
        self.bootstrapping = bootstrapping
        self.recovery_actions = for_emulator(emulator)
        self.last_frame = None
        self.telemetry_started = time.monotonic()
        self._next_preview = 0.0
        self._plot_slow_batches = 0
        self._last_samples = {}
        self.current_plot_operation = None
        self.last_plot_operation = None
        self.plot_history = deque(maxlen=32)
        self.plot_tempo = None
        self._holding_plots = False
        self.last_plot_landed = []

    def wait(self, seconds):
        started = time.monotonic()
        if self.stop.wait(seconds):
            raise _Stopped
        if self.current_plot_operation is not None and seconds:
            name = "pointer_schedule" if self._holding_plots else "fixed_wait"
            self.current_plot_operation.add(name, time.monotonic() - started)

    def inspect(self):
        self.wait(0)
        started = time.monotonic()
        self.last_frame = self.emulator.frame()
        self.last_frame.flags.writeable = False
        captured = time.monotonic()
        view = self.vision.inspect(self.last_frame)
        normalize = getattr(self, "normalize_growth_map", None)
        if normalize is not None and view.screen == "unknown" and not self._holding_plots:
            view = normalize(self, view)
        observe = getattr(self, "observe_growth", None)
        if (observe and view.screen == "map" and not self._holding_plots
                and self.current_plot_operation is None and captured >= getattr(self, "_next_growth_read", 0)):
            observe(self, view)
            self._next_growth_read = captured + (20 if getattr(self, "growth_progress", None) else 1)
        if self.current_plot_operation is not None:
            self.current_plot_operation.add("capture", captured - started)
            self.current_plot_operation.add("vision", time.monotonic() - captured)
        preview = getattr(self.emulator, "on_farm_frame", None)
        now = time.monotonic()
        if preview is not None and now >= self._next_preview:
            self._next_preview = now + 3.0
            preview(self.last_frame, view)
        return view

    def expect(self, check, message, *, timeout=VIEW_TIMEOUT, delay=0.22):
        deadline = time.monotonic() + timeout
        recovery_deadline = deadline + 18
        found = None
        capture_issue = None
        dismissed = None
        book_candidate = None
        book_dispatched = {}
        book_total = 0
        while time.monotonic() < deadline:
            self.wait(delay if found is None else min(delay, 0.14))
            try:
                view = self.inspect()
            except CaptureError as error:
                found = None
                book_candidate = None
                self.recovery_actions.clear_candidate()
                capture_issue = error
                continue
            capture_issue = None
            if view.screen in INTERRUPTION_SCREENS:
                grace = self.recovery_actions.confirm_interruption(
                    view.screen, view.controls.get("interrupt_action"), self.emulator, self.stop, self.log,
                    allow_reconnect=getattr(self.emulator, "auto_entry", False),
                )
                if grace:
                    from farm_telemetry import mark_interference

                    mark_interference(self, view.screen)
                    if view.screen == "idle_disconnect" and not self.bootstrapping:
                        raise ReconnectStarted
                    deadline = max(deadline, min(time.monotonic() + grace, recovery_deadline))
                found = None
                book_candidate = None
                continue
            self.recovery_actions.clear_candidate()
            if view.screen == "book_notice":
                step = view.popup_step or "view"
                from farm_vision import book_content_key

                key = book_content_key(self.last_frame, step)
                stamp = time.monotonic()
                prior, last_click = book_dispatched.get(key, (0, -float("inf")))
                if book_candidate == key and prior < 3 and stamp-last_click >= .8 and book_total < 64:
                    from farm_telemetry import mark_interference

                    mark_interference(self, view.screen)
                    self.log("识别到书帖收录，点击空白继续农田作业。")
                    self.tap_control(view, "book_dismiss", "未能确认书帖的空白退出位置。")
                    deadline = max(deadline, time.monotonic() + 2.3)
                    book_dispatched[key] = prior + 1, stamp
                    book_total += 1
                book_candidate = key
                found = None
                continue
            book_candidate = None
            if view.screen == "unknown" and book_dispatched:
                # 卡面切换可能短暂丢失标题。继续等待，保留已点过的页码。
                found = None
                continue
            if view.screen in ("farm_reward", "book_question"):
                if dismissed != view.screen:
                    key, name = {
                        "book_question": ("reveal", "书帖问号卡"),
                        "farm_reward": ("dismiss", "农田奇遇奖励"),
                    }[view.screen]
                    from farm_telemetry import mark_interference

                    mark_interference(self, view.screen)
                    self.log(f"识别到{name}，领取后继续农田作业。")
                    self.tap_control(view, key, f"未能确认{name}的关闭位置。")
                    deadline += 0.8
                    dismissed = view.screen
                found = None
                continue
            dismissed = None
            if check(view):
                # 连续两次符合条件，避免在动画中识别到一帧旧界面。
                if found == view.screen:
                    return view
                found = view.screen
            else:
                found = None
        if capture_issue:
            message += f" 最近一次取帧：{capture_issue}"
        raise RuntimeError(message)

    def tap(self, point):
        self.wait(0)
        self.emulator.tap(*point)

    def tap_control(self, view, control, message):
        point = view.controls.get(control)
        if point is None:
            raise RuntimeError(message)
        self.tap(point)

    def drag(self, origin, targets):
        """保持一个触点，从工具或种子图标经过本行每个目标。"""
        self.wait(0)
        if not getattr(self.emulator, "fast_touch", True):
            self.emulator.swipe(*origin, *targets[0], 720)
            return
        self.emulator.touch_down(*origin)
        try:
            last = origin
            self.wait(_DRAG_PRESS_SECONDS)
            for target in targets:
                distance = hypot(target[0] - last[0], target[1] - last[1])
                steps = max(1, round(distance / 9))
                for point in _waypoints(last, target, steps):
                    self.wait(_DRAG_MOVE_SECONDS)
                    self.emulator.touch_move(*point)
                self.wait(_DRAG_LAND_SECONDS)
                last = target
        finally:
            self.emulator.touch_up()

    def drag_plots(self, origin, targets, *, continuous=False, while_held=None, checkpoint=None):
        """从已确认的选中格起连续扫田，返回本笔实际触及并停留的点。"""
        self.wait(0)
        targets = tuple(targets)
        self.last_plot_landed = []
        if not targets:
            return ()
        if not self.emulator.fast_touch:
            self.drag(origin, targets[:1])
            return targets[:1]

        # 诊断可固定档位，同样的样本可比较扫过后的漏格，正常运行仍使用自适应速度。
        profiles = {
            "steady": (_DRAG_MOVE_SECONDS, 9, _DRAG_LAND_SECONDS),
            "normal": (_PLOT_MOVE_SECONDS, 15, _PLOT_LAND_SECONDS),
            "fast": (.010, 18, .027),
        }
        old_tempo = self._plot_slow_batches > 0
        tempo = self.plot_tempo or ("steady" if old_tempo else "normal")
        gap, spacing, land = profiles[tempo]
        if self.current_plot_operation is not None:
            self.current_plot_operation.tempo = tempo
        hold = _DRAG_PRESS_SECONDS
        planned = []
        last = origin
        limit = float("inf") if continuous else _PLOT_HOLD_LIMIT
        points = targets if continuous else targets[:8 if old_tempo else 32]
        for index, target in enumerate(points):
            steps = max(1, round(hypot(target[0] - last[0], target[1] - last[1]) / spacing))
            dwell = max(land, _PLOT_FIRST_LAND) if index == 0 else land
            hold += steps * (gap + 0.004) + dwell
            if hold >= limit:
                break
            planned.append((target, steps, dwell))
            last = target
        if not planned:
            return ()
        if old_tempo and not continuous:
            points = tuple(point for point, _, _ in planned)
            self.drag(origin, points)
            return points

        landed = self.last_plot_landed
        operation = self.current_plot_operation

        def touch(method, *point):
            if operation is None:
                method(*point)
                return
            with operation.measure("pointer_io"):
                method(*point)

        self._holding_plots = True
        try:
            touch(self.emulator.touch_down, *origin)
            cutoff = time.monotonic() + limit
            self.wait(_DRAG_PRESS_SECONDS)
            last = origin
            for target, steps, dwell in planned:
                next_move = time.monotonic() + gap
                for point in _waypoints(last, target, steps):
                    if time.monotonic() >= cutoff - dwell:
                        return tuple(landed)
                    self.wait(max(0.006, next_move - time.monotonic()))
                    touch(self.emulator.touch_move, *point)
                    next_move += gap
                if time.monotonic() + dwell >= cutoff:
                    break
                self.wait(dwell)
                landed.append(target)
                last = target
                if checkpoint is not None and not checkpoint(target):
                    break
            if while_held is not None and landed:
                while_held(last, tuple(landed))
        finally:
            self._holding_plots = False
            touch(self.emulator.touch_up)
        return tuple(landed)

    def plot_feedback(self, confirmed, attempted):
        if attempted and confirmed < max(1, 0.60 * attempted):
            if not self._plot_slow_batches:
                self.log("地块动作核验比例偏低，改回原速度和短批。")
            self._plot_slow_batches = 3
        elif self._plot_slow_batches:
            self._plot_slow_batches -= 1

    def save_snapshot(self, prefix):
        if self.last_frame is None:
            return None
        base = Path(sys.executable if getattr(sys, "frozen", False) else __file__).parent
        folder = base / "test_temp"
        if prefix in ("sickle_highlight_unconfirmed", "chicken_feed_unread"):
            recent = self._last_samples.get(prefix)
            if recent and time.monotonic() - recent[0] < 600:
                return recent[1]
        try:
            folder.mkdir(exist_ok=True, parents=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            path = folder / f"{prefix}_{stamp}.png"
            ok, encoded = cv2.imencode(".png", self.last_frame)
            if ok:
                path.write_bytes(encoded.tobytes())
                self._last_samples[prefix] = (time.monotonic(), path)
                return path
        except OSError as exc:
            self.log(f"画面留档失败：{exc}")
        return None

    def select_wheat(self, view):
        self.tap(_central(view.empty))
        return self.expect(
            lambda each: each.screen == "full" or (
                each.screen == "seed"
                and {"wheat_seed", "selected_empty"} <= each.controls.keys()
            ),
            "点空地后没有识别到小麦种子和选中的地块。",
        )

    def harvest_batch(self, view, target=None, *, serpentine=False, neighbours=None, field_sites=(), target_sites=None):
        from farm_harvest import harvest_batch
        from farm_telemetry import checkpoint, record_action

        before, since, previous = self.last_frame, checkpoint(self), self.last_plot_operation
        after, count = harvest_batch(self, view, target, serpentine=serpentine, neighbours=neighbours,
                                     field_sites=field_sites, target_sites=target_sites)
        if count and self.last_plot_operation is previous:
            record_action(self, "harvest", item="wheat", quantity=count, unit="plots", before=before,
                          after=self.last_frame, since=since, reason="legacy_unregistered_land")
        return after, count

    def sell_wheat(self, view, *, confirmed_full=False, threshold=None):
        from farm_warehouse import sell_wheat

        return sell_wheat(self, view, confirmed_full=confirmed_full, threshold=threshold)


def _near(point, points, tolerance=POINT_TOLERANCE):
    return any(hypot(point[0] - x, point[1] - y) <= tolerance for x,y in points)


def _central(points):
    return min(points, key=lambda p: hypot(p[0]-480,p[1]-269))


def _patch(points, start):
    from farm_plot_path import route_from
    return route_from(points, start)


def _view_line(view):
    return (
        f"画面 {view.screen}｜成熟 {len(view.ready)}｜空地 {len(view.empty)}"
        f"｜生长中 {len(view.growing)}｜按钮 {', '.join(sorted(view.controls)) or '无'}"
    )


def run(emulator, stop, log, *, cycles, observe_only):
    """运行到指定小麦轮数；cycles=None 时运行到停止信号。"""
    from farm_calendar_claim import claim_ready_calendar

    session = FarmSession(emulator, stop, log)
    try:
        if observe_only:
            view = session.inspect()
            log(_view_line(view))
            path = session.save_snapshot("observe")
            if path:
                log(f"识别截图 {path}")
            return

        view = session.expect(lambda v: v.screen in ("map","full","seed","sickle"),
                              "未识别到屯田地图或播收面板。")
        completed = 0
        planted_at = None
        verified_harvest = 0
        sales = 0
        waiting = False
        while True:
            session.wait(0)
            view = claim_ready_calendar(session, view)
            if view.screen == "full":
                if sales >= MAX_SALES_PER_HARVEST:
                    raise RuntimeError("连续处理仓满仍然没有收进小麦。")
                view = session.sell_wheat(view)
                sales += 1
                continue
            if view.screen == "map" and not (view.ready or view.empty or view.growing):
                view = seek(session, view, lambda v: bool(v.ready or v.empty or v.growing),
                            purpose="小麦地", preferred=(-980,220))
            if view.screen == "map" and view.ready:
                view, count = session.harvest_batch(view)
                if count:
                    log(f"已确认 {count} 块麦田收割后变为空地。")
                    verified_harvest += count
                    sales = 0
                if view.screen == "full":
                    continue
                if planted_at is not None and verified_harvest and not view.ready and not view.growing:
                    completed += 1
                    log(f"已完成 {completed} 轮小麦播种与收割。")
                    planted_at = None
                    if cycles is not None and completed >= cycles:
                        return
                continue
            if view.screen == "sickle":
                view, count = session.harvest_batch(view)
                verified_harvest += count
                continue
            if view.screen == "seed" or (view.empty and planted_at is None):
                selection = view if view.screen == "seed" else session.select_wheat(view)
                if selection.screen == "full":
                    view = selection
                    continue
                from farm_planting import sow
                from farm_telemetry import checkpoint, record_action

                before, since = session.last_frame, checkpoint(session)
                view,count=sow(session,selection)
                if count:
                    record_action(session, "sow", item="wheat", quantity=count, unit="plots",
                                  before=before, after=session.last_frame, since=since,
                                  reason="legacy_unregistered_land")
                    planted_at=time.monotonic()
                    verified_harvest=0
                    waiting=False
                continue
            if planted_at is not None and time.monotonic()-planted_at > WHEAT_STALL_SECONDS:
                raise RuntimeError("本轮播种后超过七分钟，未确认收割完成。")
            if not waiting:
                log("已播种，等待画面出现成熟镰刀。")
                waiting=True
            session.wait(POLL_SECONDS)
            view=session.expect(lambda v: v.screen in ("map","full"),"等待成熟时失去地图。")
    except _Stopped:
        log("已按要求停止。")
    except RuntimeError:
        path = session.save_snapshot("stopped")
        if path:
            log(f"停止时的截图 {path}")
        raise
    finally:
        try:
            emulator.touch_up()
        except CaptureError as exc:
            log(f"释放触点时发生错误：{exc}")

