"""为回放编译记录每次操作前的实机原图。"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from threading import Event

from qibusha.__main__ import ROOT, configure, positive
from qibusha.adb import Device, HostMemoryPressure, exclusive_run
from qibusha.game import BATTLE_NUMBER_REGION, Game
from qibusha.replay import (
    JUDGMENT_FALLBACK_SECONDS, JUDGMENT_POINTS, InputTiming, Replay, ReplayError,
    ResponseWatch, ScreenTimeout, Stopped, _execution_source, _guard_variants, _preferred_hand_input,
    battle_settle_delay, input_anchor, judgment_trigger, ordered_guards, rescue_trigger,
)
from qibusha.runner import Report
from qibusha.seats import BATTLE_CONTROLS
from qibusha.vision import CountdownRefresh, JudgmentCountdown, VisionError, WindowsOcr


WAIT_EVIDENCE_SECONDS = (0.40, 1.20, 2.80, 5.50, 8.00)


def validate_snapshot_name(name):
    if (not isinstance(name, str) or not re.fullmatch(r"[\w-]+", name)
            or re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³]", name, re.IGNORECASE)):
        raise ValueError("截图名称只能使用文字、数字、短横线及下划线")


def snapshot(folder, name, frame):
    validate_snapshot_name(name)
    if frame.size != (1920, 1080):
        raise ReplayError("录制需要1920 × 1080原生画面")
    frame.image.save(folder / f"{name}.png", compress_level=1)


def verify_battle(game, screen, stage):
    mismatched_number = None

    def battle_number(current):
        nonlocal mismatched_number
        if not game.hit(current, "battle_plus"):
            mismatched_number = None
            return None
        actual = game._number(current, BATTLE_NUMBER_REGION)
        if actual == stage:
            return actual
        if actual is not None and actual == mismatched_number:
            raise ReplayError(f"连续读到实机第{actual}关，预期第{stage}关")
        mismatched_number = actual
        return None

    game.replay.wait(battle_number, initial=screen, timeout=5, interval=0.06, paced=True,
                     description=f"核对左上角第{stage}关残局序号")


def pixel_point(point):
    """录制与编译都使用同一套1920×1080像素位置。"""
    if not isinstance(point, list) or len(point) != 2:
        raise ValueError("录制动作需要两个像素坐标或两个归一化坐标")
    if all(type(value) is int for value in point):
        x, y = point
        if 0 <= x < 1920 and 0 <= y < 1080:
            return x, y
    elif all(type(value) in (int, float) and 0 <= value <= 1 for value in point):
        x, y = point
        return min(round(x * 1920), 1919), min(round(y * 1080), 1079)
    raise ValueError("录制坐标超出画面")


def guard_diagnostics(screen, locators, expected, alternatives, target_anchor=None):
    def misses(guards, unique=None):
        failures = {}
        for name in guards:
            hits = screen.match(locators[name])
            if not hits:
                failures[name] = "未命中"
            elif name == unique and len(hits) != 1:
                failures[name] = f"命中{len(hits)}处"
        return failures

    return {
        "expect": [misses(guards, target_anchor) for guards in expected],
        "skip_if": [misses(guards) for guards in alternatives],
    }


def record(game, folder, stage, commands, *, stop_at_result=False, wait_evidence=None, step_offset=0):
    for step in commands:
        validate_snapshot_name(step["capture"])
    observe = getattr(game.replay, "observe", None)
    input_timing = getattr(game, "capture_input_timing", None)
    if input_timing is None:
        input_timing = game.capture_input_timing = InputTiming()

    def result_visible(screen):
        return stop_at_result and (game.hit(screen, "mvp") or game.hit(screen, "result_back"))

    current = game.replay.screen()
    if result_visible(current):
        snapshot(folder, "result_before_next_input", current.frame)
        if observe is not None and commands:
            observe({"index": step_offset + 1, "state": "settled", "elapsed_ms": 0})
        return True
    if game.hit(current, "intro"):
        game.await_battle(stage, accept_intro=True)
        current = game.replay.last_screen
        snapshot(folder, "entry", current.frame)
    verify_battle(game, current, stage)
    skipped_screen = None
    judgment_countdown = JudgmentCountdown()
    rescue_countdown = CountdownRefresh(layout="battle")
    for index, step in enumerate(commands):
        name = step["capture"]
        tap = step.get("tap")
        swipe = step.get("swipe")
        target_anchor = input_anchor(step)
        countdown = step.get("judgment_countdown")
        rescue = step.get("rescue_countdown")
        if rescue is not None and (rescue not in ("first", "next") or countdown or tap != "guide_cancel"):
            raise ValueError(f"按红条取消只支持预置的取消键（{name}）")
        if countdown not in (None, "first", "next") or (
            countdown and (not isinstance(tap, str) or tap not in JUDGMENT_POINTS)
        ):
            raise ValueError(f"判定倒计时只支持预设的上排按钮（{name}）")
        anchors = step.get("expect", [])
        if not isinstance(anchors, list) or any(not isinstance(anchor, str) for anchor in anchors):
            raise ValueError(f"录制画面校验需要锚点名称列表（{name}）")
        expected = [anchors, *_guard_variants(step.get("expect_any"))]
        if any(
            not isinstance(group, list) or any(not isinstance(anchor, str) for anchor in group)
            for group in expected
        ):
            raise ValueError(f"录制输入的可选画面需要锚点列表（{name}）")
        expected = [group.copy() for group in expected]
        if tap is not None and swipe is not None:
            raise ValueError(f"单张操作前截图只能记录一种操作（{name}）")
        if tap is not None and not isinstance(tap, (list, str)):
            raise ValueError(f"录制点击需要锚点或像素坐标（{name}）")
        if target_anchor is not None:
            for group in expected:
                if target_anchor not in group:
                    group.append(target_anchor)
        alternatives = _guard_variants(step.get("skip_if"))
        if any(
            not isinstance(group, list) or not group
            or any(not isinstance(anchor, str) for anchor in group)
            for group in alternatives
        ):
            raise ValueError(f"录制的已自动完成画面需要有效锚点（{name}）")
        excluded = step.get("unless", [])
        if not isinstance(excluded, list) or any(not isinstance(anchor, str) for anchor in excluded):
            raise ValueError(f"录制的排除画面需要有效锚点（{name}）")
        required = {anchor for group in [*expected, *alternatives, excluded] for anchor in group}
        if not required <= game.locators.keys():
            raise ValueError(f"录制画面使用了未知锚点（{name}）")
        target_locator = _preferred_hand_input(step, game.locators.get(target_anchor), game.locators, target_anchor)
        recorded_geometry = isinstance(target_locator, dict) and target_locator.get("recorded_slot_geometry")
        expected = [
            ordered_guards(group, game.locators, target_anchor, recorded_geometry)
            for group in expected
        ]
        alternatives = [ordered_guards(group, game.locators) for group in alternatives]
        target = pixel_point(tap) if isinstance(tap, list) else None
        drag = None
        if swipe is not None:
            start = None if target_anchor else pixel_point(swipe["start"])
            end, duration = pixel_point(swipe["end"]), swipe["milliseconds"]
            if start == end or type(duration) is not int or not 1 <= duration <= 3000:
                raise ValueError(f"拖拽坐标或时长无效（{name}）")
            drag = start, end, duration
        timeout = step.get("timeout", 8)
        settle = step.get("settle", 0.45)
        if not (0 < timeout <= 90 and 0 <= settle <= 15):
            raise ValueError(f"录制等待时长超出范围（{name}）")
        if tap is not None or swipe is not None:
            following = commands[index + 1] if index + 1 < len(commands) else None
        else:
            following = None

        blocking_conditions = []
        guard_wait = {}
        first_guard_hits = {}
        observations = wait_evidence.get(name) if wait_evidence is not None else None
        response_watch = ResponseWatch()
        countdown_reading = None
        countdown_triggered = False
        execution_source = None

        def ready(screen):
            nonlocal countdown_reading, countdown_triggered, execution_source
            blocking_conditions.clear()
            execution_source = None
            if result_visible(screen):
                return screen, None, "result"
            if "battle_network_request" in game.locators and game.replay.handle_battle_reconnect(screen, game.locators):
                blocking_conditions.append("battle_network_request")
                return None
            if "battle_trustee" in game.locators and game.replay.dismiss_trustee(screen, game.locators):
                blocking_conditions.append("battle_trustee")
                return None
            if not game.hit(screen, "battle_plus"):
                blocking_conditions.append("battle_plus")
                return None
            if matches := [anchor for anchor in excluded if screen.match(game.locators[anchor])]:
                blocking_conditions.extend(matches)
                return None
            if any(all(screen.match(game.locators[anchor]) for anchor in group)
                   for group in alternatives):
                return screen, None, True
            elapsed = time.monotonic() - start
            if rescue:
                countdown_reading, point = rescue_trigger(screen, rescue_countdown, rescue, game.locators)
                return (screen, point, False) if point is not None else None
            if countdown:
                countdown_reading, countdown_triggered = judgment_trigger(
                    screen, judgment_countdown, countdown, game.locators[tap],
                )
                if countdown_triggered:
                    return screen, JUDGMENT_POINTS[tap], False
                if (countdown_reading is None or countdown_reading["layout"] != "judgment"
                        or elapsed < JUDGMENT_FALLBACK_SECONDS):
                    return None
            for group in expected:
                point = target
                source = None
                local_fallback = False
                for anchor in group:
                    locator = target_locator if anchor == target_anchor else game.locators[anchor]
                    hits = screen.match(locator)
                    if not hits or (anchor == target_anchor and len(hits) != 1):
                        blocking_conditions.append(anchor)
                        break
                    if anchor in BATTLE_CONTROLS or getattr(hits[0], "source", "") == "slot_geometry":
                        first_guard_hits.setdefault(anchor, round(elapsed * 1000, 3))
                    if locator.get("recorded_slot_geometry") and hits[0].source == "local_card":
                        local_fallback = True
                    if anchor == target_anchor:
                        point = hits[0].center
                        source = getattr(hits[0], "source", None)
                else:
                    if drag and (drag[0] or point) == drag[1]:
                        blocking_conditions.append(target_anchor or "swipe")
                        continue
                    execution_source = _execution_source(step, game.locators, group,
                                                         source or ("local_card" if local_fallback else None))
                    return screen, point, False
            response_watch.observe(screen, elapsed, game.replay.notify, name)
            if observations is not None and len(observations) < len(WAIT_EVIDENCE_SECONDS):
                if elapsed >= WAIT_EVIDENCE_SECONDS[len(observations)]:
                    observations.append((round(elapsed * 1000), screen.frame))
            return None

        timing = {"capture": name, "label": step.get("label", name), "input": None, "input_duration_ms": None,
                  "input_interval_ms": None, "within_target": None, "validation_wait_ms": 0,
                  "assistant_interval_ms": None, "client_wait_ms": None}
        game.replay.action_timings.append(timing)
        next_update = 0.45

        def emit(state, **detail):
            if observe is not None:
                measured = {key: timing[key] for key in ("frame_checks", "capture_ms", "guard_ms") if key in timing}
                observe({"index": step_offset + index + 1, "state": state, **measured, **detail})

        def watched_ready(screen):
            nonlocal next_update
            sampled_at = time.monotonic()
            result = ready(screen)
            input_timing.observe(screen, sampled_at, game.locators, actionable=result is not None)
            if result is None:
                elapsed = time.monotonic() - start
                elapsed_ms = round(elapsed * 1000, 3)
                # 只记录已检查的守卫，避免把短路后未检查的条件判成缺失。
                guard_wait.setdefault("first_failed_ms", elapsed_ms)
                guard_wait["last_failed_ms"] = elapsed_ms
                guard_wait["last_missing"] = list(dict.fromkeys(blocking_conditions))
                if observe is not None and elapsed >= next_update:
                    emit("waiting", elapsed_ms=round(elapsed * 1000),
                         missing=tuple(dict.fromkeys(blocking_conditions)),
                         countdown=countdown_reading if rescue else response_watch.first_seen,
                         judgment=bool(countdown), rescue=bool(rescue), frame=screen.frame.image)
                    next_update = elapsed + 0.35
            return result

        emit("waiting", elapsed_ms=0)
        start = time.monotonic()
        try:
            screen, point, automatic = game.replay.wait(
                watched_ready,
                timeout=timeout, description=name, interval=0.06, initial=skipped_screen,
                paced=True, metrics=timing,
            )
        except ScreenTimeout:
            timing["blocking_conditions"] = blocking_conditions.copy()
            last_screen = game.replay.last_screen
            checked = game.locators | {target_anchor: target_locator} if recorded_geometry else game.locators
            details = last_screen.failed_template_details(checked, blocking_conditions) if last_screen else {}
            if details:
                timing["failed_templates"] = details
            if game.replay.last_screen is not None and "battle_plus" not in blocking_conditions:
                response_watch.report_timeout(game.replay.last_screen, timing)
                try:
                    timing["guard_diagnostics"] = guard_diagnostics(
                        game.replay.last_screen, checked, expected, alternatives, target_anchor,
                    )
                except (VisionError, OSError) as error:
                    timing["guard_diagnostic_error"] = str(error)
            if observe is not None:
                diagnostics = timing.get("response_countdown", {})
                emit("timeout", elapsed_ms=round((time.monotonic() - start) * 1000),
                     missing=tuple(dict.fromkeys(blocking_conditions)), countdown=diagnostics.get("at_timeout"),
                     judgment=bool(countdown), rescue=bool(rescue), failed_templates=details,
                     frame=last_screen.frame.image if last_screen is not None else None)
            raise
        except Stopped:
            emit("stopped", elapsed_ms=round((time.monotonic() - start) * 1000))
            raise
        finally:
            timing["validation_wait_ms"] = round((time.monotonic() - start) * 1000, 3)
            if guard_wait or first_guard_hits:
                timing["guard_wait"] = guard_wait
                if first_guard_hits:
                    guard_wait["first_hits_ms"] = first_guard_hits
        ready_at = time.perf_counter()
        skipped_screen = None
        if automatic == "result":
            timing["ended_before_input"] = True
            snapshot(folder, f"{name}_outcome", screen.frame)
            emit("settled", elapsed_ms=timing["validation_wait_ms"])
            print(f"{name}（客户端已进入结算）", flush=True)
            return True
        if automatic:
            timing["skipped"] = True
            if rescue:
                rescue_countdown.submitted(None)
                rescue_countdown.empty_frames = 2
            skipped_screen = screen
            snapshot(folder, f"{name}_automatic", screen.frame)
            emit("skipped", elapsed_ms=timing["validation_wait_ms"])
            print(f"{name}（客户端已自动处理）", flush=True)
            continue
        if countdown:
            timing["judgment_trigger"] = "countdown" if countdown_triggered else "checkpoint"
            timing["judgment_countdown"] = countdown_reading
            judgment_countdown.submitted(countdown_reading)
        if rescue:
            timing["rescue_countdown"] = countdown_reading
            rescue_countdown.submitted(countdown_reading)
        planned_settle = settle
        # 已经持有点击前的原始画面，先发输入，再用过场时间保存这同一帧。
        sent = time.monotonic()
        ready_to_dispatch_ms = round((time.perf_counter() - ready_at) * 1000, 3)
        try:
            if drag is not None:
                timing["input"] = "swipe"
                timing["input_points"] = (drag[0] or point, drag[1], drag[2])
                game.replay.device.swipe(*timing["input_points"])
            elif point is not None:
                timing["input"] = "tap"
                timing["input_points"] = (point,)
                game.replay.tap(point)
        except Stopped:
            emit("stopped", elapsed_ms=timing["validation_wait_ms"])
            raise
        except HostMemoryPressure:
            # ADB 的内存检查发生在实际发送触屏命令前。
            timing["input"] = None
            timing.pop("input_points", None)
            emit("waiting", message="内存保护已阻止本次触屏")
            raise
        except Exception:
            emit("uncertain", message="触屏返回异常，需核对当前画面")
            raise
        finally:
            finished = time.monotonic()
            if timing["input"] is not None:
                timing["ready_to_dispatch_ms"] = ready_to_dispatch_ms
                timing["input_duration_ms"] = round((finished - sent) * 1000, 3)
                input_timing.dispatch(timing, sent)
            snapshot(folder, name, screen.frame)
        settle = battle_settle_delay(step, following, settle, before_input=screen, locators=game.locators)
        timing.update(planned_settle_ms=round(planned_settle * 1000), applied_settle_ms=round(settle * 1000))
        if timing["input"] is not None and execution_source is not None:
            timing["execution_source"] = execution_source
        if (timing["input"] is not None and step.get("auxiliary") and not (rescue or countdown_triggered)
                and execution_source not in {"slot_geometry", "countdown"}):
            timing["auxiliary_missing"] = [anchor for anchor in step["auxiliary"]
                                           if "template" in game.locators[anchor] and not screen.match(game.locators[anchor])]
        if observe is not None:
            if timing["input"] is None:
                emit("checked", elapsed_ms=timing["validation_wait_ms"])
            else:
                emit("sent", elapsed_ms=timing["validation_wait_ms"], input_ms=timing["input_duration_ms"],
                     interval_ms=timing["input_interval_ms"], assistant_interval_ms=timing["assistant_interval_ms"],
                     client_wait_ms=timing["client_wait_ms"], operation=timing["input"], points=timing["input_points"],
                     previous_input_duration_ms=timing.get("previous_input_duration_ms"),
                     assistant_after_input_ms=timing.get("assistant_after_input_ms"),
                     auxiliary_missing=timing.get("auxiliary_missing"),
                     trigger="rescue_countdown" if rescue else timing.get("judgment_trigger", execution_source),
                     settle_ms=timing["applied_settle_ms"],
                     frame=screen.frame.image)
        game.replay.delay(max(0, settle - (time.monotonic() - finished)))
        print(name, flush=True)
    return False


def finish(game, folder, recipe):
    entry_path = folder / "entry.png"
    verify_battle(game, game.replay.screen(), recipe.stage)
    report = Report(ROOT / "runs")
    report.info["mode"] = "calibration"
    print(f"记录目录 {report.directory}", flush=True)
    try:
        game.replay.perform(recipe.actions[-1:], recipe.locators)
        game._finish_battle()
        elapsed = round(max(0, time.time() - entry_path.stat().st_mtime), 3)
        report.mark(
            recipe.stage, recipe.title, "cleared", elapsed,
            "从实机开局到胜利，包含采集和校准时间",
            action_timings=game.replay.action_timings,
        )
        snapshot(folder, "victory", game.replay.last_screen.frame)
        game.return_to_list()
        report.info["ending_progress"] = game.inspect()["progress"]
        report.info["phase"] = "finished"
        print(json.dumps(report.info["ending_progress"], ensure_ascii=False), flush=True)
    except Exception as error:
        report.info["phase"] = "error"
        report.info["error"] = str(error)
        raise
    finally:
        report.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=positive)
    parser.add_argument("mode", choices=("enter", "steps", "finish", "exit"))
    args = parser.parse_args()
    folder = ROOT / "test_temp" / f"stage{args.stage}_trace"
    folder.mkdir(parents=True, exist_ok=True)
    commands = json.load(sys.stdin) if args.mode == "steps" else None
    if args.mode == "steps" and (not isinstance(commands, list) or not all(isinstance(step, dict) for step in commands)):
        raise ValueError("录制操作需要 JSON 数组")
    with exclusive_run(ROOT / "runs"):
        replay = Replay(Device(), WindowsOcr(), Event())
        locators, recipes = configure()
        game = Game(replay, locators)
        if args.mode == "enter":
            game._ensure_filtered(game._enter_list())
            if args.stage not in game.inspect()["visible_stages"]:
                raise ReplayError(f"只显示未通关的列表中未找到第{args.stage}关")
            game.enter_battle(args.stage)
            snapshot(folder, "entry", replay.last_screen.frame)
        elif args.mode == "exit":
            verify_battle(game, replay.screen(), args.stage)
            game.recover()
            print(game.inspect())
        elif args.mode == "finish":
            recipe = recipes.get(args.stage)
            if recipe is None:
                raise ReplayError(f"第{args.stage}关缺少已编译指令")
            finish(game, folder, recipe)
        else:
            record(game, folder, args.stage, commands)


if __name__ == "__main__":
    main()
