"""按未通关列表依次回放并保存逐关和全程用时。"""

from __future__ import annotations

import csv
import json
import time
import uuid
from datetime import datetime, timedelta

from .adb import PRE_BATTLE_COMMIT_HEADROOM, Device, HostMemoryPressure, available_commit_bytes
from .game import Card
from .replay import BattleDefeat, Disconnected, INPUT_INTERVAL_TARGET_MS, ReplayError, ScreenTimeout, Stopped
from .session import SessionExpired
from .settings import REPLAY_PROFILE


def _stage_actions(row):
    for attempt in row.get("previous_attempts", ()):
        yield from attempt.get("battle_timing", {}).get("actions", ())
    yield from row.get("battle_timing", {}).get("actions", ())


def summarize_battle_timing(actions):
    actions = list(actions)
    intervals = [action for action in actions if action["input_interval_ms"] is not None]
    over_target = sum(not action["within_target"] for action in intervals)
    assistant_intervals = [
        action["assistant_interval_ms"] for action in actions
        if action.get("assistant_interval_ms") is not None
    ]
    client_waits = [action["client_wait_ms"] for action in actions if action.get("client_wait_ms") is not None]
    assistant_over_target = sum(interval > INPUT_INTERVAL_TARGET_MS for interval in assistant_intervals)
    return {
        "target_interval_ms": INPUT_INTERVAL_TARGET_MS,
        "input_count": sum(action["input"] is not None for action in actions),
        "interval_count": len(intervals),
        "over_target_count": over_target,
        "max_input_interval_ms": max((action["input_interval_ms"] for action in intervals), default=None),
        "all_intervals_within_target": over_target == 0 if intervals else None,
        "validation_wait_ms": round(sum(action["validation_wait_ms"] for action in actions), 3),
        "assistant_timing": {
            "target_interval_ms": INPUT_INTERVAL_TARGET_MS,
            "interval_count": len(assistant_intervals),
            "over_target_count": assistant_over_target,
            "max_assistant_interval_ms": max(assistant_intervals, default=None),
            "all_intervals_within_target": assistant_over_target == 0 if assistant_intervals else None,
            "client_wait_ms": round(sum(client_waits), 3) if client_waits else None,
        },
    }


class Report:
    def __init__(self, directory, *, started_clock=None):
        now = time.monotonic()
        self.started_clock = now if started_clock is None else started_clock
        self.started = datetime.now().astimezone() - timedelta(seconds=now - self.started_clock)
        stamp = self.started.strftime("%Y%m%d_%H%M%S")
        self.directory = directory / f"{stamp}_{uuid.uuid4().hex[:6]}"
        self.directory.mkdir(parents=True)
        self.rows = {}
        self.info = {"phase": "running", "starting_progress": None, "ending_progress": None, "rewards": {}}
        self.save()

    def settings_checked(self, reason):
        checks = self.info.setdefault("settings_check_reasons", [])
        checks.append(reason)
        self.info.update(settings_profile=REPLAY_PROFILE, settings_checks=len(checks))
        self.save()

    def mark(self, stage, title, status, elapsed=None, detail="", *,
             action_timings=None, retry=False, profile=None, failure_kind=None):
        row = dict(stage=stage, title=title, status=status, seconds=elapsed, detail=detail)
        previous = self.rows.get(stage, {})
        history = previous.get("previous_attempts", [])
        if status == "unconfirmed" and elapsed is None and (
            previous.get("retry_after_recovery") or previous.get("status") == "deferred"
        ):
            interrupted = {
                "seconds": previous.get("attempt_seconds", previous["seconds"]),
                "detail": previous["detail"],
            }
            if "settings_profile" in previous:
                interrupted["settings_profile"] = previous["settings_profile"]
                interrupted["status"] = previous["status"]
            if "failure_kind" in previous:
                interrupted["failure_kind"] = previous["failure_kind"]
            if "battle_timing" in previous:
                interrupted["battle_timing"] = previous["battle_timing"]
            history = [*history, interrupted]
        if history:
            row["previous_attempts"] = history
            if elapsed is not None or any(attempt["seconds"] is not None for attempt in history):
                row["seconds"] = round(sum(attempt["seconds"] or 0 for attempt in history) + (elapsed or 0), 3)
            if elapsed is not None:
                row["attempt_seconds"] = elapsed
        if profile is not None:
            row["settings_profile"] = profile
        if retry:
            row["retry_after_recovery"] = True
        if failure_kind is not None:
            row["failure_kind"] = failure_kind
        if action_timings is not None:
            row["battle_timing"] = {**summarize_battle_timing(action_timings), "actions": action_timings}
        self.rows[stage] = row
        self.save()

    def battle_timing(self):
        return summarize_battle_timing(
            action for row in self.rows.values() for action in _stage_actions(row)
        )

    def save(self):
        elapsed = round(time.monotonic() - self.started_clock, 3)
        statuses = (
            "cleared", "no_recipe", "failed", "deferred", "interrupted", "unconfirmed"
        )
        rows = [self.rows[stage] for stage in sorted(self.rows)]
        measured_stages = [row["seconds"] for row in rows if row["seconds"] is not None]
        result = {
            **self.info,
            "started_at": self.started.isoformat(timespec="seconds"),
            "elapsed_seconds": elapsed,
            "recorded_stage_seconds": round(sum(measured_stages), 3) if measured_stages else None,
            "counts": {status: sum(row["status"] == status for row in rows) for status in statuses},
            "battle_timing": self.battle_timing(),
            "stages": rows,
        }
        scratch = self.directory / ".report.tmp"
        scratch.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        self._publish(scratch, self.directory / "report.json")
        scratch = self.directory / ".stages.tmp"
        with scratch.open("w", encoding="utf-8-sig", newline="") as file:
            csv_writer = csv.DictWriter(
                file, fieldnames=("stage", "title", "status", "seconds", "detail"), extrasaction="ignore"
            )
            csv_writer.writeheader()
            csv_writer.writerows(rows)
        try:
            self._publish(scratch, self.directory / "stages.csv")
        except PermissionError:
            # Excel 可能占用上一个导出。保留 JSON 时钟和运行状态。
            self._publish(scratch, self.directory / "stages_latest.csv")

    @staticmethod
    def _publish(source, target):
        for attempt in range(3):
            try:
                source.replace(target)
                return
            except PermissionError:
                if attempt == 2:
                    raise
                time.sleep(0.05)


def _eligible(row):
    return row is None or row.get("retry_after_recovery", False)


def _run_pass(game, recipes, report, *, stage, selected, limit, notify, session=None,
              on_stage_started=None, on_stage_finished=None, automatic_recovery=False, hold_on_failure=False,
              paused_battle=None):
    first_requested = min(
        (number for number in selected or () if _eligible(report.rows.get(number))),
        default=stage,
    )
    options = {"single": True} if stage is not None and selected is None else {}
    entered_card = None
    resume_at = 0
    if paused_battle is not None:
        number = paused_battle["stage"]
        screen = game.replay.screen()
        at_result = game.hit(screen, "result_back") or game.hit(screen, "mvp")
        if at_result or game.hit(screen, "battle_plus"):
            if stage is not None and stage != number:
                raise ReplayError(f"第{number}关仍在当前画面，请选中该关继续")
            if recipes[number].actions != paused_battle["actions"]:
                raise ReplayError(f"第{number}关的预置已更新，请在当前对局结算后使用新答案")
            if at_result:
                if game._intro_stage(screen, mvp=True) != number:
                    raise ReplayError(f"未核对到第{number}关的结算画面")
            else:
                game.await_battle(number)
            progress = paused_battle["progress"]
            game.total = progress["total"]
            entered_card = Card(number, recipes[number].title, (0, 0))
            resume_at = paused_battle["resume_at"]
            report.info["resumed_battle"] = {"stage": number, "next_step": resume_at + 1}
            notify(f"从第{number}关第{resume_at + 1}步继续")
    if entered_card is None:
        progress = game.prepare(first_requested=first_requested, **options)
    initial = report.info["starting_progress"]
    if initial is None:
        report.info["starting_progress"] = progress
    elif progress["total"] != initial["total"] or progress["cleared"] < initial["cleared"] + sum(
        row["status"] == "cleared" for row in report.rows.values()
    ):
        raise ReplayError("恢复后的七步杀进度与本次报告不符，请核对登录账号和活动")
    report.save()
    remaining_range = range(first_requested or 1, progress["total"] + 1)
    direct_next = (stage is None and hasattr(game, "await_next_uncleared")
                   and all(number in recipes and (selected is None or number in selected) for number in remaining_range))
    device = getattr(game.replay, "device", None)
    memory_watch = device if isinstance(device, Device) else None
    visible_pending = set()
    while True:
        if limit is not None and report.info.get("stage_attempts", 0) >= limit:
            break
        already_entered = entered_card is not None
        page = (entered_card,) if already_entered else game.page()
        visible_pending.update(card.stage for card in page)
        entered_card = None
        target = None
        for card in page:
            if selected is not None and card.stage not in selected:
                continue
            previous = report.rows.get(card.stage)
            if not _eligible(previous) or (stage is not None and card.stage != stage):
                continue
            recipe = recipes.get(card.stage)
            if recipe is not None:
                target = (card, recipe)
                break
            report.mark(card.stage, card.title, "no_recipe", detail="缺少可执行解法")
            notify(f"第 {card.stage} 关跳过，缺少可执行解法")
        if target is None:
            if selected and page and page[0].stage > max(selected):
                break
            requested = report.rows.get(stage)
            if requested and not _eligible(requested):
                break
            if selected:
                remaining = [n for n in selected if _eligible(report.rows.get(n))
                             and (not page or n > page[-1].stage)]
                if not remaining or not game.advance(toward=min(remaining)):
                    break
            elif not game.advance(toward=stage):
                break
            continue
        card, recipe = target
        if automatic_recovery and not already_entered:
            remaining = available_commit_bytes()
            if remaining is not None and remaining < PRE_BATTLE_COMMIT_HEADROOM:
                error = HostMemoryPressure(remaining, threshold=PRE_BATTLE_COMMIT_HEADROOM)
                raise error
        report.info["stage_attempts"] = report.info.get("stage_attempts", 0) + 1
        started = time.monotonic()
        if stage is None and selected is None and limit is None:
            first = report.info["starting_progress"]
            pending = first["total"] - first["cleared"] - sum(
                row["status"] == "cleared" for row in report.rows.values()
            )
            report.info["estimated_run"] = {
                "stage": card.stage, "count": max(1, pending),
                "started_at": report.started.timestamp() + started - report.started_clock,
                "visible": sorted(n for n in visible_pending if n >= card.stage and n in recipes
                                  and _eligible(report.rows.get(n))),
            }
        report.mark(card.stage, recipe.title, "unconfirmed", detail="进行中")
        if on_stage_started is not None:
            on_stage_started(card.stage)
        previous_timings = getattr(game.replay, "action_timings", None)
        status, detail, retry = "unconfirmed", "进行中", False
        verified_battle = False
        failure_kind = None
        departure = None
        departed_at = None
        pressure = None
        if memory_watch is not None:
            memory_watch.watch_battle_memory(notify)
        try:
            try:
                if already_entered and resume_at:
                    game.play(card, recipe, already_entered=True, resume_at=resume_at)
                elif already_entered:
                    game.play(card, recipe, already_entered=True)
                else:
                    game.play(card, recipe)
            except ScreenTimeout:
                if getattr(game.replay, "action_timings", None) is previous_timings:
                    raise
                failure_screen = game.replay.last_screen
                if not game.finish_if_result_visible(card.stage):
                    game.replay.last_screen = failure_screen
                    raise
                detail = "步骤等待超时后核对到客户端胜利结算"
        except Disconnected as error:
            status, detail = "interrupted", str(error)
            report.info["disconnect_stage"] = card.stage
            raise
        except Stopped:
            status, detail = "interrupted", ""
            timings = getattr(game.replay, "action_timings", None)
            if timings is not previous_timings and not any(
                step.get("settling_for_retry") for step in timings or ()
            ):
                attempt = (timings or [{}])[-1].get("attempt")
                completed = [step["action_index"] + 1 for step in timings or ()
                             if step.get("completed") and step.get("attempt") == attempt]
                report.info["paused_battle"] = {
                    "stage": card.stage, "resume_at": max(completed, default=resume_at),
                    "progress": {**progress, "cleared": progress["cleared"] + sum(
                        row["status"] == "cleared" for row in report.rows.values()
                    )},
                }
            raise
        except HostMemoryPressure as error:
            detail, retry = str(error), True
            error.interrupted_stage = card.stage
            report.info["stage_attempts"] -= 1
            raise
        except ReplayError as error:
            if session and session.interrupted(game):
                retry = getattr(session, "reconnect", True)
                detail = f"{getattr(session, 'client', '九游')}登录中断"
                if retry:
                    detail += "，等待恢复后核对关卡"
                report.info["stage_attempts"] -= 1
                interrupted = SessionExpired(detail)
                interrupted.interrupted_stage = card.stage
                if getattr(session, "preserve_battle", False):
                    timings = getattr(game.replay, "action_timings", None)
                    completed = [] if timings is previous_timings else [
                        item["action_index"] + 1 for item in timings or () if item.get("completed")
                    ]
                    interrupted.checkpoint = {
                        "stage": card.stage, "resume_at": max(completed, default=resume_at), "actions": recipe.actions,
                        "progress": {**progress, "cleared": report.info["starting_progress"]["cleared"] +
                                     sum(row["status"] == "cleared" for row in report.rows.values())},
                    }
                raise interrupted from error
            verified_battle = getattr(game.replay, "action_timings", None) is not previous_timings
            status = "failed"
            detail = str(error)
            if isinstance(error, ScreenTimeout):
                failure_kind = "battle_step_timeout" if verified_battle else "entry_timeout"
            elif isinstance(error, BattleDefeat):
                failure_kind = "game_defeat"
            else:
                failure_kind = "replay_state_mismatch"
        else:
            status = "cleared"
            if detail == "进行中":
                detail = ""
        finally:
            finished_at = time.monotonic()
            seconds = round(finished_at - started, 3)
            timings = getattr(game.replay, "action_timings", None)
            if timings is previous_timings:
                timings = None
            if memory_watch is not None:
                pressure = memory_watch.finish_battle_memory_watch()
            try:
                if status == "cleared" and pressure is None:
                    can_continue = direct_next and (limit is None or report.info["stage_attempts"] < limit)
                    if can_continue and memory_watch is not None:
                        memory_watch.watch_battle_memory(notify)
                    departed_at = time.monotonic()
                    departure = game.leave_victory(direct=can_continue)
                    report.info.setdefault("result_transitions", []).append({"from": card.stage, **departure})
            finally:
                report.mark(
                    card.stage, recipe.title, status, seconds, detail,
                    action_timings=timings, retry=retry, failure_kind=failure_kind,
                )
        resume_at = 0
        if pressure is not None and (status == "cleared" or failure_kind == "game_defeat"):
            pressure.settled_stage = card.stage
            if on_stage_finished is not None:
                on_stage_finished(report, card.stage)
            raise pressure
        if status == "failed":
            failure_image = f"stage_{card.stage:03d}_last.png"
            if game.replay.last_screen:
                game.replay.last_screen.frame.image.save(report.directory / failure_image)
            if hold_on_failure or pressure is not None:
                report.info.update(phase="held_at_stage", held_stage=card.stage)
                if game.replay.last_screen:
                    report.info["held_screenshot"] = failure_image
                report.save()
                if on_stage_finished is not None:
                    on_stage_finished(report, card.stage)
                notify(f"第 {card.stage} 关停在当前画面，{detail}")
                return
            notify(f"第 {card.stage} 关异常，{detail}")
            try:
                game.recover()
            except HostMemoryPressure as error:
                if verified_battle:
                    error.interrupted_stage = card.stage
                raise
        else:
            notify(f"第 {card.stage} 关通关，{report.rows[card.stage]['seconds']:.1f} 秒")
            try:
                used_next = departure["control"] == "result_next_unfinished"
                next_stage = game.await_next_uncleared(card.stage) if used_next else None
                if next_stage is not None:
                    entered_card = Card(next_stage, recipes[next_stage].title, (0, 0))
                    report.info.setdefault("direct_next", []).append({
                        "from": card.stage, "to": next_stage,
                        "seconds": round(time.monotonic() - departed_at, 3),
                    })
                else:
                    if memory_watch is not None and (pressure := memory_watch.finish_battle_memory_watch()):
                        pressure.settled_stage = card.stage
                        raise pressure
                    game.return_to_list(after_result_back=not used_next, resume_after=card.stage)
                report.save()
            finally:
                if on_stage_finished is not None:
                    on_stage_finished(report, card.stage)
            continue
        if on_stage_finished is not None:
            on_stage_finished(report, card.stage)


def _finish_run(game, report, *, stage, limit, claim, notify):
    ending = game.progress()
    report.info["ending_progress"] = ending
    if claim and ending["cleared"] == ending["total"]:
        rewards = report.info["rewards"]
        if "individual" not in rewards:
            notify("账号已全部通关，正在领取逐关和累计奖励。")
            rewards["individual"] = game.claim_individual(range(1, ending["total"] + 1), pending_only=True)
            report.save()
        rewards.update(game.claim())
    elif claim:
        notify(f"账号已通关 {ending['cleared']} / {ending['total']} 关，全部通关后统一领奖。")
    unscanned = None
    if stage is None and limit is None:
        initial = report.info["starting_progress"]
        unscanned = initial["total"] - initial["cleared"] - len(report.rows)
        report.info["unaccounted_stages"] = unscanned
    pending = sorted(stage for stage, row in report.rows.items() if row.get("retry_after_recovery"))
    if pending:
        report.info["unconfirmed_stages"] = pending
    deferred = sorted(stage for stage, row in report.rows.items() if row["status"] == "deferred")
    if deferred:
        report.info["deferred_stages"] = deferred
    report.info["phase"] = "incomplete_scan" if unscanned or pending else "finished"


def run(
    game, recipes, report, *, stage=None, limit=None, claim=True, notify=print,
    make_game=None, recovery=None, apply_profile=None, selected=None, session=None,
    on_stage_started=None, on_stage_finished=None,
    hold_on_failure=False, settings_valid=None, paused_battle=None,
):
    settings_due = "start"
    try:
        session_checkpoint = None
        while True:
            try:
                if game is None:
                    game = make_game()
                if apply_profile is not None and settings_due is not None:
                    if settings_due == "start" and settings_valid is not None and settings_valid(game):
                        report.info.update(settings_profile=REPLAY_PROFILE, settings_checks=0,
                                           settings_check_reasons=[])
                        report.save()
                        notify("沿用当前助手窗口已核对的游戏设置")
                    else:
                        notify("本次回放开始前核对游戏设置" if settings_due == "start" else "客户端恢复后核对游戏设置")
                        apply_profile(game)
                        report.settings_checked(settings_due)
                    settings_due = None
                current_pause = session_checkpoint
                if current_pause is None and paused_battle is not None:
                    current_pause = paused_battle(game)
                session_checkpoint = None
                paused_battle = None
                _run_pass(game, recipes, report, stage=stage, selected=selected, limit=limit,
                          notify=notify, session=session,
                          on_stage_started=on_stage_started,
                          on_stage_finished=on_stage_finished,
                          automatic_recovery=recovery is not None, hold_on_failure=hold_on_failure,
                          paused_battle=current_pause)
                if report.info["phase"] == "held_at_stage":
                    break
                _finish_run(game, report, stage=stage, limit=limit, claim=claim, notify=notify)
            except HostMemoryPressure as error:
                if recovery is None:
                    raise
                active_device = getattr(game.replay, "device", None) if game is not None else None
                if isinstance(active_device, Device):
                    active_device.close()
                game = recovery.restart(error, report, make_game, notify)
                settings_due = "emulator_recovery"
                continue
            except SessionExpired as error:
                destination = session.restore(game, report, error.interrupted_stage, notify)
                session_checkpoint = getattr(error, "checkpoint", None) if destination == "battle" else None
                settings_due = None if session_checkpoint is not None else "session_recovery"
                continue
            except Stopped:
                raise
            except ReplayError:
                if not session or game is None or not session.interrupted(game):
                    raise
                session.restore(game, report, None, notify)
                settings_due = "session_recovery"
                continue
            break
    except Stopped as error:
        report.info["phase"] = "stopped"
        report.info["stop_reason"] = str(error)
    except Exception as error:
        report.info["phase"] = "error"
        report.info["error"] = str(error)
        raise
    finally:
        report.save()
        counts = {status: sum(row["status"] == status for row in report.rows.values())
                  for status in ("cleared", "no_recipe", "failed")}
        discrepancy = report.info.get("unaccounted_stages")
        difference = f"，列表识别数量与预期相差 {abs(discrepancy)} 关" if discrepancy else ""
        deferred = sum(row["status"] == "deferred" for row in report.rows.values())
        carryover = f"，延后 {deferred} 关" if deferred else ""
        notify(
            f"总耗时 {time.monotonic() - report.started_clock:.1f} 秒，"
            f"通关 {counts['cleared']} 关，缺少解法 {counts['no_recipe']} 关，"
            f"回放异常 {counts['failed']} 关{carryover}{difference}"
        )
        timing = report.battle_timing()["assistant_timing"]
        if timing["interval_count"]:
            notify(
                f"助手可控输入最大间隔 {timing['max_assistant_interval_ms']:.3f} 毫秒，"
                f"超过 {timing['target_interval_ms']} 毫秒 {timing['over_target_count']}/{timing['interval_count']} 次"
            )
        if stop_reason := report.info.get("stop_reason"):
            notify(stop_reason)
