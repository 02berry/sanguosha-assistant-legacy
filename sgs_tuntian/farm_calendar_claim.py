"""只在屯田地图的任务横条明确亮起时领取四时册历奖励。"""

from time import monotonic

import numpy as np

from farm_calendar_reward import calendar_banner_visible, ready_calendar
from farm_yield_meter import read_tuntian_coins


def _task_ink(frame):
    # 取不受横条宽度变化和边缘闪光影响的正文左端。
    text = frame[159:182, 89:211]
    return (text[:, :, 1] < 175) & (text[:, :, 2] < 223)


def _same_task(first, second):
    differing = np.count_nonzero(first ^ second)
    total = np.count_nonzero(first | second)
    return differing <= 0.30 * total


def claim_ready_calendar(session, view):
    if view.screen != "map" or ready_calendar(session.last_frame) is None:
        return view

    observed = _task_ink(session.last_frame)
    view = session.inspect()
    frame = session.last_frame
    point = ready_calendar(frame) if view.screen == "map" else None
    if point is None:
        return view
    task = _task_ink(frame)
    if np.count_nonzero(task) < 50 or not _same_task(task, observed):
        return view

    now = monotonic()
    recent = session.recovery_actions.calendar_attempt
    if recent is not None and now - recent[0] < 90 and _same_task(recent[1], task):
        return view

    balance = read_tuntian_coins(frame)
    session.recovery_actions.calendar_attempt = now, task
    session.tap(point)
    earned = None

    def settled(current):
        nonlocal earned
        if current.screen != "map":
            return False
        updated = _task_ink(session.last_frame)
        if _same_task(updated, task):
            return False
        current_balance = read_tuntian_coins(session.last_frame)
        if balance is not None and current_balance is not None and current_balance > balance:
            earned = current_balance - balance
            return True
        # 领奖后可以换到普通浅色任务。用清晰横幅与正文更替核对，不等下一项也亮黄。
        earned = None
        return np.count_nonzero(updated) >= 50 and calendar_banner_visible(session.last_frame)

    try:
        view = session.expect(settled, "四时册历领奖后未确认任务更替或奖励到账。", timeout=5)
    except RuntimeError:
        view = session.inspect()
        if view.screen != "map":
            raise
        session.log("已点四时册历亮黄任务，暂未核实领奖反馈，稍后复查。")
        return view
    if earned is not None:
        session.log(f"已领取四时册历任务奖励，核对增加{earned}屯田币。")
    else:
        session.log("四时册历已切换到下一项任务。")
    return view

