"""从实机胜利样本估计关卡用时和顺序通关的剩余时间。"""

import math
from statistics import median


def stage_estimates(recipes, samples):
    rates = [samples[str(stage)]["seconds"] / len(recipe.actions)
             for stage, recipe in recipes.items() if recipe.actions and str(stage) in samples]
    seconds_per_step = median(rates) if rates else 2
    return {
        stage: (samples[str(stage)]["seconds"] if str(stage) in samples
                else max(8, len(recipe.actions) * seconds_per_step))
        for stage, recipe in recipes.items()
    }


def remaining_seconds(plan, estimates, now):
    stage = plan["stage"]
    remaining = plan["count"]
    visible = {number for number in plan["visible"] if number > stage and number in estimates}
    default = median(estimates.values()) if estimates else 0
    unfinished = max(0, remaining - 1 - len(visible))
    later = [seconds for number, seconds in estimates.items() if number > stage and number not in visible]
    if unfinished >= len(later):
        other = sum(later) + max(0, unfinished - len(later)) * default
    else:
        other = unfinished * (median(later) if later else default)
    elapsed = max(0, now - plan["started_at"])
    total = max(0, estimates.get(stage, default) - elapsed) + sum(estimates[n] for n in visible) + other
    return math.ceil(total)
