"""把通过录像预演的逐关操作编入助手，可以只带 data 目录在另一台机器运行。"""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from qibusha.__main__ import DATA, ROOT
from qibusha.catalog import load_titles, read_json
from qibusha.replay import _guard_variants, validate_actions
from qibusha.seats import BATTLE_CONTROLS, fixed_hand_point, fixed_picker_point, resolve_seat_actions

from .capture_trace import pixel_point
from .guide_batch import checked_rehearsal, load_plans, rehearsal_signature


def relative_point(point):
    if isinstance(point, str):
        return point
    x, y = pixel_point(point)
    return [x / 1920, y / 1080]


def build_stage(plan, shared, specific, source, proof=None):
    actions = []
    needed = set()
    specific = dict(specific)
    measured = {row["capture"]: row for row in proof["steps"]} if proof else {}
    for index, step in enumerate(plan.steps):
        groups = [list(group) for group in [step["expect"], *_guard_variants(step.get("expect_any"))]]
        action = {"label": step.get("label") or step["capture"], "timeout": step.get("timeout", 8),
                  "settle": step.get("settle", 0.45)}
        if "unless" in step:
            action["unless"] = list(step["unless"])
        tap = step.get("tap")
        if plan.cancel_enemy_rescue and index == len(plan.steps) - 1:
            tap = [1300, 715]
            for group in groups:
                group.extend(["battle_disabled_confirm", "guide_cancel"])
            action["unless"] = [*action.get("unless", []), "battle_idle"]
        locator = (specific.get(tap) or shared.get(tap)) if isinstance(tap, str) else None
        if locator and "hand_template" in locator and "guanxing_slot" not in locator:
            samples = measured.get(step["capture"], {}).get("samples", [])
            points = [sample["target_result"]["point"] for sample in samples
                      if sample["expected_branch"] == "tap" and sample.get("target_result")]
            if points and all(isinstance(point, list) and len(point) == 2 and 890 <= point[1] <= 970
                              for point in points):
                xs = [point[0] for point in points]
                origin = sorted(xs)[len(xs) // 2] - 70
                if max(xs) - min(xs) <= 8 and 133 <= origin <= 1180:
                    hint = f"packed_s{plan.stage}_hand_slot_{index + 1}"
                    specific[hint] = {**locator, "slot_hint": origin}
                    groups = [[hint if name == tap else name for name in group] for group in groups]
                    tap = hint
        if isinstance(tap, str):
            for group in groups:
                group.append(tap)
            if tap in BATTLE_CONTROLS and "judgment_countdown" not in step and "rescue_countdown" not in step:
                action["control"] = tap
            else:
                action["tap"] = tap
        elif tap is not None:
            action["tap"] = relative_point(tap)
        if "swipe" in step:
            swipe = step["swipe"]
            action["swipe"] = {"start": relative_point(swipe["start"]), "end": relative_point(swipe["end"]),
                               "milliseconds": swipe["milliseconds"]}
        if slot := step.get("fixed_hand_slot"):
            point = relative_point(list(fixed_hand_point(slot)))
            declared_point = locator.get("tap_point") if locator else None
            exact_anchor = isinstance(tap, str) and declared_point is not None and list(declared_point) == point
            if action.get("tap") == point or (exact_anchor and action.get("tap") == tap):
                action.pop("tap")
                action["hand_slot"] = slot
            elif action.get("swipe", {}).get("start") == point:
                action["swipe"].pop("start")
                action["swipe"]["hand_slot"] = slot
            else:
                raise ValueError(f"第{plan.stage}关录像槽位与校准点不一致（{step['capture']}）")
        if picker_slot := step.get("fixed_picker_slot"):
            point = relative_point(list(fixed_picker_point(picker_slot)))
            if action.get("tap") != point:
                raise ValueError(f"第{plan.stage}关面板槽位与点击点不一致（{step['capture']}）")
            action.pop("tap")
            action["picker_slot"] = picker_slot
        groups = [list(dict.fromkeys(group)) for group in groups]
        action["expect"] = groups[0]
        if len(groups) > 1:
            action["expect_any"] = groups[1:]
        if "skip_if" in step:
            action.update(skip_if=step["skip_if"], prefer_skip=step.get("prefer_skip", True))
        if "judgment_countdown" in step:
            action["judgment_countdown"] = step["judgment_countdown"]
        if "rescue_countdown" in step:
            action["rescue_countdown"] = step["rescue_countdown"]
        if "auxiliary" in step:
            action["auxiliary"] = step["auxiliary"]
        for group in [*groups, *_guard_variants(step.get("skip_if")), action.get("unless", []), action.get("auxiliary", [])]:
            needed.update(group)
        actions.append(action)
    validate_actions(resolve_seat_actions(actions, None), shared.keys() | specific.keys())
    if not isinstance(source, str) or not source.strip():
        raise ValueError("缺少预演录像来源")
    return {"stage": plan.stage, "title": plan.title, "requires_manual": plan.requires_manual, "source": source,
            "locators": {key: specific[key] for key in sorted(needed & specific.keys())}, "actions": actions}


def main():
    shared = read_json(DATA / "profile.json")
    titles = load_titles(DATA, {})
    cancel = read_json(DATA / "recipes/032.json")["locators"]["s32_rescue_cancel"]
    target = DATA / "rehearsed.json"
    verified = {int(path.stem) for path in (DATA / "recipes").glob("*.json")
                if path.stem.isdecimal() and read_json(path).get("status") == "replay_ready"}
    preset = read_json(target)["stages"] if target.is_file() else []
    # 已发放的预置答案由实机通过的正式解法替换。仅预演通过的修订留在调试目录。
    stages = [entry for entry in preset if entry["stage"] not in verified]
    incorporated = verified | {entry["stage"] for entry in stages}
    for file in sorted((ROOT / "test_temp").glob("stage[0-9]*_rehearsal_report.json")):
        stage = int(file.name.split("_", 1)[0][5:])
        if stage in incorporated:
            continue
        signature = rehearsal_signature(stage)
        if checked_rehearsal(stage, check_live_mismatch=False):
            continue
        extra = file.with_name(f"stage{stage}_guide_locators.json")
        specific = read_json(extra) if extra.is_file() else {}
        if specific.keys() & (shared.keys() | {"guide_cancel"}):
            raise ValueError(f"第{stage}关与公共锚点重名")
        specific["guide_cancel"] = cancel
        try:
            plan = load_plans([stage], shared | specific, titles)[stage]
            report = read_json(file)
            entry = build_stage(plan, shared, specific, report["source"], report)
        except (KeyError, ValueError) as error:
            print(f"第{stage}关跳过：{error}", flush=True)
            continue
        if rehearsal_signature(stage) != signature or checked_rehearsal(stage, check_live_mismatch=False):
            print(f"第{stage}关打包期间有更新，等下次使用新预演记录", flush=True)
            continue
        stages.append(entry)
        incorporated.add(stage)
    stages.sort(key=lambda row: row["stage"])
    with NamedTemporaryFile("w", encoding="utf-8", dir=DATA, delete=False) as tmp:
        json.dump({"stages": stages}, tmp, ensure_ascii=False, indent=2)
        tmp.write("\n")
    Path(tmp.name).replace(target)
    print(f"已编入 {len(stages)} 关离线预演操作，共 {sum(len(row['actions']) for row in stages)} 步", flush=True)


if __name__ == "__main__":
    main()
