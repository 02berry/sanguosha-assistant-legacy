"""把已从官方客户端记录到胜利的录像指令编入回放目录。"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

from qibusha.__main__ import DATA, ROOT, positive
from qibusha.catalog import read_json, video_hand_locators
from qibusha.replay import Screen, _guard_variants, load_locators, result_back_hits, validate_actions
from qibusha.seats import BATTLE_CONTROLS
from qibusha.vision import Frame, WindowsOcr

from .compile_trace import unmatched_anchors


def normalized(point):
    if isinstance(point, str):
        return point
    return [point[0] / 1920, point[1] / 1080]


def verified_hand_fallback(screen, action, groups, strict, compatible):
    """严格校验优先。仅对可用原图验证的手牌记录回放兼容方式。"""
    fallbacks = []
    for group in groups:
        candidate = {**action, "expect": group}
        missing = tuple(unmatched_anchors(screen, candidate, strict))
        if not missing:
            return ()
        if all("hand_template" in strict[key] for key in missing) and not tuple(
            unmatched_anchors(screen, candidate, compatible)
        ):
            fallbacks.append(missing)
    return min(fallbacks, key=len, default=None)


def build_collection(report_path, stage):
    report = read_json(report_path)
    stage_row = next((row for row in report["stages"] if row["stage"] == stage), None)
    button_trial = report.get("mode") == "button_only_trial"
    if report.get("mode") not in ("guide_batch", "button_only_trial") or not stage_row or stage_row["status"] != "cleared":
        raise ValueError(f"第{stage}关缺少已通过的录像批跑报告")
    signature = report.get("rehearsal_signatures", {}).get(str(stage))
    plan_path = ROOT / "test_temp" / f"stage{stage}_capture_steps.json"
    extra_path = ROOT / "test_temp" / f"stage{stage}_guide_locators.json"
    if signature:
        receipt_path = ROOT / "test_temp" / f"stage{stage}_rehearsal_report.json"
        if hashlib.sha256(receipt_path.read_bytes()).hexdigest() != signature:
            raise ValueError(f"第{stage}关预演版本与实机批跑不符")
        receipt = read_json(receipt_path)
        for key, path in (("plan_sha256", plan_path), ("locators_sha256", extra_path)):
            digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
            if digest != receipt.get(key):
                raise ValueError(f"第{stage}关素材或指令在实机批跑后更新")

    plan = read_json(plan_path)
    if button_trial:
        actions = stage_row.get("battle_timing", {}).get("actions", ())
        if (report.get("phase") != "finished" or report.get("selected_stages") != [stage]
                or not report.get("starting_progress") or report["starting_progress"] != report.get("ending_progress")
                or [item.get("capture") for item in actions] != [step["capture"] for step in plan]
                or any(not (item.get("input") or item.get("skipped")) for item in actions)):
            raise ValueError(f"第{stage}关亮键复测缺少连续完整的输入记录")
    trace = "button_only_trial" if button_trial else "trace"
    folder = ROOT / "test_temp" / f"stage{stage}_{trace}"
    entry, victory = folder / "entry.png", folder / "victory.png"
    started = entry.stat().st_mtime
    stopped = victory.stat().st_mtime
    lower = datetime.fromisoformat(report["started_at"]).timestamp()
    if not lower <= started <= stopped <= report_path.stat().st_mtime:
        raise ValueError(f"第{stage}关截图时间与通关报告不符")
    if button_trial and any(path.exists() and path.stat().st_mtime > started for path in (plan_path, extra_path)):
        raise ValueError(f"第{stage}关指令或素材清单晚于亮键复测")
    shared = load_locators(read_json(DATA / "profile.json") | read_json(DATA / "entry_ui.json"), DATA)
    ocr = WindowsOcr()
    result = Screen(Frame.open(victory), ocr)
    if not result.match(shared["victory"]) or not result_back_hits(result, shared):
        raise ValueError(f"第{stage}关缺少可核对的胜利画面")

    extra = read_json(extra_path) if extra_path.is_file() else {}
    extra["guide_cancel"] = read_json(DATA / "recipes" / "032.json")["locators"]["s32_rescue_cancel"]
    locators = shared | load_locators(extra, DATA)
    compatible = video_hand_locators(locators)
    compatible_hand = set()
    steps = []
    required_specific = set()
    for idx, step in enumerate(plan):
        name = step["capture"]

        def recorded(suffix):
            path = folder / f"{name}{suffix}.png"
            return path.is_file() and started <= path.stat().st_mtime <= stopped

        suffix = next((tag for tag in ("", "_automatic", "_outcome") if recorded(tag)), None)
        prior_result = folder / "result_before_next_input.png"
        if suffix is None and prior_result.is_file() and started <= prior_result.stat().st_mtime <= stopped:
            break
        if suffix is None:
            raise ValueError(f"第{stage}关没有本轮输入前的截图（{name}）")
        screen = Screen(Frame.open(folder / f"{name}{suffix}.png"), ocr)
        is_last = idx == len(plan) - 1
        tap = step.get("tap")
        swipe = step.get("swipe")
        guard = list(step["expect"])
        where = [guard, *_guard_variants(step.get("expect_any"))]
        if tap is None and is_last and "finish_tap" in step:
            tap = step["finish_tap"]
        if tap is None and swipe is None and is_last and "dying" in name:
            tap = [1300, 715]
            where[0].append("guide_cancel")

        action = {"label": step.get("label", name), "expect": [],
                  "settle": step.get("settle", 0.45), "timeout": step.get("timeout", 8)}
        if tap is not None:
            action["tap"] = normalized(tap) if isinstance(tap, list) else tap
        if swipe is not None:
            action["swipe"] = {"start": normalized(swipe["start"]), "end": normalized(swipe["end"]),
                               "milliseconds": swipe["milliseconds"]}
        groups = [list(dict.fromkeys(group + ([tap] if isinstance(tap, str) else []))) for group in where]
        skip = list(_guard_variants(step.get("skip_if")))
        terminal = False
        if suffix:
            terminal = bool(screen.match(shared["mvp"]) or result_back_hits(screen, shared))
            if terminal:
                skip.extend([["mvp"], ["result_back"], ["result_back_center"]])
            else:
                fallback = verified_hand_fallback(screen, {}, skip, locators, compatible)
                if suffix == "_outcome" or fallback is None:
                    raise ValueError(f"第{stage}关无法核对自动处理画面（{name}）")
                compatible_hand.update(fallback)
        else:
            fallback = verified_hand_fallback(screen, action, groups, locators, compatible)
            if fallback is None:
                raise ValueError(f"第{stage}关无法核对录像动作（{name}）")
            compatible_hand.update(fallback)
        if isinstance(tap, str) and tap in BATTLE_CONTROLS:
            action["tap"] = normalized(BATTLE_CONTROLS[tap])
        action["expect"] = groups[0]
        if groups[1:]:
            action["expect_any"] = groups[1:]
        if skip:
            action["skip_if"] = skip
            action["prefer_skip"] = True
        for subgroup in [*groups, *skip]:
            required_specific.update(subgroup)
        steps.append(action)
        if terminal:
            break

    draft = read_json(DATA / "drafts" / f"{stage:03d}.json")
    source = plan[0].get("source") or next(
        (entry["url"] for entry in draft.get("sources", ()) if isinstance(entry, dict) and entry.get("url")),
        draft.get("source"),
    )
    if not isinstance(source, str) or not source:
        raise ValueError(f"第{stage}关缺少公开攻略来源")
    validate_actions(steps, locators)
    return {
        "stage": stage, "title": stage_row["title"], "status": "replay_ready", "source": source,
        "locators": {name: loc for name, loc in extra.items() if name in required_specific}, "actions": steps,
        **({"compatible_hand": sorted(compatible_hand)} if compatible_hand else {}),
        **({"requires_manual": True} if draft.get("skill_auto") == "off"
           or stage_row.get("settings_profile") == "manual" else {}),
    }


def publish(report_path, stage):
    target = DATA / "recipes" / f"{stage:03d}.json"
    if target.exists():
        raise FileExistsError(f"第{stage}关已有回放配方")
    collection = build_collection(report_path, stage)
    scratch = target.with_suffix(".json.tmp")
    scratch.write_text(json.dumps(collection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    scratch.replace(target)
    print(f"第{stage}关已编入 {len(collection['actions'])} 个条件步骤", flush=True)


def publish_passed(report_path, *, only_stage=None):
    report = read_json(report_path)
    issues = {}
    for row in report["stages"]:
        stage = row["stage"]
        if only_stage is not None and stage != only_stage:
            continue
        if row["status"] != "cleared" or (DATA / "recipes" / f"{stage:03d}.json").is_file():
            continue
        try:
            publish(report_path, stage)
        except (OSError, ValueError) as error:
            issues[stage] = str(error)
            print(f"第{stage}关实机已通关，编入正式库时需复核：{error}", flush=True)
    return issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("stage", type=positive)
    args = parser.parse_args()
    publish(args.report, args.stage)


if __name__ == "__main__":
    main()
