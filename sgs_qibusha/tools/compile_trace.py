"""把实机操作记录的坐标和截图转成可校验的关卡指令。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qibusha.__main__ import DATA
from qibusha.catalog import read_json
from qibusha.hand import CARD_LABEL, card_label, valid_guanxing_slot
from qibusha.replay import Screen, input_anchor, load_locators, validate_actions
from qibusha.seats import resolve_seat_actions
from qibusha.vision import Frame, WindowsOcr


def _expand_steps(steps):
    for step in steps:
        if "play_card" not in step:
            yield step
            continue
        if "swipe" in step:
            raise ValueError(f"出牌快捷步骤不能同时拖拽（{step['label']}）")
        card = step["play_card"]
        label = step["label"]
        shots = step["images"]
        target = step.get("target")
        manual = target and ("tap" in target or "seat" in target)
        if manual and "tap" in target and "seat" in target:
            raise ValueError(f"出牌只能选择座位按钮或原生坐标（{label}）")
        if not isinstance(shots, list) or len(shots) != (3 if manual else 2):
            raise ValueError(f"出牌动作需提供每次输入前的对应画面（{label}）")
        yield {
            "label": f"{label} · 选牌",
            "tap": f"{card}_ready",
            "expect": ["battle_idle", f"{card}_ready", *step.get("before", [])],
            "image": shots[0],
            "timeout": step.get("timeout", 8),
        }
        selected_context = step.get("selected_context", [])
        confirm = ["battle_active_confirm", f"{card}_raised", *selected_context]
        if target:
            if manual:
                yield {
                    "label": f"{label} · 指定目标",
                    **{key: target[key] for key in ("tap", "seat") if key in target},
                    "expect": [
                        f"{card}_raised", "battle_disabled_confirm", *selected_context, *target["expect"],
                    ],
                    "image": shots[1],
                }
            confirm.extend(target["selected"])
        yield {
            "label": f"{label} · 确定",
            "tap": "battle_active_confirm",
            "expect": confirm,
            "image": shots[-1],
            "settle": step.get("settle", 0.45),
        }


def unmatched_anchors(shot, action, locators):
    target = input_anchor(action)
    for name in action["expect"]:
        hits = shot.match(locators[name]) if name in locators else ()
        if not hits or (target == name and len(hits) != 1):
            yield name


def audit_anchors(steps, actions, files, ocr, locators):
    """列出输入动作在其他实机截图上也能触发的画面。"""
    checked = [(step, action, []) for step, action in zip(steps, actions, strict=True)
               if "image" in step and ("tap" in action or "swipe" in action)]
    for name, frame in files.items():
        shot = Screen(frame, ocr)
        for step, action, alternatives in checked:
            if name != step["image"] and next(unmatched_anchors(shot, action, locators), None) is None:
                alternatives.append(name)
    return [(action["label"], step["image"], alternatives)
            for step, action, alternatives in checked if alternatives]


def compile_trace(specification, output=None, *, audit=False):
    spec = read_json(specification)
    stage = spec["stage"]
    if type(stage) is not int or stage < 1:
        raise ValueError("关号必须是正整数")
    trace = (specification.parent / spec["frames"]).resolve()
    files = {}

    def frame(name):
        if name not in files:
            files[name] = Frame.open(trace / name)
            if files[name].size != (1920, 1080):
                raise ValueError(f"操作记录需要 1920×1080 原生截图（{name}）")
        return files[name]

    profile = read_json(DATA / "profile.json")
    shared = load_locators(profile, DATA)
    folder = DATA / "ui" / f"stage{stage}"
    anchors = {}
    samples = {}

    def check_name(name):
        if not name.replace("_", "").isalnum() or name in shared or name in anchors:
            raise ValueError(f"锚点名称无效或重复（{name}）")

    for name, reference in spec.get("templates", {}).items():
        check_name(name)
        box = reference["box"]
        if len(box) != 4 or not (0 <= box[0] < box[2] <= 1920 and 0 <= box[1] < box[3] <= 1080):
            raise ValueError(f"模板区域超出实机截图（{name}）")
        path = folder / f"{name}.png"
        samples[path] = frame(reference["image"]).image.crop(box)
        anchors[name] = {
            "region": [value / (1920 if index % 2 == 0 else 1080) for index, value in enumerate(box)],
            "template": path.relative_to(DATA).as_posix(),
            "max_distance": reference.get("max_distance", 0.05),
        }
    for name, reference in spec.get("card_labels", {}).items():
        x, y = reference["origin"]
        if not (0 <= x <= 1920 - CARD_LABEL[2] and 0 <= y <= 1080 - CARD_LABEL[3]):
            raise ValueError(f"手牌裁剪超出画面（{name}）")
        path = folder / f"{name}_label.png"
        samples[path] = card_label(frame(reference["image"]).image, (x, y))
        for state in ("ready", "raised"):
            anchor_name = f"{name}_{state}"
            check_name(anchor_name)
            hand_state = "auto_raised" if state == "raised" and reference.get("auto_raised") else state
            anchor = {"hand_template": path.relative_to(DATA).as_posix(), "hand_state": hand_state}
            anchor.update((key, reference[key]) for key in ("rank_distance", "face_distance") if key in reference)
            anchors[anchor_name] = anchor

    locators = dict(shared)
    for name, anchor in anchors.items():
        field = "template" if "template" in anchor else "hand_template"
        locators[name] = {**anchor, field: samples[DATA / anchor[field]]}
    for name, reference in spec.get("guanxing_slots", {}).items():
        check_name(name)
        slot = {key: value for key, value in reference.items() if key != "card"}
        if not valid_guanxing_slot(slot):
            raise ValueError(f"观星槽位无效（{name}）")
        ready_name = f"{reference.get('card', '')}_ready"
        base = anchors.get(ready_name) or profile.get(ready_name)
        if not base or "hand_template" not in base:
            raise ValueError(f"观星槽位缺少有效的牌面样本（{name}）")
        anchor = {key: base[key] for key in ("hand_template", "rank_distance", "face_distance") if key in base}
        anchor["guanxing_slot"] = slot
        anchors[name] = anchor
        locators[name] = {**anchor, "hand_template": locators[ready_name]["hand_template"]}
    for name, reference in spec.get("target_glows", {}).items():
        check_name(name)
        box = reference["box"]
        anchor = {
            "region": [value / (1920 if index % 2 == 0 else 1080) for index, value in enumerate(box)],
            "selected_glow": reference.get("minimum", 0.08),
        }
        anchors[name] = anchor
        locators.update(load_locators({name: anchor}, DATA))
    actions = []
    steps = list(_expand_steps(spec["steps"]))
    ocr = WindowsOcr()
    failures = []
    for step in steps:
        action = {key: value for key, value in step.items() if key != "image"}
        if isinstance(action.get("tap"), list):
            x, y = action["tap"]
            action["tap"] = [x / 1920, y / 1080]
        if "swipe" in action:
            swipe = action["swipe"]
            if not isinstance(swipe, dict) or set(swipe) != {"start", "end", "milliseconds"}:
                raise ValueError(f"拖拽需要起点、终点与毫秒数（{action['label']}）")
            swipe = dict(swipe)
            for key in ("start", "end"):
                point = swipe[key]
                if key == "start" and isinstance(point, str):
                    continue
                if not isinstance(point, list) or len(point) != 2 or not all(type(value) is int for value in point):
                    raise ValueError(f"拖拽需要原生截图像素坐标（{action['label']}）")
                swipe[key] = [point[0] / 1920, point[1] / 1080]
            action["swipe"] = swipe
        if "image" in step:
            shot = Screen(frame(step["image"]), ocr)
            missing = ", ".join(unmatched_anchors(shot, action, locators))
            if missing:
                failures.append(f"{action['label']} 的现场截图中未找到 {missing}")
        actions.append(action)
    if failures:
        raise ValueError("\n".join(failures))
    table_size = spec.get("table_size")
    table_layout = spec.get("table_layout")
    resolved_actions = resolve_seat_actions(actions, table_size, table_layout)
    validate_actions(resolved_actions, locators)
    if audit:
        for label, expected, alternatives in audit_anchors(steps, resolved_actions, files, ocr, locators):
            print(f"{label}（{expected}）也匹配 {', '.join(alternatives)}")
    recipe = {
        "stage": stage,
        "title": spec["title"],
        "status": "replay_ready",
        "source": spec["source"],
        "locators": anchors,
        "actions": actions,
    }
    if "max_attempts" in spec:
        recipe["max_attempts"] = spec["max_attempts"]
    if table_size is not None:
        recipe["table_size"] = table_size
    if table_layout is not None:
        recipe["table_layout"] = table_layout
    if output is None:
        return recipe
    folder.mkdir(exist_ok=True, parents=True)
    for path, sample in samples.items():
        scratch = path.with_suffix(".png.tmp")
        sample.save(scratch, format="PNG")
        scratch.replace(path)
    output.parent.mkdir(exist_ok=True, parents=True)
    scratch = output.with_suffix(".json.tmp")
    scratch.write_text(json.dumps(recipe, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    scratch.replace(output)
    return recipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("specification", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--audit", action="store_true", help="交叉核对所有引用截图上会触发的动作")
    args = parser.parse_args()
    if args.output is None and not args.audit:
        parser.error("省略输出文件时需要 --audit")
    compile_trace(args.specification, args.output, audit=args.audit)


if __name__ == "__main__":
    main()
