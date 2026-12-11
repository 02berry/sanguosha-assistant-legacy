"""把已核对的录像帧和操作语义转换成批跑与离线预演共用的点击表。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qibusha.catalog import read_json


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_FIELDS = frozenset((
    "before_frame", "after_frame", "before_note", "after_note", "after_anchors",
    "samples", "target_box", "target_anchor", "swipe_boxes", "before_sample", "after_sample",
))
GUIDE_FIELDS = frozenset(("label", "tap", "swipe", "expect", "expect_any", "skip_if", "settle", "timeout"))


def bind(value, parameters):
    if isinstance(value, str) and value.startswith("$"):
        return parameters[value[1:]]
    if isinstance(value, list):
        return [bind(item, parameters) for item in value]
    if isinstance(value, dict):
        return {key: bind(item, parameters) for key, item in value.items()}
    return value


def compile_bindings(operations, specs, patterns, source_info):
    stage = operations["stage"]
    if specs["stage"] != stage or specs["source"] != operations["source"] or specs["source"] != source_info["source_url"]:
        raise ValueError(f"第{stage}关语义、绑定与缓存来源不一致")
    if missing := specs.get("pending_native"):
        raise ValueError(f"第{stage}关仍有需要取证的动作：{missing}")
    source_steps = {row["source_step"]: row for row in operations["actions"]}
    steps, checks, capture_names = [], [], set()
    covered_steps = set()
    previous_source_step, previous_frame = 0, 0
    for section in specs["sections"]:
        number = section["source_step"]
        if number not in source_steps or number < previous_source_step:
            raise ValueError(f"第{stage}关录像步骤不存在或顺序错误：{number}")
        previous_source_step = number
        covered_steps.add(number)
        pattern = patterns[section["pattern"]]
        parameters = section["parameters"]
        if set(parameters) != set(pattern["parameters"]):
            raise ValueError(f"第{stage}关步骤{number}的模板参数不完整")
        for template, annotation in zip(pattern["actions"], section["annotations"], strict=True):
            name = annotation["capture"]
            if name in capture_names:
                raise ValueError(f"第{stage}关重复命名的动作：{name}")
            capture_names.add(name)
            permitted = EVIDENCE_FIELDS | {"capture", "guide"}
            if unexpected := annotation.keys() - permitted:
                raise ValueError(f"第{stage}关{name}存在未知标注：{unexpected}")
            evidence = {key: value for key, value in annotation.items() if key in EVIDENCE_FIELDS}
            before, after = evidence["before_frame"], evidence["after_frame"]
            if not previous_frame <= before < after <= source_info["frame_count"]:
                raise ValueError(f"第{stage}关{name}预演帧顺序错误")
            previous_frame = before
            overrides = annotation.get("guide", {})
            if set(overrides) - GUIDE_FIELDS:
                raise ValueError(f"第{stage}关{name}存在未知点击字段")
            action = {**bind(template, parameters), **overrides}
            if not action.get("expect") or ("tap" in action) == ("swipe" in action):
                raise ValueError(f"第{stage}关{name}缺少触屏动作或验证画面")
            branches = {sample["expected_branch"] for sample in evidence["samples"]}
            required = {"tap", "wait", "skip"} if action.get("skip_if") else {"tap", "wait"}
            if not required <= branches or not evidence["after_anchors"]:
                raise ValueError(f"第{stage}关{name}缺少前后帧、反例或自动分支证据")
            steps.append({"capture": name, **action, "source_step": number, "source_frame": before})
            checks.append({"capture": name, **evidence})
    if not steps:
        raise ValueError(f"第{stage}关缺少录像动作")
    omitted = [
        number for number, row in source_steps.items()
        if number not in covered_steps
        and (row.get("unresolved") or any(command["op"] != "wait" for command in row["inputs"]))
    ]
    if omitted:
        raise ValueError(f"第{stage}关录像步骤缺少点击绑定：{omitted}")
    steps[0].update(source=specs["source"], frame_cache=specs["frame_cache"])
    if "tap" in steps[-1]:
        steps[-1]["finish_tap"] = steps[-1].pop("tap")
    controls = {key: value for key, value in specs.get("rehearsal", {}).items() if key != "steps"}
    return steps, {**controls, "steps": checks}


def save_json(path, value):
    contents = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(contents, encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", type=int, nargs="+")
    args = parser.parse_args()
    folder = ROOT / "test_temp"
    patterns = read_json(ROOT / "data" / "interaction_patterns.json")["patterns"]
    for stage in args.stages:
        specs = read_json(folder / f"stage{stage}_guide_bindings.json")
        cache = (folder / "guide_frames" / specs["frame_cache"]).resolve()
        if cache.parent != (folder / "guide_frames").resolve():
            raise ValueError("录像缓存必须是 guide_frames 的直接子目录")
        source_info = read_json(cache / "source.json")
        operations = read_json(ROOT / "data" / "operations" / f"{stage:03}.json")
        steps, evidence = compile_bindings(operations, specs, patterns, source_info)
        save_json(folder / f"stage{stage}_capture_steps.json", steps)
        save_json(folder / f"stage{stage}_rehearsal.json", evidence)
        print(f"第{stage}关生成{len(steps)}项点击计划，待录像预演")


if __name__ == "__main__":
    main()
