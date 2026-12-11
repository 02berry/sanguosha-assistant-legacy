"""用已保存的录像帧及原生截图离线检查批跑计划。"""

from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
import re
from tempfile import NamedTemporaryFile
from pathlib import Path

from qibusha.__main__ import DATA, ROOT, configure, positive
from qibusha.catalog import load_titles, read_json, video_hand_locators
from qibusha.replay import Screen, _guard_variants, input_anchor, load_locators
from qibusha.vision import Frame, WindowsOcr

from .guide_batch import load_plans, rehearsal_assets
from .rehearsal_targets import check_target


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def source_frame(path, patches, number=None):
    image = Frame.open(path).image
    width, height = image.size
    image = image.resize((round(width * 1080 / height), 1080))
    offset = (image.width - 1920) // 2
    screen = image.crop((offset, 0, offset + 1920, 1080))
    for patch in patches:
        if "first_frame" in patch or "last_frame" in patch:
            first, last = patch.get("first_frame", 1), patch.get("last_frame")
            if (
                type(number) is not int or type(first) is not int or first < 1
                or (last is not None and (type(last) is not int or last < first))
            ):
                raise ValueError("录像补片的帧范围无效")
            if number < first or (last is not None and number > last):
                continue
        box = tuple(patch["source_box"])
        destination = tuple(patch["destination"])
        if not (
            0 <= box[0] < box[2] <= image.width
            and 0 <= box[1] < box[3] <= 1080
            and 0 <= destination[0] <= 1920 - (box[2] - box[0])
            and 0 <= destination[1] <= 1080 - (box[3] - box[1])
        ):
            raise ValueError("录像坐标换算的补片超出画面")
        screen.paste(image.crop(box), destination)
    return Frame(screen)


def freeze_native_samples(evidence_path, evidence, root):
    # 开局记录同名截图会在下次开局覆盖，预演固定使用审阅时的那张图。
    origins = evidence.get("native_origins", {}).copy()
    saved = {}
    def freeze(value):
        if not isinstance(value, str) or not re.fullmatch(r"test_temp/stage\d+_trace/[\w-]+\.png", value.replace("\\", "/")):
            return value
        if value in saved:
            return saved[value]
        raw = (root / value).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        destination = root / "test_temp" / "rehearsal_frames" / f"{digest}.png"
        destination.parent.mkdir(exist_ok=True)
        if not destination.exists():
            with NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
                temp.write(raw)
                temporary = Path(temp.name)
            temporary.replace(destination)
        archived = destination.relative_to(root).as_posix()
        saved[value] = archived
        origins[archived] = value
        return archived

    for step in evidence["steps"]:
        for key in ("before_sample", "after_sample"):
            if key in step:
                step[key] = freeze(step[key])
        for sample in step["samples"]:
            sample["frame"] = freeze(sample["frame"])
    if saved:
        evidence["native_origins"] = origins
        temporary = evidence_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(evidence_path)


def evaluate_stage(stage, shared, compiled, titles):
    temporary = ROOT / "test_temp"
    path = temporary / f"stage{stage}_capture_steps.json"
    extra_path = temporary / f"stage{stage}_guide_locators.json"
    evidence_path = temporary / f"stage{stage}_rehearsal.json"
    report = {
        "stage": stage,
        "passed": False,
        "plan_sha256": sha256(path),
        "locators_sha256": sha256(extra_path),
        "shared_profile_sha256": sha256(DATA / "profile.json"),
        "evidence_sha256": sha256(evidence_path),
        "steps": [],
        "errors": [],
    }
    locators = {**shared, "guide_cancel": compiled[32].locators["s32_rescue_cancel"]}
    if extra_path.is_file():
        extra = load_locators(read_json(extra_path), DATA)
        if extra.keys() & locators.keys():
            raise ValueError("专属与共享锚点名称重复")
        locators.update(extra)
    plan = load_plans([stage], locators, titles)[stage]
    evidence = read_json(evidence_path)
    freeze_native_samples(evidence_path, evidence, ROOT)
    report["evidence_sha256"] = sha256(evidence_path)
    by_name = {item["capture"]: item for item in evidence["steps"]}
    if len(by_name) != len(evidence["steps"]) or set(by_name) != {
        action["capture"] for action in plan.steps
    }:
        raise ValueError("录像标注必须逐项覆盖计划，且截图名称应唯一")
    frame_cache = plan.steps[0]["frame_cache"]
    cache = temporary / "guide_frames" / frame_cache
    if cache.parent != temporary / "guide_frames":
        raise ValueError("攻略缓存目录必须是直接子目录")
    source_info = read_json(cache / "source.json")
    report.update(source=source_info["source_url"], fps=source_info["fps"], frame_cache=frame_cache)
    source_locators = dict(locators)
    aliases = evidence.get("source_anchor_aliases", {})
    visual_keys = {"template", "hand_template", "selected_glow", "unselected_glow"}
    for live_name, source_name in aliases.items():
        if not visual_keys & locators[live_name].keys() or not visual_keys & locators[source_name].keys():
            raise ValueError(f"录像替代锚点必须使用画面定位 {live_name}")
        source_locators[live_name] = locators[source_name]
    report["source_anchor_aliases"] = aliases
    limits = {"max_distance": 0.16, "rank_distance": 0.12, "face_distance": 0.12}
    source_tolerances = evidence.get("source_tolerances", {})
    for name, changes in source_tolerances.items():
        if any(key not in limits or not 0 < value <= limits[key] for key, value in changes.items()):
            raise ValueError(f"录像压缩容差超出范围 {name}")
        source_locators[name] = {**source_locators[name], **changes}
    report["source_tolerances"] = source_tolerances
    native_locators = video_hand_locators(locators)
    ocr = WindowsOcr() if any("text" in anchor for anchor in locators.values()) else None
    @lru_cache(maxsize=8)
    def get_screen(ref):
        if type(ref) is int:
            if not 1 <= ref <= source_info["frame_count"]:
                raise ValueError(f"录像帧序号超出范围 {ref}")
            frame_path = cache / f"frame_{ref:05d}.jpg"
            frame = source_frame(frame_path, evidence.get("source_patches", []), ref)
        elif isinstance(ref, str):
            screenshot = (ROOT / Path(ref)).resolve()
            if not screenshot.is_relative_to(ROOT.resolve()):
                raise ValueError("历史截图不在项目内")
            frame = Frame.open(screenshot)
            if frame.size != (1920, 1080):
                raise ValueError("历史截图须为原生 1920×1080")
        else:
            raise ValueError("输入帧应是录像序号或项目内的原生截图路径")
        return Screen(frame, ocr)

    def check_samples(action, row):
        tap = input_anchor(action)
        expected = [action["expect"], *_guard_variants(action.get("expect_any"))]
        skipped = _guard_variants(action.get("skip_if"))
        checked = []
        for sample in row["samples"]:
            reference = sample["frame"]
            screen = get_screen(reference)
            lookup = source_locators if type(reference) is int else native_locators
            state = sample["expected_branch"]
            markers = sample.get("markers", {})
            hits = {
                name: bool(screen.match(lookup[name]))
                for name in markers
            }
            marker_results = {
                name: {"expected": wanted, "observed": hits[name], "passed": hits[name] == wanted}
                for name, wanted in markers.items()
            }
            if any(all(screen.match(lookup[name]) for name in group) for group in skipped):
                branch = "skip"
            elif any(
                all(screen.match(lookup[name]) for name in group)
                and (not isinstance(tap, str) or len(screen.match(lookup[tap])) == 1)
                for group in expected
            ):
                branch = "tap"
            else:
                branch = "wait"
            target_spec = {**row, **{key: sample[key] for key in ("target_box", "target_anchor", "swipe_boxes")
                                    if key in sample}}
            target_result = check_target(action, target_spec, screen, lookup) if state == branch == "tap" else None
            checked.append({
                **sample,
                "observed_branch": branch,
                "marker_results": marker_results,
                "target_result": target_result,
                "passed": branch == state and all(result["passed"] for result in marker_results.values())
                and (target_result is None or target_result["passed"]),
            })
        return checked

    for action in plan.steps:
        name = action["capture"]
        row = by_name[name]
        before, after = row["before_frame"], row["after_frame"]
        get_screen(before)
        get_screen(after)
        before_sample = row.get("before_sample", before)
        after_sample = row.get("after_sample", after)
        samples = check_samples(action, row)
        expected_branches = {sample["expected_branch"] for sample in samples}
        after_lookup = source_locators if type(after_sample) is int else native_locators
        after_screen = get_screen(after_sample)
        after_markers = {
            key: bool(after_screen.match(after_lookup[key]))
            for key in row.get("after_anchors", [])
        }
        passed = (
            type(before) is int and type(after) is int and before < after
            and bool(row.get("before_note")) and bool(row.get("after_note"))
            and {"tap", "wait"} <= expected_branches
            and any(sample["frame"] == before_sample and sample["expected_branch"] != "wait" for sample in samples)
            and (not action.get("skip_if") or "skip" in expected_branches)
            and bool(after_markers) and all(after_markers.values())
            and all(sample["passed"] for sample in samples)
        )
        report["steps"].append({
            "capture": name,
            "input": action.get("tap", action.get("swipe")),
            "before_frame": before,
            "after_frame": after,
            "before_sample": before_sample,
            "after_sample": after_sample,
            "before_note": row.get("before_note"),
            "after_note": row.get("after_note"),
            "after_anchor_results": after_markers,
            "samples": samples,
            "passed": passed,
        })
    report["passed"] = all(row["passed"] for row in report["steps"])
    report["asset_sha256"], _ = rehearsal_assets(stage, plan.steps, evidence)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="+", type=positive)
    args = parser.parse_args()
    shared, compiled = configure()
    titles = load_titles(DATA, compiled)
    all_passed = True
    for stage in args.stages:
        folder = ROOT / "test_temp"
        destination = folder / f"stage{stage}_rehearsal_report.json"
        try:
            report = evaluate_stage(stage, shared, compiled, titles)
        except (ValueError, OSError, KeyError) as exc:
            report = {
                "stage": stage,
                "passed": False,
                "plan_sha256": sha256(folder / f"stage{stage}_capture_steps.json"),
                "locators_sha256": sha256(folder / f"stage{stage}_guide_locators.json"),
                "errors": [str(exc)],
                "steps": [],
            }
        temporary = destination.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(destination)
        count = sum(row["passed"] for row in report["steps"])
        print(f"第{stage}关 {count}/{len(report['steps'])} 步预演通过，报告 {destination}", flush=True)
        all_passed = all_passed and report["passed"]
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
