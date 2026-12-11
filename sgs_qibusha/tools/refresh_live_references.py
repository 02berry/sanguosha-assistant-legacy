"""用兼容的官服胜局截图更新正式配方的局部画面模板。"""

import argparse
import re
from collections import Counter, defaultdict
from datetime import datetime
from io import BytesIO
from hashlib import sha256
import json
from pathlib import Path

from qibusha.__main__ import DATA, ROOT, configure
from qibusha.catalog import read_json
from qibusha.replay import Screen, _guard_variants, input_anchor, is_legacy_picture_guard, load_locators
from qibusha.vision import Frame


def official_frames(reports, stages):
    evidence = defaultdict(dict)
    for report_path in sorted(reports):
        report = read_json(report_path)
        if report.get("mode") != "official_prepared_chain":
            continue
        started = datetime.fromisoformat(report["started_at"]).timestamp()
        finished = report_path.stat().st_mtime
        for row in report.get("stages", ()):
            stage = row["stage"]
            if stage not in stages or row["status"] != "cleared":
                continue
            folder = ROOT / "test_temp" / f"stage{stage}_trace"
            if not (report_path.parent / f"stage_{stage:03d}_victory.png").is_file():
                continue
            for index, action in enumerate(row.get("battle_timing", {}).get("actions", ()), 1):
                capture = action.get("capture", "")
                if action.get("input") not in ("tap", "swipe"):
                    continue
                if re.fullmatch(r"[\w-]+", capture):
                    frame = folder / f"{capture}.png"
                    if frame.is_file() and started <= frame.stat().st_mtime <= finished:
                        evidence[stage][action["label"]] = (frame, report_path.parent.name)
                elif not row.get("detail"):
                    # 普通预置回放在本次运行目录保存输入前截图，编号从开局第一步起算。
                    frame = report_path.parent / f"stage_{stage:03d}_before_step_{index:02d}.png"
                    if frame.is_file() and frame.stat().st_mtime >= started:
                        evidence[stage][action["label"]] = (frame, report_path.parent.name)
    return evidence


def applicable_templates(recipe, actions):
    refs = defaultdict(set)
    for action in actions:
        branches = [action["expect"], *_guard_variants(action.get("expect_any"))]
        names = {name for branch in branches for name in branch}
        names.update(action.get("auxiliary", ()))
        point = action.get("swipe", {}).get("start", action.get("tap"))
        if isinstance(point, str):
            names.add(point)
        for name in names:
            item = recipe["locators"].get(name, {})
            if not is_legacy_picture_guard(name, item) or item.get("reference_capture"):
                continue
            left, top, right, bottom = item["region"]
            if right - left <= .48 and bottom - top <= .35:
                refs[name].add(action["label"])
    return refs


def refresh_stage_references(recipe, runtime_actions, evidence):
    """只替换样本帧中的同一状态，并核对同关其他已存操作帧的判断。"""
    wanted = applicable_templates(recipe, runtime_actions)
    scoped = {name: recipe["locators"][name] for name in wanted}
    locators = load_locators(scoped, DATA)
    active = {name for action in runtime_actions for field in ("expect", "expect_any", "skip_if", "retry_if", "unless")
              for group in _guard_variants(action.get(field)) for name in group}
    active.update(input_anchor(action) for action in runtime_actions)
    labels = Counter(action["label"] for action in runtime_actions)
    screens = {}
    for label, (path, report) in evidence.items():
        if labels[label] == 1:
            frame = Frame.open(path)
            if frame.size == (1920, 1080):
                screens[label] = (Screen(frame, None), path, report)
    counts = {"frames": len(screens), "active": 0, "auxiliary": 0, "unconfirmed": 0}
    for name, labels in wanted.items():
        if not labels.intersection(screens):
            counts["unconfirmed"] += 1
            continue
        locator = locators[name].copy()
        locator.pop("recorded_slot_geometry", None)
        baseline = {label: bool(screen.match(locator)) for label, (screen, _, _) in screens.items()}
        for label in sorted(labels.intersection(screens)):
            if not baseline[label]:
                continue
            screen, path, report = screens[label]
            _, image = screen._template_crop(locator)
            updated = {**locator, "template": image}
            if not all(bool(sample.match(updated)) == baseline[key] for key, (sample, _, _) in screens.items()):
                continue
            with BytesIO() as buffer:
                image.save(buffer, format="PNG")
                raw = buffer.getvalue()
            path_hash = sha256(raw).hexdigest()[:24]
            sample_path = Path("ui") / f"stage{recipe['stage']}" / f"official_{path_hash}.png"
            target = DATA / sample_path
            target.parent.mkdir(exist_ok=True, parents=True)
            if not target.is_file():
                scratch = target.with_suffix(".tmp")
                scratch.write_bytes(raw)
                scratch.replace(target)
            recipe["locators"][name].update(template=sample_path.as_posix(),
                                            reference_capture={"run": report, "frame": path.name})
            counts["active" if name in active else "auxiliary"] += 1
            break
        else:
            counts["unconfirmed"] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", type=int, nargs="*")
    args = parser.parse_args()
    _, recipes = configure()
    paths = {int(p.stem): p for p in (DATA / "recipes").glob("*.json") if p.stem.isdecimal()}
    stages = set(args.stages) if args.stages else set(paths)
    evidence = official_frames((ROOT / "runs").glob("*/report.json"), stages)
    totals = defaultdict(int)
    for stage in sorted(stages & paths.keys() & evidence.keys()):
        path = paths[stage]
        recipe = read_json(path)
        counts = refresh_stage_references(recipe, recipes[stage].actions, evidence[stage])
        for key, count in counts.items():
            totals[key] += count
        if counts["active"] or counts["auxiliary"]:
            scratch = path.with_suffix(".tmp")
            scratch.write_text(json.dumps(recipe, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            scratch.replace(path)
            totals["stages"] += 1
        print(stage, counts, flush=True)
    print("合计", dict(totals), "有匹配胜局留存帧的关卡", len(stages & evidence.keys()), flush=True)


if __name__ == "__main__":
    main()
