"""逐步检查运行版中仍能阻拦、跳过或重试输入的旧截图。"""

import csv
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from qibusha.__main__ import DATA, ROOT, configure
from qibusha.catalog import RehearsedRecipe, read_json
from qibusha.replay import _guard_variants, input_anchor, is_legacy_picture_guard


def legacy_references(action, locators):
    names = {name for field in ("expect", "expect_any", "skip_if", "retry_if")
             for group in _guard_variants(action.get(field)) for name in group}
    names.update(action.get("unless", ()))
    if anchor := input_anchor(action):
        names.add(anchor)
    return sorted(name for name in names if is_legacy_picture_guard(name, locators[name]))


def main():
    with patch("qibusha.catalog.retire_legacy_picture_guards", side_effect=lambda actions, _: actions):
        shared, before = configure()
    _, after = configure()
    total = read_json(DATA / "source_index.json")["stage_count"]
    assert sorted(after) == list(range(1, total + 1)) == sorted(before)
    stats = Counter()
    changed_stages = set()
    audited = []
    for stage, recipe in sorted(after.items()):
        stats["预置关" if isinstance(recipe, RehearsedRecipe) else "已有实机记录关"] += 1
        old_locators = shared | before[stage].locators
        locators = shared | recipe.locators
        for number, (previous, action) in enumerate(zip(before[stage].actions, recipe.actions, strict=True), 1):
            assert action["label"] == previous["label"]
            old = legacy_references(previous, old_locators)
            left = legacy_references(action, locators)
            assert not left, (stage, number, left)
            groups = [action["expect"], *_guard_variants(action.get("expect_any"))]
            generic = groups == [["battle_countdown"], ["battle_idle"], ["battle_active_confirm"]]
            anchor = input_anchor(action)
            semantic = bool(anchor and "hand_template" in locators[anchor]
                            and "recorded_slot_geometry" not in locators[anchor]
                            and not action.get("fixed_hand_slot"))
            stats.update({"操作": 1, "涉及旧截图的操作": bool(old), "通用就绪操作": generic,
                          "无固定槽且以局部牌面定位的输入": semantic})
            if old:
                changed_stages.add(stage)
            audited.append((stage, recipe.title, number, action["label"], "、".join(old), len(left),
                            " 或 ".join(" + ".join(group) for group in groups),
                            "通用红条或按钮" if generic else "指定状态",
                            "局部牌面" if semantic else ""))
    output = ROOT / "reports" / "旧截图规则逐步审计.csv"
    output.parent.mkdir(exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("关号", "关名", "步骤", "操作", "原阻塞或分支用的截图", "剩余旧截图条件数",
                         "现执行条件", "就绪检查", "位置补查"))
        writer.writerows(audited)
    stats["涉及旧截图的关"] = len(changed_stages)
    print(dict(stats))
    print(Path(output))


if __name__ == "__main__":
    main()
