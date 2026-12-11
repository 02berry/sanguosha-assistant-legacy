"""载入按关号维护的七步杀解法。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .picker import upgrade_unique_hand_pickers
from .replay import load_locators, relax_picture_guards, retire_legacy_picture_guards, validate_actions
from .seats import resolve_seat_actions
from .skills import expand_skill_actions, skill_names


@dataclass(frozen=True)
class Recipe:
    stage: int
    title: str
    source: str
    locators: dict
    actions: list
    max_attempts: int = 1
    requires_manual: bool = False
    skills: tuple[str, ...] = ()
    retry_actions: tuple[dict, ...] = ()


@dataclass(frozen=True)
class RehearsedRecipe(Recipe):
    """局部锚点保留为文件名，进入这一关才解码模板。"""

    directory: Path = Path(".")

    def battle_locators(self, shared):
        definitions = {name: data for name, data in self.locators.items() if "recorded_slot_source" not in data}
        locators = shared | load_locators(definitions, self.directory)
        for name, data in self.locators.items():
            if source := data.get("recorded_slot_source"):
                overrides = {key: data[key] for key in ("recorded_slot_geometry", "recorded_slot_selected",
                                                       "slot_hint", "tap_point") if key in data}
                locators[name] = {**locators[source], **overrides}
        return video_hand_locators(locators)


def video_hand_locators(locators, names=None):
    """允许指定手牌锚点对压叠与字形作兼容匹配。"""
    return {name: ({"video_compatible": True, **locator}
                     if ("hand_template" in locator and "guanxing_slot" not in locator
                         and (names is None or name in names)) else locator)
            for name, locator in locators.items()}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_titles(directory, recipes):
    titles = {}
    index = directory / "source_index.json"
    if index.is_file():
        for number, sources in read_json(index)["stages"].items():
            name = next((source.get("observed_stage_name") for source in sources if source.get("observed_stage_name")), "")
            if name:
                titles[int(number)] = name
    for path in sorted((directory / "drafts").glob("*.json")):
        if not path.stem.isdecimal():
            continue
        data = read_json(path)
        title = data.get("title", data.get("stage_name"))
        if isinstance(title, str) and title:
            titles[int(path.stem)] = title
    titles.update((stage, recipe.title) for stage, recipe in recipes.items())
    return titles


def count_transcripts(directory):
    return sum(path.stem.isdecimal() for path in (directory / "drafts").glob("*.json"))


def _record_hand_slots(actions, stage_audit):
    if not stage_audit:
        return
    for record in stage_audit["actions"]:
        index = record["step"] - 1
        # 内置配方经过实机校对可能插入或删除动作，序号和动作名都相同才展示候选记录。
        if 0 <= index < len(actions) and actions[index]["label"] == record["label"]:
            actions[index]["recorded_hand_slot"] = {**record, "players": stage_audit["players"]}


def _retry_configuration(data, locators, label):
    attempts = data.get("max_attempts", 1)
    if type(attempts) is not int or not 1 <= attempts <= 10:
        raise ValueError(f"关卡尝试次数须为1至10（{label}）")
    if "retry_actions" not in data:
        return attempts, ()
    if attempts < 2:
        raise ValueError(f"关卡设置了再战动作但没有剩余尝试次数（{label}）")
    steps = resolve_seat_actions(data["retry_actions"], data.get("table_size"), data.get("table_layout"))
    validate_actions(steps, locators)
    steps = retire_legacy_picture_guards(steps, locators)
    validate_actions(steps, locators)
    return attempts, tuple(steps)


def load_recipes(directory, shared):
    recipes = {}
    slot_file = directory / "hand_slots.json"
    slot_audit = read_json(slot_file)["stages"] if slot_file.is_file() else {}
    for path in sorted((directory / "recipes").glob("*.json")):
        data = read_json(path)
        if data.get("status") != "replay_ready":
            continue
        stage = data.get("stage")
        if type(stage) is not int or stage < 1 or stage in recipes or not path.stem.isdecimal() or int(path.stem) != stage:
            raise ValueError(f"关号无效、文件名不符或重复（{path.name}）")
        title = data.get("title")
        source = data.get("source")
        if not isinstance(title, str) or not title.strip() or not isinstance(source, str) or not source.strip():
            raise ValueError(f"缺少关名或来源（{path.name}）")
        definitions = dict(data.get("locators", {}))
        source_actions = data.get("actions")
        expanded = expand_skill_actions(source_actions, stage, definitions)
        specific = load_locators(definitions, directory)
        if specific.keys() & shared.keys():
            raise ValueError(f"解法不能覆盖公共定位锚点（{path.name}）")
        locators = shared | specific
        compatible_hand = data.get("compatible_hand", [])
        if not isinstance(compatible_hand, list) or any(
            not isinstance(name, str) or "hand_template" not in locators.get(name, {}) for name in compatible_hand
        ):
            raise ValueError(f"手牌兼容锚点无效（{path.name}）")
        if compatible_hand:
            locators = video_hand_locators(locators, set(compatible_hand))
        actions = resolve_seat_actions(expanded, data.get("table_size"), data.get("table_layout"))
        validate_actions(actions, locators)
        _record_hand_slots(actions, slot_audit.get(str(stage)))
        resolved = relax_picture_guards(actions, locators)
        actions = upgrade_unique_hand_pickers(actions, resolved, locators, directory=directory)
        actions = retire_legacy_picture_guards(actions, locators)
        validate_actions(actions, locators)
        max_attempts, retry_actions = _retry_configuration(data, locators, path.name)
        requires_manual = data.get("requires_manual", False)
        if type(requires_manual) is not bool:
            raise ValueError(f"requires_manual 必须为布尔值（{path.name}）")
        recipes[stage] = Recipe(stage, title, source, locators, actions, max_attempts, requires_manual,
                                skill_names(source_actions), retry_actions)
    pack = directory / "rehearsed.json"
    if pack.is_file():
        for row in read_json(pack)["stages"]:
            stage = row["stage"]
            if stage in recipes:
                continue  # 已有实机验证版本时优先回放该版本。
            specific = dict(row["locators"])
            expanded = expand_skill_actions(row["actions"], stage, specific)
            if specific.keys() & shared.keys():
                raise ValueError(f"第{stage}关覆盖公共锚点")
            actions = resolve_seat_actions(expanded, row.get("table_size"), row.get("table_layout"))
            validate_actions(actions, shared.keys() | specific.keys())
            _record_hand_slots(actions, slot_audit.get(str(stage)))
            merged = shared | specific
            resolved = relax_picture_guards(actions, merged)
            actions = upgrade_unique_hand_pickers(actions, resolved, merged)
            actions = retire_legacy_picture_guards(actions, merged)
            validate_actions(actions, merged)
            max_attempts, retry_actions = _retry_configuration(row, merged, f"第{stage}关")
            specific = {name: locator for name, locator in merged.items() if name not in shared}
            recipes[stage] = RehearsedRecipe(stage, row["title"], row["source"], specific, actions,
                                             requires_manual=row["requires_manual"], skills=skill_names(row["actions"]),
                                             max_attempts=max_attempts, retry_actions=retry_actions,
                                             directory=directory)
    return recipes
