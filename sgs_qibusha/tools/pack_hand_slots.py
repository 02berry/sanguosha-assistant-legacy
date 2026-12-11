"""合并录像和实机已核对的手牌槽位，发布不带截图的关卡索引。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qibusha.__main__ import configure
from qibusha.catalog import read_json
from qibusha.hand import hand_slot_point


ROOT = Path(__file__).resolve().parents[1]


def combine(paths, data, previous=None):
    plans = {row["stage"]: row["actions"] for row in read_json(data / "rehearsed.json")["stages"]}
    result = {int(number): stage for number, stage in (previous or {}).items()}
    replaced = set()
    for path in paths:
        for stage in read_json(path)["stages"]:
            number = stage["stage"]
            players = stage["player_count"]
            if type(number) is not int or number < 1 or number in replaced:
                raise ValueError(f"关号无效或重复（{number}）")
            replaced.add(number)
            if type(players) is not int or not 2 <= players <= 8:
                raise ValueError(f"第{number}关人数有误")
            if number in plans:
                labels = {index: action["label"] for index, action in enumerate(plans[number], 1)}
            else:
                # 实机版本升级后保留此前录像的动作标签，避免按新的动作序号重新对齐。
                labels = {row["step"]: row["label"] for row in result.get(number, {}).get("actions", [])}
                if not labels:
                    raise ValueError(f"找不到第{number}关的录像操作表")
            seen = set()
            slots = []
            for raw in stage["hand_steps"]:
                index, count, slot = raw["step"], raw["hand_count"], raw["slot"]
                if type(index) is not int or index not in labels or index in seen:
                    raise ValueError(f"第{number}关手牌动作序号有误（{index}）")
                seen.add(index)
                card = raw["card"]
                if not isinstance(card, str) or not card.strip():
                    raise ValueError(f"第{number}关第{index}步缺少牌面")
                native_layout = bool(raw.get("native_evidence_path") or raw.get("native_comparison"))
                observed_layout = raw.get("layout") if native_layout else None
                slot_data = {"step": index, "label": labels[index], "count": count,
                             "slot": slot, "card": card, "frame": raw.get("evidence_frame")}
                if note := raw.get("note"):
                    slot_data["note"] = note
                if count is not None and slot is not None:
                    # 六张以内间距相同。压叠布局需要官方版原图支持才给出本机候选点位。
                    point = hand_slot_point(count, slot, observed_layout or "standard")
                    if count <= 6 or observed_layout:
                        slot_data["point"] = point
                    if count > 6 and observed_layout:
                        slot_data["layout"] = observed_layout
                slots.append(slot_data)
            result[number] = {"players": players, "actions": sorted(slots, key=lambda row: row["step"])}
    return {"stages": {str(number): result[number] for number in sorted(result)}}


def combine_window_notes(paths, recipes, previous):
    """按采集动作名核对补录，槽位逐步绑定当前发布版的操作标题。"""
    stages = dict(previous)
    imported = 0
    for path in paths:
        note = read_json(path)
        number = note["stage"]
        players = note["players"]
        if isinstance(players, dict):
            entries = (entry for key, entry in players.items()
                       if key not in {"note", "说明", "证据", "seat_evidence"})
            players = sum(len(entry) if isinstance(entry, list) else 1 for entry in entries)
        elif isinstance(players, list):
            players = len(players)
        source = ROOT / "test_temp" / f"stage{number}_capture_steps.json"
        if number not in recipes or type(players) is not int or not 2 <= players <= 8:
            continue
        labels = {step["capture"]: step.get("label") or step["capture"]
                  for step in (read_json(source) if source.is_file() else ())
                  if isinstance(step.get("capture"), str)}
        compiled = {}
        actions = recipes[number].actions
        for index, action in enumerate(actions, 1):
            compiled.setdefault(action["label"], []).append(index)
        known = {row["step"]: row for row in stages.get(str(number), {}).get("actions", [])}
        proposed = {}
        ambiguous = set()
        for row in note["steps"]:
            command, slot = row.get("input"), row.get("slot")
            if not isinstance(command, dict) or command.get("type") not in {"hand_tap", "hand_drag"}:
                continue
            if (row.get("eligible_for_slot_import") is False
                    or row.get("slot_confidence") in {"hud_candidate", "geometry_candidate"}):
                continue
            if not isinstance(slot, dict):
                continue
            a, b, card = slot.get("a"), slot.get("b"), slot.get("card")
            if type(a) is not int or type(b) is not int or not 1 <= a <= b <= 20 or not isinstance(card, str):
                continue
            capture = row.get("capture")
            explicit = row.get("label", row.get("action"))
            index = row.get("runtime_step", row.get("order"))
            if type(index) is int and 1 <= index <= len(actions) and actions[index - 1]["label"] == explicit:
                label = explicit
            else:
                label = labels.get(capture) if isinstance(capture, str) else None
                matches = compiled.get(label, [])
                if len(matches) != 1:
                    continue
                index = matches[0]
            case = {"step": index, "label": label, "count": b, "slot": a, "card": card,
                    "note": "补录槽位，与当前预置动作名已核对"}
            if slot.get("layout") in ("standard", "compact"):
                case["layout"] = slot["layout"]
            if index in proposed and proposed[index] != case:
                ambiguous.add(index)
            proposed[index] = case
        added = {index: value for index, value in proposed.items() if index not in ambiguous}
        if added:
            known.update(added)
            stages[str(number)] = {"players": players, "actions": [known[i] for i in sorted(known)]}
            imported += len(added)
    print(f"本次从补录加载 {imported} 条槽位。")
    return {"stages": {number: stages[number] for number in sorted(stages, key=int)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--window-notes", action="store_true", help="读取各窗口的分关补录 JSON")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "hand_slots.json")
    args = parser.parse_args()
    previous = read_json(args.output)["stages"] if args.output.is_file() else {}
    if args.window_notes:
        _, recipes = configure()
        result = combine_window_notes(args.sources, recipes, previous)
    else:
        result = combine(args.sources, ROOT / "data", previous)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n", "utf-8")
    temporary.replace(args.output)
    count = sum(len(stage["actions"]) for stage in result["stages"].values())
    print(f"已建立 {len(result['stages'])} 关、{count} 条手牌操作索引。{args.output.stat().st_size} 字节。")


if __name__ == "__main__":
    main()
