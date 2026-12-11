"""在官方版测试号连续执行已整理的录像点击，并记录实际首通。"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from threading import Event

from qibusha.__main__ import DATA, ROOT, LiveGame, configure, finish_live_run, positive, settings_profile_applier
from qibusha.adb import Device, exclusive_run
from qibusha.catalog import load_titles, read_json, video_hand_locators
from qibusha.live import LiveRun
from qibusha.recovery import LocalLDPlayer
from qibusha.replay import Replay, ReplayError, ScreenTimeout, _guard_variants, input_anchor, load_locators
from qibusha.runner import Report, run
from qibusha.vision import WindowsOcr

from .capture_trace import record, snapshot
from .publish_guide import publish_passed


SLOW_RESCUE_STEPS = {44: "20_zhan_dying", 78: "03_decline_zhangliao_dying"}


@dataclass(frozen=True)
class GuidePlan:
    stage: int
    title: str
    steps: list
    cancel_enemy_rescue: bool
    requires_manual: bool = False


def load_plans(stages, locators, titles):
    plans = {}
    for stage in stages:
        path = ROOT / "test_temp" / f"stage{stage}_capture_steps.json"
        steps = read_json(path)
        if not isinstance(steps, list) or not steps:
            raise ValueError(f"第{stage}关缺少完整的预写点击")
        if "finish_tap" in steps[-1] and not ("tap" in steps[-1] or "swipe" in steps[-1]):
            steps[-1] = {**steps[-1], "tap": steps[-1]["finish_tap"]}
        for index, step in enumerate(steps):
            if step.get("pending_native") or step.get("requires_manual"):
                raise ValueError(f"第{stage}关存在需另行核实的步骤 {index + 1}")
            has_input = step.get("tap") is not None or step.get("swipe") is not None
            legacy_finish = index == len(steps) - 1 and "dying" in step["capture"]
            if not has_input and step.get("wait_only") is not True and not legacy_finish:
                raise ValueError(f"第{stage}关第{index + 1}步没有输入，也未标注为只等待")
            if not step.get("expect"):
                raise ValueError(f"第{stage}关第{index + 1}步缺少面板校验")
            groups = [
                step.get("expect", ()), *_guard_variants(step.get("expect_any")),
                *_guard_variants(step.get("skip_if")),
            ]
            if not {anchor for group in groups for anchor in group} <= locators.keys():
                raise ValueError(f"第{stage}关第{index + 1}步使用了未知锚点")
        last = steps[-1]
        cancel_enemy_rescue = last.get("tap") is None and last.get("swipe") is None
        if cancel_enemy_rescue and "dying" not in last["capture"]:
            raise ValueError(f"第{stage}关尚无明确的终局操作")
        draft = DATA / "drafts" / f"{stage:03d}.json"
        manual = draft.is_file() and read_json(draft).get("skill_auto") == "off"
        plans[stage] = GuidePlan(stage, titles.get(stage) or f"第{stage}关", steps, cancel_enemy_rescue, manual)
    return plans


def enemy_rescue_action(action):
    return {**action, "tap": [1300, 715], "expect": [*action["expect"], "guide_cancel"], "settle": 0.08}


def live_actions(recipe):
    steps = recipe.steps
    if recipe.cancel_enemy_rescue:
        steps = [*steps[:-1], enemy_rescue_action(steps[-1])]
    return [{**step, "label": step.get("label") or step["capture"]} for step in steps]


class GuideGame(LiveGame):
    def play(self, card, recipe):
        shared = self.locators
        try:
            try:
                self.locators = video_hand_locators(shared | stage_locators(card.stage, shared))
            except (OSError, ValueError) as error:
                raise ReplayError(f"第{card.stage}关读取点击素材失败：{error}") from error
            self._play_guide(card, recipe)
        finally:
            self.locators = shared

    def _play_guide(self, card, recipe):
        folder = ROOT / "test_temp" / f"stage{card.stage}_trace"
        folder.mkdir(parents=True, exist_ok=True)
        self.enter_battle(card.stage)
        self.replay.action_timings = []
        self.capture_input_timing = None
        snapshot(folder, "entry", self.replay.last_screen.frame)
        commands = recipe.steps[:-1] if recipe.cancel_enemy_rescue else recipe.steps
        trace_step = SLOW_RESCUE_STEPS.get(card.stage)
        wait_evidence = {trace_step: []} if trace_step else {}
        try:
            result_shown = record(self, folder, card.stage, commands, stop_at_result=True,
                                  wait_evidence=wait_evidence)
            if recipe.cancel_enemy_rescue:
                if result_shown:
                    if self.replay.observe is not None:
                        self.replay.observe({"index": len(recipe.steps), "state": "settled"})
                else:
                    self._cancel_enemy_rescue(folder, card.stage, recipe.steps[-1], len(recipe.steps))
            self._finish_battle()
        finally:
            # 等离开局内输入循环再写诊断截图，避免影响相邻操作耗时。
            for name, frames in wait_evidence.items():
                for elapsed_ms, frame in frames:
                    try:
                        snapshot(folder, f"{name}_waiting_{elapsed_ms}ms", frame)
                    except OSError as error:
                        self.replay.notify(f"第{card.stage}关诊断截图保存失败：{error}")
        snapshot(folder, "victory", self.replay.last_screen.frame)

    def _cancel_enemy_rescue(self, folder, stage, action, index):
        def state(screen):
            if self.hit(screen, "mvp") or self.hit(screen, "result_back"):
                return screen, True
            if (
                self.hit(screen, "battle_disabled_confirm")
                and not self.hit(screen, "battle_idle")
                and self.hit(screen, "guide_cancel")
                and all(screen.match(self.locators[name]) for name in action["expect"])
            ):
                return screen, False
            return None

        observe = self.replay.observe
        if observe is not None:
            observe({"index": index, "state": "waiting", "elapsed_ms": 0})
        try:
            screen, automatic = self.replay.wait(
                state, timeout=action.get("timeout", 20), interval=0.06, description="敌将求桃或胜利", paced=True,
            )
        except ScreenTimeout:
            if observe is not None:
                last_screen = self.replay.last_screen
                observe({"index": index, "state": "timeout", "frame": last_screen.frame.image if last_screen else None})
            raise
        if automatic:
            snapshot(folder, action["capture"] + "_automatic", screen.frame)
            if observe is not None:
                observe({"index": index, "state": "settled", "frame": screen.frame.image})
            self.replay.notify(f"{action['capture']}（客户端已自动处理）")
        else:
            record(
                self, folder, stage, [enemy_rescue_action(action)], stop_at_result=True, step_offset=index - 1,
            )

    def finish_if_result_visible(self, stage):
        if not super().finish_if_result_visible(stage):
            return False
        folder = ROOT / "test_temp" / f"stage{stage}_trace"
        snapshot(folder, "victory", self.replay.last_screen.frame)
        return True

    def recover(self):
        screen = self.replay.last_screen
        if screen and self.hit(screen, "mvp"):
            try:
                self._finish_battle()
            except ReplayError:
                pass
            self.return_to_list()
        else:
            super().recover()


def rehearsal_signature(stage):
    folder = ROOT / "test_temp"
    receipt = folder / f"stage{stage}_rehearsal_report.json"
    return hashlib.sha256(receipt.read_bytes()).hexdigest()


def rehearsal_assets(stage, steps, evidence):
    # 只对这关真正核过的牌名、按钮、角色和反例模板取指纹。
    controls = read_json(DATA / "profile.json")
    extra = ROOT / "test_temp" / f"stage{stage}_guide_locators.json"
    if extra.is_file():
        controls.update(read_json(extra))
    names = set()
    for step in steps:
        names.update(step.get("expect", ()))
        for key in ("expect_any", "skip_if", "retry_if"):
            for group in _guard_variants(step.get(key)):
                names.update(group)
        target = input_anchor(step) or step.get("finish_tap")
        if isinstance(target, str):
            names.add(target)
    for row in evidence["steps"]:
        names.update(row.get("after_anchors", ()))
        if row.get("target_anchor"):
            names.add(row["target_anchor"])
        for sample in row["samples"]:
            names.update(sample.get("markers", ()))
            if sample.get("target_anchor"):
                names.add(sample["target_anchor"])
    names.update(evidence.get("source_anchor_aliases", {}).values())
    if "guide_cancel" in names:
        controls["guide_cancel"] = read_json(DATA / "recipes/032.json")["locators"]["s32_rescue_cancel"]
    paths = {controls[name][key] for name in names for key in ("template", "hand_template")
             if key in controls[name]}
    assets = {}
    newest = 0
    for relative in sorted(paths):
        path = (DATA / relative).resolve()
        if not path.is_relative_to(DATA.resolve()):
            raise ValueError("画面模板位于数据目录外")
        info = path.stat()
        newest = max(newest, info.st_mtime_ns)
        assets[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return assets, newest


def _entry_timeout(row, stage):
    return row.get("failure_kind") == "entry_timeout" or row.get("detail") in (
        f"等待超时（第 {stage} 关详情）", f"等待超时（第 {stage} 关开局）",
    )


def remember_mismatches(report, signatures, *, only_stage=None):
    stages = report.rows if only_stage is None else (only_stage,)
    for stage in stages:
        row = report.rows[stage]
        if row["status"] != "failed" or _entry_timeout(row, stage):
            continue
        path = ROOT / "test_temp" / f"stage{stage}_last_mismatch.json"
        result = {"signature": signatures[stage], "run": report.directory.name,
                  "detail": row["detail"], "stage": stage}
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)


def checked_rehearsal(stage, *, check_live_mismatch=True):
    folder = ROOT / "test_temp"
    report_path = folder / f"stage{stage}_rehearsal_report.json"
    if not report_path.is_file():
        return "尚无逐步录像预演报告"
    report = read_json(report_path)
    if report.get("stage") != stage or report.get("passed") is not True:
        return "逐步预演存在未通过的操作"
    plan = folder / f"stage{stage}_capture_steps.json"
    extra = folder / f"stage{stage}_guide_locators.json"
    evidence = folder / f"stage{stage}_rehearsal.json"
    for file, key in ((plan, "plan_sha256"), (extra, "locators_sha256"),
                      (evidence, "evidence_sha256"), (DATA / "profile.json", "shared_profile_sha256")):
        digest = hashlib.sha256(file.read_bytes()).hexdigest() if file.is_file() else None
        if report.get(key) != digest:
            return "预演后指令或画面守卫已更改"
    last_mismatch = folder / f"stage{stage}_last_mismatch.json"
    if check_live_mismatch and last_mismatch.is_file():
        previous = read_json(last_mismatch)
        if not _entry_timeout(previous, stage) and previous.get("signature") == rehearsal_signature(stage):
            return "同一份预演已经发生实机偏差，先用失败画面修正对应步骤"
    steps = read_json(plan)
    actual = [step.get("capture") for step in report.get("steps", ())]
    if not actual or actual != [step["capture"] for step in steps]:
        return "预演缺少部分点击或顺序不符"
    try:
        assets, newest = rehearsal_assets(stage, steps, read_json(evidence))
    except (OSError, ValueError, KeyError) as error:
        return f"预演引用的画面素材需要核对：{error}"
    if "asset_sha256" in report:
        if assets != report["asset_sha256"]:
            return "预演后使用的牌面或按钮图片已更改"
    elif newest > report_path.stat().st_mtime_ns:
        return "有模板图片晚于原预演记录，请使用当前图片重演"
    return None


def stage_locators(stage, shared):
    path = ROOT / "test_temp" / f"stage{stage}_guide_locators.json"
    if not path.is_file():
        return {}
    raw = read_json(path)
    if raw.keys() & shared.keys():
        raise ValueError(f"第{stage}关的附加锚点与共用定义重复")
    return load_locators(raw, DATA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="*", type=positive)
    parser.add_argument("--all-ready", action="store_true", help="按当前有效的逐关预演汇集待测指令")
    parser.add_argument("--prepare-only", action="store_true", help="核对所选指令和素材，显示测试关号")
    parser.add_argument("--difficulty", choices=("普通", "困难", "噩梦"))
    parser.add_argument("--live", action="store_true", help="在本次记录目录写入可供界面跟随的实时进度")
    args = parser.parse_args()
    if args.all_ready == bool(args.stages):
        parser.error("请选择明确的关号，或使用 --all-ready")
    if args.all_ready:
        args.stages = sorted(
            int(path.name.split("_", 1)[0][5:])
            for path in (ROOT / "test_temp").glob("stage[0-9]*_rehearsal_report.json")
            if path.name.split("_", 1)[0][5:].isdigit()
        )
    if args.difficulty:
        matched = []
        for stage in args.stages:
            draft = DATA / "drafts" / f"{stage:03d}.json"
            if draft.is_file() and read_json(draft).get("difficulty") == args.difficulty:
                matched.append(stage)
            elif not args.all_ready:
                parser.error(f"第{stage}关的攻略难度未确认是{args.difficulty}")
        args.stages = matched
    eligible = []
    for stage in sorted(set(args.stages)):
        issue = checked_rehearsal(stage)
        if issue:
            print(f"第{stage}关先跳过，{issue}", flush=True)
        else:
            eligible.append(stage)
    if not eligible:
        return
    shared, compiled = configure()
    titles = load_titles(DATA, compiled)
    locators = {**shared, "guide_cancel": compiled[32].locators["s32_rescue_cancel"]}
    plans = {}
    for stage in eligible:
        # 一关一关预读，避免数百关的所有牌面图片同时常驻内存。
        try:
            specific = stage_locators(stage, locators)
            plans.update(load_plans([stage], locators | specific, titles))
        except (OSError, KeyError, ValueError) as error:
            print(f"第{stage}关素材或指令异常，先跳过：{error}", flush=True)
    if not plans:
        return
    print(f"可进入整体测试 {len(plans)} 关：" + "、".join(map(str, plans)), flush=True)
    if args.prepare_only:
        return
    stopped = Event()
    recovery = LocalLDPlayer(stopped)
    live = None
    replay = None

    def notify(message):
        print(message, flush=True)
        if live is not None:
            live.status(message)

    def stage_started(number):
        recipe = plans[number]
        live.stage(number, recipe.title, live_actions(recipe))

    def make_game():
        nonlocal replay
        device = Device(recovery.adb, recovery.serial)
        replay = Replay(device, WindowsOcr(), stopped, notify=notify, observe=live.step if live is not None else None)
        return GuideGame(replay, locators, titles=titles, allow_battle_exit=False, live=live)

    with exclusive_run(ROOT / "runs"):
        report = Report(ROOT / "runs")
        if args.live:
            live = LiveRun(report.directory)
        signatures = {}
        failure = None

        def save_stage_results(current, stage=None):
            if not signatures:
                return
            try:
                remember_mismatches(current, signatures, only_stage=stage)
                publish_passed(current.directory / "report.json", only_stage=stage)
            except OSError as error:
                notify(f"保存实机证据时遇到文件错误：{error}")

        try:
            notify(f"记录目录 {report.directory}")
            signatures = {stage: rehearsal_signature(stage) for stage in plans}
            report.info.update(mode="guide_batch", selected_stages=sorted(plans), rehearsal_signatures=signatures)
            run(None, plans, report, limit=len(plans), claim=False, notify=notify,
                make_game=make_game, recovery=recovery, selected=set(plans),
                apply_profile=settings_profile_applier(), on_stage_finished=save_stage_results,
                on_stage_started=stage_started if live is not None else None, hold_on_failure=True)
        except KeyboardInterrupt:
            stopped.set()
            report.info["phase"] = "stopped"
            report.save()
            return 130
        except Exception as error:
            failure = error
            raise
        finally:
            try:
                save_stage_results(report)
            finally:
                finish_live_run(live, report, replay, failure)


if __name__ == "__main__":
    raise SystemExit(main())
