
"""固定左田纯麦实验，逐轮保存实机证据，不调用经营轮转。"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
from threading import Event, Thread
from time import monotonic, process_time
import ctypes
import sqlite3

from capture import Emulator, _signature
from farm_app import active_game_control
from farm_camera import dismiss_field_tool
from farm_field_layout import FieldAtlas, regions, spacing
from farm_field_trace import trace
from farm_fixed_wheat_plan import endpoints, route_for, sites_by_index, zones
from farm_fixed_wheat_review import RouteEvidence, StageEvidence, write_round_review
from farm_harvest import harvest_batch
from farm_logic import FarmSession, _Stopped
from farm_planting import sow
from farm_round_scan import scan_patch
from farm_telemetry import Telemetry, snapshot
from farm_warehouse import _open, _close
from shortcuts import VK_F9


class CountedEmulator(Emulator):
    def __init__(self):
        self.captures = 0
        super().__init__()

    def frame(self):
        image = super().frame()
        self.captures += 1
        return image


class Trial:
    def __init__(self, emulator, stop, log, directory, database, *, gentle=False, anchor_image=None, extra_anchors=None):
        self.session = FarmSession(emulator, stop, log)
        self.session.wheat_only = True
        self.session.plot_edge_probe = True
        self.session.plot_tempo = "normal"
        self.gentle = gentle
        self.session.fixed_visible_sweep = gentle
        self.session.fixed_gentle_edge = gentle
        self.session.active_field = "left"
        self.session.telemetry = Telemetry(directory / "经营账本.sqlite3")
        self.session.v22_field_trace = directory / "手势与移镜.jsonl"
        self.directory, self.database = directory, database
        if anchor_image is not None:
            from farm_fixed_wheat_localize import LeftExperimentAtlas

            self.atlas = LeftExperimentAtlas(self.session, anchor_image, extra_anchors)
        else:
            self.atlas = FieldAtlas(self.session)
        self.session._harvest_atlas = self.atlas
        self.region = regions()[0]
        self.index = sites_by_index()
        self.reverse = {point: idx for idx, point in self.index.items()}
        self.ids = {point: f"L{i:03}" for i, point in enumerate(self.region.plots, 1)}
        self.view = None
        self.stages, self.routes, self.moves = [], [], []
        self.stable_scan = None
        self.count = Counter()
        self.recognition = Counter()
        original = self.session.vision.inspect

        def measure(frame):
            before = monotonic()
            try:
                return original(frame)
            finally:
                self.count["screen_inspections"] += 1
                self.recognition["screen"] += monotonic() - before

        self.session.vision.inspect = measure

    def get_map(self, *, fresh=False):
        if fresh or self.view is None:
            self.view = self.session.inspect()
        if self.view.screen in ("sickle", "seed"):
            self.view = dismiss_field_tool(self.session, self.view)
        if self.view.screen == "full":
            self.session.log("出现明确仓满提示，按原有保护仅处理小麦。")
            self.count["full_notices"] += 1
            self.session.tap_control(self.view, "full_dismiss", "无法核实仓满提示关闭按钮。")
            self.view = self.session.expect(
                lambda each: each.screen in ("map", "warehouse", "warehouse_selected", "warehouse_upgrade"),
                "关闭仓满后没有识别到地图或仓库。", timeout=3.0,
            )
            if self.view.screen == "map" and "warehouse" not in self.view.controls:
                self.view = self.atlas.goto((594, 467), self.view, anchor=(490, 315),
                                            max_steps=4, tolerance=48,
                                            accept=lambda current: "warehouse" in current.controls)
                if "warehouse" not in self.view.controls:
                    raise RuntimeError("未核实丰字仓库，停止清理，保留原货物。")
            self.view = self.session.sell_wheat(self.view, confirmed_full=True)
        if self.view.screen != "map":
            self.view = self.session.expect(
                lambda each: each.screen == "map", "未确认屯田地图，停止固定路径实验。", timeout=3.0
            )
        return self.view

    def locate_start(self):
        if self.atlas.locate(self.session.last_frame) is not None:
            return
        self.session.log("当前地图缺少可靠地标，先做有限次数的安全移镜定位。")

        def moved(before, after, gesture, recovery, elapsed, error):
            row = {"before": before.tolist() if before is not None else None,
                   "after": after.tolist() if after is not None else None,
                   "target": self.region.world, "gesture": gesture, "recovery": recovery,
                   "elapsed_ms": elapsed, "error": error, "progress": after is not None}
            self.moves.append(row)
            trace(self.session, "experiment_relocalize", **row)

        self.view = self.atlas.goto(self.region.world, self.view, max_steps=4, tolerance=46,
                                    on_move=moved, accept=lambda _: self.atlas.transform is not None)
        if self.atlas.locate(self.session.last_frame) is None:
            raise RuntimeError("恢复后仍不能确认登记坐标。")

    def scan(self, view=None):
        view = self.view if view is None else view
        frame = self.session.last_frame
        if self.stable_scan is not None and frame is self.stable_scan[0]:
            return self.stable_scan[1]
        started = monotonic()
        if self.atlas.locate(frame) is None:
            raise RuntimeError("左田世界格未能配准，保留当前画面，不使用旧坐标。")
        self.count["field_scans"] += 1
        scan = scan_patch(self.atlas, frame, view, self.region.plots, spacing=spacing(),
                          large_plots=self.region.large_plots)
        self.recognition["field"] += monotonic() - started
        self.stable_scan = frame, scan
        return scan

    def stage(self, name, note=""):
        current = self.scan()
        self.stages.append(StageEvidence(name, self.session.last_frame.copy(),
                                         self.atlas.transform.copy(), note=note))
        return {"visible": len(current.sites), "empty": len(current.empty),
                "growing": len(current.growing_sites), "ripe": len(current.ready_sites),
                "uncertain": len(set(self.region.plots) - set(current.empty)
                                 - set(current.growing_sites) - set(current.ready_sites))}

    def refocus(self, wanted, tried, *, harvest, start=None):
        location = start or self.atlas.best_workstation(self.region, wanted, avoid=tried, harvest=harvest)
        if location is None:
            location = next((point for point in self.region.viewpoints if point not in tried), None)
        if location is None:
            return
        tried.add(location)
        before_visible = set(self.scan().sites)

        def center(pose):
            return [round(value, 1) for value in self.atlas.to_world(((480, 270),), pose)[0]] if pose is not None else None

        def moved(before, after, gesture, recovery, elapsed, error):
            row = {"before": center(before), "after": center(after), "target": location, "gesture": gesture,
                   "recovery": recovery, "elapsed_ms": elapsed, "error": error}
            row["progress"] = bool(before is not None and after is not None and
                                   sum(abs(a-b) for a, b in zip(row["before"], row["after"])) >= 6)
            self.moves.append(row)
            trace(self.session, "experiment_camera", **row)

        anchor = (410, 285) if start is not None else (480, 270)
        self.view = self.atlas.goto(location, self.view, anchor=anchor,
                                    max_steps=4 if start is not None else 3, tolerance=30,
                                    on_move=moved)
        added = (set(self.scan().sites) - before_visible) & wanted
        self.session.log(f"左田补位视角，新增可见待查格{len(added)}。")

    def starter(self, allowable, wanted, state, recent, preferred=None):
        viable = (wanted & state.keys()) - recent
        if not viable:
            return None
        if preferred is not None:
            return min(viable, key=lambda site: (
                abs(site[0] - preferred[0]) + abs(site[1] - preferred[1]),
                site[0], self.ids[site]))
        edges = endpoints(allowable)

        def order(site):
            index = self.reverse[site]
            near_end = min(abs(index[0]-i) + abs(index[1]-j) for i, j in edges)
            x, y = state[site]
            return near_end, abs(x - 480) + abs(y - 269), self.ids[site]

        return min(viable, key=order)

    def action(self, method, phase):
        harvesting = phase == "harvest"
        covered, confirmed, still, pending, prior = set(), set(), set(), set(), set()
        settled = set()
        stage_timing = Counter()
        repair_time = 0.
        primary_coverage, zone_results = set(), []
        start_time = monotonic()
        partitions = zones(method)
        if self.gentle:
            partitions = sorted(partitions, key=lambda partition: (-1, 5) not in partition[1])
        for zone, cells in partitions:
            zone_targets = {self.index[point] for point in cells}
            zone_reached, starts = set(), set()
            moves_this_zone = set()
            motions = 0
            preferred = None
            if self.gentle:
                preferred = (self.index[(-1, 5)] if (-1, 5) in cells else
                             min(zone_targets, key=lambda site: (site[0], site[1])))
            for attempt_index in range(6):
                self.get_map()
                current = self.scan()
                state = current.ready_sites if harvesting else current.empty
                occupied = set(current.growing_sites) if harvesting else set(current.growing_sites) | set(current.ready_sites)
                prior.update((set(state) & zone_targets) - covered)
                known_done = (set(current.empty) if harvesting else occupied) & zone_targets
                settled.update(known_done)
                remaining = zone_targets - zone_reached
                if motions:
                    # 首笔优先沿几何覆盖，续笔优先处理已拍到的遗漏与仍在原状态的格。
                    todo = (remaining - settled) | ((set(state) & zone_targets) - confirmed)
                else:
                    todo = zone_targets
                if not todo:
                    break
                if not motions and preferred is not None and preferred not in current.sites and preferred not in moves_this_zone:
                    repair_started = monotonic()
                    try:
                        self.refocus(todo, moves_this_zone, harvest=harvesting, start=preferred)
                    except RuntimeError as error:
                        self.session.log(f"{zone}左侧起点补位受限。{error}")
                        self.get_map(fresh=True)
                        self.locate_start()
                    repair_time += monotonic() - repair_started
                    continue
                start = self.starter(cells, todo, state, starts, preferred)
                if start is None:
                    if len(moves_this_zone) >= 2 or not (todo - set(current.sites)):
                        break
                    last_motion = len(self.moves)
                    repair_started = monotonic()
                    try:
                        self.refocus(todo, moves_this_zone, harvest=harvesting)
                    except RuntimeError as error:
                        self.session.log(f"{zone}补位停止。{error}")
                        self.get_map(fresh=True)
                        break
                    if last_motion == len(self.moves):
                        break
                    repair_time += monotonic() - repair_started
                    continue

                chosen_index = self.reverse[start]
                self.session.log(f"{zone}{phase}起点 {self.ids[start]}，"
                                 f"边缘首选 {self.ids[preferred] if preferred else '斜行端点'}。")
                ordered = route_for(cells, chosen_index,
                                    None if not motions else {self.reverse[item] for item in todo},
                                    rightward=self.gentle and not motions)
                self.session.field_patch_id = f"{method}-{zone}-{phase}-{motions + 1}"
                starts.add(start)
                motions += 1
                self.count["gestures_requested"] += 1
                old_attempt = self.session.last_plot_operation
                operation_started = monotonic()
                try:
                    action = harvest_batch if harvesting else sow
                    self.view, _ = action(
                        self.session, self.view, state[start],
                        field_sites=self.region.plots, target_sites=ordered,
                        fixed_route=ordered, known_actionable=set(state) & zone_targets
                    )
                except RuntimeError as error:
                    self.session.log(f"{zone}手势暂停。{error}")
                    self.view = self.session.inspect()
                finally:
                    latest = self.session.last_plot_operation
                    if latest is not None and latest is not old_attempt:
                        reached = set(latest.touched) & zone_targets
                        receipts = set(latest.confirmed) & prior
                        zone_reached.update(reached)
                        covered.update(reached)
                        confirmed.update(receipts)
                        still.update(set(latest.known_failed) & prior)
                        pending.update(set(latest.effect_seen) & prior)
                        if motions == 1:
                            primary_coverage.update(reached)
                        if reached:
                            self.count["held_gestures"] += 1
                        if latest.cross_screen:
                            self.count["verified_held_camera_shifts"] += 1
                        if latest.edge:
                            self.count["edge_attempts"] += 1
                        stage_timing.update(latest.timing_ms)
                        self.routes.append(RouteEvidence(
                            phase, ordered, tuple(latest.touched), zone=zone,
                            reason=latest.reason or str(latest.edge.get("result", "")),
                            confirmed=tuple(receipts), known_failed=tuple(set(latest.known_failed) & prior),
                            effect_seen=tuple(set(latest.effect_seen) & prior),
                        ))
                    if motions > 1:
                        repair_time += monotonic() - operation_started
                self.get_map()
                self.locate_start()
            zone_results.append({"zone": zone, "planned": len(zone_targets), "touched": len(zone_reached),
                                 "gestures_requested": motions})
        after = self.scan()
        after_state = set(after.ready_sites if harvesting else after.empty)
        changed = set(after.empty if harvesting else after.growing_sites)
        confirmed.update(changed & prior & covered)
        known_fail = (still | (after_state & covered)) - confirmed
        effect_unclassified = pending - confirmed
        field = set(self.region.plots)
        return {
            "planned": len(field), "touched": len(covered), "first_gesture_per_zone_touched": len(primary_coverage),
            "confirmed": len(confirmed), "known_actionable_before": len(prior), "remaining_at_final_view": len(after_state),
            "unreached": sorted(self.ids[x] for x in field - covered),
            "reached_and_still_actionable": sorted(self.ids[x] for x in known_fail),
            "effect_seen_receipt_pending": sorted(self.ids[x] for x in effect_unclassified),
            "before_actionable_receipt_pending": sorted(self.ids[x] for x in (covered & prior) - confirmed - known_fail),
            "reached_without_verified_before": sorted(self.ids[x] for x in covered - prior),
            "elapsed_s": round(monotonic() - start_time, 3), "retry_seconds": round(repair_time, 3),
            "gesture_timings_ms": {key: round(value) for key, value in stage_timing.items()}, "zones": zone_results,
        }

    def wallet(self):
        value = snapshot(self.session.last_frame)
        experience = asdict(value.experience) if value.experience is not None else None
        return {"coins": value.coins, "experience": experience, "ingots": value.ingots}

    def wheat_stock(self):
        # 仓库入口已在同一视角时才做只读盘点，避免为统计额外转场。
        if "warehouse" not in self.view.controls:
            return None
        panel = _open(self.session, self.view)
        count = panel.wheat_count
        self.view = _close(self.session, panel)
        return count

    def sales(self, *, after_id=0):
        path = self.directory / "经营账本.sqlite3"
        if not path.exists():
            return 0, 0, 0
        with sqlite3.connect(path) as connection:
            newest = connection.execute("SELECT COALESCE(max(id),0) FROM events").fetchone()[0]
            count, coins = connection.execute(
                "SELECT count(*),sum(coin_delta) FROM events WHERE id>? AND action='sale'", (after_id,)
            ).fetchone()
        return newest, count, coins if coins is not None else (None if count else 0)

    def clear_existing(self):
        out = self.directory / f"{self.directory.name}_initial_harvest"
        out.mkdir(exist_ok=False)
        self.session.v22_field_evidence_dir = out / "手势底图"
        self.get_map(fresh=True)
        self.locate_start()
        if not self.scan().ready_sites:
            return
        self.session.log("专项前先收左田已成熟小麦，单独记录，不计正式轮次。")
        report = {"status": "preparation", "scheme": "B"}
        try:
            report["harvest_before"] = self.stage("harvest_before")
            report["harvest"] = self.action("B", "harvest")
            report["harvest_after"] = self.stage("harvest_after")
        except RuntimeError as error:
            report["stop_reason"] = str(error)
            self.session.log(f"预收遇到定位限制。{error}")
        finally:
            (out / "统计.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
            if self.stages:
                page = write_round_review(out, self.stages, routes=self.routes, metrics=report, database=self.database)
                self.session.log(f"预收审阅页 {page}。")
        self.get_map(fresh=True)
        self.locate_start()

    def round(self, sequence, method):
        out = self.directory / f"{self.directory.name}_round_{sequence:02}_{method}"
        out.mkdir(exist_ok=False)
        self.session.v22_field_evidence_dir = out / "手势底图"
        self.stages, self.routes, self.moves = [], [], []
        self.count.clear()
        self.recognition.clear()
        start_capture = self.session.emulator.captures
        cpu, began = process_time(), monotonic()
        start_sale_id, _, _ = self.sales()
        report = {"scheme": method, "sequence": sequence, "status": "partial", "registered": len(self.ids),
                  "started_at": datetime.now().astimezone().isoformat(),
                  "method": "左上起手、仅水平短推边" if self.gentle else "初版固定次序"}
        self.session.log(f"第{sequence}轮，方案{method}；开始左田96格固定路径，F9可停止。")
        try:
            self.get_map(fresh=True)
            self.locate_start()
            report["start_wallet"] = self.wallet()
            report["sow_before"] = self.stage("sow_before")
            report["sow"] = self.action(method, "sow")
            report["sow_after"] = self.stage("sow_after")
            if not report["sow"]["touched"]:
                raise RuntimeError("播种手势未触达任何格，停止并保留诊断。")
            if not report["sow"]["confirmed"] and not report["sow_after"]["growing"]:
                raise RuntimeError("播后未核对到任何小麦幼苗，停止并保留诊断。")
            ready_by = monotonic() + 121
            self.session.log(f"播种触达{report['sow']['touched']}，确认新增{report['sow']['confirmed']}；等待小麦成熟。")
            stock_prior = self.wheat_stock()
            self.session.wait(max(0, ready_by - monotonic()))
            self.get_map(fresh=True)
            self.locate_start()
            if not self.scan().ready_sites:
                self.session.wait(5)
                self.get_map(fresh=True)
                self.locate_start()
            report["harvest_before"] = self.stage("harvest_before")
            report["harvest"] = self.action(method, "harvest")
            report["harvest_after"] = self.stage("harvest_after")
            report["end_wallet"] = self.wallet()
            stock_after = self.wheat_stock()
            report["wheat_inventory_before"] = stock_prior
            report["wheat_inventory_after"] = stock_after
            if stock_prior is not None and stock_after is not None and not self.count["full_notices"]:
                report["verified_wheat_units"] = stock_after - stock_prior
            if report["harvest"]["confirmed"]:
                report["status"] = "sow_and_harvest_observed"
            elif report["harvest"]["touched"]:
                report["status"] = "harvest_unconfirmed"
            else:
                report["status"] = "no_harvest_gesture"
        except (RuntimeError, _Stopped) as error:
            report["stop_reason"] = str(error) or "F9停止"
        finally:
            elapsed = monotonic() - began
            report["duration_s"] = round(elapsed, 3)
            report["process_cpu_pct_single_core"] = round((process_time() - cpu) / max(elapsed, .001) * 100, 2)
            report["captures"] = self.session.emulator.captures - start_capture
            report["inspection_counts"] = dict(self.count)
            report["vision_ms"] = {kind: round(value * 1000) for kind, value in self.recognition.items()}
            report["camera_moves"] = len(self.moves)
            report["no_progress_moves"] = sum(not row["progress"] for row in self.moves)
            report["camera_move_details"] = self.moves
            _, sale_count, sale_coins = self.sales(after_id=start_sale_id)
            report["sales"] = {"sales": sale_count, "confirmed_coins": sale_coins}
            (out / "统计.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            if self.stages:
                page = write_round_review(out, self.stages, routes=self.routes, metrics=report, database=self.database)
                self.session.log(f"第{sequence}轮审阅页 {page}；状态 {report['status']}。")
        return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--database", type=Path, required=True)
    cli.add_argument("--schemes", nargs="+", choices=("A", "B"), default=["A", "B", "A", "B"])
    cli.add_argument("--gentle-left-start", action="store_true")
    cli.add_argument("--anchor-image", type=Path)
    cli.add_argument("--extra-anchors", type=Path)
    cli.add_argument("--clear-existing", action="store_true")
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    stop = Event()

    def log(message):
        row = f"{datetime.now().astimezone().isoformat(timespec='seconds')} {message}"
        print(row, flush=True)
        with (args.output / "实机.log").open("a", encoding="utf-8") as handle:
            handle.write(row + "\n")

    def f9():
        key = _signature(ctypes.WinDLL("user32", use_last_error=True),
                         "GetAsyncKeyState", ctypes.c_short, ctypes.c_int)
        while not stop.wait(.04):
            if key(VK_F9) & 0x8000:
                log("收到F9。")
                stop.set()
                return

    Thread(target=f9, daemon=True).start()
    with active_game_control(log):
        emu = CountedEmulator()
        try:
            if not emu.fast_touch:
                raise RuntimeError("快速触摸未连接，暂停固定路径实验。")
            trial = Trial(emu, stop, log, args.output, args.database, gentle=args.gentle_left_start,
                          anchor_image=args.anchor_image, extra_anchors=args.extra_anchors)
            if args.clear_existing:
                trial.clear_existing()
            for index, method in enumerate(args.schemes, 1):
                result = trial.round(index, method)
                if stop.is_set() or result.get("stop_reason"):
                    break
        finally:
            stop.set()
            emu.close()


if __name__ == "__main__":
    main()

