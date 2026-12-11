"""验证已结算的窗口和两个改判布局可以分别识别。"""

import hashlib
import json
import os
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from PIL import Image, ImageDraw

from qibusha.__main__ import DATA
from qibusha.catalog import read_json
from qibusha.replay import Screen, load_locators
from qibusha.vision import Frame, JudgmentCountdown, response_countdown
from tools.capture_trace import guard_diagnostics, pixel_point, record, snapshot
from tools.guide_batch import checked_rehearsal, load_plans, rehearsal_signature, remember_mismatches
from tools.pack_rehearsed import build_stage
from tools.rehearsal_targets import check_target


class GuideCaptureTests(unittest.TestCase):
    def test_capture_accepts_chinese_labels_and_rejects_paths_before_input(self):
        frame = Frame(Image.new("RGB", (1920, 1080)))
        with TemporaryDirectory() as scratch:
            folder = Path(scratch)
            snapshot(folder, "03_黑桃K_pick", frame)
            self.assertTrue((folder / "03_黑桃K_pick.png").is_file())
            with self.assertRaisesRegex(ValueError, "截图名称"):
                record(object(), folder, 386, [{"capture": "../逃逸"}])

    def test_capture_converts_normalized_points_rewritten_by_recipe_guards(self):
        self.assertEqual(pixel_point([0.5, 0.875]), (960, 945))
        self.assertEqual(pixel_point([960, 945]), (960, 945))
        self.assertEqual(pixel_point([1.0, 1.0]), (1919, 1079))
        for point in ([960.0, 945], [1920, 945], [True, 0], [float("nan"), 0]):
            with self.subTest(point=point), self.assertRaises(ValueError):
                pixel_point(point)

    def test_pack_retains_fixed_slot_for_exact_local_card_fallback(self):
        slot = {"count": 4, "slot": 3}
        anchor = "local_card_phase_prompt"
        step = {"capture": "third_card", "tap": anchor, "expect": ["battle_idle"], "fixed_hand_slot": slot}
        plan = SimpleNamespace(stage=151, title="测试", cancel_enemy_rescue=False, requires_manual=False,
                               steps=[step])
        shared = {"battle_idle": {}}
        fallback = {anchor: {"tap_point": [586 / 1920, 945 / 1080]}}
        result = build_stage(plan, shared, fallback, "录像")
        self.assertEqual(result["actions"][0]["hand_slot"], slot)
        self.assertIn(anchor, result["actions"][0]["expect"])
        fallback[anchor]["tap_point"] = [398 / 1920, 945 / 1080]
        with self.assertRaisesRegex(ValueError, "槽位与校准点不一致"):
            build_stage(plan, shared, fallback, "录像")

    def test_capture_returns_terminal_screen_instead_of_waiting_for_cancel(self):
        terminal = SimpleNamespace(frame=Frame(Image.new("RGB", (1920, 1080))))
        game = SimpleNamespace(
            replay=SimpleNamespace(screen=lambda: terminal),
            hit=lambda screen, name: (900, 710) if screen is terminal and name == "mvp" else None,
        )
        with TemporaryDirectory() as scratch:
            folder = Path(scratch)
            self.assertTrue(record(game, folder, 53, [], stop_at_result=True))
            self.assertTrue((folder / "result_before_next_input.png").is_file())

    def test_slow_battle_step_retains_only_pending_frames_until_record_finishes(self):
        waiting = SimpleNamespace(frame=Frame(Image.new("RGB", (1920, 1080))), match=lambda _: ())
        actionable = SimpleNamespace(frame=object(), match=lambda _: [(500, 700)])
        evidence = {"rescue": []}
        elapsed = 0
        taps = []

        def poll(read, **options):
            nonlocal elapsed
            self.assertTrue(options["paced"])
            for elapsed in (0.2, 0.5, 0.8, 1.5):
                self.assertIsNone(read(waiting))
            elapsed = 6
            return read(actionable)

        game = SimpleNamespace(
            replay=SimpleNamespace(screen=lambda: waiting, wait=poll, action_timings=[],
                                   tap=taps.append, delay=lambda _: None, notify=lambda _: None),
            hit=lambda screen, name: name == "battle_plus",
            locators={"ready": {}},
        )
        step = {"capture": "rescue", "expect": ["ready"], "tap": [500, 700]}
        with (
            patch("tools.capture_trace.verify_battle"),
            patch("tools.capture_trace.time.monotonic", side_effect=lambda: elapsed),
            patch("tools.capture_trace.snapshot") as snapshot,
        ):
            self.assertFalse(record(game, Path("."), 44, [step], stop_at_result=True,
                                    wait_evidence=evidence))
        self.assertEqual(evidence["rescue"], [(500, waiting.frame), (1500, waiting.frame)])
        self.assertEqual(taps, [(500, 700)])
        self.assertEqual(snapshot.call_count, 1)
        self.assertEqual(game.replay.action_timings[0]["guard_wait"], {
            "first_failed_ms": 200.0, "last_failed_ms": 1500.0, "last_missing": ["ready"],
        })

    def test_judgment_refresh_requires_refill_or_a_clear_gap(self):
        timer = JudgmentCountdown()

        def reading(fill):
            image = Image.new("RGB", (1920, 1080), (30, 20, 20))
            if fill:
                ImageDraw.Draw(image).rectangle((514, 587, 514 + round(892 * fill / 100), 596), fill=(214, 16, 33))
            return response_countdown(Frame(image))

        self.assertTrue(timer.refreshed(reading(97), first=True))
        timer.submitted(reading(97))
        self.assertFalse(timer.refreshed(reading(96)))
        self.assertFalse(timer.refreshed(reading(98)))
        self.assertFalse(timer.refreshed(reading(88)))
        self.assertTrue(timer.refreshed(reading(99)))
        timer.submitted(reading(99))
        self.assertFalse(timer.refreshed(reading(0)))
        self.assertFalse(timer.refreshed(reading(0)))
        self.assertTrue(timer.refreshed(reading(98)))

    def test_judgment_sequence_uses_fixed_points_without_checking_each_title(self):
        def screen(fill):
            image = Image.new("RGB", (1920, 1080))
            ImageDraw.Draw(image).rectangle((514, 587, 514 + round(892 * fill / 100), 596), fill=(214, 16, 33))

            def match(anchor):
                self.assertIn(anchor, {"judgment_upper_cancel", "judgment_upper_confirm"})
                return [(1249 if anchor.endswith("cancel") else 960, 523)]

            return SimpleNamespace(frame=Frame(image), match=match)

        initial = screen(98)
        attempts = iter(((initial,), (screen(97), screen(92), screen(100))))
        taps = []

        def poll(read, **options):
            for frame in next(attempts):
                result = read(frame)
                if result is not None:
                    return result
            self.fail("倒计时刷新后应当确认")

        locators = {key: key for key in ("judgment_upper_cancel", "judgment_upper_confirm", "title")}
        game = SimpleNamespace(
            replay=SimpleNamespace(screen=lambda: initial, wait=poll, action_timings=[],
                                   tap=taps.append, delay=lambda _: None),
            hit=lambda _, name: name == "battle_plus",
            locators={key: {} for key in locators},
        )
        for key in ("judgment_upper_cancel", "judgment_upper_confirm"):
            game.locators[key] = key
        steps = [
            {"capture": "cancel", "expect": ["title"], "tap": "judgment_upper_cancel", "judgment_countdown": "first"},
            {"capture": "confirm", "expect": ["title"], "tap": "judgment_upper_confirm", "judgment_countdown": "next"},
        ]
        with (
            patch("tools.capture_trace.verify_battle"),
            patch("tools.capture_trace.snapshot"),
        ):
            self.assertFalse(record(game, Path("."), 46, steps))
        self.assertEqual(taps, [(1249, 523), (960, 523)])
        self.assertEqual([row["judgment_trigger"] for row in game.replay.action_timings], ["countdown", "countdown"])

    def test_guide_plan_rejects_implicit_wait_where_an_input_was_expected(self):
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            (root / "test_temp").mkdir()
            plan = root / "test_temp/stage340_capture_steps.json"
            actions = [{"capture": "drag_card", "tap": None, "expect": ["ok"]},
                       {"capture": "confirm", "tap": "ok", "expect": ["ok"]}]
            with patch("tools.guide_batch.ROOT", root), patch("tools.guide_batch.DATA", root):
                plan.write_text(json.dumps(actions), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "没有输入"):
                    load_plans([340], {"ok": {}}, {})
                actions[0]["wait_only"] = True
                plan.write_text(json.dumps(actions), encoding="utf-8")
                self.assertTrue(load_plans([340], {"ok": {}}, {})[340].steps[0]["wait_only"])

    def test_same_card_face_in_neighboring_slot_is_rejected(self):
        board = Screen(Frame(Image.new("RGB", (1920, 1080))), None)
        card = {"target_box": [440, 268, 624, 516]}
        self.assertFalse(check_target({"tap": [335, 395]}, card, board, {})["passed"])
        self.assertTrue(check_target({"tap": [529, 395]}, card, board, {})["passed"])

    def test_timeout_diagnostics_distinguish_absent_and_ambiguous_guards(self):
        hits = {"button": [(1, 1), (2, 2)], "card": [], "portrait": [(3, 3)], "settled": []}
        screen = SimpleNamespace(match=hits.__getitem__)
        result = guard_diagnostics(screen, {name: name for name in hits},
                                   [["button", "card"], ["portrait"]], [["settled"]], "button")
        self.assertEqual(result, {"expect": [{"button": "命中2处", "card": "未命中"}, {}],
                                  "skip_if": [{"settled": "未命中"}]})

    def test_mismatched_run_cannot_reenter_without_new_rehearsal(self):
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            folder = root / "test_temp"
            folder.mkdir()
            plan = folder / "stage41_capture_steps.json"
            plan.write_text('[{"capture":"choose", "expect":["ok"], "tap":"ok"}]', encoding="utf-8")
            evidence = folder / "stage41_rehearsal.json"
            evidence.write_text('{"steps":[{"samples":[]}]}', encoding="utf-8")
            profile = root / "profile.json"
            profile.write_text('{"ok":{"template":"button.png"}}', encoding="utf-8")
            button = root / "button.png"
            Image.new("RGB", (12, 12), "green").save(button)
            receipt = {"stage": 41, "passed": True, "steps": [{"capture": "choose"}],
                       "asset_sha256": {"button.png": hashlib.sha256(button.read_bytes()).hexdigest()},
                       "plan_sha256": hashlib.sha256(plan.read_bytes()).hexdigest(),
                       "locators_sha256": None, "evidence_sha256": hashlib.sha256(evidence.read_bytes()).hexdigest(),
                       "shared_profile_sha256": hashlib.sha256(profile.read_bytes()).hexdigest()}
            (folder / "stage41_rehearsal_report.json").write_text(json.dumps(receipt), encoding="utf-8")
            with patch("tools.guide_batch.ROOT", root), patch("tools.guide_batch.DATA", root):
                self.assertIsNone(checked_rehearsal(41))
                previous = button.read_bytes()
                mtime_ns = button.stat().st_mtime_ns
                Image.new("RGB", (12, 12), "yellow").save(button)
                os.utime(button, ns=(mtime_ns, mtime_ns))
                self.assertIn("图片已更改", checked_rehearsal(41))
                button.write_bytes(previous)
                self.assertIsNone(checked_rehearsal(41))
                deferred = SimpleNamespace(rows={41: {"status": "deferred", "detail": "等待关闭自动技能"}}, directory=root)
                remember_mismatches(deferred, {41: rehearsal_signature(41)})
                self.assertIsNone(checked_rehearsal(41))
                mismatch = folder / "stage41_last_mismatch.json"
                entry = {"signature": rehearsal_signature(41), "detail": "等待超时（第 41 关详情）"}
                mismatch.write_text(json.dumps(entry), encoding="utf-8")
                self.assertIsNone(checked_rehearsal(41))
                report = SimpleNamespace(rows={41: {"status": "failed", "detail": "提示未识别"}}, directory=root)
                remember_mismatches(report, {41: rehearsal_signature(41)})
                self.assertIn("实机偏差", checked_rehearsal(41))
                previous = mismatch.read_bytes()
                report.rows[41].update(detail="等待超时（勾选后的未通关关卡）", failure_kind="entry_timeout")
                remember_mismatches(report, {41: rehearsal_signature(41)})
                self.assertEqual(mismatch.read_bytes(), previous)
                self.assertIsNone(checked_rehearsal(41, check_live_mismatch=False))
                plan.write_text('[{"capture":"different"}]', encoding="utf-8")
                self.assertIn("已更改", checked_rehearsal(41))
                self.assertIn("已更改", checked_rehearsal(41, check_live_mismatch=False))

    def test_judgment_buttons_distinguish_layout_and_enabled_state(self):
        raw = read_json(DATA / "profile.json")
        picked = [f"judgment_{level}_{state}" for level in ("upper", "lower") for state in ("select", "confirm")]
        locators = load_locators({name: raw[name] for name in picked}, DATA)
        for expected, locator in locators.items():
            with self.subTest(expected=expected):
                board = Image.new("RGB", (1920, 1080), "#242019")
                left, top = (round(locator["region"][0] * 1920), round(locator["region"][1] * 1080))
                board.paste(locator["template"], (left, top))
                screen = Screen(Frame(board), None)
                self.assertEqual([name for name, target in locators.items() if screen.match(target)], [expected])
