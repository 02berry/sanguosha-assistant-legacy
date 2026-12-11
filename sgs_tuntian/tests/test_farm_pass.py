"""覆盖账号隔离、卡证据和一键工具的安全分支。"""
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

import cv2
import numpy as np

from farm_daily_chests import _GAME_TIME
from farm_crop_sale import Stock, _sale_candidates, sell_ordinary_crop
from farm_four_field_policy import choose_economic_crop
from farm_pass import (CardState, _day, _load, _needs_check, _save, _template,
                       harvest_button, parse_remaining, seed_switch, set_seed_switch, try_batch)
from farm_plot_motion import PlotAttempt
from farm_rounds import FieldSweep, PassSowing, PatchResult, Rotation
from farm_vision import FarmVision
from farm_wheat_debuff import WheatDebuff


class PassPolicyTests(TestCase):
    def test_card_duration_uses_safe_lower_bound(self):
        self.assertEqual(parse_remaining("有效期7天,立即延长"), ("7天", 6 * 86400))
        self.assertEqual(parse_remaining("有效期2天3小时"), ("2天3小时", 2 * 86400 + 2 * 3600))
        self.assertIsNone(parse_remaining("购买立得30天"))

    def test_daily_verification_and_different_accounts(self):
        before = datetime(2026, 12, 4, 23, 50, tzinfo=_GAME_TIME).timestamp()
        previous = _day(before)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "card.sqlite"
            _save(path, "player-a", "week", CardState("active", "7天", before + 86400, before, previous))
            _save(path, "player-a", "month", CardState("inactive", checked_at=before))
            _save(path, "player-b", "week", CardState("inactive", checked_at=before))
            same = _load(path, "player-a")
            self.assertFalse(_needs_check(same, before + 100, False))
            self.assertTrue(_needs_check(same, before + 901, False))
            self.assertEqual(_load(path, "player-b")["week"].status, "inactive")

    def test_warehouse_compares_wheat_and_rice_after_reserves(self):
        stocks = {key: Stock(key, (x, 162), count) for x, (key, count) in enumerate((
            ("wheat", 68), ("rice", 198), ("corn", 19), ("cane", None),
        ))}
        floors = {"wheat": 20, "rice": 20, "corn": 20, "cane": 20}
        self.assertEqual([(item.key, surplus) for item, surplus in _sale_candidates(stocks, floors, preflight=False)],
                         [("rice", 178), ("wheat", 48)])
        floors["rice"] = 180
        self.assertEqual([(item.key, surplus) for item, surplus in _sale_candidates(stocks, floors, preflight=False)],
                         [("wheat", 48)])

    def test_warehouse_repeats_verified_halves_until_the_crop_reaches_target(self):
        session = mock.Mock(bulletin_material_plan=None, v2_supply_plan=None)
        view = SimpleNamespace(screen="warehouse")
        protection = SimpleNamespace(station_known=True, protected={"水稻": 5}, targets={"水稻": 20})
        remaining = [222]

        def stock(_):
            return {"rice": Stock("rice", (365, 162), remaining[0])}

        def offer(_session, _view, item):
            return item.count // 2, item.count // 2 * 6, (366, 399)

        def sale(_session, item, quote):
            remaining[0] = item.count - quote[0]
            return view, remaining[0]

        session.expect.side_effect = lambda check, *_args, **_kwargs: view if check(view) else self.fail("等待真实库存")
        with mock.patch("farm_crop_sale.stocks", side_effect=stock), \
                mock.patch("farm_crop_sale._read_default_offer", side_effect=offer), \
                mock.patch("farm_crop_sale._confirm_default_sale", side_effect=sale) as receipts, \
                mock.patch("farm_crop_sale.sale_success_visible", return_value=False), \
                mock.patch("farm_v2_supply.protection_for", return_value=protection), \
                mock.patch("farm_v2_supply.remember_stock"):
            self.assertIs(sell_ordinary_crop(session, view), view)
        self.assertEqual([call.args[1].count for call in receipts.call_args_list], [222, 111, 56, 28])
        self.assertEqual(remaining[0], 14)

    def test_bulk_crop_moves_beyond_wheat_and_rice_when_both_slow(self):
        session = SimpleNamespace()
        choices = ("wheat", "rice", "soy", "cane", "corn", "pumpkin")
        self.assertEqual(choose_economic_crop(session, Rotation(), choices, now=100).crop, "wheat")
        session.crop_debuffs = {"wheat": WheatDebuff(100, 200)}
        self.assertEqual(choose_economic_crop(session, Rotation(), choices, now=100).crop, "rice")
        session.crop_debuffs["rice"] = WheatDebuff(100, 200)
        session.crop_debuffs["wheat"] = WheatDebuff(200, 200)
        self.assertEqual(choose_economic_crop(session, Rotation(), choices, now=100).crop, "soy")


class BatchToolTests(TestCase):
    def test_gold_sickle_full_return_uses_one_touch(self):
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        patch = _template("sickle")
        frame[450:510, 607:665] = patch
        session = mock.Mock(pass_bulk_enabled=True, _pass_harvest_uncertain=False, last_frame=frame)
        session.expect.return_value = SimpleNamespace(screen="full")
        attempt = PlotAttempt("harvest", "rice")
        outcome = try_batch(session, SimpleNamespace(screen="sickle"), attempt, None, {(1, 1)})
        self.assertEqual(outcome[0].screen, "full")
        self.assertEqual(attempt.tempo, "一键")
        session.tap.assert_called_once_with(harvest_button(frame))

    def test_dot_needs_checked_transition_and_valid_seed(self):
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        frame[373:390, 671:751] = _template("seed_label")
        frame[371:392, 645:669] = _template("seed_dot")
        self.assertEqual(seed_switch(frame), ((657, 380), False))
        session = mock.Mock(pass_bulk_enabled=True, _pass_sow_uncertain=False, pass_harvest_needs_retry=False,
                            pass_seed_bulk=True, last_frame=frame)
        session.expect.side_effect = RuntimeError("勾选未确认")
        with self.assertRaisesRegex(RuntimeError, "勾选未确认"):
            try_batch(session, SimpleNamespace(screen="seed", controls={}), PlotAttempt("sow", "rice"), (344, 451), {(1, 1)})
        session.tap.assert_called_once_with((657, 380))

    def test_full_retries_harvest_until_clear_and_blocks_sow(self):
        full = SimpleNamespace(screen="full")
        landed = SimpleNamespace(screen="map")
        session = mock.Mock(pass_bulk_enabled=True, _pass_harvest_uncertain=False, _pass_sow_uncertain=False,
                            pass_seed_bulk=True)
        session.expect.side_effect = [full, full, landed, landed]
        with mock.patch("farm_pass.harvest_button", return_value=(637, 480)), \
                mock.patch("farm_pass.seed_switch", return_value=((657, 380), True)):
            for _ in range(2):
                view, _ = try_batch(session, SimpleNamespace(screen="sickle"), PlotAttempt("harvest", "rice"), None, {(1, 1)})
                self.assertIs(view, full)
                self.assertTrue(session.pass_harvest_needs_retry)
                self.assertIsNone(try_batch(session, SimpleNamespace(screen="seed"), PlotAttempt("sow", "rice"), (344, 451), {(1, 1)}))
            view, _ = try_batch(session, SimpleNamespace(screen="sickle"), PlotAttempt("harvest", "rice"), None, {(1, 1)})
            self.assertIs(view, landed)
            self.assertFalse(session.pass_harvest_needs_retry)
        self.assertEqual(session.tap.call_args_list, [mock.call((637, 480))] * 3)

    def test_manual_field_seeding_disables_checked_switch(self):
        view = SimpleNamespace(screen="seed", controls={"selected_empty": (480, 269)})
        session = mock.Mock()
        with mock.patch("farm_pass.seed_switch", side_effect=[((657, 380), True), ((657, 380), False)]):
            session.expect.side_effect = lambda ready, *_args, **_kwargs: view if ready(view) else self.fail("缺少关闭回执")
            self.assertIs(set_seed_switch(session, view, False), view)
        session.tap.assert_called_once_with((657, 380))

    def test_two_shortages_get_distinct_whole_fields_with_unknown_stock_retained(self):
        log = mock.Mock()
        plan = PassSowing()
        areas = [SimpleNamespace(name=name) for name in ("补料一", "补料二", "主田一")]
        stocks = {"wheat": 20, "rice": None, "soy": 18, "cane": 41, "corn": 1, "pumpkin": 20}
        plan.update(log, stocks, areas)
        self.assertEqual(plan.assigned, {"补料一": "corn", "补料二": "soy"})
        self.assertFalse(plan.complete_stock)
        plan.done.add("补料一")
        plan.update(log, {**stocks, "rice": 45}, areas)
        self.assertTrue(plan.complete_stock)
        self.assertEqual(plan.pending, {"补料二"})
        sweep = FieldSweep(set(), sow={"补料二": frozenset({(1, 1)}), "主田一": frozenset({(3, 3)})},
                           phase="sow", pass_sowing=plan)
        sweep.finish("补料二", PatchResult(pass_seed_deferred=True))
        self.assertIn("补料二", sweep.sow)

    def test_missing_gold_button_preserves_drag_path(self):
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        session = mock.Mock(pass_bulk_enabled=True, _pass_harvest_uncertain=False, last_frame=frame)
        self.assertIsNone(try_batch(session, SimpleNamespace(screen="sickle"), PlotAttempt("harvest", "wheat"), None, {(1, 1)}))
        session.tap.assert_not_called()

    def test_unseen_book_card_uses_corner_and_footer(self):
        vision = FarmVision()
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        for name, (x, y) in (("book_generic_corner", (340, 89)), ("book_view_button", (421, 453))):
            template = vision.templates[name]
            h, w = template.shape[:2]
            frame[y:y+h, x:x+w] = template
        view = vision.inspect(frame)
        self.assertEqual(view.screen, "book_notice")
        self.assertEqual(view.controls["book_dismiss"], (839, 400))
