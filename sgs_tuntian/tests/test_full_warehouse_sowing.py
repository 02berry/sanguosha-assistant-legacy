"""仓满地图的补播、弹窗退让、种子预算及设施优先级回归。"""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from time import monotonic
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from farm_field_trace import TileRetry
from farm_round_scan import PatchScan
from farm_rounds import FieldSweep, PatchResult, Rotation, _seed_during_full_warehouse, _to_map, _work_patch
from farm_vision import FarmView, FarmVision
from farm_warehouse import has_full_notice


class FullWarehouseSowing(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.map = FarmView("map")
        self.full = FarmView("full", controls={"full_dismiss": (88, 43)})
        self.sites = {(i, i): (160 + 22*i, 190) for i in range(8)}
        self.bare = dict(list(self.sites.items())[1:])
        ripe = {(0,0): self.sites[0,0]}
        self.scan = PatchScan(tuple(ripe.values()), self.bare, 0, self.sites, ripe)
        self.region = SimpleNamespace(key="main", name="西北田", world=(3,3), plots=tuple(self.sites), large_plots=())
        self.session = SimpleNamespace(emulator=SimpleNamespace(fast_touch=True), last_frame=np.zeros((540,960,3),np.uint8),
                                       mature_continuous=True, four_field_layout=True, full_warehouse_seed_pass=True,
                                       warehouse_needs_clear=True, secondary_plots={}, field_patch_id=1,
                                       field_navigation_moves=[], harvest_batch=Mock(), log=Mock(), wait=Mock())
        self.atlas = Mock(transform=np.eye(2,3))
        self.retry = TileRetry()
        self.rotation = Rotation()
        self.rotation.next_read = float("inf")
        self.deadline = monotonic() + 24
        self.urgent = {}
        for name in ("station_needs_attention", "station_manifest_recheck_due", "orchard_needs_attention", "due_production_visit"):
            self.urgent[name] = self.p("farm_services."+name, return_value=False)

    def p(self, key, **kwargs):
        return self.stack.enter_context(patch(key, **kwargs))

    def work(self, *, crop="wheat", cash=100, modal=False):
        self.p("farm_rounds.scan_patch", return_value=self.scan)
        self.p("farm_rounds._to_map", side_effect=lambda session, view: view)
        self.p("farm_rounds._field_crop_evidence", return_value={"wheat": 1})
        self.p("farm_rounds._visible_secondary_ready", return_value={})
        self.p("farm_crop_rotation.discover_ripe_secondary", return_value=False)
        self.mixed = self.p("farm_crop_rotation.harvest_mixed_world")
        self.harvest = self.p("farm_rounds._secondary_harvest")
        self.p("farm_wheat_debuff.wheat_growth_seconds", return_value=120)
        self.p("farm_wheat_debuff.cycle_probe_due", return_value=False)
        self.p("farm_four_field_policy.assign_field_crop", return_value=(SimpleNamespace(crop=crop, reason="本田作物"), ""))
        self.p("farm_yield_meter.read_tuntian_coins", return_value=cash)
        ledger = Mock(history={s: SimpleNamespace(state="empty", crop=None) for s in self.sites},
                      by_world={s:s for s in self.sites})
        self.p("farm_world_ledger.for_session", return_value=ledger)
        self.sow = self.p("farm_rounds.sow", return_value=(self.full if modal else self.map, 0 if modal else 3))
        self.secondary = self.p("farm_rounds._secondary_bed", return_value=(self.map, True))
        return _work_patch(self.session,self.atlas,self.map,self.region,self.rotation,self.retry,
                           phase="sow",facility_deadline=self.deadline)

    def test_positive_real_map_and_blocking_dialog_are_distinct(self):
        frames = Path(__file__).resolve().parents[1] / "test_temp" / "frames"
        if not (frames / "warehouse_full_map.png").is_file():
            self.skipTest("未安装本机历史仓满截图")
        vision = FarmVision()
        def read(name):
            return vision.inspect(cv2.imdecode(np.fromfile(frames / name, np.uint8), cv2.IMREAD_COLOR))
        field, modal = read("warehouse_full_map.png"), read("warehouse_full.png")
        self.assertEqual((field.screen, has_full_notice(field), len(field.empty)), ("map", True, 3))
        self.assertEqual((modal.screen, len(modal.empty), set(modal.controls)), ("full", 0, {"full_dismiss"}))
        with patch("farm_rounds.clear_full_warehouse") as clear:
            self.assertIs(_to_map(self.session, modal), modal)
        clear.assert_not_called()

    def test_full_map_with_ripe_and_empty_plots_only_sows_one_bounded_batch(self):
        view, result = self.work()
        self.assertIs(view,self.map)
        self.assertEqual(result.sown,3)
        self.sow.assert_called_once()
        targets = self.sow.call_args.kwargs["target_sites"]
        self.assertEqual(len(targets),3)
        self.assertTrue(set(targets) <= self.bare.keys())
        self.assertFalse(self.sow.call_args.kwargs["allow_tool_empty"])
        self.mixed.assert_not_called()
        self.harvest.assert_not_called()
        self.session.harvest_batch.assert_not_called()

    def test_unreadable_coin_balance_never_purchases_seed(self):
        view,result = self.work(crop="pumpkin",cash=None)
        self.assertEqual(result.secondary_sown,0)
        self.sow.assert_not_called()
        self.secondary.assert_not_called()
        self.session.harvest_batch.assert_not_called()

    def test_server_refusal_never_counts_a_seeded_plot(self):
        view,result = self.work(modal=True)
        self.assertIs(view,self.full)
        self.assertEqual(result.sown,0)
        self.sow.assert_called_once()

    def test_refusal_closes_dialog_once_and_turns_off_special_pass(self):
        self.session.full_warehouse_seed_pass = False
        sweep = FieldSweep({"西北田"})
        self.p("farm_rounds._scan", return_value=self.scan)
        attempt = self.p("farm_rounds._work_patch", return_value=(self.full, PatchResult()))
        self.p("farm_rounds._report")
        back = self.p("farm_rounds._to_map", return_value=self.map)
        before = monotonic()
        for _ in range(2):
            _seed_during_full_warehouse(self.session,self.atlas,self.map,(self.region,),self.rotation,
                                        self.retry,sweep,self.deadline)
        attempt.assert_called_once()
        back.assert_called_once_with(self.session,self.full)
        self.assertFalse(self.session.full_warehouse_seed_pass)
        self.assertGreaterEqual(self.session.full_warehouse_seed_retry, before+60)

    def test_empty_unseen_layout_only_moves_camera_and_does_not_sow(self):
        self.p("farm_rounds._scan",return_value=PatchScan((),{},0,{}))
        attempt = self.p("farm_rounds._work_patch")
        self.atlas.goto.return_value = self.map
        _seed_during_full_warehouse(self.session,self.atlas,self.map,(self.region,),self.rotation,
                                    self.retry,FieldSweep({"西北田"}),self.deadline)
        self.assertEqual(self.atlas.goto.call_args.args[0],self.region.world)
        self.assertEqual(self.atlas.goto.call_args.kwargs["max_steps"],1)
        attempt.assert_not_called()

    def test_urgent_tasks_and_pure_wheat_yield_before_scan(self):
        sweep = FieldSweep({"西北田"})
        with patch("farm_rounds._scan") as scan:
            for urgent in self.urgent.values():
                urgent.return_value = True
                view = _seed_during_full_warehouse(self.session, self.atlas, self.map, (self.region,),
                                                  self.rotation,self.retry,sweep,self.deadline)
                self.assertIs(view,self.map)
                urgent.return_value = False
            self.session.mature_continuous = False
            _seed_during_full_warehouse(self.session,self.atlas,self.map,(self.region,),self.rotation,
                                        self.retry,sweep,self.deadline)
        scan.assert_not_called()


if __name__ == "__main__":
    unittest.main()
