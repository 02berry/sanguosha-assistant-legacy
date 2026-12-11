"""用临时数据库核对持续保存、结算去重和 Excel 导出。"""

import csv
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from history import History, UNKNOWN


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "渔获.sqlite3"
        self.history = History(self.path)

    def test_stats_survive_reopen_without_counting_pending_casts(self):
        first = self.history.begin_run(ground="雷夏泽", client="九游")
        self.assertTrue(self.history.record_cast(first, 1))
        self.assertTrue(self.history.settle_cast(first, 1, caught=True, duration_s=12, name="胭脂鱼", quality="稀有"))
        self.assertTrue(self.history.record_cast(first, 2))
        self.assertTrue(self.history.settle_cast(first, 2, caught=False, duration_s=18))
        self.assertTrue(self.history.record_cast(first, 3))
        self.assertTrue(self.history.finish_run(first, duration_s=36, reason="手动停止"))
        reopened = History(self.path)
        second = reopened.begin_run()
        self.assertNotEqual(first, second)
        self.assertTrue(reopened.record_cast(second, 1))
        self.assertTrue(reopened.settle_cast(second, 1, caught=True, duration_s=24, quality="普通"))
        self.assertTrue(reopened.finish_run(second, duration_s=28, reason="鱼饵用完"))

        run = self.history.summary(first)
        self.assertEqual((run["casts"], run["caught"], run["failed"], run["pending"]), (2, 1, 1, 1))
        self.assertEqual(run["average_seconds"], 15)
        self.assertAlmostEqual(run["success_rate"], 1 / 2)
        total = self.history.summary()
        self.assertEqual((total["runs"], total["casts"], total["caught"], total["total_seconds"]), (2, 3, 2, 64))
        self.assertEqual(total["average_seconds"], 18)
        self.assertEqual(total["success_rate"], 2 / 3)
        self.assertEqual(total["qualities"], {"普通": 1, "稀有": 1})
        self.assertEqual(total["species"], {"胭脂鱼": 1, UNKNOWN: 1})

    def test_duplicate_casts_and_settlements_are_idempotent_with_threads(self):
        run_id = self.history.begin_run()
        with ThreadPoolExecutor(max_workers=4) as pool:
            inserts = tuple(pool.map(lambda _: self.history.record_cast(run_id, 1), range(6)))
            updates = tuple(pool.map(
                lambda _: self.history.settle_cast(run_id, 1, caught=True, duration_s=9), range(6),
            ))
        self.assertEqual(sum(inserts), 1)
        self.assertEqual(sum(updates), 1)
        self.assertEqual(self.history.summary()["qualities"], {UNKNOWN: 1})
        self.assertTrue(self.history.update_identity(run_id, 1, name="鲫鱼"))
        self.assertTrue(self.history.update_identity(run_id, 1, name="其他", quality="普通"))
        self.assertFalse(self.history.update_identity(run_id, 1, name="其他", quality="传说"))
        self.assertFalse(self.history.settle_cast(run_id, 1, caught=False, duration_s=4))
        self.assertEqual(self.history.summary()["fish"], ({"name": "鲫鱼", "quality": "普通", "count": 1},))
        self.assertTrue(self.history.finish_run(run_id, duration_s=17))
        self.assertFalse(self.history.finish_run(run_id, duration_s=90))
        self.assertFalse(self.history.record_cast(run_id, 2))
        self.assertFalse(self.history.record_cast(run_id + 100, 1))
        self.assertEqual(self.history.summary()["total_seconds"], 17)

    def test_quality_precedes_count_and_workbook_round_trip(self):
        from openpyxl import Workbook

        job = self.history.begin_run()
        catches = [("鱼甲", "普通"), ("鱼甲", "普通"), ("鱼乙", "稀有"),
                   ("鱼丙", "稀有"), ("鱼丙", "稀有")]
        for ordinal, (name, quality) in enumerate(catches, 1):
            self.history.record_cast(job, ordinal)
            self.history.settle_cast(job, ordinal, caught=True, duration_s=1, name=name, quality=quality)
        self.history.finish_run(job, duration_s=5)
        self.assertEqual([row["name"] for row in self.history.summary()["fish"]], ["鱼丙", "鱼乙", "鱼甲"])
        backup = self.history.export_csv(Path(self.temporary.name) / "导出")[-1]
        book = Workbook()
        with backup.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.reader(stream):
                book.active.append(row)
        excel = Path(self.temporary.name) / "迁移.xlsx"
        book.save(excel)
        restored = History(Path(self.temporary.name) / "恢复.sqlite3")
        self.assertEqual(restored.import_csv(excel), 5)
        self.assertEqual(restored.import_csv(backup), 0)
        self.assertEqual(restored.summary()["fish"], self.history.summary()["fish"])

    def test_empty_totals_and_excel_export(self):
        empty = self.history.summary()
        self.assertEqual(empty["runs"], 0)
        self.assertIsNone(empty["success_rate"])
        self.assertIsNone(empty["average_seconds"])
        run_id = self.history.begin_run(ground="大陆泽", client="=示例文本")
        self.assertTrue(self.history.record_cast(run_id, 1))
        self.assertTrue(self.history.settle_cast(run_id, 1, caught=True, duration_s=13.1234, quality="普通"))
        self.history.finish_run(run_id, duration_s=19.57, reason="鱼饵用完")
        runs, catches, totals, backup = self.history.export_csv(Path(self.temporary.name) / "导出")
        self.assertEqual(len({runs.parent, catches.parent, totals.parent}), 1)
        for path in (runs, catches, totals):
            self.assertTrue(path.read_bytes().startswith(b"\xef\xbb\xbf"))
        with runs.open(encoding="utf-8-sig", newline="") as file:
            row = next(csv.DictReader(file))
            self.assertEqual(row["客户端"], "'=示例文本")
            self.assertEqual(row["成功率"], "100.00%")
            self.assertEqual(row["总耗时（秒）"], "19.57")
            self.assertNotIn("失败", row)
        with catches.open(encoding="utf-8-sig", newline="") as file:
            row = next(csv.DictReader(file))
            self.assertEqual(row["鱼名"], UNKNOWN)
            self.assertEqual(row["品质"], "普通")
            self.assertEqual(row["耗时（秒）"], "13.123")
        with totals.open(encoding="utf-8-sig", newline="") as file:
            values = tuple((row["分类"], row["品质"], row["数值"]) for row in csv.DictReader(file))
            self.assertIn(("按品质", "普通", "1"), values)
        imported = History(Path(self.temporary.name) / "新版本.sqlite3")
        self.assertEqual(imported.import_csv(backup), 1)
        self.assertEqual(imported.import_csv(backup), 0)
        self.assertEqual(imported.summary()["fish"], self.history.summary()["fish"])
        imported.clear()
        self.assertEqual(imported.summary()["casts"], 0)
        self.assertEqual(imported.import_csv(catches), 1)
        self.assertEqual(imported.import_csv(catches), 0)


if __name__ == "__main__":
    unittest.main()
