"""验证元宝气泡移动后仍能找到，且普通背景不会触发点击。"""

from unittest import TestCase

from PIL import Image

from qibusha.__main__ import DATA
from qibusha.daily_tree import find_ingots


class DailyTreeTest(TestCase):
    def test_finds_bubbles_at_new_positions(self):
        templates = DATA / "ui" / "daily"
        screen = Image.new("RGB", (1920, 1080), (59, 47, 25))
        self.assertEqual(find_ingots(screen, templates), [])
        positions = ((644, 228, "light"), (1116, 534, "dark"))
        for x, y, kind in positions:
            with Image.open(templates / f"tree_bubble_{kind}.png") as bubble:
                screen.paste(bubble, (x - bubble.width // 2, y - bubble.height // 2))
        found = find_ingots(screen, templates)
        self.assertEqual(len(found), 2, found)
        for x, y, _ in positions:
            self.assertTrue(any(abs(x - px) < 14 and abs(y - py) < 14 for px, py, _ in found), found)
