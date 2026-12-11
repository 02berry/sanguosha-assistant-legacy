"""回放钓获结算，核对鱼名和五档品质。"""

import json
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from catches import ASSETS, CatchIdentity, _BADGES, identify_catch
from fish_match import glyph_name, sprite_species


REPLAYS = Path(__file__).resolve().parents[1] / "test_temp"


class CatchRecognitionTest(unittest.TestCase):
    def load(self, name):
        path = REPLAYS / name
        if not path.is_file():
            self.skipTest(f"本机回放未保存：{name}")
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        return cv2.resize(image, (960, 540))

    def test_real_settlements(self):
        for path, name, quality in (
            ("official_catch_20261129.png", "鲫鱼", "普通"),
            ("live1/9413.62.jpg", "鲈鱼", "普通"),
            ("v2_burst_verified/000.937.jpg", "舟鱼", "史诗"),
            ("v2_live/058.047.jpg", "刘备的草鞋", "史诗"),
            ("v2_live/081.625.jpg", "黑鱼", "普通"),
        ):
            with self.subTest(name=name):
                self.assertEqual(identify_catch(self.load(path)), CatchIdentity(name, quality))

    def test_dragon_fish_name_is_in_the_offline_font_bank(self):
        _, _, bank = self.fish_library()
        index = next(i for i, name in enumerate(bank['names']) if name == '龙鱼')
        glyph_scan = np.uint8(cv2.resize(bank['masks'][index].astype(np.float32),
                             (int(bank['shapes'][index, 1]), int(bank['shapes'][index, 0])),
                             interpolation=cv2.INTER_AREA) >= .5)
        self.assertEqual(glyph_name(glyph_scan, ASSETS), '龙鱼')

    def test_library_covers_catalog(self):
        species, sprites, glyphs = self.fish_library()
        self.assertEqual(set(species), {str(fish_id) for fish_id in sprites['ids']})
        names = {item['name'] for item in species.values()}
        names.update(alias['name'] for item in species.values() for alias in item.get('aliases', ()))
        self.assertEqual(names, set(glyphs['names']))

    def fish_library(self):
        catalog = ASSETS / 'fish_catalog'
        species = json.loads((catalog / 'index.json').read_text(encoding='utf-8'))['species']
        with np.load(catalog / 'sprites.npz', allow_pickle=False) as sprites:
            with np.load(ASSETS / 'fish_names.npz', allow_pickle=False) as glyphs:
                return species, dict(sprites), dict(glyphs)

    def test_sprite_recognizes_actual_fish_without_a_name_line(self):
        frame = self.load('v2_live/058.047.jpg')
        with patch('catches._known_name', return_value=None), patch('catches.glyph_name', return_value=None):
            self.assertEqual(identify_catch(frame), CatchIdentity('刘备的草鞋', '史诗'))

    def test_missing_sprite_leaves_fish_name_unknown(self):
        frame = self.load('official_catch_20261129.png')
        frame[100:415, 15:365] = frame[100:415, 406:756]
        self.assertIsNone(sprite_species(frame, ASSETS))

    def test_atlas_has_all_five_quality_badges(self):
        settlement = self.load("live1/9413.62.jpg")
        settlement[73:220, 20:102] = (190, 220, 225)
        for quality, key in _BADGES:
            with self.subTest(quality=quality):
                png = ASSETS / f"catch_quality_{key}.png"
                rgba = cv2.imdecode(np.frombuffer(png.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
                badge = cv2.resize(rgba, None, fx=.72, fy=.72, interpolation=cv2.INTER_AREA)
                height, width = badge.shape[:2]
                y, x = 148 - height // 2, 54 - width // 2
                frame = settlement.copy()
                crop = frame[y:y + height, x:x + width]
                alpha = badge[:, :, 3:4] / 255
                crop[:] = (1 - alpha) * crop + alpha * badge[:, :, :3]
                self.assertEqual(identify_catch(frame).quality, quality)

    def test_non_settlement_does_not_trigger_matching(self):
        with patch("catches.glyph_name") as glyph, patch("catches.sprite_species") as sprite:
            self.assertEqual(identify_catch(self.load("ground_v6_cast_dalu.png")), CatchIdentity())
            glyph.assert_not_called()
            sprite.assert_not_called()


if __name__ == "__main__":
    unittest.main()
