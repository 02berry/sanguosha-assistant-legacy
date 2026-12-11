"""覆盖显式求桃定位的战斗红条、文案和座位证据。"""

from pathlib import Path
import unittest

from PIL import Image

from qibusha.replay import Screen, load_locators
from qibusha.rescue import load_dying_patterns
from qibusha.vision import Frame


DATA = Path(__file__).resolve().parents[1] / "data"


def seat_roi(center):
    x, y = center
    return [(x - 38) / 1920, (y - 57) / 1080, (x + 38) / 1920, (y + 57) / 1080]


def make_screen(*, red_bar=True, peach=True, danger=True, need=True, seat=True, shift=0, faded_need=False):
    image = Image.new("RGB", (1920, 1080), (80, 49, 45))
    if red_bar:
        image.paste((230, 35, 24), (406, 788, 1414, 799))
    samples = load_dying_patterns(DATA)
    for present, sample, color, point in (
        (peach, samples[0], (75, 174, 171), (1135 + shift, 772)),
        (danger, samples[1], (205, 187, 170), (786 + shift, 776)),
        (need, samples[2], (205, 187, 170), (996 + shift, 776)),
        (seat, samples[3], (245, 207, 166), (933, 122)),
    ):
        if present:
            x, y = point
            if faded_need and point == (996 + shift, 776):
                sample = sample.copy()
                pixels = sample.load()
                for row in range(sample.height):
                    for col in range(sample.width):
                        if (row + col) % 4 == 0:
                            pixels[col, row] = 0
            image.paste(color, (x, y, x + sample.width, y + sample.height), sample)
    return Screen(Frame(image), None)


class DyingResponseTests(unittest.TestCase):
    def setUp(self):
        self.locators = load_locators({
            "north_dying": {"dying_response": {"seat_roi": seat_roi((960, 169))}},
            "right_dying": {"dying_response": {"seat_roi": seat_roi((1782, 376))}},
        }, DATA)

    def test_combines_shared_prompt_with_explicit_seat(self):
        for shift in (-128, 0, 45):
            with self.subTest(shift=shift):
                screen = make_screen(shift=shift)
                self.assertTrue(screen.match(self.locators["north_dying"]))
                self.assertFalse(screen.match(self.locators["right_dying"]))

    def test_requires_battle_countdown_both_words_and_seat_mark(self):
        for missing in ("red_bar", "peach", "danger", "need", "seat"):
            with self.subTest(missing=missing):
                screen = make_screen(**{missing: False})
                self.assertFalse(screen.match(self.locators["north_dying"]))

    def test_tolerates_missing_strokes_in_need_only(self):
        screen = make_screen(faded_need=True)
        self.assertTrue(screen.match(self.locators["north_dying"]))
        self.assertFalse(make_screen(faded_need=True, danger=False).match(self.locators["north_dying"]))

    def test_loader_rejects_ambiguous_and_invalid_seat_windows(self):
        for locator in (
            {"dying_response": {}},
            {"dying_response": {"seat_roi": [0, 0, 1, 1]}},
            {"dying_response": {"seat_roi": [None, 0, .3, .4]}},
            {"dying_response": {"seat_roi": seat_roi((960, 169)), "count": 1}},
            {"dying_response": {"seat_roi": seat_roi((960, 169))}, "template": "unused"},
        ):
            with self.subTest(locator=locator), self.assertRaisesRegex(ValueError, "bad_dying"):
                load_locators({"bad_dying": locator}, DATA)
