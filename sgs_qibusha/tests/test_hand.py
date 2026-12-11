"""验证手牌可在换槽后定位，并且不会合并不同牌或同牌两张。"""

from pathlib import Path
import unittest

from PIL import Image, ImageDraw

from qibusha.hand import CARD_LABEL, LABEL_SIZE, card_label, locate_guanxing_card, locate_hand_card, same_card_identity
from qibusha.vision import Frame
from tools.compile_trace import _expand_steps


def label(rank_line=9, face_line=64):
    image = Image.new("RGB", LABEL_SIZE, (245, 230, 200))
    draw = ImageDraw.Draw(image)
    draw.rectangle((rank_line, 8, rank_line + 9, 35), fill=(20, 20, 20))
    draw.ellipse((7, 39, 22, 57), fill=(20, 20, 20))
    draw.rectangle((face_line, 20, face_line + 30, 59), fill=(20, 20, 20))
    return image


class HandTests(unittest.TestCase):
    def test_card_identity_ignores_card_theme_and_checks_each_glyph(self):
        folder = Path(__file__).resolve().parents[1] / "data/ui/hand"
        expected = Frame.open(folder / "card_duel_diamond_a.png").image
        recolored = expected.point([min(channel, 238) for channel in range(256)]
                                  + [max(0, channel - 20) for channel in range(256)]
                                  + [max(0, channel - 40) for channel in range(256)])
        board = Image.new("RGB", (1920, 1080), (60, 49, 38))
        board.paste(recolored, (332, 826))
        self.assertTrue(same_card_identity(expected, recolored))
        self.assertEqual(locate_hand_card(Frame(board), expected, "ready", slot_hint=328, only_hint=True),
                         ((392, 944),))
        for other, box in (("card_wine_diamond_9.png", (0, 0, 30, 34)),
                           ("card_archers_heart_a.png", (0, 34, 30, 65)),
                           ("card_duel_club_a.png", (0, 34, 30, 65)),
                           ("card_slash_diamond_6.png", (32, 0, 151, 82))):
            wrong = recolored.copy()
            wrong.paste(Frame.open(folder / other).image.crop(box), box[:2])
            self.assertFalse(same_card_identity(expected, wrong), other)
        club = Frame.open(folder / "card_duel_club_a.png").image
        spade = club.copy()
        spade.paste(Frame.open(folder / "card_ancient_blade_spade_a.png").image.crop((0, 34, 30, 65)), (0, 34))
        self.assertFalse(same_card_identity(club, spade))

    def test_recorded_slot_miss_still_finds_the_card_in_a_different_slot(self):
        screen = Image.new("RGB", (1920, 1080), (83, 68, 53))
        expected = label()
        screen.paste(label(rank_line=20), (143, 826))
        screen.paste(expected, (332, 826))
        self.assertEqual(locate_hand_card(Frame(screen), expected, "ready", slot_hint=139), ((398, 944),))
        self.assertEqual(locate_hand_card(Frame(screen), expected, "ready", slot_hint=139, only_hint=True), ())

    def test_precomputed_slot_accepts_visible_face_under_overlap(self):
        screen = Image.new("RGB", (1920, 1080), (83, 68, 53))
        expected = label()
        left, top, _, _ = CARD_LABEL
        x, y = 912, 819
        screen.paste(expected, (x + left, y + top))
        ImageDraw.Draw(screen).rectangle((x + 116, y, x + 153, y + 90), fill=(20, 20, 20))
        self.assertEqual(
            locate_hand_card(Frame(screen), expected, "ready", compatible=True, slot_hint=x),
            ((976, 944),),
        )

    def test_suit_only_accepts_another_rank_of_same_card(self):
        screen = Image.new("RGB", (1920, 1080), (83, 68, 53))
        expected = label()
        alternate = expected.copy()
        draw = ImageDraw.Draw(alternate)
        draw.rectangle((0, 0, 29, 27), fill=(245, 230, 200))
        draw.rectangle((1, 1, 25, 24), fill=(180, 0, 0))
        screen.paste(alternate, (143, 826))
        frame = Frame(screen)
        self.assertEqual(locate_hand_card(frame, expected, "ready"), ())
        self.assertEqual(locate_hand_card(frame, expected, "ready", suit_only=True), ((209, 944),))

    def test_visible_face_finds_moved_overlapped_card_without_accepting_wrong_rank(self):
        screen = Image.new("RGB", (1920, 1080), (83, 68, 53))
        expected = label()
        start = 711
        for x, card in ((139, label(rank_line=20)), (start, expected)):
            screen.paste(card, (x + 4, 826))
            ImageDraw.Draw(screen).rectangle((x + 116, 819, x + 154, 910), fill=(20, 20, 20))
        frame = Frame(screen)
        self.assertEqual(locate_hand_card(frame, expected, "ready", slot_hint=139), ())
        self.assertEqual(locate_hand_card(frame, expected, "ready", slot_hint=139, visible_face=True,
                                          rank_limit=0.022), ((781, 944),))

    def test_hand_matches_card_rank_type_and_lift_state_at_moved_slot(self):
        screen = Image.new("RGB", (1920, 1080), (83, 68, 53))
        px, py, _, _ = CARD_LABEL
        expected = label()
        for x, y, card in ((139, 819, label(rank_line=20)), (328, 819, label(face_line=106)), (517, 802, expected)):
            screen.paste(card, (x + px, y + py))
        frame = Frame(screen)
        self.assertEqual(locate_hand_card(frame, expected, "ready"), ())
        self.assertEqual(locate_hand_card(frame, expected, "raised"), ((587, 927),))
        self.assertEqual(card_label(screen, (517, 802)).tobytes(), expected.tobytes())

    def test_auto_raised_response_matches_both_observed_heights(self):
        px, py, _, _ = CARD_LABEL
        expected = label()
        for top in (786, 801):
            with self.subTest(top=top):
                screen = Image.new("RGB", (1920, 1080), (83, 68, 53))
                screen.paste(expected, (139 + px, top + py))
                frame = Frame(screen)
                self.assertEqual(locate_hand_card(frame, expected, "auto_raised"), ((209, top + 125),))
                self.assertEqual(locate_hand_card(frame, expected, "ready"), ())

    def test_identical_cards_at_distinct_positions_remain_ambiguous(self):
        screen = Image.new("RGB", (1920, 1080), (83, 68, 53))
        px, py, _, _ = CARD_LABEL
        expected = label()
        for x in (139, 328):
            screen.paste(expected, (x + px, 819 + py))
        self.assertEqual(locate_hand_card(Frame(screen), expected, "ready"), ((209, 944), (398, 944)))

    def test_full_row_search_preserves_matches_at_band_rounding_boundary(self):
        expected = label()
        actual = expected.copy()
        expected_draw, actual_draw = ImageDraw.Draw(expected), ImageDraw.Draw(actual)
        # 每组四行的亮度差是 29.25，整数平均后变成 30，超过 0.115 的精确阈值。
        for y in range(64):
            expected_draw.line((0, y, 29, y), fill=(109 + (y % 4 >= 2),) * 3)
            actual_draw.line((0, y, 29, y), fill=(80 + (y % 4 == 3),) * 3)
        screen = Image.new("RGB", (1920, 1080), (83, 68, 53))
        px, py, _, _ = CARD_LABEL
        for x in (139, 328):
            screen.paste(actual, (x + px, 819 + py))
        self.assertEqual(locate_hand_card(Frame(screen), expected, "ready", rank_limit=0.115),
                         ((209, 944), (398, 944)))

    def test_disabled_cards_match_only_the_dimmed_copy(self):
        screen = Image.new("RGB", (1920, 1080), (83, 68, 53))
        px, py, _, _ = CARD_LABEL
        expected = label()
        dimming = [level // 2 for level in range(256)] * 3
        screen.paste(expected, (139 + px, 819 + py))
        screen.paste(expected.point(dimming), (328 + px, 819 + py))
        screen.paste(label(rank_line=20).point(dimming), (517 + px, 819 + py))
        frame = Frame(screen)
        self.assertEqual(locate_hand_card(frame, expected, "ready"), ((209, 944),))
        self.assertEqual(locate_hand_card(frame, expected, "disabled"), ((398, 944),))

    def test_guanxing_checks_row_and_column_with_the_same_card_sample(self):
        screen = Image.new("RGB", (1920, 1080), (83, 68, 53))
        px, py, _, _ = CARD_LABEL
        expected = label()
        screen.paste(label(rank_line=20), (544 + px, 184 + py))
        screen.paste(expected, (754 + px, 458 + py))
        frame = Frame(screen)
        slot = {"columns": 4, "row": "bottom", "column": 2}
        self.assertEqual(locate_guanxing_card(frame, expected, slot), ((845, 584),))
        self.assertEqual(locate_guanxing_card(frame, expected, {**slot, "row": "top"}), ())
        self.assertEqual(locate_guanxing_card(frame, expected, {**slot, "row": "top", "column": 1}), ())

    def test_compiler_requires_selected_target_state_before_confirming(self):
        play = {
            "label": "对典韦出梅花3杀",
            "play_card": "club3",
            "images": ["ready.png", "raised.png", "selected.png"],
            "target": {"tap": [1790, 395], "expect": ["actor"], "selected": ["actor_selected"]},
            "selected_context": ["choose_target"],
        }
        steps = list(_expand_steps([play]))
        self.assertEqual([step["image"] for step in steps], play["images"])
        self.assertIn("battle_disabled_confirm", steps[1]["expect"])
        self.assertIn("actor", steps[1]["expect"])
        self.assertEqual(steps[2]["tap"], "battle_active_confirm")
        self.assertIn("actor_selected", steps[2]["expect"])
        self.assertIn("choose_target", steps[2]["expect"])
