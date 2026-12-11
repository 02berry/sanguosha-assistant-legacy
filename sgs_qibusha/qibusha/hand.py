"""在不同手牌槽位中核对牌面、花色与点数。"""

from __future__ import annotations

from functools import lru_cache
from math import ceil
from pathlib import Path

from PIL import Image, ImageChops, ImageFilter, ImageStat


TABLE_SIZE = (1920, 1080)
CARD_LABEL = (4, 7, 155, 89)
LABEL_SIZE = (151, 82)
RANK_BOX = (0, 0, 30, 64)
SUIT_BOX = (0, 28, 30, 64)
FACE_BOX = (32, 0, 151, 82)
VISIBLE_FACE_BOX = (32, 0, 108, 82)
IDENTITY_RANK = (1, 0, 30, 34)
IDENTITY_SUIT = (1, 34, 30, 65)
INK_RED = [0] * 48 + [255] * 208
INK_DARK = [255] * 96 + [0] * 160
INK_BINARY = [0] * 128 + [255] * 128
FLAT_ROWS = (817, 818, 819, 820, 821)
RAISED_ROWS = (800, 801, 802, 803, 804)
TOPS = {
    "ready": FLAT_ROWS, "disabled": FLAT_ROWS, "raised": RAISED_ROWS,
    # 实测决斗响应自动选牌时，同一张牌可能出现在两个抬高位置。
    "auto_raised": RAISED_ROWS + (784, 785, 786, 787, 788),
}
DISABLED_COLORS = [level // 2 for level in range(256)] * 3
HAND_SPANS = {"standard": 1030, "compact": 960, "span_912": 912, "narrow": 884}
MAX_HAND_CARDS = 20


def _hand_stride(count, layout):
    if type(count) is not int or not 1 <= count <= MAX_HAND_CARDS:
        raise ValueError("手牌数超出范围")
    if not isinstance(layout, str) or layout not in HAND_SPANS:
        raise ValueError(f"未知手牌布局 {layout}")
    return min(188.7, HAND_SPANS[layout] / max(count - 1, 1))


def hand_slot_points(count, layout="standard"):
    """为当前手牌数建立从左到右的全部固定触屏点。"""
    stride = _hand_stride(count, layout)
    offset = min(70, stride / 2)
    return tuple((round(139 + slot * stride + offset), 945) for slot in range(count))


def hand_slot_point(count, slot, layout="standard"):
    """按当前手牌数 b 取槽位表，再选从左数第 a 项。"""
    points = hand_slot_points(count, layout)
    if type(slot) is not int or not 1 <= slot <= count:
        raise ValueError("手牌槽位超出范围")
    return points[slot - 1]


def hand_slot_origin(count, slot, layout="standard"):
    """给局部牌头校验提供当前槽位的左缘。"""
    stride = _hand_stride(count, layout)
    if type(slot) is not int or not 1 <= slot <= count:
        raise ValueError("手牌槽位超出范围")
    return round(139 + (slot - 1) * stride)


def ready_hand_slot(frame, count, slot, layout="standard"):
    """在预定槽位寻找可用卡的顶边和左边，避免用背景亮斑代替槽位。"""
    return _flat_hand_slot(frame, count, slot, layout, dimmed=False)


def dimmed_hand_slot(frame, count, slot, layout="standard"):
    """检测清晰的灰暗平放牌。缺少完整边界时仍留给局部校验。"""
    return _flat_hand_slot(frame, count, slot, layout, dimmed=True)


def _flat_hand_slot(frame, count, slot, layout, *, dimmed):
    origin = hand_slot_origin(count, slot, layout)
    width, height = frame.size
    pixels = frame.image.load()

    def color(x, y):
        return pixels[round(x * width / 1920), round(y * height / 1080)]

    def paper(rgb):
        r, g, b = rgb
        if dimmed:
            return 82 <= r <= 118 and 72 <= g <= 111 and 3 < r - b < 35 and g >= b - 2
        return r >= 150 and g >= 131 and 6 < r - b < 66 and g >= b - 4

    columns = range(origin + 12, origin + 39, 2)
    contrast = 12 if dimmed else 25
    for top in range(817, 827):
        if sum(paper(color(x, top)) and color(x, top)[0] - color(x, top - 6)[0] >= contrast
               for x in columns) >= 10:
            break
    else:
        return False
    # 相邻已抬牌可能用亮黄框盖住左边背景，仍须同时看见本槽的牌顶与边界。
    edge = 0
    for y in range(827, 876, 3):
        inside = color(origin + 7, y)
        outside = color(origin - 2, y)
        against_gold = outside[0] >= 200 and outside[1] >= 140 and outside[1] - outside[2] >= 95
        if dimmed:
            edge += paper(inside) and inside[0] - outside[0] >= contrast
        elif inside[0] >= 150 and (inside[0] - outside[0] >= contrast
                                  or (against_gold and inside[2] - outside[2] >= 30)):
            edge += 1
    if edge >= 5:
        return True
    if dimmed or _hand_stride(count, layout) >= _hand_stride(2, layout):
        return False
    # 手牌互相遮住外侧背景时，检查本槽的连续暗边。
    for border in range(origin - 1, origin + 3):
        if sum(paper(color(origin + 7, y)) and color(origin + 7, y)[0] - color(border, y)[0] >= 24
               for y in range(842, 920, 3)) >= 15:
            return True
    return False


def raised_hand_origin(count, slot, layout, group_start):
    """连续抬牌时，前一张牌展开只将相邻槽右推一次。"""
    origin = hand_slot_origin(count, slot, layout)
    if slot == group_start:
        return origin
    return round(origin + _hand_stride(2, layout) - _hand_stride(count, layout))


def raised_hand_slot(frame, count, slot, layout="standard", *, group_start=None):
    """在指定槽位核对抬起后露出的黄下沿，以及这张牌自己的黄左沿。"""
    origin = (hand_slot_origin(count, slot, layout) if group_start is None
              else raised_hand_origin(count, slot, layout, group_start))
    width, height = frame.size
    left, right = (round(x * width / 1920) for x in (origin + 9, origin + 44))

    def gold_edge(band, coverage):
        pixels = band.load()
        steady = 0
        for y in range(band.height):
            yellow = sum(r >= 180 and g >= 145 and r - b >= 60 and g - b >= 45
                         for r, g, b in (pixels[x, y] for x in range(band.width)))
            steady = steady + 1 if yellow >= band.width * coverage else 0
            if steady == 2:
                return True
        return False

    def hand_band(top, bottom):
        return frame.image.crop((left, round(top * height / 1080), right, round(bottom * height / 1080)))

    # 紧凑手牌抬起时会铺开，相邻槽也可能看见它的黄上沿和黄下沿。
    # 左沿用于确定是哪一槽，下沿在抬起后的高度出现；上沿可能被操作提示遮住。
    if not gold_edge(hand_band(1030, 1071), .75):
        return False
    side = frame.image.crop((round((origin - 9) * width / 1920), round(825 * height / 1080),
                             round((origin + 8) * width / 1920), round(940 * height / 1080)))
    return gold_edge(side.transpose(Image.Transpose.TRANSPOSE), .6)


def _hand_columns(span):
    # 六张以内槽距固定，更多手牌由当前桌面的可用宽度决定。
    positions = {139}
    for count in range(2, MAX_HAND_CARDS + 1):
        step = min(188.7, span / (count - 1))
        positions.update(round(139 + i * step) for i in range(count))
    return tuple(sorted({x + dx for x in positions for dx in (-2, -1, 0, 1, 2)}))


COLUMNS = _hand_columns(HAND_SPANS["standard"])
COMPATIBLE_COLUMNS = tuple(sorted(set(COLUMNS) | set(_hand_columns(HAND_SPANS["compact"]))))
LABEL_FILTER = ImageFilter.GaussianBlur(2)


def _distance(sample, other):
    return sum(ImageStat.Stat(ImageChops.difference(sample, other)).mean) / 765


def card_label(image, origin):
    """按手牌边框左上角裁出完整的牌名、点数与花色。"""
    x, y = origin
    left, top, right, bottom = CARD_LABEL
    return image.crop((x + left, y + top, x + right, y + bottom)).convert("RGB")


def _ink_shape(image, box):
    # 三种底板共享字形。保留红色油墨和深色笔画，丢弃亮底纹、金属边框和纸色。
    image = image.crop(box)
    red, green, _ = image.split()
    chroma = ImageChops.subtract(red, green).point(INK_RED)
    dark = image.convert("L").point(INK_DARK)
    mask = ImageChops.lighter(chroma, dark)
    bounds = mask.getbbox()
    count = mask.histogram()[255]
    if not bounds or count < 25 or count > mask.width * mask.height * .72:
        return None
    ink = mask.crop(bounds)
    normalized = ink.resize((40, 32), Image.Resampling.BILINEAR).point(INK_BINARY)
    return normalized, chroma.histogram()[255] > count / 2, ink.size


def _identity_parts(label, visible_face):
    return (_ink_shape(label, box) for box in (
        IDENTITY_RANK, IDENTITY_SUIT, (34, 1, 108 if visible_face else 146, 66),
    ))


def _ink_distance(first, second):
    intersection = ImageChops.darker(first, second).histogram()[255]
    union = ImageChops.lighter(first, second).histogram()[255]
    return 1 - intersection / union if union else 1


@lru_cache(maxsize=1)
def _suit_shapes():
    # 手游图集 pokercolor0–3 的透明字形，依次为红桃、方块、黑桃、梅花。
    path = Path(__file__).resolve().parents[1] / "data/ui/card_suit_shapes.png"
    with Image.open(path) as image:
        sheet = image.convert("L")
    return tuple(sheet.crop((x, 0, x + 40, 32)) for x in range(0, 160, 40))


def _suit_kind(shape, red):
    choices = (0, 1) if red else (2, 3)
    sprites = _suit_shapes()
    (best, kind), (other, _) = sorted((_ink_distance(shape, sprites[k]), k) for k in choices)
    return kind if best <= .19 and other - best >= .015 else None


def _same_ink_parts(expected, actual):
    for part, (first, second, limit) in enumerate(zip(expected, actual, (.23, .20, .34), strict=True)):
        if not first or not second or first[1] != second[1]:
            return False
        image, _, (width, height) = first
        candidate, _, (other_width, other_height) = second
        if abs(width - other_width) > max(4, width * .19) or abs(height - other_height) > max(4, height * .19):
            return False
        if _ink_distance(image, candidate) > limit:
            return False
        if part == 1:
            suit = _suit_kind(image, first[1])
            if suit is None or suit != _suit_kind(candidate, second[1]):
                return False
    return True


def same_card_identity(expected, actual, *, visible_face=False):
    """核对点数、花色、牌名的笔画，忽略标准、金色与黑金底板的差异。"""
    return _same_ink_parts(_identity_parts(expected, visible_face), _identity_parts(actual, visible_face))


def _match_cards(frame, label, columns, rows, rank_limit, face_limit, *,
                 compatible=False, face_box=FACE_BOX, rank_box=RANK_BOX):
    board = frame.image
    if board.size != TABLE_SIZE:
        board = board.resize(TABLE_SIZE)
    expected_rank = label.crop(rank_box)
    expected_face = label.crop(face_box)
    raw_rank_limit = 0.105 if compatible else rank_limit
    prefilter = len(columns) > 100
    if prefilter:
        rank_width = expected_rank.width
        expected_total = sum(expected_rank.resize((rank_width, 1), Image.Resampling.BOX).tobytes())
        # 总亮度差是逐像素差值的下界。两次整数平均各放宽每列三个通道的舍入误差。
        total_limit = (raw_rank_limit * 765 + 6) * rank_width
        # 逐列对每四行取平均，压缩后的绝对差仍是精确距离的下界（忽略舍入时）。
        # 两张图各有最多半个亮度级的舍入误差，每组 RGB 像素预留三个亮度级。
        rank_bands = expected_rank.height // 4
        expected_bands = expected_rank.resize((rank_width, rank_bands), Image.Resampling.BOX)
        band_limit = ceil((raw_rank_limit * 765 + 3) * rank_width * rank_bands)
    if compatible:
        rank_shape = expected_rank.filter(LABEL_FILTER)
        face_shape = expected_face.filter(LABEL_FILTER)
    px, py, _, _ = CARD_LABEL
    rank_left, rank_top, rank_right, rank_bottom = rank_box
    matches = []
    for y in rows:
        rank_y = y + py
        if prefilter:
            line = board.crop((0, rank_y + rank_top, board.width, rank_y + rank_bottom))
            totals = line.resize((board.width, 1), Image.Resampling.BOX).tobytes()
            bands = line.resize((board.width, rank_bands), Image.Resampling.BOX)
        for x in columns:
            left, top = x + px, y + py
            if prefilter:
                offset = (left + rank_left) * 3
                if abs(sum(totals[offset:offset + rank_width * 3]) - expected_total) > total_limit:
                    continue
                candidate_bands = bands.crop((left + rank_left, 0, left + rank_right, rank_bands))
                if sum(ImageChops.difference(expected_bands, candidate_bands).tobytes()) > band_limit:
                    continue
            rank = board.crop((left + rank_left, top + rank_top, left + rank_right, top + rank_bottom))
            rank_score = _distance(expected_rank, rank)
            if rank_score > raw_rank_limit:
                continue
            if compatible and _distance(rank_shape, rank.filter(LABEL_FILTER)) > rank_limit:
                continue
            face = board.crop((left + face_box[0], top, left + face_box[2], top + face_box[3]))
            face_score = _distance(expected_face, face)
            if compatible:
                face_score = _distance(face_shape, face.filter(LABEL_FILTER))
            if face_score <= face_limit:
                matches.append((rank_score + face_score, x, y))
    return sorted(matches)


def locate_hand_card(frame, label, state, *, rank_limit=0.037, face_limit=0.045,
                     compatible=False, slot_hint=None, suit_only=False, visible_face=False, hint_offset=64,
                     only_hint=False):
    """返回每张匹配的可见手牌中心，保留同牌多张时的歧义。"""
    if state == "disabled":
        # 客户端把当前不能使用的手牌亮度降为约一半。
        label = label.point(DISABLED_COLORS)
        rank_limit *= 0.65
        face_limit *= 0.65
    rank_box = SUIT_BOX if suit_only else RANK_BOX
    face_box = VISIBLE_FACE_BOX if visible_face else FACE_BOX
    if slot_hint is not None:
        # 固定卡槽没有几何信号时，先在记录的槽位核对局部牌头。
        columns = range(slot_hint - 4, slot_hint + 5)
        hinted = _match_cards(frame, label, columns, TOPS[state], rank_limit, face_limit,
                              face_box=face_box, rank_box=rank_box)
        if not hinted and compatible and state != "disabled":
            hinted = _match_cards(frame, label, columns, TOPS[state], 0.046, 0.033,
                                  compatible=True, face_box=VISIBLE_FACE_BOX, rank_box=rank_box)
        if not hinted and state != "disabled" and not suit_only:
            board = frame.image if frame.size == TABLE_SIZE else frame.image.resize(TABLE_SIZE)
            # 卡槽内的重叠只露出牌名左部时，使用这个步骤已校准的有效宽度。
            expected = tuple(_identity_parts(label, visible_face))
            for y in TOPS[state]:
                found = next((x for x in columns if _same_ink_parts(
                    expected, _identity_parts(card_label(board, (x, y)), visible_face))), None)
                if found is not None:
                    hinted = [(0, found, y)]
                    break
        if hinted:
            _, _, y = hinted[0]
            return (frame.point(((slot_hint + hint_offset) / 1920, (y + 125) / 1080)),)
        if only_hint:
            return ()
    matches = _match_cards(frame, label, COLUMNS, TOPS[state], rank_limit, face_limit,
                           face_box=face_box, rank_box=rank_box)
    used_compatible = compatible and not matches and state != "disabled"
    if used_compatible:
        # 轻微软化录像字形，仍分别核对点数花色和牌名。只有精确模板失配才走这条分支。
        matches = _match_cards(frame, label, COMPATIBLE_COLUMNS, TOPS[state], 0.046, 0.033,
                               compatible=True, face_box=face_box, rank_box=rank_box)
    points = []
    for _, x, y in matches:
        # 同一张牌可能在多个近邻裁剪处匹配，两个实际槽位之间至少相隔 70 px。
        if all(abs(x - earlier_x) > 18 for earlier_x, _ in points):
            points.append((x, y))
    click_offset = 53 if used_compatible else 70
    return tuple(frame.point(((x + click_offset) / 1920, (y + 125) / 1080)) for x, y in sorted(points))


def valid_guanxing_slot(slot):
    if not isinstance(slot, dict) or set(slot) != {"columns", "row", "column"}:
        return False
    columns, row, column = slot["columns"], slot["row"], slot["column"]
    return (
        type(columns) is int and type(column) is int
        and 1 <= column <= columns <= 7 and row in ("top", "bottom")
    )


def locate_guanxing_card(frame, label, slot, *, rank_limit=0.037, face_limit=0.045):
    """牌堆顶和牌堆底共享列宽，列数取决于观星展示的总牌数。"""
    origin_x = 859 + 105 * (2 * slot["column"] - slot["columns"] - 1)
    origin_y = 184 if slot["row"] == "top" else 458
    matches = _match_cards(
        frame, label, range(origin_x - 4, origin_x + 5), range(origin_y - 3, origin_y + 4),
        rank_limit, face_limit,
    )
    if not matches:
        return ()
    _, x, y = matches[0]
    return (frame.point(((x + 91) / 1920, (y + 126) / 1080)),)
