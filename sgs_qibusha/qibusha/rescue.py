"""从红条字形和指定座位的救我标记核对求桃状态。"""

from functools import lru_cache

from PIL import Image, ImageChops

from .vision import Frame


_NATIVE = (1920, 1080)
_PROMPT_BOXES = ((740, 766, 1270, 808), (612, 766, 1142, 808))
_SEAT_SIZE = (54, 94)
_SEAT_LIMIT = (112, 144)
_CYAN_LIMIT = .24
_PALE_LIMIT = .23
_NEED_LIMIT = .28
_SEAT_DISTANCE_LIMIT = .49


def validate_seat_roi(roi):
    """要求给出只覆盖一个座位的局部归一化区域。"""
    if (not isinstance(roi, (list, tuple)) or len(roi) != 4
            or any(type(value) not in (float, int) for value in roi)):
        raise ValueError("求桃定位需要指定座位的四个归一化坐标")
    x1, y1, x2, y2 = roi
    width = round(x2 * _NATIVE[0]) - round(x1 * _NATIVE[0]) if 0 <= x1 < x2 <= 1 else 0
    height = round(y2 * _NATIVE[1]) - round(y1 * _NATIVE[1]) if 0 <= y1 < y2 <= 1 else 0
    if not (_SEAT_SIZE[0] <= width <= _SEAT_LIMIT[0] and _SEAT_SIZE[1] <= height <= _SEAT_LIMIT[1]):
        raise ValueError("求桃定位区域应覆盖指定座位的救我标记，尺寸以1920×1080计为54–112×94–144")


@lru_cache(maxsize=4)
def load_dying_patterns(directory):
    # 资源只含官服第91关的二值字形。角色名、原画和红条背景未纳入。
    sheet = Frame.open(directory / "ui/dying_response.png").image.convert("L")
    return (
        sheet.crop((0, 0, 41, 31)),      # 桃
        sheet.crop((0, 31, 163, 55)),    # 生命危急
        sheet.crop((0, 55, 80, 79)),     # 需要
        sheet.crop((0, 79, 54, 173)),    # 救我
    )


def _native_crop(frame, box):
    width, height = frame.size
    pixels = tuple(round(value * actual / native) for value, actual, native in zip(
        box, (width, height, width, height), (*_NATIVE, *_NATIVE),
    ))
    patch = frame.image.crop(pixels)
    size = (box[2] - box[0], box[3] - box[1])
    return patch if patch.size == size else patch.resize(size, Image.Resampling.BILINEAR)


def _minimum(channel, level):
    return channel.point([0] * level + [255] * (256 - level))


def _pale_text(patch):
    red, green, blue = patch.split()
    muted = ImageChops.difference(red, green).point([255] * 47 + [0] * 209)
    return ImageChops.darker(muted, ImageChops.darker(_minimum(green, 153), _minimum(blue, 135)))


def _seat_text(patch):
    red, green, blue = patch.split()
    return ImageChops.darker(_minimum(red, 202), ImageChops.darker(_minimum(green, 145), _minimum(blue, 107)))


def _glyph_distance(sample, actual):
    union = ImageChops.lighter(sample, actual).histogram()[255]
    return ImageChops.difference(sample, actual).histogram()[255] / union if union else 1


def _glyph_at(mask, sample, left, top):
    return _glyph_distance(sample, mask.crop((left, top, left + sample.width, top + sample.height)))


def dying_prompt(frame, patterns, cyan_text_mask):
    """核对常规和左移出牌布局中的求桃字形。"""
    return any(_dying_prompt_in_box(frame, box, patterns, cyan_text_mask) for box in _PROMPT_BOXES)


def _dying_prompt_in_box(frame, box, patterns, cyan_text_mask):
    peach, danger, need, _ = patterns
    patch = _native_crop(frame, box)
    cyan = cyan_text_mask(patch.crop((355, 0, 530, 41)))
    if not cyan.getbbox():
        return False
    pale = _pale_text(patch)
    # 非原生尺寸的细笔画经过插值。用官服正反例的缩放样本另行校验容差。
    cyan_limit, pale_limit, need_limit = (
        (_CYAN_LIMIT, _PALE_LIMIT, _NEED_LIMIT) if frame.size == _NATIVE else (.28, .56, .56)
    )
    for y in range(-2, 3):
        for x in range(-37, 87):
            if _glyph_at(cyan, peach, 40 + x, 6 + y) > cyan_limit:
                continue
            # 数字和相邻字的宽度会改变短语相对「桃」的位置。
            has_danger = any(_glyph_at(pale, danger, 46 + x + offset, 10 + y) <= pale_limit
                             for offset in range(-9, 10))
            # 倒计时与字形重叠时，「需要」比前面的「生命危急」更容易掉细笔画。
            if has_danger and any(_glyph_at(pale, need, 256 + x + offset, 10 + y) <= need_limit
                                  for offset in range(-9, 10)):
                return True
    return False


def dying_seat(frame, roi, patterns):
    """在配方明确指定的一个局部区域识别救我，且不借用相邻座位。"""
    sample = patterns[-1]
    box = tuple(round(value * dimension) for value, dimension in zip(roi, (*_NATIVE, *_NATIVE)))
    mask = _seat_text(_native_crop(frame, box))
    width, height = mask.size
    return any(_glyph_at(mask, sample, x, y) <= _SEAT_DISTANCE_LIMIT
               for y in range(height - sample.height + 1) for x in range(width - sample.width + 1))
