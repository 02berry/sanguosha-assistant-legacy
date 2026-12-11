"""识别普通耕地六类种子、即时库存和播种后的实况信息。"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from farm_inventory import _read_flat


_SEEDS = ("wheat", "rice", "soy", "cane", "corn", "pumpkin")
_SEED_X = (253, 344, 435, 526, 617, 707)
_ASSETS = Path(__file__).resolve().parent / "assets" / "vision"
_NATIVE_TITLES = {"cane": "甘蔗", "corn": "玉米"}
_CORN_FOLIAGE = ((34, 97, 84), (53, 255, 239))
_GROWTH_COLORS = {
    "rice": ((73, 80, 115), (103, 255, 255)),
    "soy": ((27, 105, 88), (56, 255, 218)),
    "cane": ((55, 135, 85), (68, 255, 215)),
    "pumpkin": ((34, 93, 111), (73, 255, 240)),
}


@dataclass(frozen=True)
class CropDetail:
    crop: str
    amount: int | None
    max_amount: int | None
    seconds: int


@lru_cache(maxsize=35)
def _template(name, *, gray=False):
    path = _ASSETS / f"rotation_{name}.png"
    if not path.is_file():
        return None
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)


def _find(frame, image, rect):
    if image is None:
        return None
    x, y, ex, ey = rect
    area = frame[y:ey, x:ex]
    if min(area.shape[:2]) <= 0 or any(n > m for n, m in zip(image.shape[:2], area.shape[:2])):
        return None
    scores = cv2.matchTemplate(area, image, cv2.TM_CCOEFF_NORMED)
    _, quality, _, (dx, dy) = cv2.minMaxLoc(scores)
    return quality, (x + dx, y + dy, x + dx + image.shape[1], y + dy + image.shape[0])


def seed_controls(frame):
    if frame is None or frame.shape[:2] != (540, 960):
        return {}
    result, missing = {}, []
    for name, x in zip(_SEEDS, _SEED_X):
        match = _find(frame, _template(f"seed_{name}"), (x - 42, 417, x + 42, 483))
        if match is None or match[0] < .94:
            missing.append((name, x))
            continue
        left, top, right, bottom = match[1]
        result[name] = ((left + right) // 2, (top + bottom) // 2)
    if len(missing) > 1:
        return {}
    if missing:
        from farm_native_raster import find_sprite

        name, x = missing[0]
        native = find_sprite(frame, f"seed_{name}", (x-37, 415, x+38, 486),
                             (.60, .625, .65, .675, .70), .79)
        if native is None or abs(native[1][0] - x) > 9 or abs(native[1][1] - 451) > 9:
            return {}
        result[name] = native[1]
    return result


def seed_inventory(frame):
    if not seed_controls(frame):
        return {}
    result = {}
    marker = _template("stock_marker")
    for name, x in zip(_SEEDS, _SEED_X):
        found = _find(frame, marker, (x - 31, 490, x + 12, 509))
        if found is None or found[0] < 0.93:
            result[name] = None
            continue
        left = found[1][2] + 2
        digits = np.clip((232 - frame[491:508, left:x + 34, 1].astype(np.float32)) / 97, 0, 1)
        result[name] = _read_flat(digits, max_length=4, style="seed")
    return result


def seed_stock_digit_regions(frame, crops):
    marker = _template("stock_marker")
    for name, x in zip(_SEEDS, _SEED_X):
        if name in crops:
            found = _find(frame, marker, (x - 31, 490, x + 12, 509))
            if found is not None and found[0] >= .93:
                yield name, (found[1][2] + 2, 490, x + 34, 509)


def _timer_mask(frame, *, floor=90):
    patch = frame[304:329, 425:557]
    blue, green, red = (part.astype(np.float32) for part in cv2.split(patch))
    mask = np.clip((blue - floor) / (170 - floor), 0, 1) * (red + 45 >= blue) * (green + 25 >= blue)
    return mask


def _timer_number(mask, start, stop, *, style="timer"):
    columns = np.flatnonzero((mask[:, start:stop] > .42).any(axis=0))
    if not len(columns):
        return None
    spans = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
    measured = []
    for span in spans:
        a, b = int(span[0]) + start, int(span[-1]) + start + 1
        rows = np.flatnonzero((mask[:, a:b] > .42).any(axis=1))
        if 3 <= b - a <= 13 and 8 <= rows[-1] - rows[0] + 1 <= 15:
            measured.append((a, b))
    if not measured:
        return None
    first, last = measured[-1]
    for previous, end in reversed(measured[:-1]):
        if first - end > 8:
            break
        first = previous
    if first <= 0 or last >= mask.shape[1]:
        return None
    return _read_flat(mask[:, first - 1:last + 1], max_length=2, style=style)


def _read_timer(frame, *, cane=False):
    mask = _timer_mask(frame)
    gray = (mask * 255).astype(np.uint8)
    anchors = []
    for name in ("hour", "minute", "second"):
        needle = _template(f"unit_{name}", gray=True)
        found = _find(gray, needle, (0, 0, gray.shape[1], gray.shape[0]))
        if found is not None and found[0] >= .79:
            box = found[1]
            anchors.append((name, box[0], box[2]))
    kinds = [name for name, _, _ in anchors]
    if kinds not in (["second"], ["minute"], ["minute", "second"], ["hour", "minute"],
                     ["hour", "minute", "second"]):
        return None
    # 甘蔗实拍的透明面板后有屋檐，底色会粘连字列。保留数字本身的固定高度和字间距。
    clean = _timer_mask(frame, floor=110) if cane else None
    previous = 0
    seconds = 0
    for name, left, right in anchors:
        begin = max(previous, left - (25 if cane else 31))
        if left - begin < 3:
            return None
        if cane:
            options = {_timer_number(clean[9:bottom], begin, left - 1, style="timer_cane")
                       for bottom in (19, 20)} - {None}
            number = options.pop() if len(options) == 1 else None
        else:
            number = _timer_number(mask, begin, left)
        limit = 48 if name == "hour" else 59
        if number is None or not 0 <= number <= limit:
            return None
        seconds += number * {"hour": 3600, "minute": 60, "second": 1}[name]
        previous = right + 1 if cane else right - 1
    return seconds if seconds > 0 else None


def _read_output(frame):
    title = _find(frame, _template("output_label"), (417, 273, 512, 297))
    line = _find(frame, _template("output_slash"), (474, 273, 554, 296))
    if title is None or line is None or min(title[0], line[0]) < .90:
        return None
    left, slash_start, slash_end = title[1][2], line[1][0], line[1][2]
    if slash_start - left < 3:
        return None
    quantity = np.clip((235 - frame[275:294, left:slash_start, 1].astype(np.float32)) / 105, 0, 1)
    maximum = np.clip((235 - frame[275:294, slash_end:548, 1].astype(np.float32)) / 105, 0, 1)
    produced = _read_flat(quantity, max_length=3)
    max_produced = _read_flat(maximum, max_length=3)
    if produced is None or max_produced is None or not 0 < produced <= max_produced:
        return None
    return produced, max_produced


def calibrated(crop):
    if _template(f"detail_{crop}") is not None:
        return True
    if crop not in _NATIVE_TITLES:
        return False
    from farm_native_ocr import available

    return available()


def crop_panel_visible(frame):
    clock = _find(frame, _template("clock"), (392, 298, 441, 334))
    return clock is not None and clock[0] >= .91


def crop_info_visible(frame, crop):
    if not crop_panel_visible(frame):
        return False
    template = _template(f"detail_{crop}")
    if template is not None:
        match = _find(frame, template, (414, 242, 546, 307))
        return match is not None and match[0] >= .93
    if crop not in _NATIVE_TITLES:
        return False
    label = _find(frame, _template("detail_pill"), (430, 276, 457, 308))
    if label is None or label[0] < .92:
        return False
    from farm_native_ocr import read_crop_title

    return read_crop_title(frame) == _NATIVE_TITLES[crop]


def crop_detail(frame, crop):
    if not crop_info_visible(frame, crop):
        return None
    output = _read_output(frame)
    seconds = _read_timer(frame, cane=crop == "cane")
    if seconds is None:
        return None
    amount, maximum = output if output is not None else (None, None)
    return CropDetail(crop, amount, maximum, seconds)


def _ground_hsv(frame, point):
    x, y = map(round, point)
    if not 18 <= x < 942 or not 12 <= y < 525:
        return None
    return cv2.cvtColor(frame[y - 8:y + 13, x - 17:x + 18], cv2.COLOR_BGR2HSV)


def is_rice_ground(frame, point, *, minimum=.12):
    patch = _ground_hsv(frame, point)
    if patch is None:
        return False
    water = cv2.inRange(patch, (73, 80, 115), (103, 255, 255))
    return np.count_nonzero(water) >= minimum * water.size


def is_rice_marker(frame, marker):
    x, y = marker
    return any(is_rice_ground(frame, (x, y + distance)) for distance in (24, 31, 37))


@lru_cache(maxsize=1)
def _corn_sprout_image():
    source = _ASSETS.parent / "native_raster" / "corn_field_young.png"
    return cv2.imdecode(np.fromfile(source, np.uint8), cv2.IMREAD_UNCHANGED) if source.is_file() else None


@lru_cache(maxsize=24)
def _corn_sprout_mask(factor):
    original = _corn_sprout_image()
    reduced = cv2.resize(original, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    hue = cv2.cvtColor(reduced[:, :, :3], cv2.COLOR_BGR2HSV)
    return ((cv2.inRange(hue, *_CORN_FOLIAGE) > 0) & (reduced[:, :, 3] >= 50)).astype(np.float32)


def _corn_sprout_score(frame, point, *, scale=2., hsv=None, dense=False):
    """原生玉米幼苗的四株叶片须集中在同一田格的落点。"""
    x, y = map(round, point)
    zoom = scale / 2
    if not .72 <= zoom <= 1.27 or _corn_sprout_image() is None:
        return 0.
    half, above, below = (round(n * zoom) for n in (58, 50, 24))
    if not (half <= x < frame.shape[1] - half and above <= y <= frame.shape[0] - below):
        return 0.
    patch = (hsv[y - above:y + below, x - half:x + half + 1] if hsv is not None else cv2.cvtColor(
        frame[y - above:y + below, x - half:x + half + 1], cv2.COLOR_BGR2HSV))
    foliage = (cv2.inRange(patch, *_CORN_FOLIAGE) > 0).astype(np.float32)
    if foliage.sum() < 350 * zoom * zoom:
        return 0.
    best = 0.
    for factor in (.96, 1., 1.04):
        template = _corn_sprout_mask(round(.555 * zoom * factor, 3))
        height, width = template.shape
        center_x = half - width / 2
        center_y = above - height / 2
        left, right = max(0, round(center_x - 6 * zoom)), round(center_x + 6 * zoom) + 1
        top, bottom = max(0, round(center_y - 20 * zoom)), round(center_y - 2 * zoom) + 1
        limits = np.s_[top:bottom, left:right]
        intersection = cv2.matchTemplate(foliage, template, cv2.TM_CCORR)[limits]
        if not intersection.size:
            continue
        if dense:
            # 密植时邻格叶片能伸进整块矩形。只核本株轮廓附近，并要求上下两半各有足够实拍叶片。
            margin = 2 * round(4 * zoom) + 1
            surround = cv2.dilate(template, np.ones((margin, margin), np.uint8))
            cover = cv2.matchTemplate(foliage, surround, cv2.TM_CCORR)[limits]
            upper = template.copy()
            upper[height // 2:] = 0
            upper_match = cv2.matchTemplate(foliage, upper, cv2.TM_CCORR)[limits]
            lower_match = np.maximum(0., intersection - upper_match)
            both = np.minimum(upper_match / upper.sum(), lower_match / (template.sum() - upper.sum()))
            precision = intersection / np.maximum(1., cover)
            value = np.where((both >= .75) & (precision >= .49), intersection / template.sum(), 0.)
        else:
            cover = cv2.matchTemplate(foliage, np.ones_like(template), cv2.TM_CCORR)[limits]
            value = intersection / np.maximum(1., template.sum() + cover - intersection)
        best = max(best, float(np.max(value)))
    return best


@lru_cache(maxsize=16)
def _corn_tall_template(factor):
    source = _ASSETS.parent / "native_raster" / "corn_field_tall.png"
    image = cv2.imdecode(np.fromfile(source, np.uint8), cv2.IMREAD_UNCHANGED) if source.is_file() else None
    if image is None:
        return None
    resized = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(resized[:, :, :3]), np.uint8(resized[:, :, 3] >= 185)


def _tall_corn_at(frame, point, scale):
    """只核对当前田格根部附近的玉米原生长株，透明背景不参与匹配。"""
    x, y = point
    zoom = scale / 2
    if not .72 <= zoom <= 1.27:
        return False
    travel = round(8 * zoom)
    for ratio in (.93, 1., 1.07):
        template = _corn_tall_template(round(.555 * zoom * ratio, 3))
        if template is None:
            return False
        sprite, mask = template
        height, width = mask.shape
        left = x - width // 2 - travel
        right = left + width + 2 * travel + 1
        top, bottom = y + round(zoom) - height + 1, y + round(24 * zoom)
        if not (0 <= left < right <= frame.shape[1] and 0 <= top < bottom <= frame.shape[0]):
            continue
        scores = cv2.matchTemplate(frame[top:bottom, left:right], sprite, cv2.TM_SQDIFF_NORMED, mask=mask)
        if cv2.minMaxLoc(scores)[0] <= .027:
            return True
    return False


def growing_crop(frame, point, *, scale=1.0, hsv=None, include_tall_corn=False):
    """以田格中心的水面或幼苗轮廓核对品种，证据不足时保留未知。"""
    x, y = map(round, point)
    left, top = x - round(14 * scale), y - round(12 * scale)
    right, bottom = x + round(14 * scale) + 1, y + round(6 * scale) + 1
    if not (0 <= left < right <= frame.shape[1] and 0 <= top < bottom <= frame.shape[0]):
        return None
    patch = hsv[top:bottom, left:right] if hsv is not None else cv2.cvtColor(
        frame[top:bottom, left:right], cv2.COLOR_BGR2HSV,
    )
    water = cv2.inRange(patch, *_GROWTH_COLORS["rice"])
    if cv2.countNonZero(water) >= .18 * water.size:
        seedlings = cv2.inRange(patch, (54, 102, 89), (77, 255, 230))
        if cv2.countNonZero(seedlings) >= .08 * seedlings.size:
            return "rice"
    if np.mean(cv2.inRange(patch, *_CORN_FOLIAGE) > 0) >= .105 and _corn_sprout_score(
            frame, point, scale=scale, hsv=hsv) >= .60:
        return "corn"

    # 南瓜幼苗的两大片叶在同一田心围绕短茎展开，和裸地边线及狭长麦苗分开。
    leaf = cv2.inRange(patch, (47, 95, 100), (55, 245, 217))
    num, _, stats, centroids = cv2.connectedComponentsWithStats(leaf, connectivity=8)
    if num <= 1:
        return None
    component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = stats[component, cv2.CC_STAT_AREA]
    width, height = stats[component, cv2.CC_STAT_WIDTH:cv2.CC_STAT_HEIGHT + 1]
    cx, cy = centroids[component]
    if (.20 * leaf.size <= area <= .53 * leaf.size and width >= .62 * leaf.shape[1]
            and height >= .44 * leaf.shape[0] and abs(cx - (x - left)) <= .19 * leaf.shape[1]
            and cy <= .71 * leaf.shape[0]):
        # 密植玉米的长叶也会连成这片绿色。登记田位下再核对根部及整株模板。
        if include_tall_corn and _tall_corn_at(frame, (x, y), scale):
            return "corn"
        return "pumpkin"
    return None


def is_ripe_soy_ground(frame, point):
    patch = _ground_hsv(frame, point)
    if patch is None or not 52 <= point[0] <= 906 or not 43 <= point[1] <= 497:
        return False
    pods = cv2.inRange(patch, (29, 75, 107), (66, 255, 255))
    if np.count_nonzero(pods) < 0.55 * pods.size:
        return False
    x, y = map(round, point)
    needle = _template("ripe_soy")
    if needle is None:
        return False
    # 中段、黄框旁和末端的豆荚外观各有实拍。模板只接受本地块中心，避免借用邻地。
    for crop in np.hsplit(needle, 3):
        for zoom in (.76, .87, 1., 1.13, 1.29):
            template = crop if zoom == 1. else cv2.resize(crop, None, fx=zoom, fy=zoom)
            half_height, half_width = np.asarray(template.shape[:2]) // 2
            score = _find(frame, template, (x - half_width - 8, y - half_height - 8,
                                            x + half_width + 9, y + half_height + 9))
            if score is not None and score[0] >= .79:
                return True
    return False


def batch_crop_supported(crop):
    return crop in _GROWTH_COLORS or (crop == "corn" and _corn_sprout_image() is not None)


def changed_to_crop(before, after, source, target, crop, *, scale=2.):
    """同一地块触播前为裸土，触播后有该类幼苗或水田实色。"""
    old, new = _ground_hsv(before, source), _ground_hsv(after, target)
    bounds = _GROWTH_COLORS.get(crop)
    if old is None or new is None or (bounds is None and crop != "corn"):
        return False
    before_soil = np.mean(cv2.inRange(old, (15, 126, 161), (23, 185, 219)) > 0)
    after_soil = np.mean(cv2.inRange(new, (15, 126, 161), (23, 185, 219)) > 0)
    if crop == "corn":
        before_leaf = np.mean(cv2.inRange(old, *_CORN_FOLIAGE) > 0)
        after_leaf = np.mean(cv2.inRange(new, *_CORN_FOLIAGE) > 0)
        return (before_soil >= .78 and before_leaf <= .06 and before_soil - after_soil >= .10
                and after_leaf >= .13 and (_corn_sprout_score(after, target, scale=scale) >= .60
                                           or _corn_sprout_score(after, target, scale=scale, dense=True) >= .80))
    before_crop = np.mean(cv2.inRange(old, *bounds) > 0)
    after_crop = np.mean(cv2.inRange(new, *bounds) > 0)
    # 甘蔗幼苗下仍可见旱地，排除与翠绿甘蔗叶色相近的整片水稻水面。
    if crop == "cane" and after_soil < .25:
        return False
    return (before_soil >= .65 and before_crop <= .10 and
            before_soil - after_soil >= .16 and after_crop - before_crop >= .15)
