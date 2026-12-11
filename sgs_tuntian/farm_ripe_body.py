"""用已实拍的作物主体外观核对成熟玉米、南瓜和甘蔗。"""

from functools import lru_cache

import cv2

from crop_vision import _template


_SHAPES = {
    "pumpkin": (("pumpkin", -6, .75),),
    "pumpkin_large": (("pumpkin_large", -5, .78), ("pumpkin", -6, .83)),
    "corn": (("corn", -4, .81), ("corn_center", -4, .79)),
    "cane": (("cane_side", 3, .78), ("cane", 3, .80)),
    "soy": (("soy_side", 0, .82),),
}
_SCALES = (.72, .81, .90, 1.00, 1.10, 1.21, 1.33, 1.48)
_CANE_CLOSE_SCALES = (.81, .89, .96, 1.0, 1.06, 1.15, 1.25)
_CANE_CLOSE = {
    True: (("cane_gold_close", 0, -5, .88),),
    False: (
        ("cane_upper_close", .5, -6.5, .83),
        ("cane_middle_close", .5, -6.5, .83),
        ("cane_lower_close", .5, -6, .83),
    ),
}


@lru_cache(maxsize=None)
def _scaled(name, scale):
    reference = _template("ripe_" + name)
    if reference is None or scale == 1.0:
        return reference
    return cv2.resize(reference, None, fx=scale, fy=scale)


def cane_close_body(frame, point, *, large=False):
    """强核当前版本的成熟甘蔗截面。成熟仍需另验同格镰刀。"""
    x, y = point
    for name, dx, dy, threshold in _CANE_CLOSE[large]:
        for scale in _CANE_CLOSE_SCALES:
            image = _scaled(name, scale)
            if image is None:
                continue
            h, w = image.shape[:2]
            left = round(x + dx * scale - w / 2)
            top = round(y + dy * scale - h / 2)
            area = frame[max(0, top - 7):top + h + 7, max(0, left - 7):left + w + 7]
            if area.shape[0] < h or area.shape[1] < w:
                continue
            score = cv2.matchTemplate(area, image, cv2.TM_CCOEFF_NORMED).max()
            if score >= threshold:
                return True
    return False


def ripe_body(frame, point, crop, *, large=False):
    x, y = point
    if crop == "cane":
        if cane_close_body(frame, point, large=large):
            return True
        stem = frame[max(0, y - 15):y + 23, max(0, x - 9):x + 10]
        if not stem.size:
            return False
        brown = cv2.inRange(cv2.cvtColor(stem, cv2.COLOR_BGR2HSV), (0, 89, 55), (23, 255, 185))
        if cv2.countNonZero(brown) < .17 * brown.size:
            return False
    key = "pumpkin_large" if crop == "pumpkin" and large else crop
    for name, dy, threshold in _SHAPES.get(key, ()):
        for scale in _SCALES:
            image = _scaled(name, scale)
            if image is None:
                return False
            h, w = image.shape[:2]
            left, top = x - w // 2, y + round(dy * scale) - h // 2
            area = frame[max(0, top - 11):top + h + 12, max(0, left - 11):left + w + 12]
            if area.shape[0] < h or area.shape[1] < w:
                continue
            _, best, _, _ = cv2.minMaxLoc(cv2.matchTemplate(area, image, cv2.TM_CCOEFF_NORMED))
            if best >= threshold:
                return True
    return False


def crop_sickle(frame, point, *, selected=False):
    """复核被高叶或黄框盖到的镰刀标记。"""
    x, y = point
    if not (44 <= x <= 916 and 87 <= y <= 426):
        return None
    left, top = x - 23, y - 63
    area = frame[top:y - 13, left:x + 24]
    variants = ("sickle_gold", "sickle_corn_gold", "sickle_corn") if selected else ("sickle_corn",)
    for variant in variants:
        for scale in (.84, 1.00, 1.16, 1.32):
            image = _scaled(variant, scale)
            if image is None or any(a > b for a, b in zip(image.shape[:2], area.shape[:2])):
                continue
            _, score, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(area, image, cv2.TM_CCOEFF_NORMED))
            match = (left + dx + image.shape[1] // 2, top + dy + image.shape[0] // 2)
            if score >= .90 and abs(match[0] - x) <= 8:
                return match
    return None
