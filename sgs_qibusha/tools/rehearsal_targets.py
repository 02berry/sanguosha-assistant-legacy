"""离线校验一次录像指令真正落入的按钮、牌槽或角色位置。"""

from __future__ import annotations


def _point(raw):
    if not isinstance(raw, (tuple, list)) or len(raw) != 2:
        return None
    if any(type(value) is not int for value in raw):
        return None
    return tuple(raw) if 0 <= raw[0] < 1920 and 0 <= raw[1] < 1080 else None


def _inside(point, box):
    if not point or not isinstance(box, (list, tuple)) or len(box) != 4:
        return False
    if any(type(value) is not int for value in box):
        return False
    left, top, right, bottom = box
    return (0 <= left <= point[0] < right <= 1920 and 0 <= top <= point[1] < bottom <= 1080
            and (right - left) * (bottom - top) < 1920 * 1080 / 4)


def check_target(action, row, screen, lookup):
    tap = action.get("tap", action.get("finish_tap"))
    swipe = action.get("swipe")
    size = screen.frame.size
    def locate(name):
        hits = screen.match(lookup[name]) if name in lookup else ()
        if len(hits) != 1:
            return None
        x, y = hits[0].center
        return (round(x * 1920 / size[0]), round(y * 1080 / size[1]))
    if swipe:
        start = swipe.get("start")
        points = [locate(start) if isinstance(start, str) else _point(start), _point(swipe.get("end"))]
        boxes = row.get("swipe_boxes", [])
        valid = len(boxes) == 2 and all(_inside(p, b) for p, b in zip(points, boxes))
        return {"passed": valid, "point": points, "reason": "拖动起终点与录像标注"}
    if tap is None:
        return {"passed": True, "point": None, "reason": "该步仅等待画面"}
    point = locate(tap) if isinstance(tap, str) else _point(tap)
    box = row.get("target_box")
    anchor = row.get("target_anchor")
    if box is not None:
        valid = _inside(point, box)
        reason = "点击落在标注的控件内" if valid else "点击在标注控件以外"
    elif anchor is not None:
        target = locate(anchor)
        valid = bool(point and target and abs(point[0] - target[0]) <= 38 and abs(point[1] - target[1]) <= 55)
        reason = "与录像标注的目标控件中心比对"
    else:
        valid = isinstance(tap, str) and point is not None
        reason = "按唯一命中的控件点击" if valid else "固定坐标缺少独立目标标注"
    return {"passed": valid, "point": point, "reason": reason}
