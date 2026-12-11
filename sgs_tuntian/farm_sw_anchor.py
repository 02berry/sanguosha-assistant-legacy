"""用西南田外已登记的羊圈篱笆核对近景镜头。"""

from functools import lru_cache

import cv2
import numpy as np


@lru_cache(maxsize=1)
def _fence_reference():
    from farm_field_layout import _LAYOUT, _four_field_calibration

    name = "four_west_south_clear.png"
    reference = next(row for row in _four_field_calibration()["references"] if row["file"] == name)
    image = cv2.imdecode(np.fromfile(_LAYOUT / name, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None, None
    left, top = 18, 203
    pose = np.asarray(reference["screen_to_world"])
    return image[top:249, left:109], pose


def fence_projection(frame):
    """篱笆两个不重叠的半部均匹配，且只接受唯一的地图位置。"""
    reference, pose = _fence_reference()
    if reference is None or frame.shape != (540, 960, 3):
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    candidates = []
    for relative in (.94, .97, 1., 1.03, 1.06):
        template = cv2.resize(reference, None, fx=relative, fy=relative)
        height, width = template.shape
        matches = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
        # 任务横条上方及打开工具时底部操作区都不参与绝对定位。
        matches[:194] = -1
        matches[444 - height:] = -1
        for _ in range(2):
            _, score, _, (left, top) = cv2.minMaxLoc(matches)
            if score < .983:
                break
            pixels = gray[top:top + height, left:left + width]
            split = width // 2
            halves = zip((pixels[:, :split], pixels[:, split:]), (template[:, :split], template[:, split:]))
            if all(cv2.matchTemplate(area, witness, cv2.TM_CCOEFF_NORMED)[0, 0] >= .95
                   for area, witness in halves):
                candidates.append((score, (left, top), relative))
            matches[max(0, top - 18):top + 19, max(0, left - 26):left + 27] = -1
    if not candidates:
        return None
    score, point, relative = max(candidates, key=lambda item: item[0])
    if any(other_score >= score - .014 and np.linalg.norm(np.asarray(other) - point) > 20
           for other_score, other, _ in candidates):
        return None
    known_world = pose @ (18., 203., 1.)
    scale = relative / pose[0, 0]
    return np.column_stack((scale * np.eye(2), np.asarray(point) - known_world * scale))
