
"""左田实验的固定地标配准回退，只接受多个独立画面块的一致结果。"""
import json
from pathlib import Path

import cv2
import numpy as np

from farm_atlas import Reference
from farm_field_layout import FieldAtlas


# 1倍广角起始录像中的房屋墙体、道路边沿及旁边的固定地景。
_ANCHORS = ((102, 223, 25, 18), (93, 268, 25, 18), (129, 268, 25, 18),
            (165, 269, 25, 18), (138, 295, 25, 18), (155, 218, 23, 17))
_ZOOMS = (1., 1.27, 1.55, 1.68, 1.715, 1.75, 1.98, 2.04, 2.18, 2.205, 2.229, 2.255, 2.28)


class LeftExperimentAtlas(FieldAtlas):
    def __init__(self, session, anchor_image, extra_anchors=None):
        super().__init__(session)
        raw = cv2.imdecode(np.fromfile(Path(anchor_image), dtype=np.uint8), cv2.IMREAD_COLOR)
        pose = FieldAtlas().locate(raw) if raw is not None else None
        if raw is None or pose is None or abs(pose[0, 0] - 1) > .035:
            raise ValueError("辅助地标必须来自已完成1倍全景配准的左田实拍。")
        if extra_anchors is not None:
            extra = Path(extra_anchors)
            for source in json.loads(extra.read_text(encoding="utf-8-sig")):
                image = cv2.imdecode(np.fromfile(extra.parent / source["file"], dtype=np.uint8), cv2.IMREAD_COLOR)
                matrix = np.asarray(source["screen_to_world"], dtype=float)
                if image is None or matrix.shape != (2, 3) or not np.isfinite(matrix).all():
                    raise ValueError("左田实测辅助地标图或坐标缺失。")
                features = self._reference_features(image, source["landmarks"])
                if features.descriptors is not None and len(features.points) >= 14:
                    self.references.append(Reference(source["file"], matrix, features))
        self._anchor_pose = pose.copy()
        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        self._anchor_templates = [
            (zoom, [(x, y, cv2.resize(gray[y:y+h, x:x+w], None, fx=zoom, fy=zoom,
                                      interpolation=cv2.INTER_CUBIC)) for x, y, w, h in _ANCHORS])
            for zoom in _ZOOMS
        ]

    def _locate(self, frame):
        normal = super()._locate(frame)
        if normal is not None or frame is None:
            return normal
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        best = None
        for zoom, templates in self._anchor_templates:
            matched = []
            for x, y, image in templates:
                response = cv2.matchTemplate(gray, image, cv2.TM_CCOEFF_NORMED)
                _, score, _, pixel = cv2.minMaxLoc(response)
                if score >= .90:
                    matched.append((x, y, score, np.asarray(pixel) - zoom * (np.asarray((x, y)) + .5) + .5))
            for _, _, _, anchor in matched:
                subset = [item for item in matched if np.linalg.norm(item[3] - anchor) < 3.6]
                if len(subset) < 3 or max(item[0] for item in subset) - min(item[0] for item in subset) < 34:
                    continue
                ranking = (len(subset), sum(item[2] for item in subset) / len(subset))
                if best is None or ranking > best[0]:
                    best = ranking, zoom, np.median([item[3] for item in subset], axis=0)
        if best is None:
            return None
        ranking, zoom, shift = best
        to_anchor = np.array(((1/zoom, 0., -shift[0]/zoom),
                              (0., 1/zoom, -shift[1]/zoom), (0., 0., 1.)))
        self.transform = self._anchor_pose @ to_anchor
        self._last_match = f"左田固定屋墙/田埂{ranking[0]}块"
        return self.transform

