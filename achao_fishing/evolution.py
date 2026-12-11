"""识别钓鱼画面中的进化输出时段和结局。"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


ASSETS = Path(__file__).with_name("assets")
LABELS = (
    ("output", "active", "全力输出"),
    ("failed", "failure", "进化失败"),
    ("ultimate", "success", "终极进化"),
    ("ascend", "success", "逆天飞升"),
    ("super", "success", "超进化"),
    ("normal", "success", "进化"),
)


@dataclass(frozen=True)
class EvolutionObservation:
    stage: str | None = None
    label: str = ""


@dataclass(frozen=True)
class _Template:
    rgb: np.ndarray
    gray: np.ndarray
    mask: np.ndarray
    preview: np.ndarray
    bright: np.ndarray


@lru_cache(maxsize=12)
def _templates(assets: Path, name: str) -> tuple[_Template, ...]:
    output_line = name in ("output", "output_fallback")
    path = assets / f"evolution_{'warning' if output_line else name}.png"
    if not path.is_file():
        return ()
    raster = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if (raster is None or raster.ndim != 3 or raster.shape[2] != 4
            or raster.dtype != np.uint8 or min(raster.shape[:2]) < 8):
        return ()
    if output_line:
        # 实战中伤害数字持续挡住「即将进化」，下排仍完整可见。
        raster = raster[raster.shape[0] // 2:]
    if name == "output_fallback":
        scales = (.233, .249)
    elif name == "output":
        scales = (.238, .245, .231)
    else:
        scales = (.238, .245)
    templates = []
    # 画面缩到三分之一，覆盖客户端标称 .72 倍和出现时的小幅缩放。
    for scale in scales:
        image = cv2.resize(raster, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        mask = (image[:, :, 3] > 180).astype(np.uint8)
        x, y, width, height = cv2.boundingRect(mask)
        if not width or not height:
            continue
        crop = image[y:y + height, x:x + width]
        rgb = crop[:, :, :3].copy()
        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        mask = mask[y:y + height, x:x + width].copy()
        preview = np.where(mask, gray, 193).astype(np.uint8)
        bright = (mask != 0) & (gray > 150)
        if np.any(bright):
            templates.append(_Template(rgb, gray, mask, preview, bright))
    return tuple(templates)


def _best_match(
    frame: np.ndarray, gray: np.ndarray, template: _Template,
    failure: bool, search_masked: bool = False, cutoff: float = .63, color_error: float | None = None,
) -> float:
    height, width = template.gray.shape
    if height > gray.shape[0] or width > gray.shape[1]:
        return -1.
    if search_masked:
        scores = cv2.matchTemplate(gray, template.gray, cv2.TM_CCOEFF_NORMED, mask=template.mask)
        scores[~np.isfinite(scores)] = -1.
    else:
        scores = cv2.matchTemplate(gray, template.preview, cv2.TM_CCOEFF_NORMED)
    best = -1.
    for _ in range(3):
        _, coarse, _, (x, y) = cv2.minMaxLoc(scores)
        if coarse < (cutoff if search_masked else .27):
            break
        tx, ty, score = x, y, coarse
        if not search_masked:
            x0, y0 = max(0, x - 2), max(0, y - 2)
            sample = gray[y0:y + height + 2, x0:x + width + 2]
            fine = cv2.matchTemplate(sample, template.gray, cv2.TM_CCOEFF_NORMED, mask=template.mask)
            fine[~np.isfinite(fine)] = -1
            _, score, _, (dx, dy) = cv2.minMaxLoc(fine)
            tx, ty = x0 + dx, y0 + dy
        if score >= cutoff:
            target = frame[ty:ty + height, tx:tx + width]
            on_text = template.mask != 0
            difference = cv2.absdiff(target, template.rgb)
            error = float(np.mean(difference[on_text]))
            bright_chroma = float(np.mean(np.ptp(target[template.bright], axis=1)))
            hue_ok = bright_chroma < 55 if failure else bright_chroma > 58
            maximum_error = color_error if color_error is not None else (55 if failure else 38)
            if hue_ok and error < maximum_error:
                best = max(best, score - error / 240.)
        scores[max(0, y - height // 2):y + height // 2 + 1,
               max(0, x - width // 2):x + width // 2 + 1] = -1.
    return best


def observe_evolution(frame: np.ndarray, assets: Path = ASSETS) -> EvolutionObservation:
    """返回当前画面可确认的进化阶段和名称。"""
    if frame.shape != (540, 960, 3):
        return EvolutionObservation()
    # 进化文字跟随鱼的位置，避开上方跑马灯和下方收线、摇杆按钮。
    region = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)[34:152, 12:314]
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    best = -1.
    detection = EvolutionObservation()
    assets = Path(assets)
    for asset, stage, label in LABELS:
        for variant, template in enumerate(_templates(assets, asset)):
            score = _best_match(region, gray, template, stage == "failure", stage == "active" and variant == 0)
            if score < .51:
                continue
            if stage in ("active", "failure"):
                return EvolutionObservation(stage=stage, label=label)
            # 评估相近时优先完整词组，避免「终极进化」的尾部被单独识别成「进化」。
            if label.endswith("进化"):
                score += .04 * (len(label) - 2)
            if score > best:
                best = score
                detection = EvolutionObservation(stage=stage, label=label)
    if detection.stage == "success":
        # 「即将进化」末尾两个字与普通成功标题相近，先补查略缩放的「全力输出」。
        for template in _templates(assets, "output_fallback"):
            if _best_match(region, gray, template, False, True, cutoff=.61, color_error=25.) >= .51:
                return EvolutionObservation(stage="active", label="全力输出")
    return detection
