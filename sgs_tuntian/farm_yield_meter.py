"""从现有游戏帧读取屯田币、等级、经验条及单个浮动经验字样。"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re

import cv2
import numpy as np

from farm_inventory import _compare_shape, _tight


_ASSETS = Path(__file__).resolve().parent / "assets" / "vision"
_TRACK_BANDS = ((117, 168), (230, 285))
_FULL_ROWS = np.asarray(((149, 223, 243), (165, 243, 255), (111, 227, 255)), np.float32)
_EMPTY_ROWS = np.asarray(((70, 123, 173), (66, 121, 173), (66, 121, 173)), np.float32)
_EDGE_NOISE = .16
_EDGE_GAIN = .28


@dataclass(frozen=True)
class ExperienceRead:
    level: int | None
    edge: float | None
    gain_flash: bool = False
    saturated: bool = False
    observed_gain: int | None = None


@dataclass(frozen=True)
class YieldSample:
    coins: int | None
    experience: ExperienceRead | None


@dataclass(frozen=True)
class YieldAssessment:
    status: str
    coin_delta: int | None
    experience_pixels: float | None
    zero_batches: int
    zero_plots: int
    should_switch: bool
    evidence: str


@lru_cache(maxsize=16)
def _asset(name):
    path = _ASSETS / f"yield_{name}.png"
    data = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if data is None:
        raise ValueError(f"屯田收益模板无法读取：{path.name}")
    return data


def _correlate(frame, name, box):
    x, y, right, bottom = box
    model = _asset(name)
    result = cv2.matchTemplate(frame[y:bottom, x:right], model, cv2.TM_CCOEFF_NORMED)
    return cv2.minMaxLoc(result)[1]


@lru_cache(maxsize=1)
def _wallet_glyphs():
    sheets = [_asset(name)[:, :, 0].astype(np.float32) / 255
              for name in ("wallet_digits", "wallet_current_digits")]
    variants = []
    for digit in range(10):
        glyphs = []
        for sheet in sheets:
            for y in range(0, len(sheet), 20):
                mask = _tight(sheet[y:y+20, 20*digit:20*digit+20])
                if mask.size:
                    glyphs.append(mask)
        variants.append(glyphs)
    return variants


def _wallet_number(mask):
    columns = np.flatnonzero((mask > .42).any(axis=0))
    if not len(columns) or columns[0] < 2 or columns[-1] >= mask.shape[1] - 2:
        return None
    spans = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
    if len(spans) > 6 or any(not 1 <= int(right[0] - left[-1] - 1) <= 8
                             for left, right in zip(spans, spans[1:])):
        return None
    sequence = []
    for span in spans:
        glyph = _tight(mask[:, span[0]:span[-1]+1], .42)
        if not (11 <= glyph.shape[0] <= 15 and 4 <= glyph.shape[1] <= 13):
            return None
        scores = sorted((min(_compare_shape(glyph, model) for model in templates), digit)
                        for digit, templates in enumerate(_wallet_glyphs()) if templates)
        if scores[0][0] > .095 or scores[1][0] - scores[0][0] < .027:
            return None
        sequence.append(str(scores[0][1]))
    value = "".join(sequence)
    return None if len(value) > 1 and value[0] == "0" else int(value)


def read_tuntian_coins(frame):
    if frame is None or frame.shape[:2] != (540, 960):
        return None
    if _correlate(frame, "coin", (506, 10, 553, 52)) < .91:
        return None
    gray = cv2.cvtColor(frame[20:39,550:633], cv2.COLOR_BGR2GRAY).astype(np.float32)
    def readings(floors):
        return [reading for floor in floors
                if (reading := _wallet_number(np.clip((gray - floor) / (225 - floor), 0, 1))) is not None]

    values = readings((120, 134, 147, 156))
    if len(values) < 2:
        # 深浅背景会改变数字边缘。补查134两侧与更暗的档位，仍须多个阈值一致。
        values.extend(readings((104, 116, 126, 142)))
    if len(values) < 2:
        # 六位余额的细边可能只在很窄的亮度范围分开，保留原字形和一致性校验。
        values.extend(readings((122, 123, 132, 138)))
    return values[0] if len(values) >= 2 and len(set(values)) == 1 else None


@lru_cache(maxsize=24)
def _read_other_level(pixels):
    from farm_native_ocr import Language, OcrEngine, _recognize

    if OcrEngine is None:
        return None
    gray = np.frombuffer(pixels, np.uint8).reshape(21, 67)

    async def read():
        engine = OcrEngine.try_create_from_language(Language("en-US"))
        if not engine:
            return None
        levels = []
        for size in (4, 6):
            picture = cv2.resize(gray, None, fx=size, fy=size, interpolation=cv2.INTER_CUBIC)
            picture = cv2.copyMakeBorder(picture, 15, 15, 16, 16, cv2.BORDER_REPLICATE)
            text = await _recognize(engine, picture)
            found = re.fullmatch(r"[lIi][vV][.．]?(\d{1,3})", text)
            if found:
                levels.append(int(found.group(1)))
        return levels[0] if len(levels) == 2 and levels[0] == levels[1] else None

    try:
        return asyncio.run(read())
    except (ValueError, OSError, RuntimeError):
        return None


def _palette(frame, left, right):
    block = frame[53:56, left:right].astype(np.float32)
    vector = (_FULL_ROWS - _EMPTY_ROWS)[:, None, :]
    background = _EMPTY_ROWS[:, None, :]
    ratio = np.sum((block - background) * vector, axis=-1) / np.sum(vector * vector, axis=-1)
    projected = background + vector * np.clip(ratio, 0, 1)[..., None]
    error = np.max(np.abs(block - projected), axis=2)
    return ratio, float(np.mean(error > 11))


def _edge(frame):
    # 等级标题会盖住中间一段。只在文字两侧纯底色的范围核对抗锯齿边缘。
    for left, right in _TRACK_BANDS:
        ratio, errors = _palette(frame, left, right)
        if errors > .025:
            continue
        edges = []
        for row in ratio:
            candidates = np.flatnonzero(row < .87)
            if not len(candidates):
                break
            split = int(candidates[0])
            if split < 3 or split > len(row)-5 or np.any(row[:split] < .88) or np.any(row[split+2:] > .15):
                break
            edges.append(left + split + float(np.clip(row[split:split+2], 0, 1).sum()))
        if len(edges) == 3 and np.ptp(edges) <= .25:
            return round(float(np.median(edges)), 3)
    return None


def _track_saturated(frame):
    ratio, errors = _palette(frame, 269, 285)
    return bool(errors <= .07 and np.count_nonzero(ratio >= .87) >= ratio.size - 6)


def _gain_flash(frame):
    if any(_correlate(frame, template, (203, 48, 288, 74)) >= .90
           for template in ("experience_gain", "experience_gain_moving")):
        return True
    blue, green, red = np.moveaxis(frame[50:65, 211:283].astype(np.int16), 2, 0)
    star = (blue >= 205) & (blue - red >= 75) & (green >= 155)
    return int(np.count_nonzero(star)) >= 40



def _numeric_gain(frame):
    """返回当前帧可清晰看见的单个经验字样。浮字可只来自整批中的一格。"""
    area = frame[48:72, 211:289]
    scores = []
    for amount in (2, 5):
        for appearance in ("solid", "late"):
            image = _asset(f"gain_{amount}_{appearance}")
            result = cv2.matchTemplate(area, image, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(result)
            scores.append((score, amount, x, y, image.shape[1]))
    scores.sort(reverse=True)
    score, amount, x, y, width = scores[0]
    if score < .96 or score - max(row[0] for row in scores if row[1] != amount) < .07:
        return None
    # 确认右侧没有紧邻的另一段深棕字符，避免把叠在一起的浮字当作完整数值。
    right = area[max(0, y + 3):min(len(area), y + 14), x + width:x + width + 8]
    if right.shape[1] >= 6:
        b, g, r = np.moveaxis(right.astype(np.int16), 2, 0)
        if np.count_nonzero((r >= 105) & (r - g > 41) & (g - b > 30)) > 14:
            return None
    return amount


def read_experience(frame):
    if frame is None or frame.shape[:2] != (540, 960):
        return None
    tower = _correlate(frame, "tower", (91, 38, 124, 77))
    if tower < .55:
        return None
    flash = _gain_flash(frame)
    gain = _numeric_gain(frame) if flash else None
    if tower < .90 and not flash:
        return None
    if _correlate(frame, "level_41", (166, 49, 234, 73)) >= .96:
        level = 41
    elif _correlate(frame, "level_40", (166, 50, 222, 72)) >= .91:
        level = 40
    elif _correlate(frame, "level_prefix", (165, 49, 202, 73)) < .90:
        return ExperienceRead(None, None, True, observed_gain=gain) if flash else None
    else:
        gray = cv2.cvtColor(frame[49:70, 166:233], cv2.COLOR_BGR2GRAY)
        level = _read_other_level(np.ascontiguousarray(gray).tobytes()) if not flash else None
    if level is None and not flash:
        return None
    edge = _edge(frame) if not flash and level is not None else None
    return ExperienceRead(level, edge, flash, not flash and _track_saturated(frame), gain)


def read_yield_sample(frame):
    # 返回值只保留数字，调用方可立即复用捕获缓冲；延迟解析之前需要自行复制原始图片。
    return YieldSample(read_tuntian_coins(frame), read_experience(frame))


class WheatYieldMeter:
    """只把连续且有效的批次计入；跨入不明状态后重新累计。"""
    def __init__(self, *, minimum_batches=4, minimum_plots=60):
        if minimum_batches < 2 or minimum_plots < minimum_batches:
            raise ValueError("停涨核验至少需要多个已确认收割批次。")
        self.minimum_batches = minimum_batches
        self.minimum_plots = minimum_plots
        self.reset()

    def reset(self):
        self.zero_batches = 0
        self.zero_plots = 0
        self._previous = None

    def observe(self, before, after, harvested):
        """调用方传已确认的纯小麦收割数，并排除出售或设施奖励等混入动作。"""
        previous = self._previous
        if harvested <= 0:
            return self._report("unverified", None, None, "本次没有已核实的小麦收割地块。")
        old, new = before.experience, after.experience
        coins = after.coins - before.coins if before.coins is not None and after.coins is not None else None
        pixels = None
        if (old is not None and new is not None and old.level is not None and old.level == new.level
                and old.edge is not None and new.edge is not None and not old.saturated and not new.saturated):
            pixels = round(new.edge - old.edge, 3)
        level_up = (old is not None and new is not None and old.level is not None
                    and new.level is not None and new.level > old.level)
        fresh_flash = new is not None and new.gain_flash and old is not None and not old.gain_flash
        if coins is not None and coins < 0:
            self.reset()
            return self._report("mixed", coins, pixels, "本批屯田币减少，不能作为纯收割样本。")
        if (coins is not None and coins > 0) or level_up or fresh_flash or (pixels is not None and pixels >= _EDGE_GAIN):
            self.reset()
            return self._report("earned", coins, pixels, "已看到屯田币或经验增加。")
        if coins is None or pixels is None or old.gain_flash or new.gain_flash:
            self.reset()
            saturated = (old is not None and old.saturated) or (new is not None and new.saturated)
            evidence = "经验条满幅或接近测量边界。" if saturated else "收益或经验条未取得可靠读数。"
            return self._report("unreadable", coins, pixels, evidence)
        if coins != 0 or abs(pixels) > _EDGE_NOISE:
            self.reset()
            return self._report("mixed", coins, pixels, "本批读数不符合稳定停涨。")
        if previous is not None:
            earlier = previous.experience
            if (previous.coins != before.coins or earlier.level != old.level
                    or abs(earlier.edge - old.edge) > _EDGE_NOISE):
                self.reset()
        self.zero_batches += 1
        self.zero_plots += harvested
        self._previous = after
        if self.zero_batches >= self.minimum_batches and self.zero_plots >= self.minimum_plots:
            return self._report("likely_capped", coins, pixels, "连续多批屯田币和可读经验条均保持平稳。")
        return self._report("flat", coins, pixels, "本批两项均未见增加，继续核验。")

    def _report(self, status, coins, pixels, evidence):
        return YieldAssessment(status, coins, pixels, self.zero_batches, self.zero_plots,
                               status == "likely_capped", evidence)
