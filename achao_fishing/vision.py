"""读取阿超钓鱼界面中的按钮、提竿指针和进度条。"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ASSETS = Path(__file__).with_name("assets")
REEL = (810, 425)
STICK = (151, 425)
BAIT = (699, 463)

cv2.setNumThreads(1)


@dataclass(frozen=True)
class Match:
    score: float
    point: tuple[int, int]


class Vision:
    def __init__(self, assets=ASSETS):
        self.assets = assets
        self.cache = {}
        self.frame = None
        self.gray = None

    def inspect(self, frame):
        self.frame = frame
        self.gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def template(self, name, scale):
        key = name, scale
        if key in self.cache:
            return self.cache[key]
        data = np.frombuffer((self.assets / f"{name}.png").read_bytes(), np.uint8)
        raw = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if scale != 1:
            raw = cv2.resize(raw, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2GRAY)
        mask = None
        if raw.shape[2] == 4:
            alpha = raw[:, :, 3]
            peak = int(alpha.max())
            # 半透明图标的峰值可能低于普通不透明模板的门槛。
            threshold = 220 if peak >= 220 else max(1, round(peak * .80))
            mask = (alpha >= threshold).astype(np.uint8)
            x, y, w, h = cv2.boundingRect(mask)
            gray = gray[y:y+h, x:x+w]
            mask = mask[y:y+h, x:x+w]
        self.cache[key] = gray, mask
        return gray, mask

    def find(self, name, region, scale=.73):
        x1, y1, x2, y2 = region
        gray, mask = self.template(name, scale)
        height, width = gray.shape
        sample = self.gray[y1:y2, x1:x2]
        if not (2 <= width <= sample.shape[1] and 2 <= height <= sample.shape[0]):
            return Match(-1, (0, 0))
        scores = cv2.matchTemplate(
            sample, gray, cv2.TM_CCOEFF_NORMED, mask=mask
        )
        scores[~np.isfinite(scores)] = -1
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        return Match(score, (x1 + x + width//2, y1 + y + height//2))

    def main_button(self, names):
        matches = [(name, self.find(name, (729, 344, 894, 508))) for name in names]
        name, match = max(matches, key=lambda entry: entry[1].score)
        return name if match.score >= .72 else None

    def activity(self):
        return self.find("back", (810, 13, 942, 89)).score >= .80

    def retry(self):
        matches = [
            (self.find("retry", (621, 426, 818, 490), 1), False),
            (self.find("retry_caught", (578, 426, 794, 490), 1), True),
        ]
        match, caught = max(matches, key=lambda item: item[0].score)
        if match.score >= .83:
            return match.point, caught
        return None

    def lost(self):
        for name, label in (("got_away", "鱼脱钩了"), ("line_broke", "鱼线断了")):
            if self.find(name, (467, 139, 954, 252)).score >= .70:
                return label
        return None

    def empty_bait(self):
        match = self.find("empty_icon", (630, 415, 695, 482), 1)
        if match.score < .76:
            return False
        _, mask = self.template("empty_icon", 1)
        height, width = mask.shape
        left = match.point[0] - width // 2
        top = match.point[1] - height // 2
        pixels = self.frame[top:top + height, left:left + width][mask != 0]
        # 有库存的橙色蚯蚓与灰色空饵形状相同，还要验证低色度区域。
        return np.count_nonzero(np.ptp(pixels, axis=1) < 25) >= pixels.shape[0] * .24

    def bait_menu(self):
        return self.find("menu_trim", (280, 55, 682, 89), 1).score >= .83

    def stocked_baits(self):
        # 列表滑动后，行的纵坐标不再固定；仅匹配完整的「使用」按钮。
        x, y = 546, 95
        template, _ = self.template("use", 1)
        height, width = template.shape
        scores = cv2.matchTemplate(
            self.gray[y:441, x:635], template, cv2.TM_CCOEFF_NORMED
        )
        buttons = []
        while len(buttons) < 4:
            _, score, _, (px, py) = cv2.minMaxLoc(scores)
            if score < .82:
                break
            buttons.append((x + px + width // 2, y + py + height // 2))
            scores[max(0, py - 48):py + 49, :] = -1
        return sorted(buttons, key=lambda point: point[1])

    def selected_bait(self):
        match = self.find("bait_selected", (520, 95, 654, 440), 1)
        return match.point if match.score >= .86 else None

    def no_bait_choices(self):
        if any(
            self.find("bait_empty_page", (328, 118, 636, 425), scale).score >= .80
            for scale in (.66, .73)
        ):
            return True
        # 现版空列表的淡色鱼图案会变化，改用提示文字与绿色按钮共同确认。
        return (
            self.find("bait_empty_notice", (324, 282, 637, 337), 1).score >= .87
            and self.find("bait_empty_buy", (369, 355, 595, 447), 1).score >= .85
        )

    def bait_page(self):
        return cv2.resize(self.gray[108:431, 321:641], (40, 36), interpolation=cv2.INTER_AREA)

    def lift_timing(self):
        # 只在提竿阶段读取左侧针尖；红区会因鱼而异，直接从当帧找。
        match = self.find("lift_cursor", (276, 117, 338, 434))
        cursor_y = match.point[1] if match.score >= .83 else None
        samples = self.frame[180:368, 309:318].astype(np.int16)
        b, g, r = (samples[:, :, i] for i in range(3))
        rows = np.flatnonzero(((r > 165) & (r - g > 58) & (g > 49) & (g - b > 7)).mean(axis=1) > .75)
        if len(rows) >= 4:
            # 指针横穿红条时会遮住几行。用红区两端定位，避免落点跟着指针偏移。
            center = (int(rows[0]) + int(rows[-1])) / 2 + 180
            half_span = float(rows[-1] - rows[0] + 1) / 2
            return cursor_y, center, half_span
        return cursor_y, None, None

    def tier(self):
        scores = []
        for tier in (1, 2, 3):
            s = self.find(f"bite{tier}", (390, 180, 548, 307), .73).score
            scores.append((s, tier))
        scores.sort(reverse=True)
        score, tier = scores[0]
        if score >= .79 and score - scores[1][0] >= .04:
            return tier
        return None


    def bars(self):
        # 张力模板只使用边框内部的固定纹样，透明底避开日夜渔场背景。
        if self.find("tension_edge", (268, 26, 304, 77), 1).score < .76:
            return None, None
        tension = self.frame[45:57, 296:668].astype(np.int16)
        b, g, r = (tension[:, :, i] for i in range(3))
        # 高张力区域经闪烁会偏红，仍要把它计入已填充的长度。
        filled = ((g > 104) & ((g - r > 14) | (g - b > 24))) | (
            (r > 145) & (r - g > 29) & (r - b > 53)
        )
        energy = self.frame[79:85, 279:681].astype(np.int16)
        b, g, r = (energy[:, :, i] for i in range(3))
        charged = ((r > 165) & (g > 98) & (r - b > 57)) | (
            (r > 200) & (g > 133) & (r - b > 22)
        )
        # 满能量的发光动画有白色亮斑。末端和大部分槽仍发亮时，按满能量处理。
        end_is_lit = charged[:, -23:].mean() > .48 and charged.mean() > .57
        energy_level = 1.0 if end_is_lit else self.filled_fraction(charged)
        return self.filled_fraction(filled), energy_level

    @staticmethod
    def filled_fraction(pixels):
        columns = (pixels.mean(axis=0) >= .40).astype(np.uint8)[None, :]
        columns = cv2.morphologyEx(columns, cv2.MORPH_CLOSE, np.ones((1, 7), np.uint8))[0]
        empty = np.flatnonzero(columns == 0)
        return float(empty[0] / len(columns)) if len(empty) else 1.0

    def direction(self):
        prompt = self.find("swing_text", (17, 268, 274, 351))
        x, _ = prompt.point
        if prompt.score >= .78 and abs(x - STICK[0]) >= 8:
            return -1 if x < STICK[0] else 1
        return 0

    def burst(self):
        return self.find("burst_text", (748, 237, 867, 426), .70).score >= .68
