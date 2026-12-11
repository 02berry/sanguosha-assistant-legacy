"""识别雷电 960×540 截图上的屯田界面、地块和小麦操作。"""

from dataclasses import dataclass, field
from pathlib import Path
import re

import cv2
import numpy as np

from crop_vision import is_rice_marker
from farm_interruptions import inspect_interruption
from farm_warehouse import warehouse_map_controls

try:
    from farm_inventory import read_sale_amount, read_stock
except ImportError:
    def read_stock(_frame):
        return None

    def read_sale_amount(_frame, stock=None):
        return None


Point = tuple[int, int]
_TEMPLATE_ROOT = Path(__file__).resolve().parent / "assets" / "vision"
_WORLD_SCALES = (0.93, 1.0, 1.06, 1.115, 1.17)
_WORLD = (0, 58, 960, 522)
_SELECTION_CENTER = (480, 269)
_EDGE_SAMPLES = np.linspace(0.14, 0.88, 26)[:, None]
_PEAK_KERNEL = np.ones((9, 9), np.uint8)
_LARGE_SEARCH = 120_000


@dataclass(frozen=True)
class FarmView:
    screen: str
    ready: tuple[Point, ...] = ()
    empty: tuple[Point, ...] = ()
    growing: tuple[Point, ...] = ()
    controls: dict[str, Point] = field(default_factory=dict)
    wheat_count: int | None = None
    sale_amount: int | None = None
    popup_step: str | None = None


def _book_continue_step(frame):
    """核实页码时才允许连续处理多个仍带「点击空白继续」的书帖。"""
    from farm_bulletin import _ocr

    footer = cv2.cvtColor(frame[433:452, 390:564], cv2.COLOR_BGR2GRAY)
    ink = np.where(footer >= 98, 0, 255).astype(np.uint8)
    page = re.search(r"(?<!\d)(\d{1,2})[/／](\d{1,2})(?!\d)", _ocr(ink))
    if page:
        current, total = map(int, page.groups())
        if 1 <= current <= total:
            return f"continue:{current}/{total}"
    return "continue"


def book_content_key(frame, step):
    """读书帖内页的粗粒度指纹，不依赖书名、卡面素材或顶部跑马灯。"""
    patch = cv2.cvtColor(frame[110:354, 357:603], cv2.COLOR_BGR2GRAY)
    small = cv2.resize(patch, (22, 18), interpolation=cv2.INTER_AREA)
    return step, np.packbits(small >= 163).tobytes()


class FarmVision:
    def __init__(self):
        self.templates = {}
        for file in _TEMPLATE_ROOT.glob("*.png"):
            if not file.stem.startswith("inventory_"):
                self.templates[file.stem] = cv2.imdecode(
                    np.fromfile(file, dtype=np.uint8), cv2.IMREAD_COLOR
                )
        self.scaled = {}
        self.reduced_templates = {}
        self.last_frame = None
        self.last_view = None

    def _sized(self, name, scale):
        key = name, scale
        if key not in self.scaled:
            template = self.templates[name]
            self.scaled[key] = template if scale == 1.0 else cv2.resize(
                template, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR
            )
        return self.scaled[key]

    def _verified_peaks(self, area, reduced, template, key, score):
        # 缩小画面只用于筛选候选。最终仍以原始分辨率和彩色模板确认。
        if key not in self.reduced_templates:
            self.reduced_templates[key] = cv2.resize(
                template, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA,
            )
        response = cv2.matchTemplate(reduced, self.reduced_templates[key], cv2.TM_CCOEFF_NORMED)
        peaks = cv2.dilate(response, _PEAK_KERNEL[:5, :5])
        ys, xs = np.nonzero((response >= max(0.48, score - 0.13)) & (response == peaks))
        height, width = template.shape[:2]
        verified = []
        for x, y in zip(xs, ys):
            x, y = int(x) * 2, int(y) * 2
            left, top = max(0, x - 3), max(0, y - 3)
            patch = area[top:y + height + 4, left:x + width + 4]
            exact = cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)
            _, value, _, (dx, dy) = cv2.minMaxLoc(exact)
            if value >= score:
                verified.append((value, (left + dx, top + dy)))
        return verified

    def _find(self, frame, name, bounds, score, *, scales=(1.0,), multiple=False, offset=(0, 0)):
        x0, y0, x1, y1 = bounds
        area = frame[y0:y1, x0:x1]
        reduced = None
        if area.shape[0] * area.shape[1] >= _LARGE_SEARCH:
            reduced = cv2.resize(area, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        candidates = []
        for scale in scales:
            template = self._sized(name, scale)
            height, width = template.shape[:2]
            if area.shape[0] < height or area.shape[1] < width:
                continue
            if reduced is not None:
                maxima = self._verified_peaks(area, reduced, template, (name, scale), score)
                if not multiple and maxima:
                    maxima = [max(maxima)]
            else:
                result = cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED)
                if multiple:
                    local_max = cv2.dilate(result, _PEAK_KERNEL)
                    ys, xs = np.nonzero((result >= score) & (result == local_max))
                    maxima = [(float(result[y, x]), (x, y)) for x, y in zip(xs, ys)]
                else:
                    _, value, _, where = cv2.minMaxLoc(result)
                    maxima = [(value, where)] if value >= score else []
            for value, (x, y) in maxima:
                point = (x0 + int(x) + width // 2 + round(offset[0] * scale),
                         y0 + int(y) + height // 2 + round(offset[1] * scale))
                candidates.append((value, point))
        points = []
        for _, point in sorted(candidates, reverse=True):
            if all((point[0] - x) ** 2 + (point[1] - y) ** 2 > 22 ** 2 for x, y in points):
                points.append(point)
        if multiple:
            return tuple(points)
        return points[0] if points else None

    @staticmethod
    def _empty_plots(frame):
        # 空地的裸土形成边缘连续的菱形，和建筑底座、成熟麦穗的颜色或形状不同。
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (15, 129, 168), (23, 177, 216))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        points = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if not (52 <= w <= 194 and 0.45 * w <= h <= 0.58 * w):
                continue
            cx, cy = x + w // 2, y + h // 2
            if not 0.40 <= cv2.contourArea(contour) / (w * h) <= 0.63:
                continue
            if w > 106 and (float(hsv[cy, cx, 2]) > 217 or hsv[cy, cx, 1] < 146):
                continue
            if min(mask[cy, cx], mask[cy - h // 4, cx], mask[cy + h // 4, cx],
                   mask[cy, cx - w // 4], mask[cy, cx + w // 4]) == 0:
                continue
            points.append((cx, cy))
        return tuple(points)

    @staticmethod
    def _selected_plot(frame):
        x, y = _SELECTION_CENTER
        blue, green, red = map(int, frame[y, x])
        if not (180 <= red <= 238 and 112 <= green <= 190 and 42 <= blue <= 112
                and red - green >= 22 and green - blue >= 40):
            return None

        # 库房可以遮住一条边。确认同一菱形的三条边，且两条相邻边有连续高亮。
        half_x, half_y = 95, 55
        blue, green, red = np.moveaxis(
            frame[y - half_y:y + half_y + 1, x - half_x:x + half_x + 1], 2, 0,
        ).astype(np.int16)
        yellow = (green >= 206) & (red >= 230) & (green - blue >= 96) & (
            (red - green >= -10) & (red - green <= 47)
        )
        outline = cv2.dilate(yellow.astype(np.uint8), np.ones((5, 5), np.uint8))
        for width in range(40, 89, 2):
            vertices = np.float32((
                (half_x, half_y - width / 2), (half_x + width, half_y),
                (half_x, half_y + width / 2), (half_x - width, half_y),
            ))
            starts = vertices[:, None, :]
            ends = np.roll(vertices, -1, axis=0)[:, None, :]
            edges = np.rint(starts + _EDGE_SAMPLES * (ends - starts)).astype(np.intp)
            support = outline[edges[:, :, 1], edges[:, :, 0]].mean(axis=1)
            strong = support >= 0.76
            if np.count_nonzero(support >= 0.48) >= 3 and np.any(strong & np.roll(strong, 1)):
                return _SELECTION_CENTER
        return None

    @staticmethod
    def _green_crop_under_marker(frame, marker):
        x, y = marker
        soil = frame[y + 20:y + 45, max(0, x - 17):x + 18]
        if soil.shape[0] < 18 or soil.shape[1] < 27:
            return False
        hsv = cv2.cvtColor(soil, cv2.COLOR_BGR2HSV)
        green = cv2.inRange(hsv, (29, 75, 107), (66, 255, 255))
        return np.count_nonzero(green) >= 0.63 * green.size

    @staticmethod
    def _cane_under_marker(frame, marker):
        x, y = marker
        if not 24 <= x <= 936 or not 8 <= y <= 486:
            return False
        hsv = cv2.cvtColor(frame[y - 7:y + 52, x - 22:x + 23], cv2.COLOR_BGR2HSV)
        stalk = cv2.inRange(hsv[23:49, 15:30], (2, 100, 60), (23, 255, 183))
        leaves = cv2.inRange(hsv[:30], (43, 120, 75), (84, 255, 217))
        return np.count_nonzero(stalk) >= 125 and np.count_nonzero(leaves) >= 50

    def _plots(self, frame, screen):
        ready = self._find(frame, "wheat_ripe", _WORLD, 0.69, scales=_WORLD_SCALES,
                           multiple=True, offset=(0, -13))
        found = list(ready)
        for name, offset in (("small_ripe", (0, -18)), ("large_ripe", (0, -29))):
            for pos in self._find(frame, name, _WORLD, 0.78, scales=(0.85, 1., 1.13, 1.3), multiple=True, offset=offset):
                if all(np.hypot(pos[0]-x,pos[1]-y)>15 for x,y in found):
                    found.append(pos)
        ready = []
        for x,y in found:
            marker = self._find(frame, "ripe_sickle",
                                (max(0,x-22),max(0,y-23),min(960,x+23),min(540,y+24)),
                                0.83, scales=(0.72,0.84,1.,1.15,1.30,1.5,1.72,1.95))
            if (marker and np.hypot(marker[0] - x, marker[1] - y) < 12
                    and not is_rice_marker(frame, marker)
                    and not self._cane_under_marker(frame, marker)
                    and not self._green_crop_under_marker(frame, marker)):
                ready.append(marker)
        empty = self._empty_plots(frame)
        young = self._find(frame, "wheat_young", _WORLD, 0.80, scales=_WORLD_SCALES,
                           multiple=True, offset=(0, 6))
        tall = self._find(frame, "wheat_tall", _WORLD, 0.80, scales=_WORLD_SCALES,
                          multiple=True, offset=(0, 10))

        young += self._find(frame, "large_young", _WORLD, 0.81, scales=(0.85,1.,1.15,1.3),
                            multiple=True, offset=(3,8))

        def accessible(point):
            x, y = point
            if not (25 <= x <= 934 and 84 <= y <= (453 if screen == "map" else 388)):
                return False
            if (x < 310 and y < 130) or (screen == "map" and x < 338 and 143 <= y <= 197):
                return False
            return not (x > 485 and y < 70)

        return tuple(tuple(sorted(p for p in points if accessible(p)))
                     for points in (ready, empty, tuple(set(young + tall))))

    def inspect(self, frame):
        if frame.flags.writeable:
            return self._inspect(frame)
        if self.last_frame is not frame:
            # 顶部滚动消息不参与页面、仓库或地块判定。
            if self.last_frame is None or not np.array_equal(frame[20:], self.last_frame[20:]):
                self.last_view = self._inspect(frame)
            self.last_frame = frame
        return self.last_view

    def _inspect(self, frame, *, check_interruptions=True):
        if frame.shape[:2] != (540, 960):
            return FarmView("unknown")

        if check_interruptions and (interruption := inspect_interruption(frame)) is not None:
            return FarmView(interruption.kind, controls={"interrupt_action": interruption.point})

        find = self._find
        if (find(frame, "full_title", (295, 92, 432, 128), 0.92)
                or find(frame, "full_batch_warehouse", (410, 207, 551, 345), 0.95)):
            return FarmView("full", controls={"full_dismiss": (723, 113)})
        if (find(frame, "farm_event_dismiss", (392, 398, 567, 457), 0.91)
                and find(frame, "farm_event_card_edge", (747, 190, 825, 303), 0.90)):
            return FarmView("farm_reward", controls={"dismiss": (739, 425)})
        if (find(frame, "book_question", (408, 175, 550, 336), 0.94)
                and find(frame, "book_question_corner", (334, 78, 447, 147), 0.93)):
            return FarmView("book_question", controls={"reveal": (478, 249)})
        if (find(frame, "book_repeat_title", (373, 30, 591, 83), 0.93)
                or find(frame, "book_new_volume", (373, 30, 593, 86), 0.93)
                or find(frame, "book_entry_header", (350, 30, 525, 85), 0.92)
                or find(frame, "book_generic_corner", (327, 76, 383, 128), 0.94)):
            # 泛化使用卡框与已知的底部提示，始终点卡片及「前往查看」之外。
            controls = {"book_dismiss": (839, 400)}
            if find(frame, "book_view_button", (410, 443, 552, 500), 0.94):
                return FarmView("book_notice", controls=controls, popup_step="view")
            if find(frame, "book_continue_hint", (383, 430, 519, 457), 0.92):
                return FarmView("book_notice", controls=controls, popup_step=_book_continue_step(frame))

        if find(frame, "building_upgrade_title", (205, 56, 355, 105), 0.93):
            close = find(frame, "building_upgrade_close", (838, 48, 906, 117), 0.93)
            if close is not None:
                return FarmView("building_upgrade", controls={"close": close})

        if find(frame, "warehouse_title", (448, 49, 581, 104), 0.91):
            controls = {"close": (881, 130)}
            wheat = find(frame, "warehouse_wheat", (224, 125, 308, 197), 0.92)
            if wheat:
                controls["wheat_row"] = wheat
            count = read_stock(frame) if wheat else None
            if wheat and find(frame, "wheat_label", (235, 231, 294, 270), 0.93):
                button = find(frame, "sell_caption", (188, 376, 281, 422), 0.93)
                caption = find(frame, "wheat_sale_caption", (184, 377, 276, 421), 0.89)
                if not (button or caption):
                    from farm_crop_sale import _quote_control

                    # 金额位数会使居中文案落在分数像素，仍使用相同按钮模板及阈值。
                    button = _quote_control(frame, self._sized("sell_caption", 1.0), (188, 376, 281, 422), 0.93)
                if button or caption:
                    controls["sale_confirm"] = (256, 398)
                    return FarmView("sale", controls=controls, wheat_count=count,
                                    sale_amount=read_sale_amount(frame, count))
            return FarmView("warehouse", controls=controls, wheat_count=count)

        warehouse_button = find(frame, "warehouse_button", (75, 75, 910, 408), 0.93)
        if warehouse_button:
            return FarmView("warehouse_selected", controls={"warehouse_open": warehouse_button})

        seed = find(frame, "seed_wheat", (217, 412, 289, 489), 0.91)
        if seed and find(frame, "seed_end", (667, 411, 748, 490), 0.91):
            selected = self._selected_plot(frame)
            ready, empty, growing = self._plots(frame, "seed")
            controls = {"wheat_seed": seed}
            if selected:
                controls["selected_empty"] = selected
                empty = empty + (selected,)
            return FarmView("seed", ready, empty, growing, controls)

        sickle = (find(frame, "sickle_tool", (430, 405, 531, 507), 0.92)
                  or find(frame, "sickle_tool_large", (425, 396, 537, 490), 0.93))
        if sickle:
            ready, empty, growing = self._plots(frame, "sickle")
            controls = {"sickle_tool": sickle}
            # 大地被选中时，金色投影同时染亮麦穗和小镰刀，普通成熟模板可能漏掉。
            selected_body = find(frame, "large_ripe_selected_body", (414, 236, 548, 307),
                                 0.89, scales=(0.9, 1., 1.1))
            if selected_body:
                selected_marker = find(
                    frame, "large_ripe_selected_sickle", (451, 208, 510, 259),
                    0.91, scales=(0.9, 1., 1.1),
                )
                if (selected_marker and abs(selected_marker[0] - selected_body[0]) <= 9
                        and 29 <= selected_body[1] - selected_marker[1] <= 49):
                    controls["sickle_selected_large"] = (selected_body[0] + 1, selected_body[1] - 3)
                    controls["sickle_selected_marker"] = selected_marker
            return FarmView("sickle", ready, empty, growing, controls)

        if not ((find(frame, "map_back", (883, 20, 950, 60), 0.82) or find(frame,"map_shop",(620,452,680,506),0.90))
                and find(frame, "map_edit", (525, 469, 590, 520), 0.88)):
            return FarmView("unknown")

        controls = warehouse_map_controls(self, frame)
        ready, empty, growing = self._plots(frame, "map")
        return FarmView("map", ready, empty, growing, controls)



