"""提供七步杀截图的坐标换算和本机中文 OCR。"""

import asyncio
from dataclasses import dataclass, field
from io import BytesIO
import math
from pathlib import Path
import unicodedata

from PIL import Image, ImageOps

try:
    import winrt.windows.foundation
    import winrt.windows.foundation.collections
    from winrt.windows.globalization import Language
    from winrt.windows.graphics.imaging import BitmapDecoder
    from winrt.windows.media.ocr import OcrEngine
    from winrt.windows.storage.streams import DataWriter, InMemoryRandomAccessStream
except ImportError as exc:
    _WINRT_ERROR = exc
    OcrEngine = None
else:
    _WINRT_ERROR = None


Box = tuple[int, int, int, int]
Region = tuple[float, float, float, float]
Point = tuple[int, int]


class VisionError(RuntimeError):
    """截图不可读、OCR 未安装或识别调用失败。"""


def normalize_text(text: str) -> str:
    """统一全半角及大小写，忽略 OCR 插入的空格和标点。"""
    return "".join(char for char in unicodedata.normalize("NFKC", text).casefold() if char.isalnum())


@dataclass(frozen=True)
class Frame:
    image: Image.Image = field(repr=False)

    @classmethod
    def from_png(cls, data: bytes) -> "Frame":
        try:
            with Image.open(BytesIO(data), formats=("PNG",)) as image:
                return cls(image.convert("RGB"))
        except (OSError, ValueError) as exc:
            raise VisionError(f"无法读取设备返回的 PNG 截图（{len(data)} 字节）") from exc

    @classmethod
    def open(cls, path: str | Path) -> "Frame":
        try:
            with Image.open(path) as image:
                return cls(image.convert("RGB"))
        except (OSError, ValueError) as exc:
            raise VisionError(f"无法打开截图 {path}") from exc

    @property
    def size(self) -> tuple[int, int]:
        return self.image.size

    def box(self, region: Region | None = None) -> Box:
        width, height = self.size
        if region is None:
            return (0, 0, width, height)
        left, top, right, bottom = region
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError(f"无效的截图范围 {region!r}")
        return (math.floor(left * width), math.floor(top * height),
                math.ceil(right * width), math.ceil(bottom * height))

    def crop(self, region: Region | None = None) -> Image.Image:
        return self.image.crop(self.box(region))

    def point(self, point: tuple[float, float]) -> Point:
        x, y = point
        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError(f"无效的截图坐标 {point!r}")
        width, height = self.size
        return min(round(x * width), width - 1), min(round(y * height), height - 1)


def _card_declaration_buttons(pixels, width, height):
    def brightness(x, y):
        return min(pixels[round(x / 1920 * width), round(y / 1080 * height)])

    # 滔乱、矫诏共用三行六列牌名按钮，红条和单排行为面板在同一高度。
    for y in (360, 480, 600):
        buttons = sum(brightness(x, y) >= 95 for x in (238, 480, 781, 1031, 1274, 1519))
        gaps = sum(brightness(x, y) < 95 for x in (433, 711, 978, 1226, 1479))
        if buttons < 5 or gaps < 4:
            return False
    return True


def response_countdown(frame: Frame) -> dict | None:
    """识别判定弹窗和操作区红条，返回布局及填充比例。"""
    width, height = frame.size
    pixels = frame.image.load()
    for layout, left, right, rows in (
        ("shared_pick", 514, 1406, (516, 519, 522, 525)),
        ("shared_pick_response", 514, 1406, (608, 611, 614, 617)),
        ("judgment", 514, 1406, (587, 590, 593, 596)),
        ("option_dialog", 514, 1406, (653, 656, 659, 662)),
        ("judgment", 514, 1406, (672, 675, 678, 681)),
        ("single_row_picker", 514, 1406, (703, 706, 709, 712)),
        ("single_row_picker_confirm", 514, 1406, (722, 725, 728, 731)),
        ("card_declaration", 602, 1318, (722, 725, 728, 731)),
        ("pindian_reward", 514, 1406, (733, 736, 739, 742)),
        ("yingshi_reward", 514, 1406, (752, 755, 758, 761)),
        ("skill_choice", 514, 1406, (767, 770, 773, 776)),
        ("battle", 406, 1514, (789, 792, 795, 798)),
        ("skill_modifier", 514, 1406, (800, 803, 806, 809)),
        ("skill_card_picker", 514, 1406, (813, 816, 819, 822)),
        ("card_picker", 514, 1406, (839, 842, 845, 848)),
        ("card_picker_confirm", 514, 1406, (858, 862, 866, 869)),
        ("card_picker_confirm", 514, 1406, (869, 872, 875, 878)),
        ("field_card_picker", 514, 1406, (886, 889, 892, 895)),
        ("deck_reorder", 514, 1406, (899, 902, 905, 908)),
        ("qingzheng", 514, 1406, (910, 913, 916, 919)),
    ):
        red_columns = []
        scan_rows = [round(row / 1080 * height) for row in rows]
        for x in range(left, right, 4):
            # 红段须从左端开始。左侧没有红段时，后面的像素无法使该行命中。
            if x == left + 36 and not red_columns:
                break
            screen_x = round(x / 1920 * width)
            red_count = sum(
                r >= 170 and g <= 105 and r - max(g, b) >= 100
                for r, g, b in (pixels[screen_x, y] for y in scan_rows)
            )
            if red_count >= 2:
                red_columns.append(x)
        if len(red_columns) < 8 or red_columns[0] - left > 32:
            continue
        # 只统计连着的红段，排除同一行的零星红色图标，允许技能文案压住中段。
        last = next((x for x, following in zip(red_columns, red_columns[1:])
                     if following - x > 240), red_columns[-1])
        if layout == "single_row_picker_confirm" and _card_declaration_buttons(pixels, width, height):
            layout = "card_declaration"
        reading = {"layout": layout, "fill_percent": round(100 * (last - left + 4) / (right - left))}
        if layout == "judgment" and rows[0] > 650:
            reading["control_row"] = "lower"
        return reading
    return None


@dataclass
class CountdownRefresh:
    """上一输入之后，观察原有倒计时是否消失或从右侧回填。"""

    lowest_fill: int | None = None
    empty_frames: int = 0
    layout: str = "judgment"

    def refreshed(self, reading: dict | None, *, first=False) -> bool:
        if reading is None or reading["layout"] != self.layout:
            self.empty_frames += 1
            return False
        fill = reading["fill_percent"]
        if first:
            return True
        minimum = self.lowest_fill
        reappeared = self.empty_frames >= 2 and (self.layout == "battle" or fill >= 90)
        changed = reappeared or (fill >= 90 and minimum is not None and fill - minimum >= 5)
        self.lowest_fill = fill if minimum is None else min(minimum, fill)
        self.empty_frames = 0
        return changed

    def submitted(self, reading: dict | None) -> None:
        self.lowest_fill = reading["fill_percent"] if reading and reading["layout"] == self.layout else None
        self.empty_frames = 0


JudgmentCountdown = CountdownRefresh


@dataclass(frozen=True)
class TextMatch:
    text: str
    box: Box
    words: tuple["TextMatch", ...] = field(default=(), repr=False)

    @property
    def center(self) -> Point:
        left, top, right, bottom = self.box
        return (left + right) // 2, (top + bottom) // 2


def _enclose(matches: tuple[TextMatch, ...]) -> Box:
    return (min(item.box[0] for item in matches), min(item.box[1] for item in matches),
            max(item.box[2] for item in matches), max(item.box[3] for item in matches))


def _phrase_boxes(line: TextMatch, labels: tuple[str, ...]) -> tuple[TextMatch, ...]:
    # 中文 OCR 可能逐字分词。用相邻词的边框定位短语，避免点到整行的中心。
    words = line.words or (line,)
    characters = []
    rects = []
    for word in words:
        compact = normalize_text(word.text)
        left, top, right, bottom = word.box
        for index, char in enumerate(compact):
            characters.append(char)
            a = left + (right - left) * index / len(compact)
            b = left + (right - left) * (index + 1) / len(compact)
            rects.append((math.floor(a), top, math.ceil(b), bottom))
    sentence = "".join(characters)
    found = []
    for label in labels:
        start = sentence.find(label)
        while start != -1:
            end = start + len(label)
            found.append((start, end, label))
            start = sentence.find(label, start + 1)
    matches = []
    included_end = -1
    for start, end, label in sorted(found, key=lambda part: (part[0], -part[1])):
        if end <= included_end:
            continue
        included_end = end
        span = rects[start:end]
        box = (min(rect[0] for rect in span), min(rect[1] for rect in span),
               max(rect[2] for rect in span), max(rect[3] for rect in span))
        matches.append(TextMatch(label, box))
    return tuple(matches)


class WindowsOcr:
    """使用 Windows 的简体中文 OCR，返回原始截图像素坐标。"""

    def __init__(self, language: str = "zh-Hans-CN") -> None:
        self.language = language

    def available(self) -> bool:
        return OcrEngine is not None and OcrEngine.is_language_supported(Language(self.language))

    async def _recognize(self, data: bytes, to_frame_box) -> tuple[TextMatch, ...]:
        engine = OcrEngine.try_create_from_language(Language(self.language))
        if not engine:
            raise VisionError(f"Windows OCR 未安装 {self.language} 识别语言")
        with InMemoryRandomAccessStream() as stream, DataWriter(stream.get_output_stream_at(0)) as writer:
            writer.write_bytes(data)
            await writer.store_async()
            writer.detach_stream()
            stream.seek(0)
            decoder = await BitmapDecoder.create_async(stream)
            with (await decoder.get_software_bitmap_async()) as bitmap:
                result = await engine.recognize_async(bitmap)
        lines = []
        for line in result.lines:
            words = tuple(TextMatch(word.text, to_frame_box(word.bounding_rect)) for word in line.words)
            if words:
                lines.append(TextMatch(line.text, _enclose(words), words))
        return tuple(lines)

    def read(
        self,
        frame: Frame,
        region: Region | None = None,
        *,
        scale: float = 1.0,
        contrast: bool = False,
    ) -> tuple[TextMatch, ...]:
        if not self.available():
            if _WINRT_ERROR:
                raise VisionError("Windows OCR 依赖未安装，请用项目 .venv 安装 requirements.txt") from _WINRT_ERROR
            raise VisionError(f"Windows OCR 未安装 {self.language} 识别语言")
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"无效的 OCR 缩放比例 {scale!r}")
        bounds = frame.box(region)
        left, top, right, bottom = bounds
        width, height = right - left, bottom - top
        patch = frame.image.crop(bounds)
        max_size = OcrEngine.max_image_dimension
        scale = min(scale, max_size / width, max_size / height)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        if size != patch.size:
            patch = patch.resize(size, Image.Resampling.LANCZOS)
        if contrast:
            patch = ImageOps.autocontrast(ImageOps.grayscale(patch))
        payload = BytesIO()
        patch.save(payload, format="PNG", compress_level=1)

        def to_frame_box(rect) -> Box:
            # 用实际的缩放宽高回算，处理裁剪和缩放时的四舍五入。
            fx, fy = width / size[0], height / size[1]
            return (max(left, left + math.floor(rect.x * fx)),
                    max(top, top + math.floor(rect.y * fy)),
                    min(right, left + math.ceil((rect.x + rect.width) * fx)),
                    min(bottom, top + math.ceil((rect.y + rect.height) * fy)))

        try:
            return asyncio.run(self._recognize(payload.getvalue(), to_frame_box))
        except (OSError, RuntimeError, ValueError) as exc:
            if isinstance(exc, VisionError):
                raise
            raise VisionError(f"Windows OCR 调用失败：{exc}") from exc

    def find(
        self,
        frame: Frame,
        labels: str | tuple[str, ...] | list[str],
        region: Region | None = None,
        *,
        scale: float = 1.0,
        exact: bool = False,
        contrast: bool = False,
    ) -> tuple[TextMatch, ...]:
        if isinstance(labels, str):
            labels = (labels,)
        wanted = tuple(dict.fromkeys(filter(None, map(normalize_text, labels))))
        if not wanted:
            return ()
        lines = self.read(frame, region, scale=scale, contrast=contrast)
        if exact:
            return tuple(line for line in lines if normalize_text(line.text) in wanted)
        return tuple(match for line in lines for match in _phrase_boxes(line, wanted))
