"""以本机 Windows OCR 核对作物详情中的两字品名。"""

import asyncio
from functools import lru_cache

import cv2
import numpy as np

try:
    import winrt.windows.foundation
    from winrt.windows.globalization import Language
    from winrt.windows.graphics.imaging import BitmapDecoder
    from winrt.windows.media.ocr import OcrEngine
    from winrt.windows.storage.streams import DataWriter, InMemoryRandomAccessStream
except ImportError:
    OcrEngine = None


def available():
    return OcrEngine is not None and OcrEngine.is_language_supported(Language("zh-Hans-CN"))


async def _recognize(engine, image):
    ok, payload = cv2.imencode(".png", image)
    if not ok:
        return ""
    with InMemoryRandomAccessStream() as stream, DataWriter(stream.get_output_stream_at(0)) as writer:
        writer.write_bytes(payload.tobytes())
        await writer.store_async()
        writer.detach_stream()
        stream.seek(0)
        decoder = await BitmapDecoder.create_async(stream)
        with (await decoder.get_software_bitmap_async()) as bitmap:
            result = await engine.recognize_async(bitmap)
    return "".join(result.text.split())


async def _read_label(patch):
    engine = OcrEngine.try_create_from_language(Language("zh-Hans-CN"))
    if not engine:
        return ""
    votes = {}
    seen = set()
    for zoom, lower, thin, repeat in ((8, 138, 0, False), (8, 126, 6, False), (4, 138, 0, False),
                                     (6, 125, 0, True), (8, 138, 0, True), (8, 126, 6, True)):
        scaled = cv2.resize(patch, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
        if thin:
            scaled = cv2.dilate(scaled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thin, thin)))
        image = np.clip((scaled.astype(np.float32) - lower) * 2, 0, 255).astype(np.uint8)
        if repeat:
            gap = np.full((image.shape[0], 55), 255, dtype=np.uint8)
            image = np.hstack((image, gap, image))
        image = cv2.copyMakeBorder(image, 20, 20, 30, 30, cv2.BORDER_CONSTANT, value=255)
        text = await _recognize(engine, image)
        if repeat and len(text) == 4 and text[:2] == text[2:]:
            text = text[:2]
        if len(text) == 2 and all("\u4e00" <= letter <= "\u9fff" for letter in text):
            seen.add(text)
            votes[text] = votes.get(text, 0) + 1
    if len(seen) == 1:
        label = seen.pop()
        if votes[label] >= 2:
            return label
    return ""


@lru_cache(maxsize=24)
def _read(pixels):
    if not available():
        return ""
    try:
        return asyncio.run(_read_label(np.frombuffer(pixels, dtype=np.uint8).reshape(17, 55)))
    except (OSError, RuntimeError, ValueError):
        return ""


def read_crop_title(frame):
    patch = cv2.cvtColor(frame[284:301, 453:508], cv2.COLOR_BGR2GRAY)
    return _read(np.ascontiguousarray(patch).tobytes())
