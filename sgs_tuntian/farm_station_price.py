"""读取并校验驿站缺料弹窗中的元宝报价及确认、取消按钮。"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from unicodedata import normalize

import cv2


_PRICE = re.compile(
    r"(?<![A-Za-z\d.,])(?:(?P<before>\d[\d,.]*)元宝|元宝[:×x]?(?P<after>\d[\d,.]*))(?![A-Za-z\d.,])"
)
_CONFIRM = {"快速补充", "确认补充", "确定补充", "确认", "确定"}
_CANCEL = {"取消", "关闭"}
_COST = ("花费", "消耗", "支付", "使用", "需要", "价格", "费用", "需")
_DENIED = (
    "加速", "立即返回", "提前到达", "立即到达", "剩余", "余额", "至少", "最高",
    "约", "起价", "以内", "以上", "不少于", "不超过", "或", "优惠", "¥", "人民币",
)
_CROP = (194, 110, 766, 431)

_WINRT = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile,Windows.Storage,ContentType=WindowsRuntime]
$null = [Windows.Storage.FileAccessMode,Windows.Storage,ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.IRandomAccessStream,Windows.Storage.Streams,ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics.Imaging,ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.SoftwareBitmap,Windows.Graphics.Imaging,ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine,Windows.Media.Ocr,ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrResult,Windows.Media.Ocr,ContentType=WindowsRuntime]
$null = [Windows.Globalization.Language,Windows.Globalization,ContentType=WindowsRuntime]
$method = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
} | Select-Object -First 1
function Read-Result($Operation, $Type) {
    $task = $method.MakeGenericMethod($Type).Invoke($null, @($Operation))
    $task.GetAwaiter().GetResult()
}
$file = Read-Result ([Windows.Storage.StorageFile]::GetFileFromPathAsync($env:SGS_TUNTIAN_QUOTE_PNG)) ([Windows.Storage.StorageFile])
$stream = Read-Result ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
try {
    $decoder = Read-Result ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $image = Read-Result ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage([Windows.Globalization.Language]::new('zh-Hans-CN'))
    if ($null -eq $engine) { throw 'No Chinese OCR recognizer.' }
    $result = Read-Result ($engine.RecognizeAsync($image)) ([Windows.Media.Ocr.OcrResult])
    $lines = @($result.Lines | ForEach-Object {
        $line = $_
        $words = @($line.Words | ForEach-Object {
            $box = $_.BoundingRect
            @{ text = $_.Text; box = @($box.X, $box.Y, $box.Width, $box.Height) }
        })
        @{ text = $line.Text; words = $words }
    })
    ConvertTo-Json -InputObject $lines -Depth 5 -Compress
} finally {
    $stream.Dispose()
}
"""


@dataclass(frozen=True)
class Quote:
    price: int | None = None
    confirm: tuple[int, int] | None = None
    cancel: tuple[int, int] | None = None


def _compact(text):
    return "".join(normalize("NFKC", text).split()).replace("寶", "宝").replace("衤卜", "补")


def _button_words(lines):
    labels = _CONFIRM | _CANCEL
    matches = []
    for line in lines:
        words = line["words"]
        for index, word in enumerate(words):
            text = ""
            x, y, _, height = word["box"]
            right = x
            for part in words[index:index + 4]:
                px, py, width, _ = part["box"]
                if px - right > 11 or abs(py - y) > 7:
                    break
                text += _compact(part["text"])
                right = px + width
                if text in labels and 12 <= right - x <= 116 and 8 <= height <= 34:
                    matches.append((text, (round((x + right) / 2), round(y + height / 2))))
                if len(text) >= 4 or not any(label.startswith(text) for label in labels):
                    break
    return matches


def classify_quote(lines):
    """只有明确的缺料报价和同一行的确认、取消按钮才给出购买点。"""
    text = [_compact(line["text"]) for line in lines]
    all_text = " ".join(text)
    materials = "补充" in all_text and (
        "快速补充" in all_text or any(subject in all_text for subject in ("材料", "货物", "装载", "缺少"))
    )
    if not materials or any(word in all_text for word in _DENIED):
        return Quote()

    buttons = _button_words(lines)
    cancels = {point for label, point in buttons if label in _CANCEL and point[1] >= 235}
    cancel = next(iter(cancels)) if len(cancels) == 1 else None
    amounts = [(index, found) for index, line in enumerate(text) for found in _PRICE.finditer(line)]
    if len(amounts) != 1 or cancel is None:
        return Quote(cancel=cancel)
    index, match = amounts[0]
    amount = match["before"] or match["after"]
    if not re.fullmatch(r"[1-9]\d{0,3}|[1-9]\d{0,2}(?:,\d{3})+", amount):
        return Quote(cancel=cancel)
    if not any(word in text[index] for word in _COST) and not any(
        text[index] == text_amount for text_amount in (f"{amount}元宝", f"元宝{amount}", f"元宝:{amount}")
    ):
        return Quote(cancel=cancel)
    amount_y = max((word["box"][1] + word["box"][3] for word in lines[index]["words"]), default=540)
    confirms = {
        point for label, point in buttons
        if label in _CONFIRM and point[1] >= amount_y + 6 and abs(point[1] - cancel[1]) <= 15
        and 56 <= abs(point[0] - cancel[0]) <= 440
    }
    confirm = next(iter(confirms)) if len(confirms) == 1 else None
    return Quote(int(amount.replace(",", "")), confirm, cancel)


def read_quote(frame, *, scale=2.0):
    left, top, right, bottom = _CROP
    region = cv2.resize(frame[top:bottom, left:right], None, fx=scale, fy=scale,
                        interpolation=cv2.INTER_CUBIC)
    ok, png = cv2.imencode(".png", region)
    if not ok:
        return Quote()
    folder = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    powershell = folder / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    script = base64.b64encode(_WINRT.encode("utf-16-le")).decode("ascii")
    try:
        with TemporaryDirectory(prefix="sgs-tuntian-ocr-") as temporary:
            image = Path(temporary) / "quote.png"
            image.write_bytes(png.tobytes())
            result = subprocess.run(
                [str(powershell), "-NoProfile", "-NonInteractive", "-EncodedCommand", script],
                env={**os.environ, "SGS_TUNTIAN_QUOTE_PNG": str(image)},
                capture_output=True, encoding="utf-8", timeout=7.0, check=True,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        lines = json.loads(result.stdout)
        for line in lines:
            for word in line["words"]:
                x, y, w, h = word["box"]
                word["box"] = (left + x / scale, top + y / scale, w / scale, h / scale)
        return classify_quote(lines)
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError):
        return Quote()
