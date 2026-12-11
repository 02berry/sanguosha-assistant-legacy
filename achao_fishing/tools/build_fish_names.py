"""Render the client's names once so settlement lookup can run without OCR."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ASSETS = Path(__file__).resolve().parents[1] / "assets"
NORMALIZED_SIZE = (120, 24)
FONT_SIZE = 100
# The original font at ~26 px matches the 960x540 settlement screenshots.
SETTLEMENT_SCALE = 0.259
INK_ALPHA = 106


def render_name(name: str, font: ImageFont.FreeTypeFont) -> np.ndarray:
    left, top, right, bottom = font.getbbox(name)
    drawing = Image.new("L", (right - left, bottom - top))
    ImageDraw.Draw(drawing).text((-left, -top), name, font=font, fill=255)
    bounds = drawing.getbbox()
    if bounds is None:
        raise ValueError(f"字体无法绘制 {name!r}")
    drawing = drawing.crop(bounds)
    size = tuple(max(1, round(side * SETTLEMENT_SCALE)) for side in drawing.size)
    rendered = cv2.resize(np.asarray(drawing), size, interpolation=cv2.INTER_AREA)
    ink = (rendered >= INK_ALPHA).astype(np.uint8)
    x, y, width, height = cv2.boundingRect(ink)
    if not width:
        raise ValueError(f"缩放后无可用字形 {name!r}")
    return ink[y:y + height, x:x + width]


def build_name_index(catalog_path: Path, font_path: Path, output: Path) -> int:
    catalog_data = catalog_path.read_bytes()
    catalog = json.loads(catalog_data)
    names = sorted({
        record["name"]
        for species in catalog["species"].values()
        for record in (species, *species.get("aliases", ()))
    })
    if not names:
        raise ValueError("客户端鱼类目录没有名称")

    font = ImageFont.truetype(str(font_path), FONT_SIZE)
    shapes = []
    masks = []
    for name in names:
        ink = render_name(name, font)
        shapes.append(ink.shape)
        normalized = cv2.resize(ink.astype(np.float32), NORMALIZED_SIZE, interpolation=cv2.INTER_AREA)
        masks.append((normalized >= .5).astype(np.uint8))
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        names=np.asarray(names),
        masks=np.stack(masks),
        shapes=np.asarray(shapes, dtype=np.int16),
        font_sha256=sha256(font_path.read_bytes()).hexdigest(),
        catalog_sha256=sha256(catalog_data).hexdigest(),
    )
    return len(names)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("font", type=Path, help="原客户端 wenq.ttf")
    parser.add_argument("--catalog", type=Path, default=ASSETS / "fish_catalog" / "index.json")
    parser.add_argument("--output", type=Path, default=ASSETS / "fish_names.npz")
    options = parser.parse_args()
    count = build_name_index(options.catalog, options.font, options.output)
    print(f"已生成 {count} 个客户端鱼名的字形。{options.output}")


if __name__ == "__main__":
    main()
