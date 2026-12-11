"""从本机客户端资源只读导出鱼类图标、大图和字体，保留来源索引。"""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import shutil
import sys

from PIL import Image, ImageDraw

from extract_fishing_atlas import open_texture


FISH = Path("ui/pic/fish/fish")
FONT_NAMES = ("wenq.ttf", "SOURCEHANSANSCN-NORMAL.ttf", "SOURCEHANSANSCN-HEAVY.ttf")


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_images(source, output):
    records = []
    for kind in ("big", "icon"):
        directory = source / FISH / kind
        for original in sorted(directory.glob("*.png")):
            if original.stem.isascii() and original.stem.isdecimal():
                fish_id = int(original.stem)
            elif kind == "icon" and original.stem == "default":
                fish_id = None
            else:
                continue
            image = open_texture(original)
            visible = image.getchannel("A").getbbox()
            if visible is None:
                raise ValueError(f"素材全透明 {original}")
            relative = Path(kind) / original.name
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            image.save(target, optimize=True)
            records.append({
                "id": fish_id,
                "kind": kind,
                "file": relative.as_posix(),
                "source": original.relative_to(source).as_posix(),
                "source_sha256": fingerprint(original),
                "width": image.width,
                "height": image.height,
                "alpha_bounds": list(visible),
            })
    records.sort(key=lambda record: (record["kind"], record["id"] is None, record["id"] or 0))
    return records


def export_fonts(font_source, output):
    records = []
    for name in FONT_NAMES:
        original = font_source / name
        if not original.is_file():
            continue
        target = output / "fonts" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, target)
        with target.open("rb") as stream:
            if stream.read(4) not in (b"\x00\x01\x00\x00", b"OTTO", b"ttcf", b"true"):
                raise ValueError(f"无法辨识字体格式 {original}")
        records.append({
            "file": target.relative_to(output).as_posix(),
            "source": str(original),
            "source_sha256": fingerprint(original),
        })
    return records


def make_preview(images, output):
    tiles = [record for record in images if record["kind"] == "icon"]
    if not tiles:
        return
    columns, cell, rows = 10, 96, (len(tiles) + 9) // 10
    sheet = Image.new("RGBA", (columns * cell, rows * cell), "#182932")
    draw = ImageDraw.Draw(sheet)
    for index, tile in enumerate(tiles):
        x = index % columns * cell
        y = index // columns * cell
        draw.rounded_rectangle((x + 4, y + 4, x + 91, y + 91), radius=8, fill="#223b47")
        with Image.open(output / tile["file"]) as original:
            sprite = original.crop(tuple(tile["alpha_bounds"]))
        sprite.thumbnail((67, 65), Image.Resampling.LANCZOS)
        sheet.alpha_composite(sprite, (x + (cell - sprite.width) // 2, y + 5 + (65 - sprite.height) // 2))
        label = str(tile["id"]) if tile["id"] is not None else "default"
        draw.text((x + cell // 2, y + 80), label, fill="#ecf3f5", anchor="mm")
    sheet.convert("RGB").save(output / "鱼图标预览.png")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="本机 minigame_fish 源目录")
    parser.add_argument("output", type=Path, help="解码 PNG 及索引输出目录")
    parser.add_argument("--fonts", type=Path, help="客户端原始字体目录")
    parser.add_argument("--decoder-dir", type=Path, help="texture2ddecoder 模块可选所在目录")
    options = parser.parse_args()
    source, output = options.source.resolve(), options.output.resolve()
    if not all((source / FISH / kind).is_dir() for kind in ("big", "icon")):
        parser.error("找不到 ui/pic/fish/fish 下的 big 和 icon 源目录")
    font_source = options.fonts.resolve() if options.fonts else None
    if output.is_relative_to(source) or (font_source and output.is_relative_to(font_source)):
        parser.error("输出目录应与原始资源分开")
    if options.decoder_dir:
        sys.path.insert(0, str(options.decoder_dir.resolve()))
    output.mkdir(parents=True, exist_ok=True)
    images = export_images(source, output)
    fonts = export_fonts(font_source, output) if font_source else []
    make_preview(images, output)
    big = {record["id"] for record in images if record["kind"] == "big"}
    icon = {record["id"] for record in images if record["kind"] == "icon" and record["id"] is not None}
    manifest = {
        "source": str(source),
        "images": images,
        "fonts": fonts,
        "big_only_ids": sorted(big - icon),
        "icon_only_ids": sorted(icon - big),
    }
    (output / "index.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"已导出 {len(big)} 个大图编号、{len(icon)} 个图标编号、{len(fonts)} 个字体文件。{output}")


if __name__ == "__main__":
    main()
