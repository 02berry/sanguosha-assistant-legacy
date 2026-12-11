"""把正式运行使用的文件打包，逐张核对无损压缩后的模板像素。"""

from __future__ import annotations

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from PIL import Image

from qibusha.__main__ import DATA, ROOT
from qibusha.catalog import read_json
from qibusha.daily_tree import BUBBLE_FILENAMES


TEMPLATE_KEYS = {"template", "hand_template"}
FIXED_UI_ASSETS = ("ui/dying_response.png", "ui/card_suit_shapes.png", "ui/stage98/g98_dismantle_panel_title.png",
                   "ui/double_sword_offer_text.png", "ui/feather_fan_convert_text.png",
                   *(f"ui/daily/{name}" for name in BUBBLE_FILENAMES))


def build(output):
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, prefix=output.stem + "-", suffix=".tmp", delete=False) as temp:
        scratch = Path(temp.name)
    source_paths = {}
    pixel_paths = {}
    source_bytes = packed_bytes = 0
    try:
        with ZipFile(scratch, "w", compression=ZIP_DEFLATED, compresslevel=5) as archive:
            def add_template(relative):
                nonlocal source_bytes, packed_bytes
                # 技能代码也用这些原始路径定义同一个定位器。压缩时保留两边的路径一致。
                if relative in FIXED_UI_ASSETS:
                    return relative
                if relative in source_paths:
                    return source_paths[relative]
                source = (DATA / relative).resolve()
                if not source.is_relative_to(DATA.resolve()):
                    raise ValueError(f"模板路径超出数据目录：{relative}")
                encoded = source.read_bytes()
                source_bytes += len(encoded)
                with Image.open(BytesIO(encoded)) as image:
                    pixels = image.convert("RGB")
                raw = pixels.tobytes()
                digest = hashlib.sha256(repr(pixels.size).encode("ascii") + raw).hexdigest()
                if digest not in pixel_paths:
                    stream = BytesIO()
                    pixels.save(stream, format="WEBP", lossless=True, method=1)
                    stream.seek(0)
                    with Image.open(stream) as restored:
                        if restored.size != pixels.size or restored.convert("RGB").tobytes() != raw:
                            raise ValueError(f"无损模板校对失败：{relative}")
                    webp = stream.getvalue()
                    data, extension = (webp, "webp") if len(webp) < len(encoded) else (encoded, source.suffix.lstrip("."))
                    path = f"ui/{digest}.{extension}"
                    archive.writestr(f"data/{path}", data, compress_type=ZIP_STORED)
                    pixel_paths[digest] = path
                    packed_bytes += len(data)
                source_paths[relative] = pixel_paths[digest]
                return source_paths[relative]

            def copy_references(value):
                if isinstance(value, dict):
                    return {key: add_template(item) if key in TEMPLATE_KEYS and isinstance(item, str)
                            else copy_references(item) for key, item in value.items()}
                if isinstance(value, list):
                    return [copy_references(item) for item in value]
                if isinstance(value, str) and value.startswith("ui/") and Path(value).suffix.lower() in (
                    ".png", ".jpg", ".jpeg", ".webp"
                ):
                    # 技能动作的素材参数使用桃、酒等字段名，也要跟定位器一起换成同一归档路径。
                    return add_template(value)
                return value

            manifests = [DATA / name for name in ("profile.json", "entry_ui.json", "settings_ui.json",
                                                  "daily_ui.json", "rehearsed.json")]
            manifests.extend(sorted((DATA / "recipes").glob("*.json")))
            for manifest in manifests:
                content = copy_references(read_json(manifest))
                archive.writestr(manifest.relative_to(ROOT).as_posix(), json.dumps(content, ensure_ascii=False))

            app = [ROOT / name for name in ("启动七步杀助手.cmd", "requirements.txt", "README.md", "七步杀攻略册.html",
                                            "三国杀回合与点击规则.md")]
            app.extend(sorted((ROOT / "qibusha").glob("*.py")))
            app.extend(sorted((DATA / "drafts").glob("*.json")))
            app.append(DATA / "source_index.json")
            if (DATA / "stage_durations.json").is_file():
                app.append(DATA / "stage_durations.json")
            app.extend(DATA / relative for relative in FIXED_UI_ASSETS)
            if (DATA / "hand_slots.json").is_file():
                app.append(DATA / "hand_slots.json")
            for path in app:
                archive.write(path, path.relative_to(ROOT).as_posix())
        with ZipFile(scratch) as archive:
            if damaged := archive.testzip():
                raise ValueError(f"运行包内容无法解压：{damaged}")
        scratch.replace(output)
    finally:
        scratch.unlink(missing_ok=True)
    print(f"运行素材 {len(source_paths)} 个路径合并为 {len(pixel_paths)} 张，"
          f"{source_bytes / 1048576:.1f} → {packed_bytes / 1048576:.1f} MiB。"
          f"运行包 {output.stat().st_size / 1048576:.1f} MiB\n{output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist" / "七步杀助手_精简运行包.zip")
    build(parser.parse_args().output)


if __name__ == "__main__":
    main()
