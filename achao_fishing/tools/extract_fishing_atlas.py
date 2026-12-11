"""从本机三国杀图集导出阿超钓鱼透明识别模板和校准参考。"""

from argparse import ArgumentParser
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
import plistlib
import re
import sys

from PIL import Image


UI = Path("ui")
ANIMATION = UI / "anim" / "fish"
HUD = {
    "back": "fish_btn_back",
    "start": "fish_start_btn",
    "cast": "fish_btn_paogan",
    "lift": "fish_btn_tigan",
    "reel": "fish_btn_shouxian",
    "lift_cursor": "fish_tigan_cursor",
    "bait_empty_page": "fish_dlg_null_state",
    "got_away": "fish_lose_hint_txt_1",
    "line_broke": "fish_lose_hint_txt_2",
    "strike_up": "fish_opt_btn1",
    "strike_down": "fish_opt_btn2",
    "strike_left": "fish_opt_btn3",
    "strike_right": "fish_opt_btn4",
    "strike_wind": "fish_opt_btn5",
    "strike_fire": "fish_opt_btn6",
    "strike_thunder": "fish_opt_btn7",
    "strike_lightning": "fish_opt_btn8",
    "reference/tension_frame": "fish_progress_bg",
    "reference/tension_fill": "fish_zhangli_progress",
    "reference/tension_flag": "fish_zhangli_flag",
    "reference/energy_frame": "fish_baofa_bg",
    "reference/energy_fill": "fish_baofa_progress",
    "reference/health_frame": "fish_hp_bg",
    "reference/health_fill": "fish_hp_bar",
    "reference/hourglass": "fish_time_hourglass",
    "reference/strike_prompt": "fish_ex_teleprompter",
    "reference/bait_panel": "fish_bg_fishbait",
    "reference/bait_selected": "fish_using_btn_state",
}
SPINE = {
    "bite1": ("SS_DY_gantanhao", "t2_000"),
    "bite2": ("SS_DY_gantanhao", "t1_000"),
    "bite3": ("SS_DY_gantanhao", "t3_000"),
    "swing_text": ("SS_DY_baigantixing", "baigan_000"),
    "reference/swing_arrow": ("SS_DY_baigantixing", "baofa000"),
    "burst_text": ("SS_DY_baofatixing", "baofa_000"),
    "evolution_normal": ("SS_DY_dna_jinhuazi", "jh"),
    "evolution_super": ("SS_DY_dna_jinhuazi", "jh2"),
    "evolution_ascend": ("SS_DY_dna_jinhuazi", "jh3"),
    "evolution_ultimate": ("SS_DY_dna_jinhuazi", "jh4"),
    "evolution_failed": ("SS_DY_dna_jinhuazi", "jhsb"),
    "evolution_warning": ("SS_DY_dna_jijiangjinhua", "21"),
}
ASTC_MAGIC = b"\x13\xab\xa1\x5c"
SPINE_ENTRY = re.compile(
    r"^([^\s:]+)\s*\n  rotate: (true|false)\s*\n  xy: ([^\n]+)"
    r"\n  size: ([^\n]+)",
    re.MULTILINE,
)


def numbers(value):
    return tuple(map(int, re.findall(r"-?\d+", value)))


@lru_cache(maxsize=4)
def open_texture(path):
    data = path.read_bytes()
    if not data.startswith(ASTC_MAGIC):
        return Image.open(BytesIO(data)).convert("RGBA")

    try:
        from texture2ddecoder import decode_astc
    except ImportError:
        raise SystemExit("此图集使用 ASTC，请安装 texture2ddecoder 或传入 --decoder-dir。")
    block_width, block_height = data[4:6]
    width = int.from_bytes(data[7:10], "little")
    height = int.from_bytes(data[10:13], "little")
    bgra = decode_astc(data[16:], width, height, block_width, block_height)
    return Image.frombytes("RGBA", (width, height), bgra, "raw", "BGRA")


def extract_texture(image, bounds, rotated, rotation):
    x, y, w, h = bounds
    width, height = (h, w) if rotated else (w, h)
    if min(x, y) < 0 or min(width, height) <= 0 or x + width > image.width or y + height > image.height:
        raise ValueError(f"图集坐标越界 {bounds} in {image.size}")
    patch = image.crop((x, y, x + width, y + height))
    # plist 和 Spine 使用不同的旋转约定。
    return patch.transpose(rotation) if rotated else patch


@lru_cache(maxsize=4)
def spine_frames(path):
    return {
        name: ((*numbers(point), *numbers(size)), rotation == "true")
        for name, rotation, point, size in SPINE_ENTRY.findall(path.read_text(encoding="utf-8"))
    }


def save_image(output, name, image, atlas, metadata, entry, bounds, rotated):
    alpha = image.getchannel("A")
    alpha_bounds = alpha.getbbox()
    if not alpha_bounds:
        raise ValueError(f"模板全透明 {name}")
    target = output / f"{name}.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target)
    return {
        "file": target.relative_to(output).as_posix(),
        "size": image.size,
        "alpha_bounds": alpha_bounds,
        "atlas": atlas.as_posix(),
        "metadata": metadata.as_posix(),
        "entry": entry,
        "atlas_frame": bounds,
        "atlas_rotated": rotated,
    }


def extract(source, output):
    paths = []
    atlas, metadata = UI / "fish.png", UI / "fish.plist"
    with (source / metadata).open("rb") as handle:
        frames = plistlib.load(handle)["frames"]
    image = open_texture(source / atlas)
    for name, entry in HUD.items():
        frame = frames[entry + ".png"]
        bounds = numbers(frame["frame"])
        rotated = frame["rotated"]
        sprite = extract_texture(image, bounds, rotated, Image.Transpose.ROTATE_90)
        left, top, width, height = numbers(frame["sourceColorRect"])
        if (width, height) != sprite.size:
            raise ValueError(f"图集裁剪后的尺寸不符 {entry}")
        canvas = Image.new("RGBA", numbers(frame["sourceSize"]))
        canvas.paste(sprite, (left, top))
        paths.append(save_image(output, name, canvas, atlas, metadata, entry, bounds, rotated))

    for name, (stem, entry) in SPINE.items():
        atlas, metadata = ANIMATION / f"{stem}.png", ANIMATION / f"{stem}.atlas.txt"
        bounds, rotated = spine_frames(source / metadata)[entry]
        sprite = extract_texture(open_texture(source / atlas), bounds, rotated, Image.Transpose.ROTATE_270)
        paths.append(save_image(output, name, sprite, atlas, metadata, entry, bounds, rotated))
    (output / "index.json").write_text(json.dumps(paths, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return len(paths)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="包含 ui/ 的 minigame_fish 本机资源目录")
    parser.add_argument("output", type=Path, help="透明 PNG 和索引输出目录")
    parser.add_argument("--decoder-dir", type=Path, help="ASTC 解码 Python 模块的可选目录")
    options = parser.parse_args()
    source, output = options.source.resolve(), options.output.resolve()
    if not (source / UI / "fish.plist").is_file():
        parser.error("源目录应包含 ui/fish.plist")
    if output.is_relative_to(source):
        parser.error("输出目录应与原始资源分开")
    if options.decoder_dir:
        sys.path.insert(0, str(options.decoder_dir.resolve()))
    count = extract(source, output)
    print(f"已导出 {count} 个透明模板及索引 {output / 'index.json'}")


if __name__ == "__main__":
    main()
