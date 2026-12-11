"""将已解码的结算鱼图缩放到离线识别所需的尺寸。"""

from argparse import ArgumentParser
from pathlib import Path

import cv2
import numpy as np


def pack_sprites(source: Path, output: Path) -> int:
    ids, sprites = [], []
    files = sorted((p for p in source.glob("*.png") if p.stem.isdecimal()), key=lambda p: int(p.stem))
    for file in files:
        image = cv2.imdecode(np.frombuffer(file.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None or image.ndim != 3 or image.shape[2] != 4 or image.shape[0] != image.shape[1]:
            raise ValueError(f"需要正方形透明结算鱼图 {file}")
        if not np.any(image[:, :, 3] >= 242):
            raise ValueError(f"结算鱼图没有可识别的实色区域 {file}")
        ids.append(int(file.stem))
        sprites.append(cv2.resize(image, (112, 112), interpolation=cv2.INTER_AREA))
    if not sprites:
        raise ValueError(f"没有找到结算鱼图 {source}")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, ids=np.array(ids, dtype=np.uint16), sprites=np.stack(sprites))
    return len(ids)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="提取后的 big 图片目录")
    parser.add_argument("output", type=Path, help="离线识别用 sprites.npz 路径")
    options = parser.parse_args()
    count = pack_sprites(options.source, options.output)
    print(f"已保存 {count} 张鱼图到 {options.output}")


if __name__ == "__main__":
    main()
