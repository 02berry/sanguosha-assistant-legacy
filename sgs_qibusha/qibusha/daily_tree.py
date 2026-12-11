"""按气泡的局部图案寻找可摘元宝，树的等级和大小不参与定位。"""

from functools import lru_cache

from PIL import Image


BUBBLE_FILENAMES = tuple(f"tree_bubble_{variant}.png" for variant in ("light", "dark", "light2", "dark2"))


@lru_cache(maxsize=2)
def _bubble_patterns(directory):
    patterns = []
    for name in BUBBLE_FILENAMES:
        path = directory / name
        with Image.open(path) as source:
            diameter = source.width // 4
            for size in (diameter - 2, diameter, diameter + 2):
                patch = source.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
                mid = size // 2
                samples = [(x, y, patch.getpixel((mid + x, mid + y)))
                           for y in range(-mid + 2, mid - 1, 3)
                           for x in range(-mid + 2, mid - 1, 3)
                           if x*x + y*y <= (mid - 2)**2]
                patterns.append(tuple(samples))
    return tuple(patterns)


def find_ingots(image, directory):
    """返回画面上匹配的元宝气泡中心，坐标采用 1920×1080 基准。"""
    patterns = _bubble_patterns(directory)
    frame = image.convert("RGB").resize((480, 270), Image.Resampling.BILINEAR)
    pixels = frame.load()
    candidates = []
    for y in range(21, 183, 2):
        for x in range(65, 413, 2):
            red, green, blue = pixels[x, y]
            if red < 151 or green < 105 or blue > 128 or red - blue < 57:
                continue
            best = 24.0
            for pattern in patterns:
                cost = 0
                maximum = 3 * len(pattern) * best
                for dx, dy, (r, g, b) in pattern:
                    rr, gg, bb = pixels[x + dx, y + dy]
                    cost += abs(rr - r) + abs(gg - g) + abs(bb - b)
                    if cost >= maximum:
                        break
                else:
                    best = cost / (3 * len(pattern))
            if best < 24.0:
                candidates.append((best, x, y))
    selected = []
    for score, x, y in sorted(candidates):
        if all((x - px)**2 + (y - py)**2 > 15**2 for _, px, py in selected):
            selected.append((score, x, y))
    return [(x * 4, y * 4, round(score, 1)) for score, x, y in selected]
