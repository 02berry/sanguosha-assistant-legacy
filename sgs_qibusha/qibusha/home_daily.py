"""家园伙伴体检与留种后赠送作物。"""

import re

from PIL import Image, ImageChops, ImageStat

from .game import region
from .replay import ReplayError, ScreenTimeout
from .vision import normalize_text


PARTNER_TITLES = {"guard_name": "小小侍卫", "zhenji": "小小甄姬", "tiger_name": "小小白虎", "zhao_name": "小小赵云"}
PARTNER_ROWS = (300, 460, 613, 770, 925)
SEED_RESERVE = 12
HOUSE_SEEDS = {"小麦": "wheat", "冬瓜": "melon", "水稻": "rice", "大豆": "soy"}
RICE_PLOTS = ((370, 725), (442, 761), (298, 761), (514, 797), (658, 869), (586, 833),
              (230, 797), (370, 797), (514, 869), (442, 833), (298, 833), (370, 869))


def storage_full(game, screen):
    if game.hit(screen, "daily_home_storage_full"):
        return True
    text = "".join(normalize_text(row.text) for row in game.lines(screen, (616, 855, 1292, 944), scale=1.15))
    return "背包已满" in text or "背包己满" in text or "仓库已满" in text


def locate_rice(game, screen):
    markers = field_markers(game, screen)
    if len(markers) >= 4:
        return screen, markers
    for start, end in (((1500, 849), (845, 608)), ((1500, 847), (685, 672)),
                       ((1500, 843), (698, 670)), ((902, 850), (906, 313))):
        game.replay.check_stop()
        game.replay.device.swipe(game.point(screen, *start), game.point(screen, *end), 440)
        game.replay.delay(.58)
        screen = game.screen_for("daily_home_base")
        markers = field_markers(game, screen)
    return screen, markers


def number(game, screen, bounds, *, approximate=False):
    counts = {}
    for scale, contrast in ((1.25, False), (1.8, True), (2.35, False), (3, True)):
        digits = set()
        for row in game.lines(screen, bounds, scale=scale, contrast=contrast):
            text = normalize_text(row.text)
            pattern = r"(\d{1,6})$" if approximate else r"^(\d{1,6})$"
            if found := re.search(pattern, text):
                digits.add(int(found[1]))
        if len(digits) == 1:
            value = digits.pop()
            counts[value] = counts.get(value, 0) + 1
    strong = [value for value, count in counts.items() if count >= 2]
    return strong[0] if len(strong) == 1 else None


def offered_crop(game, screen):
    texts = []
    for scale in (1.3, 1.75):
        texts.extend(row.text for row in game.lines(screen, (584, 313, 1351, 363), scale=scale))
    for text in map(normalize_text, texts):
        for crop, labels in {"水稻": ("水稻", "丿孓稻"), "小麦": ("小麦",), "冬瓜": ("冬瓜",),
                             "大豆": ("大豆",)}.items():
            if any(label in text for label in labels):
                return crop
    return None


def visit_partners(game, *, read_offers):
    game.goto("daily_home_partner_button", "daily_home_partner_panel")
    partners = []
    seen = set()
    for y in PARTNER_ROWS:
        screen = game.screen_for("daily_home_partner_panel")
        game.point_on(screen, 113, y)
        game.replay.delay(.26)
        screen = game.screen_for("daily_home_partner_panel")
        name = next((name for anchor, name in PARTNER_TITLES.items() if game.hit(screen, "daily_home_" + anchor)), None)
        if not name:
            rows = game.lines(screen, (466, 82, 742, 152))
            if len(rows) == 1:
                name = normalize_text(rows[0].text).replace("刁丷卜", "小小").replace("刁卜", "小小")
        if not name or name in seen:
            break
        seen.add(name)
        level = next((level for level, key in ((10, "ten"), (7, "seven"))
                      if game.hit(screen, f"daily_home_level_{key}")), None)
        if level is None:
            level = number(game, screen, (1455, 391, 1565, 477))
        placed = bool(game.exact(screen, (385, 893, 837, 960), "已放置家园中"))
        r, g, b = ImageStat.Stat(screen.frame.crop(region(1412, 878, 1472, 932))).mean
        offer = game.hit(screen, "daily_home_offer_active") if g - b >= 16 else None
        record = {"name": name, "level": level, "row": y, "placed": placed, "can_give": bool(offer)}
        if read_offers and offer:
            game.replay.tap(offer)
            dialog = game.screen_for("daily_home_offer_dialog")
            record["crop"] = offered_crop(game, dialog)
            record["offerable"] = number(game, dialog, (777, 580, 1161, 632), approximate=True)
            close_offer(game, dialog)
        partners.append(record)
    return partners


def close_offer(game, screen):
    game.point_on(screen, 1690, 692)
    game.replay.wait(lambda s: s if game.hit(s, "daily_home_partner_panel")
                     and not game.hit(s, "daily_home_offer_dialog") else None, description="关闭赠送确认")


def donate(game):
    partners = visit_partners(game, read_offers=True)
    given = {}
    for partner in partners:
        crop = partner.get("crop")
        if not crop or crop in given or (partner.get("offerable") or 0) <= SEED_RESERVE:
            continue
        screen = game.screen_for("daily_home_partner_panel")
        game.point_on(screen, 113, partner["row"])
        game.replay.delay(.32)
        game.click("daily_home_offer_active")
        dialog = game.screen_for("daily_home_offer_dialog")
        available = number(game, dialog, (777, 580, 1161, 632), approximate=True)
        if offered_crop(game, dialog) != crop or available is None or available <= SEED_RESERVE:
            close_offer(game, dialog)
            continue
        amount = available - SEED_RESERVE
        editor = game.goto("daily_home_offer_number", "daily_home_keyboard_ok")
        typed = None
        for _ in range(2):
            game.replay.delay(.27)
            game.replay.device.replace_numeric_input(amount)
            game.replay.delay(.62)
            editor = game.screen_for("daily_home_keyboard_ok")
            typed = number(game, editor, (17, 59, 205, 121))
            if typed == amount:
                break
        if typed != amount:
            game.point_on(editor, 1864, 88)
            close_offer(game, game.screen_for("daily_home_offer_dialog"))
            raise ReplayError(f"{crop}输入数量未核对，已保留作物")
        game.replay.tap(game.hit(editor, "daily_home_keyboard_ok"))
        dialog = game.screen_for("daily_home_offer_dialog")
        if number(game, dialog, (891, 652, 1018, 717)) != amount:
            close_offer(game, dialog)
            raise ReplayError(f"{crop}赠送确认数量与输入不一致，已保留作物")
        game.click("daily_home_offer_confirm")
        game.replay.delay(.7)
        game.replay.wait(lambda s: s if game.hit(s, "daily_home_partner_panel")
                         and not game.hit(s, "daily_home_offer_dialog") else None, description="赠送后返回伙伴页")
        given[crop] = amount
    game.back("daily_home_base")
    return given


def field_markers(game, screen, anchor="daily_home_field_rice"):
    source = game.locators[anchor]["template"].convert("RGB")
    pattern = source.resize((source.width // 2, source.height // 2), Image.Resampling.BILINEAR)
    width, height = pattern.size
    image = screen.frame.image.resize((960, 540), Image.Resampling.BILINEAR)
    sample = [(x, y, pattern.getpixel((x, y))) for y in range(2, height - 2, 3) for x in range(2, width - 2, 3)]
    pivot = max(sample, key=lambda item: item[2][0] + item[2][1] - 2 * item[2][2])
    pixels = image.load()
    ranked = []
    for y in range(110, 466, 2):
        for x in range(36, 876, 2):
            r, g, b = pixels[x + pivot[0], y + pivot[1]]
            if r < 171 or g < 139 or b > 124:
                continue
            patch = image.crop((x, y, x + width, y + height))
            error = sum(ImageStat.Stat(ImageChops.difference(pattern, patch)).mean) / 3
            if error < 29:
                ranked.append((error, x + width / 2, y + height / 2))
    points = []
    for _, x, y in sorted(ranked):
        if all((x - px) ** 2 + (y - py) ** 2 > 24 ** 2 for px, py in points):
            points.append((x, y))
    return [(round(x * 2), round(y * 2)) for x, y in points]


def soil_plots(game, screen):
    locator = game.locators["daily_home_plot_landmark"]
    raw = locator["template"].convert("RGB")
    pattern = raw.resize((raw.width // 2, raw.height // 2), Image.Resampling.BILINEAR)
    photo = screen.frame.image.resize((960, 540), Image.Resampling.BILINEAR)
    start_x, start_y = 248, 265
    best = (1000, 0, 0)
    for dy in range(-26, 27, 2):
        for dx in range(-22, 23, 2):
            x, y = start_x + dx, start_y + dy
            patch = photo.crop((x, y, x + pattern.width, y + pattern.height))
            score = sum(ImageStat.Stat(ImageChops.difference(pattern, patch)).mean)
            if score < best[0]:
                best = (score, dx, dy)
    if best[0] >= 81:
        return []
    return [(x + 2*best[1], y + 2*best[2]) for x, y in RICE_PLOTS]


def sow(game, screen, locations, crop):
    anchor = "daily_home_seed_" + HOUSE_SEEDS[crop]
    planted = 0
    for x, y in locations:
        # 只有空地点开时才有四种作物托盘。已经发芽或正在长的田直接略过。
        center = screen.frame.crop(region(x-12, y-11, x+12, y+11)).convert("RGB")
        r, g, b = ImageStat.Stat(center).mean
        if not (r - g > 17 and g - b > 20):
            continue
        game.point_on(screen, x, y)
        try:
            panel = game.screen_for("daily_home_seed_palette", timeout=1.1)
        except ScreenTimeout:
            screen = game.screen_for("daily_home_base")
            continue
        seed = game.hit(panel, anchor)
        if not seed:
            game.point_on(panel, 1424, 498)
            raise ReplayError(f"{crop}的播种卡未认出")
        game.replay.check_stop()
        game.replay.device.swipe(seed, game.point(panel, x, y), 530)
        game.replay.delay(.33)
        if game.close_shortage(game.replay.screen()):
            return planted, True
        screen = game.screen_for("daily_home_base")
        if not game.hit(screen, "daily_home_seed_palette"):
            planted += 1
    return planted, False
