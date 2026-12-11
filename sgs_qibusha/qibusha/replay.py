"""校验画面并执行关卡指令。"""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from io import BytesIO
from time import perf_counter

from PIL import Image, ImageChops, ImageStat

from .hand import (
    LABEL_SIZE, TOPS, dimmed_hand_slot, hand_slot_origin, locate_guanxing_card, locate_hand_card, raised_hand_origin,
    raised_hand_slot,
    ready_hand_slot, same_card_identity, valid_guanxing_slot,
)
from .rescue import dying_prompt, dying_seat, load_dying_patterns, validate_seat_roi
from .seats import BATTLE_CONTROLS, fixed_hand_point
from .vision import CountdownRefresh, Frame, JudgmentCountdown, response_countdown


INPUT_INTERVAL_TARGET_MS = 1000
JUDGMENT_POINTS = {name: BATTLE_CONTROLS[name] for name in (
    "judgment_upper_confirm", "judgment_upper_cancel", "judgment_lower_confirm", "judgment_lower_cancel",
)}
JUDGMENT_FALLBACK_SECONDS = 0.4
_REUSE_SCREEN_SECONDS = 0.12
_ACTION_ALREADY_APPLIED = object()
_RETRY_STAGE = object()
_BATTLE_ENDED = object()
_RESPONSE_HINT_SECONDS = 0.8
_PLAYER_CONTROLS = (
    "battle_idle", "battle_active_confirm", "battle_cancel_button", "guide_cancel",
    "judgment_upper_confirm", "judgment_upper_cancel",
    "judgment_lower_confirm", "judgment_lower_cancel",
)
_HAND_PHASE_CONTROLS = {
    "battle_idle", "battle_countdown", "battle_disabled_confirm", "battle_active_confirm", "judgment_countdown",
}
_MAX_CLIENT_SAMPLE_GAP = 0.75


class ResponseWatch:
    """达到慢步骤阈值后，在已有截图中找等待响应的迹象。"""

    def __init__(self):
        self.first_seen = None
        self.next_sample = _RESPONSE_HINT_SECONDS

    def observe(self, screen, elapsed, notify, label):
        if self.first_seen is not None or elapsed < self.next_sample:
            return
        self.next_sample = elapsed + 0.25
        reading = response_countdown(screen.frame)
        if reading is not None:
            self.first_seen = {**reading, "after_ms": round(elapsed * 1000)}
            notify(f"{label}：红色倒计时已出现，正核对预定操作")

    def report_timeout(self, screen, timing):
        timing["response_countdown"] = {
            "first_seen": self.first_seen,
            "at_timeout": response_countdown(screen.frame),
        }


class InputTiming:
    """保留输入间的原始耗时，单独扣除双方截图间可确认的客户端结算。"""

    def __init__(self):
        self.previous_input = None
        self.previous_duration_ms = None
        self.previous_busy_frame = None
        self.client_wait = 0.0

    def observe(self, screen, sampled_at, locators, *, actionable):
        if self.previous_input is None:
            return
        if (actionable or "battle_plus" not in locators or not screen.match(locators["battle_plus"])
                or any(screen.match(locators[name]) for name in _PLAYER_CONTROLS if name in locators)):
            self.previous_busy_frame = None
            return
        # 对手响应和无操作的展示面板也有红条，须核对各自的原生提示。
        reading = response_countdown(screen.frame)
        if reading is not None:
            prompt = locators.get("battle_wait_nullification")
            reveal = locators.get("battle_readonly_reveal")
            picker = locators.get("battle_shared_pick_opponent_wait")
            waiting_for_opponent = prompt and screen.match(prompt)
            watching_reveal = (reading["layout"] in {"battle", "single_row_picker"}
                               and reveal and screen.match(reveal))
            watching_picker = (reading["layout"] in {"shared_pick", "shared_pick_response"}
                               and picker and screen.match(picker))
            if not (waiting_for_opponent or watching_reveal or watching_picker):
                self.previous_busy_frame = None
                return
        # 两张相邻画面都处于牌桌且没有可操作提示，才扣中间这一段。
        if self.previous_busy_frame is not None:
            gap = sampled_at - self.previous_busy_frame
            if 0 < gap <= _MAX_CLIENT_SAMPLE_GAP:
                self.client_wait += gap
        self.previous_busy_frame = sampled_at

    def dispatch(self, timing, now):
        if self.previous_input is not None:
            interval = (now - self.previous_input) * 1000
            client_wait = min(interval, self.client_wait * 1000)
            assistant = interval - client_wait
            timing.update(input_interval_ms=round(interval, 3), within_target=interval <= INPUT_INTERVAL_TARGET_MS,
                          assistant_interval_ms=round(assistant, 3), client_wait_ms=round(client_wait, 3))
            if self.previous_duration_ms is not None:
                timing["previous_input_duration_ms"] = self.previous_duration_ms
                timing["assistant_after_input_ms"] = round(max(0, assistant - self.previous_duration_ms), 3)
        self.previous_input = now
        self.previous_duration_ms = timing.get("input_duration_ms")
        self.previous_busy_frame = None
        self.client_wait = 0.0


def judgment_trigger(screen, countdown, mode, locator, *, row="upper"):
    reading = response_countdown(screen.frame)
    same_row = reading is not None and reading.get("control_row", "upper") == row
    fresh = countdown.refreshed(reading if same_row else None, first=mode == "first")
    return reading, fresh and len(screen.match(locator)) == 1


def rescue_trigger(screen, countdown, mode, locators, *, hand_slot=None):
    """按对应轮次红条取消响应，或者选中预置手牌。"""
    reading = response_countdown(screen.frame)
    cancel = screen.match(locators["guide_cancel"])
    if (len(cancel) != 1 or screen.match(locators["battle_active_confirm"])
            or (locators.get("battle_wait_nullification") and screen.match(locators["battle_wait_nullification"]))):
        countdown.refreshed(None)
        return reading, None
    if hand_slot is not None and not screen.match({"hand_slot_ready": hand_slot}):
        return reading, None
    fresh = countdown.refreshed(reading, first=mode == "first")
    if fresh:
        x, y = fixed_hand_point(hand_slot) if hand_slot is not None else BATTLE_CONTROLS["guide_cancel"]
        return reading, screen.frame.point((x / 1920, y / 1080))
    return reading, None


class ReplayError(RuntimeError):
    """画面或指令与预期不符。"""


class RetryStage(ReplayError):
    """当前画面已核实必须重新挑战本关。"""


class ScreenTimeout(ReplayError):
    """等待预写步骤的画面超时。"""


class BattleDefeat(ReplayError):
    """客户端已显示明确的失败结算。"""


class Stopped(ReplayError):
    """用户停止运行。"""


class Disconnected(Stopped):
    """断线且本轮关闭了自动重连。"""


@dataclass(frozen=True)
class Hit:
    center: tuple[int, int]
    text: str = ""
    source: str = ""


def _cyan_text_mask(patch):
    # 青字与底下不断缩短的红条分开，避免同一个提示因计时变化而失配。
    pixels = bytes(255 if g >= 73 and b >= 72 and g - r >= 14 and b - r >= 11
                   and abs(g - b) <= 70 else 0 for r, g, b in patch.convert("RGB").get_flattened_data())
    return Image.frombytes("L", patch.size, pixels)


def _panel_owner_glyph(image):
    """只保留面板左侧角色名的浅色笔画，去掉底色和位置偏差。"""
    mask = image.convert("L").point([0] * 146 + [255] * 110)
    box = mask.getbbox()
    if box is None:
        return None
    return mask.crop(box).resize((32, 72), Image.Resampling.BILINEAR).point([0] * 128 + [255] * 128)


class Screen:
    def __init__(self, frame, ocr):
        self.frame = frame
        self.ocr = ocr
        self.captured_at = perf_counter()
        self._matches = {}

    def _countdown_reading(self):
        if "countdown" not in self._matches:
            self._matches["countdown"] = response_countdown(self.frame)
        return self._matches["countdown"]

    def _countdown_layout(self):
        reading = self._countdown_reading()
        return reading["layout"] if reading else None

    def _hand_pose(self, slot):
        geometry = slot["count"], slot["slot"], slot.get("layout", "standard")
        key = ("hand_pose", *geometry)
        if key not in self._matches:
            if raised_hand_slot(self.frame, *geometry):
                state = "raised"
            elif ready_hand_slot(self.frame, *geometry):
                state = "ready"
            elif dimmed_hand_slot(self.frame, *geometry):
                state = "dimmed"
            else:
                state = None
            self._matches[key] = state
        return self._matches[key]

    def _template_crop(self, locator):
        width, height = self.frame.size
        box = tuple(round(value * dimension) for value, dimension in
                    zip(locator["region"], (width, height, width, height)))
        crop = self.frame.image.crop(box).convert("RGB").resize(locator["template"].size)
        return box, crop

    def match(self, locator):
        region = tuple(locator["region"]) if "region" in locator else None
        if response := locator.get("dying_response"):
            if self._countdown_layout() != "battle":
                return ()
            roi = tuple(response["seat_roi"])
            patterns = locator["dying_patterns"]
            prompt_key = ("dying_prompt", id(patterns))
            if prompt_key not in self._matches:
                self._matches[prompt_key] = dying_prompt(self.frame, patterns, _cyan_text_mask)
            if not self._matches[prompt_key]:
                return ()
            seat_key = ("dying_seat", id(patterns), roi)
            if seat_key not in self._matches:
                left, top, right, bottom = self.frame.box(roi)
                self._matches[seat_key] = (
                    (Hit(((left + right) // 2, (top + bottom) // 2)),)
                    if dying_seat(self.frame, roi, patterns) else ()
                )
            return self._matches[seat_key]
        selected = _selected_slot(locator) is not None
        slot_state = "hand_slot_selected" if selected else "hand_slot_ready"
        if "hand_slot_present" in locator:
            slot_state = "hand_slot_present"
        fixed_state = locator.get(slot_state)
        if slot := fixed_state or locator.get("recorded_slot_geometry"):
            if selected and (start := slot.get("group_start")) is not None:
                count, index, layout = slot["count"], slot["slot"], slot.get("layout", "standard")
                key = ("raised_group", count, index, layout, start)
                if key not in self._matches:
                    self._matches[key] = ()
                    if raised_hand_slot(self.frame, count, index, layout, group_start=start):
                        x = raised_hand_origin(count, index, layout, start) + 70
                        self._matches[key] = (Hit(self.frame.point((x / 1920, 945 / 1080)), source="slot_geometry"),)
                return self._matches[key]
            state = self._hand_pose(slot)
            if state == ("raised" if selected else "ready") or (state is not None and slot_state == "hand_slot_present"):
                x, y = fixed_hand_point(slot)
                return (Hit(self.frame.point((x / 1920, y / 1080)), source="slot_geometry"),)
            if state is not None or fixed_state:
                return ()
        if layout := locator.get("countdown_layout"):
            reading = self._countdown_reading()
            current = reading["layout"] if reading else None
            row = locator.get("countdown_control_row")
            if row and (not reading or reading.get("control_row", "upper") != row):
                return ()
            if current == layout or (layout == "card_picker" and current in {"card_picker_confirm", "skill_card_picker"}):
                return (Hit(self.frame.point((.5, .5))),)
            return ()
        if "max_brightness" in locator or "min_brightness" in locator:
            patch = self.frame.crop(region).convert("L")
            level = ImageStat.Stat(patch).mean[0] / 255
            if locator.get("min_brightness", 0) <= level <= locator.get("max_brightness", 1):
                left, top, right, bottom = self.frame.box(region)
                return (Hit(((left + right) // 2, (top + bottom) // 2)),)
            return ()
        if "green_button" in locator or "orange_button" in locator:
            patch = self.frame.crop(region).convert("RGB")
            pixels = patch.get_flattened_data()
            if "orange_button" in locator:
                threshold = locator["orange_button"]
                active = sum(r >= 145 and g >= 61 and r - g >= 26 and g - b >= 14 for r, g, b in pixels)
            else:
                threshold = locator["green_button"]
                active = sum(g >= 65 and g - r >= 4 and g - b >= 12 for r, g, b in pixels)
            if active >= patch.width * patch.height * threshold:
                left, top, right, bottom = self.frame.box(region)
                return (Hit(((left + right) // 2, (top + bottom) // 2)),)
            return ()
        if "hand_template" in locator:
            key = ("hand", id(locator))
            if key not in self._matches:
                limits = {"rank_limit": locator.get("rank_distance", 0.037),
                          "face_limit": locator.get("face_distance", 0.045)}
                if slot := locator.get("recorded_slot_geometry"):
                    limits["hint_offset"] = fixed_hand_point(slot)[0] - locator["slot_hint"]
                    limits["only_hint"] = True
                if "guanxing_slot" in locator:
                    points = locate_guanxing_card(self.frame, locator["hand_template"], locator["guanxing_slot"], **limits)
                else:
                    points = locate_hand_card(self.frame, locator["hand_template"], locator["hand_state"],
                                              compatible=locator.get("video_compatible", False),
                                              slot_hint=locator.get("slot_hint"),
                                              suit_only=locator.get("suit_only", False),
                                              visible_face=locator.get("visible_face", False), **limits)
                self._matches[key] = tuple(Hit(point, source="local_card") for point in points)
            return self._matches[key]
        if "selected_glow" in locator or "unselected_glow" in locator:
            patch = self.frame.crop(region).convert("RGB")
            bright = sum(
                r >= 215 and r - g >= 24 and g - b >= 38 for r, g, b in patch.get_flattened_data()
            )
            unselected = "unselected_glow" in locator
            threshold = locator["unselected_glow" if unselected else "selected_glow"]
            selected = bright >= patch.width * patch.height * threshold
            if selected != unselected:
                left, top, right, bottom = self.frame.box(region)
                return (Hit(((left + right) // 2, (top + bottom) // 2)),)
            return ()
        if "cyan_text" in locator and "template" not in locator:
            mask = _cyan_text_mask(self.frame.crop(region))
            if mask.histogram()[255] < mask.width * mask.height * locator["cyan_text"]:
                return ()
            left, top, right, bottom = self.frame.box(region)
            return (Hit(((left + right) // 2, (top + bottom) // 2)),)
        if "template" in locator:
            key = ("template", id(locator))
            if key in self._matches:
                return self._matches[key][1]
            sample = locator["template"]
            box, crop = self._template_crop(locator)
            if (mask := locator.get("panel_owner_mask")) is not None:
                actual = _panel_owner_glyph(self.frame.image.crop(box))
            elif (mask := locator.get("cyan_mask")) is not None:
                actual = _cyan_text_mask(crop)
            else:
                actual = None
            if mask is None:
                distance = sum(ImageStat.Stat(ImageChops.difference(sample, crop)).mean) / 765
            elif actual is None:
                distance = 1
            else:
                intersection = ImageChops.darker(mask, actual).histogram()[255]
                union = ImageChops.lighter(mask, actual).histogram()[255]
                distance = 1 - intersection / union if union else 1
            matched = distance <= locator.get("max_distance", 0.07)
            if (not matched and mask is None and sample.size == LABEL_SIZE
                    and .733 <= region[1] <= .81 and region[3] <= .87
                    and abs((region[2] - region[0]) * 1920 - LABEL_SIZE[0]) <= 4
                    and abs((region[3] - region[1]) * 1080 - LABEL_SIZE[1]) <= 4):
                matched = same_card_identity(sample, crop)
            if matched:
                center = ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)
                point = self.frame.point(locator["tap_point"]) if "tap_point" in locator else center
                source = "local_card" if "recorded_slot_geometry" in locator else ""
                hits = (Hit(point, source=source),)
            else:
                hits = ()
            self._matches[key] = (locator, hits, distance)
            return hits
        labels = tuple(locator["text"])
        scale = locator.get("scale", 1.0)
        exact = locator.get("exact", False)
        key = (labels, region, scale, exact)
        if key not in self._matches:
            self._matches[key] = self.ocr.find(self.frame, labels, region, scale=scale, exact=exact)
        return self._matches[key]

    def failed_template_details(self, locators, missing):
        details = {}
        for name in dict.fromkeys(missing):
            locator = locators.get(name)
            if not locator or "template" not in locator:
                continue
            saved = self._matches.get(("template", id(locator)))
            if saved is None or saved[1]:
                continue
            _, _, distance = saved
            details[name] = {
                "distance": round(distance, 4), "limit": locator.get("max_distance", 0.07),
            }
            # 只在超时时保留比较过的区域。参考图和实机图使用同一尺寸。
            box, crop = self._template_crop(locator)
            details[name]["comparison"] = {
                "box": box, "frame_size": self.frame.size, "cyan_only": "cyan_mask" in locator,
                "reference": _diagnostic_image(locator["template"]), "observed": _diagnostic_image(crop),
            }
            if "reference_capture" in locator:
                details[name]["comparison"]["reference_capture"] = locator["reference_capture"]
        return details


def _diagnostic_image(image):
    preview = image.convert("RGB")
    preview.thumbnail((740, 420), Image.Resampling.LANCZOS)
    with BytesIO() as buffer:
        preview.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("ascii")


def load_locators(data, directory):
    locators = {}
    for name, locator in data.items():
        locator = dict(locator)
        if "dying_response" in locator:
            response = locator["dying_response"]
            if set(locator) != {"dying_response"} or not isinstance(response, dict) or set(response) != {"seat_roi"}:
                raise ValueError(f"求桃定位须独立指定座位区域（{name}）")
            try:
                validate_seat_roi(response["seat_roi"])
            except ValueError as error:
                raise ValueError(f"{error}（{name}）") from error
            locator["dying_patterns"] = load_dying_patterns(directory)
            locators[name] = locator
            continue
        if slot_states := {"hand_slot_ready", "hand_slot_selected", "hand_slot_present"} & locator.keys():
            if len(slot_states) != 1 or locator.keys() != slot_states:
                raise ValueError(f"手牌状态只能指定一个固定槽位（{name}）")
            key = next(iter(slot_states))
            slot = locator[key]
            if key == "hand_slot_selected" and isinstance(slot, dict) and "group_start" in slot:
                fixed_hand_point({field: value for field, value in slot.items() if field != "group_start"})
                if type(slot["group_start"]) is not int or not 1 <= slot["group_start"] <= slot["slot"]:
                    raise ValueError(f"抬起牌组起点须位于该槽或其左侧（{name}）")
            else:
                fixed_hand_point(slot)
            locators[name] = locator
            continue
        if "countdown_layout" in locator:
            row = locator.get("countdown_control_row")
            if (set(locator) - {"countdown_layout", "countdown_control_row"}
                    or ("countdown_control_row" in locator and (
                        locator["countdown_layout"] != "judgment" or row not in ("upper", "lower")
                    )) or locator["countdown_layout"] not in (
                "battle", "judgment", "card_picker", "card_picker_confirm", "skill_card_picker",
                "shared_pick", "shared_pick_response", "single_row_picker", "single_row_picker_confirm",
                "field_card_picker", "pindian_reward", "deck_reorder", "qingzheng", "skill_choice", "option_dialog",
                "skill_modifier", "yingshi_reward", "card_declaration",
            )):
                raise ValueError(f"无效红条布局（{name}）")
            locators[name] = locator
            continue
        if "tap_point" in locator:
            point = locator["tap_point"]
            if ("template" not in locator or not isinstance(point, list) or len(point) != 2
                    or any(type(value) not in (int, float) or not 0 <= value <= 1 for value in point)):
                raise ValueError(f"模板点击点 {name} 需要归一化的两个坐标")
        if "hand_template" in locator:
            if "guanxing_slot" in locator:
                positioned = "hand_state" not in locator and valid_guanxing_slot(locator["guanxing_slot"])
            else:
                positioned = locator.get("hand_state") in TOPS
            if not positioned or any(key in locator for key in ("region", "text", "template")):
                raise ValueError(f"牌面锚点需要明确的手牌状态或观星槽位（{name}）")
            label = _load_template(directory, locator["hand_template"], name)
            if label.size != LABEL_SIZE:
                raise ValueError(f"手牌样本尺寸错误（{name}）")
            if "slot_hint" in locator and (
                type(locator["slot_hint"]) is not int or not 133 <= locator["slot_hint"] <= 1180
                or "guanxing_slot" in locator
            ):
                raise ValueError(f"预写手牌槽超出牌桌范围（{name}）")
            for key in ("suit_only", "visible_face", "video_compatible"):
                if key in locator and (type(locator[key]) is not bool or "guanxing_slot" in locator):
                    raise ValueError(f"手牌匹配选项 {key} 无效（{name}）")
            for key in ("rank_distance", "face_distance"):
                if key in locator and not 0 < locator[key] < 0.15:
                    raise ValueError(f"手牌匹配容差超出范围（{name}）")
            locator["hand_template"] = label
            locators[name] = locator
            continue
        if "region" in locator:
            _validate_region(locator["region"], name)
        if brightness := {"max_brightness", "min_brightness"} & locator.keys():
            if (set(locator) != {"region", *brightness}
                    or not all(type(locator[key]) in (int, float) and 0 < locator[key] < 1 for key in brightness)
                    or locator.get("min_brightness", 0) >= locator.get("max_brightness", 1)):
                raise ValueError(f"亮度定位需要区域和比例阈值（{name}）")
            locators[name] = locator
            continue
        if "cyan_text" in locator:
            value = locator["cyan_text"]
            valid_value = value is True if "template" in locator else type(value) in (int, float) and 0 < value <= 1
            if ("region" not in locator or not valid_value
                    or any(key in locator for key in ("text", "selected_glow", "unselected_glow"))):
                raise ValueError(f"青色文字定位需要区域与模板或像素占比（{name}）")
            if "template" not in locator:
                locators[name] = locator
                continue
        glow_keys = {"selected_glow", "unselected_glow"} & locator.keys()
        if color_keys := {"green_button", "orange_button"} & locator.keys():
            color = next(iter(color_keys))
            if (len(color_keys) != 1 or set(locator) != {"region", color}
                    or type(locator[color]) not in (float, int) or not 0 < locator[color] <= 1):
                raise ValueError(f"颜色按钮需要有效区域和像素占比（{name}）")
            locators[name] = locator
            continue
        if glow_keys:
            if (len(glow_keys) != 1 or "region" not in locator
                    or any(key in locator for key in ("text", "template"))
                    or not 0 < locator[next(iter(glow_keys))] <= 1):
                raise ValueError(f"目标描边需要有效区域和占比（{name}）")
            locators[name] = locator
            continue
        if "template" in locator:
            if "region" not in locator or "text" in locator:
                raise ValueError(f"模板 {name} 需要区域且不能同时定义文字")
            locator["template"] = _load_template(directory, locator["template"], name)
            if "panel_owner" in locator:
                mask = _panel_owner_glyph(locator["template"])
                if locator["panel_owner"] is not True or "cyan_text" in locator or mask is None:
                    raise ValueError(f"选牌面板的角色名样本无效（{name}）")
                locator["panel_owner_mask"] = mask
            if "cyan_text" in locator:
                mask = _cyan_text_mask(locator["template"])
                if mask.getbbox() is None:
                    raise ValueError(f"青色文字模板为空（{name}）")
                locator["cyan_mask"] = mask
        elif not isinstance(locator.get("text"), list) or not all(
            isinstance(text, str) and text.strip() for text in locator["text"]
        ) or not locator["text"]:
            raise ValueError(f"定位锚点缺少模板或文字（{name}）")
        locators[name] = locator
    return locators


def result_back_hits(screen, locators):
    for name in ("result_back", "result_back_center"):
        if name in locators and (hits := screen.match(locators[name])):
            return hits
    return ()


def _load_template(directory, relative_path, name):
    path = (directory / relative_path).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise ValueError(f"模板路径超出数据目录（{name}）")
    return Frame.open(path).image


def _validate_region(region, name):
    if len(region) != 4 or not (0 <= region[0] < region[2] <= 1 and 0 <= region[1] < region[3] <= 1):
        raise ValueError(f"锚点区域超出画面或为空（{name}）")


def _guard_variants(value):
    if not isinstance(value, list) or not value:
        return ()
    return (value,) if isinstance(value[0], str) else tuple(value)


def input_anchor(action):
    point = action["swipe"]["start"] if "swipe" in action else action.get("tap")
    return point if isinstance(point, str) else None


def _guard_priority(name, locator, target, slot):
    if "countdown_layout" in locator or name in BATTLE_CONTROLS or name in _BATTLE_PANEL_MARKERS:
        return 0
    if {"hand_slot_ready", "hand_slot_selected", "hand_slot_present", "recorded_slot_geometry", "dying_response"} & locator.keys():
        return 1
    if (name == target and slot) or "selected_glow" in locator or "unselected_glow" in locator:
        return 1
    if "hand_template" in locator or "text" in locator:
        return 3
    return 2


def ordered_guards(group, locators, target=None, slot=None):
    return sorted(group, key=lambda name: _guard_priority(name, locators[name], target, slot))


def _execution_source(action, locators, guards, hit_source):
    if hit_source:
        return hit_source
    if action.get("fixed_hand_slot") or action.get("fixed_picker_slot"):
        return "slot_geometry"
    if any(_selected_slot(locators[name]) or "hand_slot_ready" in locators[name] for name in guards):
        return "slot_geometry"
    if any("countdown_layout" in locators[name] for name in guards):
        return "countdown"
    return None


def _recorded_slot(action):
    data = action.get("recorded_hand_slot")
    if not isinstance(data, dict):
        return None
    slot = {key: data[key] for key in ("count", "slot", "layout") if data.get(key) is not None}
    try:
        fixed_hand_point(slot)
    except ValueError:
        return None
    return slot


def _slot_key(slot):
    return slot.get("layout", "standard"), slot["count"], slot["slot"]


def _has_hand_phase(action, locators, anchor):
    def phase(name):
        if name == anchor or name in BATTLE_CONTROLS or name.startswith("battle_"):
            return False
        locator = locators[name]
        if {"text", "selected_glow", "unselected_glow", "dying_response", "panel_owner"} & locator.keys():
            return True
        if "countdown_layout" in locator:
            return locator["countdown_layout"] != "battle"
        area = locator.get("region")
        return (area and area[1] < .745 and "template" in locator and not is_picture_reference(name, locator))

    return all(any(phase(name) for name in group)
               for group in [action["expect"], *_guard_variants(action.get("expect_any"))])


def _preferred_hand_input(action, locator, locators=None, anchor=None):
    slot = action.get("fixed_hand_slot") or _recorded_slot(action)
    if not slot or locator is None or locator.get("recorded_slot_geometry"):
        return locator
    hint = hand_slot_origin(slot["count"], slot["slot"], slot.get("layout", "standard"))
    if "hand_template" in locator and locator.get("hand_state") == "ready" and (
        "slot_hint" not in locator or abs(locator["slot_hint"] - hint) <= 4
    ):
        # 预定卡槽可用时直接使用坐标。卡槽迹象失效时，才匹配局部牌面。
        return {**locator, "slot_hint": hint, "recorded_slot_geometry": slot}
    if (area := locator.get("region")) and "template" in locator and (
        .745 <= area[1] < .96 and area[3] <= 1
        and abs(area[0] * 1920 - hint) <= 25 and (area[2] - area[0]) * 1920 <= 200
    ) and locators and anchor:
        x, y = fixed_hand_point(slot)
        point = x / 1920, y / 1080
        if anchor.endswith(("_phase_prompt", "_state_prompt")) and tuple(locator.get("tap_point", ())) != point:
            return locator
        groups = [action["expect"], *_guard_variants(action.get("expect_any"))]
        fixed_with_controls = action.get("fixed_hand_slot") and all(_HAND_PHASE_CONTROLS.intersection(g) for g in groups)
        if not fixed_with_controls and not _has_hand_phase(action, locators, anchor):
            return locator
        # 已编入配方的槽位可和战斗阶段信号组合。独立阶段锚点照常检查。
        return {**locator, "tap_point": point, "recorded_slot_geometry": slot}
    return locator


def _prefer_hand_input_guards(action, locators):
    """给已校对坐标的选牌或拖牌编入几何优先定位，保留同一步的局部回退。"""
    slot = action.get("fixed_hand_slot") or _recorded_slot(action)
    if not slot:
        return action
    drag = action.get("swipe")
    anchor = input_anchor(action)
    groups = [action["expect"], *_guard_variants(action.get("expect_any"))]

    def can_use_slot(name):
        preferred = _preferred_hand_input(action, locators[name], locators, name)
        return preferred.get("recorded_slot_geometry") and not _selected_slot(preferred)

    if anchor is not None:
        if not can_use_slot(anchor):
            return action
    else:
        point = drag["start"] if drag is not None else action.get("tap")
        if not isinstance(point, list):
            return action
        x, y = point if max(point) > 1 else (point[0] * 1920, point[1] * 1080)
        expected_x, expected_y = fixed_hand_point(slot)
        if abs(x - expected_x) > 20 or abs(y - expected_y) > 45:
            return action
        anchor = next((name for name in groups[0] if all(name in group for group in groups) and can_use_slot(name)), None)
        if anchor:
            action = {**action, "fixed_hand_slot": slot}
            if drag is None:
                action["tap"] = anchor
            else:
                action["swipe"] = {**drag, "start": anchor}
        elif not action.get("fixed_hand_slot"):
            return action

    count, index, layout = slot["count"], slot["slot"], slot.get("layout", "standard")
    ready = f"fixed_hand_ready_{layout}_{index}_{count}"
    expected_slot = _slot_key(slot)

    def slot_check(name):
        locator = locators[name]
        geometry = locator.get("hand_slot_ready") or locator.get("hand_slot_present") or (
            locator.get("recorded_slot_geometry") if not _selected_slot(locator) else None
        )
        return geometry and _slot_key(geometry) == expected_slot

    for i, group in enumerate(groups):
        if anchor:
            groups[i] = [name for name in group if name == anchor or not slot_check(name)]
            continue
        # 各分支可以有各自的旧牌图，但确定的槽位状态只核对一次。
        fallback = None
        for name in group:
            locator = locators[name]
            preferred = _preferred_hand_input({**action, "expect": group, "expect_any": []}, locator, locators, name)
            if "recorded_slot_geometry" not in locator and preferred.get("recorded_slot_geometry"):
                fallback = name
                composite = f"{name}__ready_slot_{layout}_{index}_{count}"
                locators.setdefault(composite, {**preferred, "recorded_slot_source": name})
                break
        if fallback:
            groups[i] = [composite if name == fallback else name for name in group if not slot_check(name)]
        elif not any(slot_check(name) for name in group):
            locators.setdefault(ready, {"hand_slot_ready": slot})
            groups[i] = [*group, ready]
    updated = {**action, "expect": groups[0]}
    if groups[1:]:
        updated["expect_any"] = groups[1:]
    return updated


_BATTLE_PHASE_TRANSITIONS = (
    ("battle_idle", "battle_active_confirm"),
    ("battle_active_confirm", "battle_idle"),
    ("battle_active_confirm", "battle_disabled_confirm"),
    ("battle_disabled_confirm", "battle_active_confirm"),
)
_BATTLE_PANEL_MARKERS = frozenset({
    "battle_idle", "battle_active_confirm", "battle_disabled_confirm", "battle_recast",
    "judgment_upper_confirm", "judgment_upper_cancel", "guide_snatch_title", "kirin_mount_panel",
})


def is_picture_reference(name, locator):
    """找出依赖角色原画或整幅桌面的参考图，保留按钮、牌面和状态描边。"""
    if "template" not in locator or "region" not in locator or {"cyan_text", "panel_owner"} & locator.keys():
        return False
    left, top, right, bottom = locator["region"]
    width, height = right - left, bottom - top
    words = set(name.split("_"))
    if width >= 0.55 and height >= 0.4:
        return True
    if words.intersection({"avatar", "portrait", "objective"}) or name == "s8_player":
        return True
    if bottom <= 0.55 and height >= 0.075:
        if "target" in words and not words.intersection({"prompt", "title"}):
            return True
        if words.intersection({"selected", "unselected"}) and width >= 0.06 and height >= 0.13:
            return True
    return False


def omit_picture_references(action, locators, references):
    action = dict(action)
    anchor = input_anchor(action)
    if anchor in references:
        locator = locators[anchor]
        left, top, right, bottom = locator["region"]
        point = list(locator.get("tap_point", ((left + right) / 2, (top + bottom) / 2)))
        if "swipe" in action:
            action["swipe"] = {**action["swipe"], "start": point}
        else:
            action["tap"] = point

    def cleaned(groups):
        return [remaining for group in groups if (remaining := [name for name in group if name not in references])]

    groups = cleaned([action["expect"], *_guard_variants(action.get("expect_any"))])
    if not groups:
        # 已由局内左上角关号核实关卡，历史独立截图不再重复核对关号。
        fallback = "battle_disabled_confirm" if anchor in references else "battle_plus"
        groups = [[fallback]]
    action["expect"] = groups[0]
    if len(groups) > 1:
        action["expect_any"] = groups[1:]
    else:
        action.pop("expect_any", None)
    for field in ("skip_if", "retry_if"):
        if field in action:
            if groups := cleaned(_guard_variants(action[field])):
                action[field] = groups
            else:
                action.pop(field)
                if field == "skip_if":
                    action.pop("prefer_skip", None)
    for field in ("auxiliary", "unless"):
        if field in action:
            if remaining := [name for name in action[field] if name not in references]:
                action[field] = remaining
            else:
                action.pop(field)
    return action


def _active_confirm_input(action):
    if action.get("fixed_control") == "battle_active_confirm" or action.get("tap") == "battle_active_confirm":
        return True
    tap = action.get("tap")
    if isinstance(tap, list) and len(tap) == 2:
        x, y = tap if max(tap) > 1 else (tap[0] * 1920, tap[1] * 1080)
        return 856 <= x <= 952 and 678 <= y <= 745
    return False


def _selected_slot(locator):
    return locator.get("hand_slot_selected") or (
        locator.get("recorded_slot_geometry") if locator.get("recorded_slot_selected") else None
    )


def _raised_card_guard(name, locator):
    if name.endswith(("_phase_prompt", "_state_prompt")):
        return False
    if _selected_slot(locator) or locator.get("hand_state") in {"raised", "auto_raised"}:
        return True
    area = locator.get("region")
    return (area is not None and area[1] >= .73 and area[3] <= .90
            and bool({"selected", "raised"} & set(name.split("_"))))


def _tapped_hand_slot(action, locators):
    if "tap" not in action or "swipe" in action:
        return None
    if fixed := action.get("fixed_hand_slot"):
        return fixed
    slot = _recorded_slot(action)
    if not slot:
        return None
    x, y = fixed_hand_point(slot)
    tap = action["tap"]
    if isinstance(tap, list):
        tx, ty = tap if max(tap) > 1 else (tap[0] * 1920, tap[1] * 1080)
        return slot if abs(tx - x) <= 10 and abs(ty - y) <= 35 else None
    return _preferred_hand_input(action, locators.get(tap, {}), locators, tap).get("recorded_slot_geometry")


def _prefer_fixed_slot_guards(action, previous_slot, bindings, locators):
    """给同一张已知手牌的确认、跳过、重试共用槽位和局部补查。"""
    checks = [action["expect"], *_guard_variants(action.get("expect_any"))]
    conditional = {field: _guard_variants(action.get(field)) for field in ("skip_if", "retry_if")}
    excluded = action.get("unless", [])
    selected = {name for group in [*checks, *conditional["skip_if"], *conditional["retry_if"], excluded]
                for name in group if _raised_card_guard(name, locators[name])}
    bindings = {name: slot for name, slot in bindings.items() if name in selected}
    unresolved = {name for name in selected - bindings.keys() if not _selected_slot(locators[name])}
    explicit = [slot for name in selected if (slot := _selected_slot(locators[name]))]
    current_slot = _tapped_hand_slot(action, locators)
    for name in sorted(unresolved):
        locator = locators[name]
        candidates = explicit.copy()
        if previous_slot and (locator.get("slot_hint") is not None or locator.get("region")
                              or len(unresolved) == 1 or not explicit):
            candidates.append(previous_slot)
        if current_slot and all(name not in group for group in checks):
            candidates.append(current_slot)
        hint = locator.get("slot_hint")
        area = locator.get("region")
        if area:
            if (area[2] - area[0]) * 1920 > 200:
                continue
            hint = round(area[0] * 1920)
        options = {}
        for geometry in candidates:
            count, slot, layout = geometry["count"], geometry["slot"], geometry.get("layout", "standard")
            origin = hand_slot_origin(count, slot, layout)
            if hint is None or abs(hint - origin) <= 18:
                options[(count, slot, layout)] = origin, geometry
        if len(options) != 1 or (hint is None and len(unresolved) != 1):
            continue
        (count, slot, layout), (origin, geometry) = next(iter(options.items()))
        key = f"{name}__raised_slot_{layout}_{slot}_{count}"
        locators.setdefault(key, {**locator, "recorded_slot_geometry": geometry, "recorded_slot_source": name,
                                  "recorded_slot_selected": True, "slot_hint": origin})
        bindings[name] = key
    if not bindings:
        return action, bindings

    def replace(groups):
        updated = []
        for group in groups:
            composite_slots = {_slot_key(_selected_slot(locators[bindings[name]]))
                               for name in group if name in bindings}
            guards = []
            for name in group:
                slot = locators[name].get("hand_slot_selected")
                if slot and _slot_key(slot) in composite_slots:
                    continue
                guards.append(bindings.get(name, name))
            updated.append(tuple(guards))
        return [list(group) for group in dict.fromkeys(updated)]

    checks = replace(checks)
    action = {**action, "expect": checks[0]}
    if checks[1:]:
        action["expect_any"] = checks[1:]
    else:
        action.pop("expect_any", None)
    for field, groups in conditional.items():
        if groups:
            action[field] = replace(groups)
    if excluded:
        action["unless"] = [bindings.get(name, name) for name in excluded]
    return action, bindings


def _add_automatic_selection_skips(actions, locators):
    """自动选择后，只有同一动作的牌与正确目标均已就绪才跳过灰键步骤。"""
    for action, following in zip(actions, actions[1:]):
        current_groups = [action["expect"], *_guard_variants(action.get("expect_any"))]
        if not _active_confirm_input(following) or not any(
            "battle_disabled_confirm" in group for group in current_groups
        ):
            continue
        before = {name for group in current_groups for name in group}
        after = [following["expect"], *_guard_variants(following.get("expect_any"))]
        unselected_regions = {tuple(locators[name]["region"]) for name in before
                              if "unselected_glow" in locators[name]}
        prior_regions = {tuple(locators[name]["region"]) for name in before
                         if "selected_glow" in locators[name]}
        if len(unselected_regions) > 1:
            continue
        hand_tap = action.get("fixed_hand_slot") or "hand_template" in locators.get(input_anchor(action), {})
        if not unselected_regions and not hand_tap:
            continue
        before.update(action.get("auxiliary", ()))
        retained = [name for name in following.get("auxiliary", ()) if name in before and (
            locators[name].get("hand_state") in {"raised", "auto_raised"}
            or ("raised" in name and "region" in locators[name] and locators[name]["region"][1] >= .72)
        )]
        skips = list(_guard_variants(action.get("skip_if")))
        for group in after:
            if "battle_active_confirm" not in group:
                continue
            selected_regions = {tuple(locators[name]["region"]) for name in group
                                if "selected_glow" in locators[name]}
            if not (unselected_regions | prior_regions) <= selected_regions:
                continue
            raised = [name for name in group if _raised_card_guard(name, locators[name])]
            if not raised and not retained:
                continue
            slot_guards = [slot for name in raised if (slot := _selected_slot(locators[name]))]
            covered_origins = {hand_slot_origin(slot["count"], slot["slot"], slot.get("layout", "standard"))
                               for slot in slot_guards}
            supplemental = [name for name in retained if locators[name].get("slot_hint") not in covered_origins]
            completed = list(dict.fromkeys([*group, *supplemental]))
            if not any(set(existing) <= set(completed) for existing in skips):
                skips.append(completed)
        if skips:
            action["skip_if"] = skips
    return actions


def relax_picture_guards(actions, locators):
    """已有按钮、阶段或定位信号时，普通对照截图只参与辅助记录。"""
    references = {name for name, locator in locators.items() if is_picture_reference(name, locator)}
    resolved = []
    bindings = {}
    previous_slot = None
    for action in actions:
        if references:
            action = omit_picture_references(action, locators, references)
        action = _prefer_hand_input_guards(action, locators)
        anchor = input_anchor(action)
        skip = _guard_variants(action.get("skip_if")) + _guard_variants(action.get("retry_if"))
        previous = resolved[-1] if resolved else None
        previous_groups = [previous["expect"], *_guard_variants(previous.get("expect_any"))] if previous else []
        groups = []
        auxiliary = list(action.get("auxiliary", ()))
        for group in [action["expect"], *_guard_variants(action.get("expect_any"))]:
            primary = [name for name in group if (
                name == anchor or name in BATTLE_CONTROLS or name in _BATTLE_PANEL_MARKERS
                or any(kind in locators[name] for kind in ("cyan_text", "selected_glow", "unselected_glow", "text",
                                                          "hand_slot_selected", "hand_slot_ready", "hand_slot_present", "recorded_slot_geometry",
                                                          "countdown_layout", "panel_owner",
                                                          "dying_response",
                                                          "max_brightness", "min_brightness", "green_button", "orange_button"))
                or _raised_card_guard(name, locators[name])
                or any(word in name for word in ("selected", "unselected", "prompt", "title"))
                or ("judgment_countdown" in group and "original" in name.split("_")
                    and locators[name].get("region", [0, 0, 1, 1])[3] <= .5)
                or name.endswith(("_cancel", "_confirm", "_cancel_active", "_confirm_active",
                                  "_cancel_disabled", "_confirm_disabled"))
            )]
            old_pictures = [name for name in group if name not in primary]
            # 灰键不能证明当前能选牌。相邻步骤复用同一个亮键时，需要一个能区分当前响应的信号。
            if primary and old_pictures:
                if set(primary) <= {"battle_disabled_confirm", "battle_plus"}:
                    primary.append(old_pictures[0])
                repeated = [branch for branch in previous_groups if set(primary) <= set(branch)]
                if repeated and any(name in BATTLE_CONTROLS or name == "battle_disabled_confirm" for name in primary):
                    different = next((name for name in old_pictures if name not in primary
                                      and all(name not in branch for branch in repeated)), None)
                    if different:
                        primary.append(different)
                    else:
                        primary = group
            if primary and not any(set(branch) <= set(primary) for branch in skip):
                auxiliary.extend(name for name in group if name not in primary)
                group = primary
            if group not in groups:
                groups.append(group)
        updated = {**action, "expect": groups[0]}
        if len(groups) > 1:
            updated["expect_any"] = groups[1:]
        else:
            updated.pop("expect_any", None)
        required = {name for group in groups for name in group}
        if optional := list(dict.fromkeys(name for name in auxiliary if name not in required)):
            updated["auxiliary"] = optional
        else:
            updated.pop("auxiliary", None)
        updated, bindings = _prefer_fixed_slot_guards(updated, previous_slot, bindings, locators)
        previous_slot = _tapped_hand_slot(updated, locators)
        if ("battle_countdown" in locators and "battle_countdown" not in updated["expect"]
                and _active_confirm_input(updated)):
            # 红条可以优先确认进入可操作状态，同时保留本步的目标与阶段边界。
            groups = [updated["expect"], *_guard_variants(updated.get("expect_any"))]
            fast = []
            target_count = max(sum("selected_glow" in locators[name] for name in group) for group in groups)
            card_count = max(sum(_raised_card_guard(name, locators[name]) for name in group) for group in groups)
            for group in groups:
                seats = [name for name in group if "selected_glow" in locators[name]]
                cards = [name for name in group if _raised_card_guard(name, locators[name])]
                known_slots = cards and all(_selected_slot(locators[name]) for name in cards)
                if ("battle_active_confirm" in group and len(seats) == target_count
                        and known_slots and len(cards) == card_count):
                    fast.append(["battle_countdown", *group])
            if fast:
                ordered = list(dict.fromkeys(tuple(dict.fromkeys(group)) for group in [*fast, *groups]))
                updated["expect"] = list(ordered[0])
                updated["expect_any"] = [list(group) for group in ordered[1:]]
            bindings = {}
        resolved.append(updated)
    return _add_automatic_selection_skips(resolved, locators)


_NATIVE_CONTROLS = frozenset(BATTLE_CONTROLS) | {
    "battle_plus", "battle_disabled_confirm", "battle_cancel_button", "battle_recast", "battle_nirvana_confirm",
    "result_back", "result_back_center", "victory", "defeat", "mvp", "battle_trustee", "battle_wait_nullification",
    "judgment_lower_confirm", "judgment_lower_cancel", "judgment_upper_select", "judgment_lower_select",
}
_PICKER_LAYOUTS = ("card_picker", "shared_pick", "shared_pick_response", "single_row_picker",
                   "single_row_picker_confirm", "field_card_picker")


def is_legacy_picture_guard(name, locator):
    """划出可以阻塞操作的原生控件之外的旧像素截图。"""
    return ("template" in locator and not {"cyan_text", "cyan_mask", "panel_owner"}.intersection(locator)
            and name not in _NATIVE_CONTROLS)


def _fixed_legacy_input(action, anchor, locators):
    if slot := action.get("fixed_hand_slot"):
        x, y = fixed_hand_point(slot)
        return [x / 1920, y / 1080]
    if anchor is None:
        return action.get("tap") or (action.get("swipe") or {}).get("start")
    locator = locators[anchor]
    slot = locator.get("recorded_slot_geometry")
    fixed = locator.get("tap_point")
    if slot and not _selected_slot(locator):
        x, y = fixed_hand_point(slot)
        fixed = (x / 1920, y / 1080)
    elif fixed is None and "region" in locator:
        left, top, right, bottom = locator["region"]
        fixed = ((left + right) / 2, (top + bottom) / 2)
    return list(fixed) if fixed is not None else None


def _legacy_native_gates(action, point, members, locators):
    """缺少可复用的独立状态时，用原生按钮或对应位置的红条执行预写点位。"""
    if action.get("rescue_countdown"):
        return [["battle_countdown", "guide_cancel"]]
    if action.get("judgment_countdown"):
        return [["judgment_countdown", action["tap"]]]
    if slot := action.get("fixed_hand_slot") or _tapped_hand_slot(action, locators):
        layout, count, order = _slot_key(slot)
        name = f"native_hand_ready_{layout}_{count}_{order}"
        locators.setdefault(name, {"hand_slot_ready": slot})
        return [["battle_countdown", name], ["battle_idle", name]]
    if isinstance(point, (tuple, list)):
        x, y = point if max(point) > 1 else (point[0] * 1920, point[1] * 1080)
        label = action["label"]
        if "swipe" not in action and not action.get("fixed_picker_slot"):
            if 845 <= x <= 978 and 670 <= y <= 750:
                return [["battle_active_confirm"]]
            if 1190 <= x <= 1380 and 670 <= y <= 750:
                ends_turn = "结束" in label and "出牌" in label
                declines_rescue = any(word in label for word in ("取消", "拒绝", "不救")) and any(
                    word in label for word in ("求桃", "救援", "濒死", "自救")
                )
                if declines_rescue and not ends_turn:
                    return [["battle_countdown", "battle_cancel_button"]]
                control = "battle_idle" if ends_turn or "battle_idle" in members else "battle_cancel_button"
                return [[control]]
    picker_names = (*members, *action.get("auxiliary", ()))
    if any("movement_panel" in name for name in picker_names):
        timer = "native_field_card_picker_timer"
        locators.setdefault(timer, {"countdown_layout": "field_card_picker"})
        return [[timer]]
    picker_label = any(word in action["label"] for word in ("牌窗", "选牌面板"))
    picker_locator = any(
        any(word in name for word in ("picker", "chengxiang", "guanxing", "wugu", "kirin_mount",
                                      "panel_title", "snatch_title", "dismantle_title"))
        or ("panel" in name and any(kind in name for kind in ("snatch", "dismantle", "ice_sword")))
        for name in picker_names
    )
    if action.get("fixed_picker_slot") or picker_label or picker_locator:
        groups = []
        for layout in _PICKER_LAYOUTS:
            name = f"native_{layout}_timer"
            locators.setdefault(name, {"countdown_layout": layout})
            groups.append([name])
        return groups
    return [["battle_countdown"], ["battle_idle"], ["battle_active_confirm"]]


def retire_legacy_picture_guards(actions, locators):
    """录像截图可随步骤查看，点击、跳过、重试和禁止条件只使用可操作状态。"""
    def old(name):
        return is_legacy_picture_guard(name, locators[name])

    def geometric(name, input_slot=None):
        locator = locators[name]
        if not old(name):
            return name
        if not (slot := input_slot or locator.get("recorded_slot_geometry")):
            return None
        pose = "hand_slot_selected" if _selected_slot(locator) else "hand_slot_ready"
        if input_slot:
            layout, count, order = _slot_key(input_slot)
            replacement = f"fixed_hand_ready_{layout}_{order}_{count}"
            pose = "hand_slot_ready"
        else:
            replacement = f"{name}__native_pose"
        locators.setdefault(replacement, {pose: slot})
        return replacement

    resolved = []
    for action in actions:
        groups = [action["expect"], *_guard_variants(action.get("expect_any"))]
        branches = {field: _guard_variants(action.get(field)) for field in ("skip_if", "retry_if")}
        exclusions = action.get("unless", ())
        anchor = input_anchor(action)
        used = [name for group in [*groups, *branches["skip_if"], *branches["retry_if"]] for name in group]
        if anchor:
            used.append(anchor)
        removed = {name for name in [*used, *exclusions] if old(name)}
        weak = ({"battle_disabled_confirm"}, {"battle_plus"})
        needs_native_gate = any(set(group) in weak for group in groups)
        if not removed and not needs_native_gate:
            resolved.append(action)
            continue
        updated = dict(action)
        point = _fixed_legacy_input(action, anchor, locators)
        if anchor in removed:
            if "swipe" in action:
                updated["swipe"] = {**action["swipe"], "start": point}
            else:
                updated["tap"] = point
        fixed_input = action.get("fixed_hand_slot")
        fallback = []
        checks = []
        for group in groups:
            remaining = list(dict.fromkeys(
                key for name in group if (key := geometric(name, fixed_input if name == anchor else None))
            ))
            if remaining and set(remaining) not in weak:
                checks.append(remaining)
            else:
                fallback.extend(_legacy_native_gates(updated, point, used, locators))
        checks = list(dict.fromkeys(tuple(branch) for branch in (checks or fallback)))
        updated["expect"] = list(checks[0])
        updated.pop("expect_any", None)
        if len(checks) > 1:
            updated["expect_any"] = [list(branch) for branch in checks[1:]]
        for field, variants in branches.items():
            # 未获独立证据时保留预写点击，避免仅凭同一颜色的按钮误跳步骤。
            kept = [list(keys) for branch in variants
                    if all((keys := tuple(geometric(name) for name in branch)))
                    and not any(set(keys) <= set(check) for check in checks)]
            updated.pop(field, None)
            if kept:
                updated[field] = kept
        if not updated.get("skip_if"):
            updated.pop("prefer_skip", None)
        updated.pop("unless", None)
        if remaining := [key for name in exclusions if (key := geometric(name))]:
            updated["unless"] = remaining
        if removed:
            updated["auxiliary"] = list(dict.fromkeys([*action.get("auxiliary", ()),
                                                      *(name for name in [*used, *exclusions] if name in removed)]))
        resolved.append(updated)
    return resolved


def _local_transition_guard(name, locator):
    if "template" not in locator or "region" not in locator:
        return False
    label = name.removesuffix("_state_prompt").removesuffix("_phase_prompt")
    left, top, right, bottom = locator["region"]
    if right - left > .35 or bottom - top > .30:
        return False
    if top >= .745 and right - left <= .11 and label.endswith(("_ready", "_raised")):
        return True
    if (name.endswith(("_phase_prompt", "_short_prompt")) and .69 <= top < bottom <= .77
            and right - left <= .23 and bottom - top <= .045 and locator.get("max_distance", .07) <= .13):
        # 原生短提示必须从旧画面消失状态切换到下一步，才用于缩短固定过场。
        return True
    return label == "result_back" or label.rsplit("_", 1)[-1] in {
        "mvp", "victory", "defeat", "defeated", "dead", "fallen",
    }


def battle_settle_delay(current, following, settle, *, before_input=None, locators=None):
    if following is None or settle == 0:
        return settle

    def required(action):
        groups = [action.get("expect", ()), *_guard_variants(action.get("expect_any"))]
        return set.intersection(*(set(group) for group in groups))

    before, after = required(current), required(following)
    automatic = [*_guard_variants(following.get("skip_if")), *_guard_variants(following.get("retry_if"))]
    if not automatic and any(old in before and new in after for old, new in _BATTLE_PHASE_TRANSITIONS):
        return 0
    if before_input is None or locators is None:
        return settle

    if not automatic and any(
        "hand_slot_ready" in locators[name] and before_input.match(locators[name])
        for name in following.get("unless", ())
    ):
        # 下一步本来就要等上一张牌退出这个槽，旧帧可安全跳过固定延时。
        return 0

    groups = [following.get("expect", ()), *_guard_variants(following.get("expect_any"))]
    geometry = {"hand_slot_ready", "hand_slot_selected", "hand_slot_present", "selected_glow", "unselected_glow", "countdown_layout",
                "dying_response", "green_button", "orange_button"}
    possible = {name for group in [*groups, *automatic] for name in group if name in locators}
    missing = {name for name in possible if (
        name in BATTLE_CONTROLS or name in _BATTLE_PANEL_MARKERS or geometry.intersection(locators[name])
        or _local_transition_guard(name, locators[name])
    ) and not before_input.match(locators[name])}
    # 如果旧帧无法触发下一步的任何分支，就直接开始轮询真实变化。
    input_needs_change = all(missing.intersection(group) for group in groups)
    if following.get("rescue_countdown") and "battle_active_confirm" in before:
        input_needs_change = True  # 求桃或无懈取消需要先退出亮确定状态。
    return 0 if input_needs_change and all(missing.intersection(group) for group in automatic) else settle

def validate_actions(actions, locators):
    if not isinstance(actions, list) or not actions:
        raise ValueError("解法没有指令")
    preceding_countdown = False
    preceding_rescue = False
    for action in actions:
        if not isinstance(action, dict):
            raise ValueError("指令必须是 JSON 对象")
        label = action.get("label")
        if not isinstance(label, str) or not label.strip():
            raise ValueError("每条指令必须有操作说明")
        countdown = action.get("judgment_countdown")
        if countdown is not None:
            tap = action.get("tap")
            if (countdown not in ("first", "next") or not isinstance(tap, str) or tap not in JUDGMENT_POINTS
                    or (countdown == "next" and not preceding_countdown)):
                raise ValueError(f"判定倒计时序列缺少预定的判定按钮或起点（{label}）")
        preceding_countdown = countdown is not None
        rescue = action.get("rescue_countdown")
        if rescue is not None:
            checks = action.get("expect")
            slot = action.get("fixed_hand_slot")
            fixed_cancel = action.get("tap") == "guide_cancel" and checks == ["guide_cancel"]
            fixed_card = (slot and isinstance(checks, list) and len(checks) == 2 and checks[0] == "guide_cancel"
                          and isinstance(checks[1], str) and checks[1] in locators
                          and (not isinstance(locators, dict) or locators[checks[1]].get("hand_slot_ready") == slot))
            if (rescue not in ("first", "next") or countdown is not None or not (fixed_cancel or fixed_card)
                    or action.get("expect_any") or "battle_active_confirm" not in locators
                    or (rescue == "next" and not preceding_rescue)):
                raise ValueError(f"按红条响应需要可用取消键、固定操作及前序步骤（{label}）")
        preceding_rescue = rescue is not None
        required = action.get("expect")
        if not isinstance(required, list) or not required or not all(
            isinstance(name, str) and name in locators for name in required
        ):
            raise ValueError(f"指令缺少有效的画面校验（{label}）")
        groups = [required, *_guard_variants(action.get("expect_any"))]
        if "auxiliary" in action and (not isinstance(action["auxiliary"], list) or not all(
            isinstance(name, str) and name in locators for name in action["auxiliary"]
        )):
            raise ValueError(f"辅助画面含有无效锚点（{label}）")
        if "unless" in action and (not isinstance(action["unless"], list) or not action["unless"]
                                   or not all(isinstance(name, str) and name in locators for name in action["unless"])):
            raise ValueError(f"排除画面含有无效锚点（{label}）")
        if "expect_any" in action and len(groups) == 1:
            raise ValueError(f"未提供可选的点击画面（{label}）")
        for group in groups[1:]:
            if not isinstance(group, list) or not group or not all(
                isinstance(name, str) and name in locators for name in group
            ):
                raise ValueError(f"可选点击画面含有无效锚点（{label}）")
        if "prefer_skip" in action and (type(action["prefer_skip"]) is not bool or "skip_if" not in action):
            raise ValueError(f"跳过优先级需要对应的自动处理条件（{label}）")
        for key in ("skip_if", "retry_if"):
            if key not in action:
                continue
            variants = _guard_variants(action[key])
            if (key == "retry_if" and not ("tap" in action or "swipe" in action)) or not variants:
                raise ValueError(f"自动完成或重试需要可区分的画面（{label}）")
            for branch in variants:
                if (
                    not isinstance(branch, list) or not branch
                    or not all(isinstance(name, str) and name in locators for name in branch)
                    or any(set(branch) <= set(group) for group in groups)
                ):
                    raise ValueError(f"自动完成或重试需要可区分的画面（{label}）")
        if "swipe" in action:
            swipe = action["swipe"]
            if "tap" in action or not isinstance(swipe, dict) or set(swipe) != {"start", "end", "milliseconds"}:
                raise ValueError(f"拖拽需要单独指定起点、终点与毫秒数（{label}）")
            for endpoint, point in (("start", swipe["start"]), ("end", swipe["end"])):
                if endpoint == "start" and isinstance(point, str):
                    if any(point not in group for group in groups):
                        raise ValueError(f"拖拽起点锚点必须先校验（{label}）")
                    continue
                if not isinstance(point, list) or len(point) != 2 or not all(
                    type(value) in (int, float) and 0 <= value <= 1 for value in point
                ):
                    raise ValueError(f"拖拽坐标无效（{label}）")
            milliseconds = swipe["milliseconds"]
            if swipe["start"] == swipe["end"] or type(milliseconds) is not int or not 1 <= milliseconds <= 3000:
                raise ValueError(f"拖拽距离或毫秒数无效（{label}）")
        if "fixed_picker_slot" in action and "tap" not in action:
            raise ValueError(f"固定选牌槽缺少点击坐标（{label}）")
        if "tap" in action:
            target = action["tap"]
            if isinstance(target, str):
                if any(target not in group for group in groups):
                    raise ValueError(f"点击锚点必须先校验（{label}）")
            elif not isinstance(target, list) or len(target) != 2 or not all(
                isinstance(number, (int, float)) and 0 <= number <= 1 for number in target
            ):
                raise ValueError(f"点击坐标无效（{label}）")
        timeout = action.get("timeout", 8)
        settle = action.get("settle", 0.3)
        if not (0 < timeout <= 90 and 0 <= settle <= 15):
            raise ValueError(f"指令等待时长超出范围（{label}）")


class Replay:
    def __init__(self, device, ocr, stopped, *, notify=print, interval=0.25, observe=None, reconnect=True):
        self.device = device
        self.ocr = ocr
        self.stopped = stopped
        self.notify = notify
        self.interval = interval
        self.observe = observe
        self.last_screen = None
        self.action_timings = []
        self._trustee_pressed = False
        self._network_pressed = False
        self.reconnect = reconnect

    def check_stop(self):
        if self.stopped.is_set():
            raise Stopped("已停止")

    def delay(self, seconds):
        if self.stopped.wait(seconds):
            self.check_stop()

    def screen(self):
        self.check_stop()
        self.last_screen = Screen(self.device.capture(), self.ocr)
        return self.last_screen

    def wait(self, read, *, timeout=8, description="画面未出现", interval=None, initial=None, paced=False, metrics=None):
        deadline = time.monotonic() + timeout
        interval = self.interval if interval is None else interval
        if metrics is not None:
            metrics.update(frame_checks=0, capture_ms=0.0, max_capture_ms=0.0, guard_ms=0.0)
        if initial is not None and perf_counter() - initial.captured_at <= _REUSE_SCREEN_SECONDS:
            self.check_stop()
            began = perf_counter() if metrics is not None else None
            actual = read(initial)
            if metrics is not None:
                metrics.update(frame_checks=1, guard_ms=(perf_counter() - began) * 1000)
            if actual is not None:
                return actual
        while True:
            started = perf_counter() if paced or metrics is not None else None
            frame = self.screen()
            captured = perf_counter() if metrics is not None else None
            actual = read(frame)
            if metrics is not None:
                capture_ms = (captured - started) * 1000
                metrics["frame_checks"] += 1
                metrics["capture_ms"] += capture_ms
                metrics["max_capture_ms"] = max(metrics["max_capture_ms"], capture_ms)
                metrics["guard_ms"] += (perf_counter() - captured) * 1000
            if actual is not None:
                return actual
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ScreenTimeout(f"等待超时（{description}）")
            # 局内的截图和校验耗时计入轮询间隔，避免每张失败截图后再固定等待。
            pause = interval - (perf_counter() - started) if paced else interval
            if pause > 0:
                self.delay(min(pause, remaining))

    def tap(self, point):
        self.check_stop()
        self.device.tap(point)

    def dismiss_trustee(self, screen, locators):
        overlay = locators.get("battle_trustee")
        battle = locators.get("battle_plus")
        hits = screen.match(overlay) if overlay and battle else ()
        if len(hits) != 1 or not screen.match(battle):
            self._trustee_pressed = False
            return False
        if not self._trustee_pressed:
            self.tap(hits[0].center)
            self._trustee_pressed = True
            self.notify("已点击托管浮层，等待托管结束后继续当前步骤")
        return True

    def handle_battle_reconnect(self, screen, locators):
        """只在重连弹窗的文案与按钮同时出现时点击，等待遮罩结束后再继续。"""
        if (login := locators.get("official_relogin_prompt")) is not None and screen.match(login):
            if not self.reconnect:
                raise Disconnected("游戏断线或登录失效，助手已停止")
            raise ReplayError("游戏登录中断，需要重新登录")
        request = locators.get("battle_network_request")
        if request is None:
            return False
        if screen.match(request):
            if not self.reconnect:
                raise Disconnected("游戏断线，助手已停止")
            retry = screen.match(locators["battle_network_retry"])
            if not self._network_pressed and len(retry) == 1:
                self.tap(retry[0].center)
                self._network_pressed = True
                self.notify("已点击官服重连，等待牌局恢复")
            return True
        self._network_pressed = False
        waiting = bool(screen.match(locators["battle_network_wait"]))
        if waiting and not self.reconnect:
            raise Disconnected("游戏连接中断，助手已停止")
        return waiting

    def perform(self, actions, locators, *, battle_only=False, resume_at=0):
        self.action_timings = []
        input_timing = InputTiming()
        skipped_screen = None
        watch_battle = battle_only or "battle_plus" in locators
        mvp = locators.get("mvp")
        watch_result = watch_battle and mvp is not None
        judgment_countdown = JudgmentCountdown()
        rescue_countdown = CountdownRefresh(layout="battle")
        for index in range(resume_at, len(actions)):
            action = actions[index]
            label = action["label"]
            if self.observe is None:
                self.notify(label)
            target = action.get("tap")
            swipe = action.get("swipe")
            target_anchor = input_anchor(action)
            target_locator = _preferred_hand_input(action, locators.get(target_anchor), locators, target_anchor)
            recorded_geometry = target_locator and target_locator.get("recorded_slot_geometry")
            # 先按操作阶段、卡槽和描边核对，再检查局部补充条件。
            groups = [
                ordered_guards(group, locators, target_anchor, recorded_geometry)
                for group in [action["expect"], *_guard_variants(action.get("expect_any"))]
            ]
            already_applied = [
                [locators[name] for name in ordered_guards(branch, locators)]
                for branch in _guard_variants(action.get("skip_if"))
            ]
            retry = [
                [locators[name] for name in ordered_guards(branch, locators)]
                for branch in _guard_variants(action.get("retry_if"))
            ]
            failed_conditions = []
            guard_wait = {}
            first_guard_hits = {}
            frame_elapsed_ms = 0.0
            watch = ResponseWatch()
            countdown = action.get("judgment_countdown")
            rescue = action.get("rescue_countdown")
            countdown_reading = None
            countdown_triggered = False
            execution_source = None

            def evaluate(screen):
                nonlocal countdown_reading, countdown_triggered, execution_source
                failed_conditions.clear()
                execution_source = None
                if watch_result and (result_back_hits(screen, locators) or screen.match(mvp)):
                    return _BATTLE_ENDED
                if watch_battle and self.handle_battle_reconnect(screen, locators):
                    failed_conditions.append("battle_network_request")
                    return None
                if watch_battle and self.dismiss_trustee(screen, locators):
                    failed_conditions.append("battle_trustee")
                    return None
                if battle_only:
                    if not screen.match(locators["battle_plus"]):
                        failed_conditions.append("battle_plus")
                        return None
                skip_first = action.get("prefer_skip", False)
                if skip_first and any(all(screen.match(item) for item in branch) for branch in already_applied):
                    return _ACTION_ALREADY_APPLIED
                if any(screen.match(locators[name]) for name in action.get("unless", ())):
                    failed_conditions.extend(action["unless"])
                    return None
                if rescue:
                    countdown_reading, point = rescue_trigger(
                        screen, rescue_countdown, rescue, locators, hand_slot=action.get("fixed_hand_slot"),
                    )
                    if point is None:
                        for name in action["expect"]:
                            if not screen.match(locators[name]):
                                failed_conditions.append(name)
                        if not failed_conditions:
                            if screen.match(locators["battle_active_confirm"]):
                                failed_conditions.append("battle_response_confirm_still_active")
                            elif locators.get("battle_wait_nullification") and screen.match(locators["battle_wait_nullification"]):
                                failed_conditions.append("battle_wait_nullification")
                            else:
                                failed_conditions.append("battle_response_fresh_bar" if rescue == "next" else "battle_countdown")
                    if point is None and not skip_first and any(
                        all(screen.match(item) for item in branch) for branch in already_applied
                    ):
                        return _ACTION_ALREADY_APPLIED
                    return point
                if countdown:
                    row = "lower" if target.startswith("judgment_lower_") else "upper"
                    countdown_reading, countdown_triggered = judgment_trigger(
                        screen, judgment_countdown, countdown, locators[target], row=row,
                    )
                    if countdown_triggered:
                        x, y = JUDGMENT_POINTS[target]
                        return screen.frame.point((x / 1920, y / 1080))
                    if (row == "lower" or countdown_reading is None or countdown_reading["layout"] != "judgment"
                            or time.monotonic() - started < JUDGMENT_FALLBACK_SECONDS):
                        return None
                for group in groups:
                    target_center = None
                    source = None
                    local_fallback = False
                    for name in group:
                        locator = target_locator if name == target_anchor else locators[name]
                        hits = screen.match(locator)
                        if not hits or (name == target_anchor and len(hits) != 1):
                            failed_conditions.append(name)
                            break
                        if name in BATTLE_CONTROLS or getattr(hits[0], "source", "") == "slot_geometry":
                            first_guard_hits.setdefault(name, frame_elapsed_ms)
                        if locator.get("recorded_slot_geometry") and hits[0].source == "local_card":
                            local_fallback = True
                        if name == target_anchor:
                            target_center = hits[0].center
                            source = getattr(hits[0], "source", None)
                    else:
                        execution_source = _execution_source(action, locators, group,
                                                             source or ("local_card" if local_fallback else None))
                        if swipe is not None:
                            start = target_center if target_anchor else screen.frame.point(swipe["start"])
                            end = screen.frame.point(swipe["end"])
                            if start == end:
                                failed_conditions.append(target_anchor or "swipe")
                                continue
                            return start, end
                        if isinstance(target, str):
                            return target_center
                        return screen.frame.point(tuple(target)) if target else ()
                if not skip_first and any(all(screen.match(item) for item in branch) for branch in already_applied):
                    return _ACTION_ALREADY_APPLIED
                if any(all(screen.match(item) for item in branch) for branch in retry):
                    return _RETRY_STAGE
                if watch_battle and watch.first_seen is None:
                    elapsed = time.monotonic() - started
                    if elapsed >= watch.next_sample and (battle_only or screen.match(locators["battle_plus"])):
                        watch.observe(screen, elapsed, self.notify, label)
                return None

            def ready(screen):
                nonlocal frame_elapsed_ms
                frame_elapsed_ms = round((perf_counter() - diagnostics_started) * 1000, 3)
                result = evaluate(screen)
                if result is None:
                    # 只保存实际求值到的缺失条件，短路后的条件仍未知。
                    guard_wait.setdefault("first_failed_ms", frame_elapsed_ms)
                    guard_wait["last_failed_ms"] = frame_elapsed_ms
                    guard_wait["last_missing"] = list(dict.fromkeys(failed_conditions))
                return result

            timing = {
                "action_index": index,
                "label": label,
                "validation_wait_ms": None,
                "input": None,
                "input_duration_ms": None,
                "input_interval_ms": None,
                "within_target": None,
                "assistant_interval_ms": None,
                "client_wait_ms": None,
            }
            self.action_timings.append(timing)
            next_update = 0.45
            next_image = 0.45

            def emit(state, **detail):
                if self.observe is not None:
                    measured = {key: timing[key] for key in ("frame_checks", "capture_ms", "guard_ms") if key in timing}
                    self.observe({"index": index + 1, "state": state, **measured, **detail})

            def watched_ready(screen):
                nonlocal next_update, next_image
                sampled_at = time.monotonic()
                result = ready(screen)
                if watch_battle:
                    input_timing.observe(screen, sampled_at, locators, actionable=result is not None)
                elapsed = time.monotonic() - started
                if result is None and elapsed >= next_update:
                    image = screen.frame.image if elapsed >= next_image else None
                    if image is not None:
                        next_image = elapsed + 0.9
                    emit("waiting", elapsed_ms=round(elapsed * 1000),
                         missing=tuple(dict.fromkeys(failed_conditions)),
                         countdown=countdown_reading if rescue else watch.first_seen,
                         judgment=bool(countdown), rescue=bool(rescue),
                         frame=image)
                    next_update = elapsed + 0.35
                return result

            emit("waiting", elapsed_ms=0)
            started = time.monotonic()
            diagnostics_started = perf_counter()
            try:
                point = self.wait(watched_ready if watch_battle or self.observe is not None else ready,
                                  timeout=action.get("timeout", 8), description=label,
                                  interval=min(self.interval, 0.06), initial=skipped_screen, paced=watch_battle,
                                  metrics=timing)
            except ScreenTimeout:
                timing["blocking_conditions"] = failed_conditions.copy()
                checked = locators | {target_anchor: target_locator} if recorded_geometry else locators
                details = self.last_screen.failed_template_details(checked, failed_conditions) if self.last_screen else {}
                if details:
                    timing["failed_templates"] = details
                if watch_battle and self.last_screen is not None and (
                    "battle_plus" not in failed_conditions if battle_only
                    else self.last_screen.match(locators["battle_plus"])
                ):
                    watch.report_timeout(self.last_screen, timing)
                if self.observe is not None:
                    diagnostics = timing.get("response_countdown", {})
                    emit("timeout", elapsed_ms=round((time.monotonic() - started) * 1000),
                         missing=tuple(dict.fromkeys(failed_conditions)), countdown=diagnostics.get("at_timeout"),
                         judgment=bool(countdown), rescue=bool(rescue), failed_templates=details,
                         frame=self.last_screen.frame.image if self.last_screen else None)
                raise
            except Stopped:
                emit("stopped", elapsed_ms=round((time.monotonic() - started) * 1000))
                raise
            finally:
                timing["validation_wait_ms"] = round((time.monotonic() - started) * 1000, 3)

            ready_at = perf_counter()
            if guard_wait or first_guard_hits:
                timing["guard_wait"] = guard_wait
                if first_guard_hits:
                    guard_wait["first_hits_ms"] = first_guard_hits
            skipped_screen = None
            if point is _BATTLE_ENDED:
                timing["ended_before_input"] = True
                emit("settled", elapsed_ms=timing["validation_wait_ms"],
                     frame=self.last_screen.frame.image if self.observe is not None and self.last_screen else None)
                return
            if point is _RETRY_STAGE:
                timing["retry_requested"] = True
                emit("stopped", message="已识别需要重试的预置分支")
                raise RetryStage(f"分支结果需要重新挑战（{label}）")
            if point is _ACTION_ALREADY_APPLIED:
                timing["skipped"] = True
                timing["completed"] = True
                if rescue:
                    rescue_countdown.submitted(None)
                    rescue_countdown.empty_frames = 2
                emit("skipped", elapsed_ms=timing["validation_wait_ms"],
                     frame=self.last_screen.frame.image if self.observe is not None and self.last_screen else None)
                # 这一步没有触屏，紧接着的一步可以在同一帧上核对自己的条件。
                skipped_screen = self.last_screen
                self.notify(f"{label}（游戏已自动处理）")
                continue
            if countdown:
                timing["judgment_trigger"] = "countdown" if countdown_triggered else "checkpoint"
                timing["judgment_countdown"] = countdown_reading
                judgment_countdown.submitted(countdown_reading)
            if rescue:
                timing["rescue_countdown"] = countdown_reading
                rescue_countdown.submitted(countdown_reading)
            if swipe is not None:
                send = self.device.swipe
                args = (*point, swipe["milliseconds"])
                input_type = "swipe"
            elif target is not None:
                send = self.device.tap
                args = (point,)
                input_type = "tap"
            else:
                timing["completed"] = True
                emit("checked", elapsed_ms=timing["validation_wait_ms"])
                continue
            self.check_stop()
            dispatched = time.monotonic()
            timing["ready_to_dispatch_ms"] = round((perf_counter() - ready_at) * 1000, 3)
            before_input = self.last_screen
            try:
                send(*args)
            except Exception:
                emit("uncertain", message="触屏返回异常，需核对当前画面")
                raise
            finally:
                timing["input"] = input_type
                timing["input_duration_ms"] = round((time.monotonic() - dispatched) * 1000, 3)
                input_timing.dispatch(timing, dispatched)
            input_finished_at = time.monotonic()
            timing["completed"] = True
            timing["input_points"] = args
            if execution_source is not None:
                timing["execution_source"] = execution_source
            if (before_input is not None and action.get("auxiliary") and not (rescue or countdown_triggered)
                    and execution_source not in {"slot_geometry", "countdown"}):
                timing["auxiliary_missing"] = [name for name in action["auxiliary"]
                                               if "template" in locators[name] and not before_input.match(locators[name])]
            following = actions[index + 1] if index + 1 < len(actions) else None
            planned_settle = action.get("settle", 0.3)
            settle = battle_settle_delay(action, following, planned_settle, before_input=before_input, locators=locators)
            timing.update(planned_settle_ms=round(planned_settle * 1000), applied_settle_ms=round(settle * 1000))
            emit("sent", elapsed_ms=timing["validation_wait_ms"], input_ms=timing["input_duration_ms"],
                 interval_ms=timing["input_interval_ms"], assistant_interval_ms=timing["assistant_interval_ms"],
                 client_wait_ms=timing["client_wait_ms"], operation=input_type, points=args,
                 previous_input_duration_ms=timing.get("previous_input_duration_ms"),
                 assistant_after_input_ms=timing.get("assistant_after_input_ms"),
                 trigger="rescue_countdown" if rescue else timing.get("judgment_trigger", execution_source),
                 auxiliary_missing=timing.get("auxiliary_missing"),
                 settle_ms=timing["applied_settle_ms"],
                 frame=before_input.frame.image if self.observe is not None and before_input else None)
            # 触屏返回后保存界面状态和核对可选模板时，客户端也在结算这一动作。
            self.delay(max(0, settle - (time.monotonic() - input_finished_at)))
