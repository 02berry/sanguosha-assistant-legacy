"""以真实四时册历条件驱动低等级屯田任务。"""
import asyncio
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from math import hypot
import re
from time import monotonic

import cv2
import numpy as np

from farm_beginner_field import run_beginner_field
from farm_beginner_guide import _match, inspect_beginner
from farm_beginner_progress import _config, beginner_plan, chapter_tasks, identify_task, recipe_candidates, task_requirement, unlock_requirement


_CROPS = dict(zip(range(10001, 10007), ("wheat", "rice", "soy", "cane", "corn", "pumpkin")))
_PROGRESS = re.compile(r"(?:[（(](\d{1,4})[/／](\d{1,4})[)）])$")
_FLOUR = 20201
_WAIT_SECONDS = 35
_NOTE_ROWS = (78, 171, 265, 359)
_NOTE_COUNTS = ((0, 1), (1, 1), (0, 2), (2, 2), (3, 4), (4, 4), (0, 6), (6, 6))
_FACILITY_TASKS = {71005: "chicken_feed", 71006: "chicken_slots", 71007: "eggs"}


@dataclass(frozen=True)
class GrowthTask:
    task_id: int
    text: str
    current: int | None
    total: int | None


@dataclass(frozen=True)
class _NoteRow:
    task: GrowthTask
    goto: tuple[int, int] | None = None
    claim: tuple[int, int] | None = None
    completed: bool = False


@dataclass(frozen=True)
class _Notes:
    chapter: int | None
    close: tuple[int, int]
    rows: tuple[_NoteRow, ...]
    chapter_claim: tuple[int, int] | None


def _note_start(frame):
    if frame is None or frame.shape != (540, 960, 3):
        return None
    icon = _match(frame, "growth_note_icon", (24, 141, 86, 181), .89)
    caption = _match(frame, "growth_note_caption", (11, 173, 94, 208), .88)
    return icon if icon is not None and caption is not None and abs(icon[0] - caption[0]) <= 3 else None


@lru_cache(maxsize=96)
def _note_ocr(pixels, shape):
    from farm_native_ocr import Language, OcrEngine, _recognize, available

    if not available():
        return ()
    patch = np.frombuffer(pixels, np.uint8).reshape(shape)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    green = patch[..., 1].astype(np.float32)

    async def read():
        engine = OcrEngine.try_create_from_language(Language("zh-Hans-CN"))
        if not engine:
            return ()
        samples = []
        # 札记棕色细字接近背景，使用灰度、绿色两个独立视图保留笔画。
        for plane, low, spread, zoom in ((gray, 90, 135, 3), (gray, 90, 135, 5), (gray, 115, 90, 4),
                                        (green, 90, 135, 4), (green, 115, 90, 3), (green, 135, 70, 5)):
            digits = np.uint8(np.clip((plane - low) * 255 / spread, 0, 255))
            digits = cv2.resize(digits, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
            padded = cv2.copyMakeBorder(digits, 15, 15, 17, 17, cv2.BORDER_CONSTANT, value=255)
            text = await _recognize(engine, padded)
            if text:
                samples.append(text)
        return tuple(samples)

    try:
        return asyncio.run(read())
    except (OSError, RuntimeError, ValueError):
        return ()


def _note_text(frame, top, bottom, left, right):
    sample = frame[top:bottom, left:right]
    return _note_ocr(np.ascontiguousarray(sample).tobytes(), sample.shape)


def _chapter_text(samples):
    ordinals = "一二三四五六七八九"
    choices = {int(key): {f"第{key}章{chapter['name']}", f"第{ordinals[int(key)-1]}章{chapter['name']}"}
               for key, chapter in _config()["chapters"].items() if 1 <= int(key) <= len(ordinals)}
    votes = Counter(number for sample in samples for number, names in choices.items()
                    if "".join(sample.split()) in names)
    return next(iter(votes)) if len(votes) == 1 and max(votes.values()) >= 2 else None


def _note_row_text(samples, chapter):
    # 只接受对应章节中唯一、完整的任务正文。耗时单位或尾数字有歧义时不猜进度。
    titles = [(key, task_requirement(key)["description"]) for key in chapter_tasks(chapter)]
    identities = Counter()
    ratios = {}
    for raw in samples:
        text = "".join(raw.split())
        match = [(key, title) for key, title in titles if text.startswith(title)]
        if len(match) != 1:
            continue
        key, title = match[0]
        suffix = text[len(title):]
        if suffix and suffix[0] not in "（({[@囤：" and not suffix[0].isdigit():
            continue
        identities[key] += 1
        ratio = _PROGRESS.fullmatch(suffix)
        if ratio:
            ratios.setdefault(key, Counter())[tuple(map(int, ratio.groups()))] += 1
    if len(identities) != 1:
        return None, None
    key, repeats = next(iter(identities.items()))
    agree = ratios.get(key, {})
    current = next(iter(agree)) if len(agree) == 1 and max(agree.values()) >= 2 else None
    return (key, current) if repeats >= 2 else (None, None)


def inspect_growth_notes(frame):
    if frame is None or frame.shape != (540, 960, 3):
        return None
    close = _match(frame, "growth_note_panel_close", (425, 23, 477, 68), .94)
    footer = _match(frame, "growth_note_footer", (187, 419, 319, 456), .94)
    if not (close and footer):
        return None
    first = _match(frame, "growth_note_head_1", (137, 24, 376, 61), .94)
    chapter = 1 if first else _chapter_text(_note_text(frame, 29, 58, 145, 354))
    if chapter is None:
        return _Notes(None, close, (), None)
    rows = []
    for y in _NOTE_ROWS:
        bounds = (339, y+12, 468, min(414, y+61))
        goto = _match(frame, "growth_note_go", bounds, .88)
        take = _match(frame, "growth_note_take", bounds, .95)
        done = _match(frame, "growth_note_done", (368, y+18, 446, min(414, y+63)), .93)
        if goto is None and take is None and done is None:
            continue
        candidate = [task for task in chapter_tasks(chapter) if _match(
            frame, f"growth_note_title_{task}", (41, y-13, 221, y+14), .90)]
        ratio = None
        if len(candidate) == 1:
            key = candidate[0]
        elif not candidate:
            key, ratio = _note_row_text(_note_text(frame, y-13, y+12, 44, 338), chapter)
            if key is None:
                continue
        else:
            continue
        data = task_requirement(key)
        conditions = data["conditions_all"]
        total = conditions[0]["count"] if len(conditions) == 1 and not data["conditions_any"] else None
        options = [done for done, required in _NOTE_COUNTS if required == total and _match(
            frame, f"growth_note_count_{done}_{required}", (125, y-13, 325, y+14), .89)]
        current = options[0] if len(options) == 1 else None
        if ratio is not None and ratio[1] == total and 0 <= ratio[0] <= total:
            current = ratio[0] if current is None or current == ratio[0] else None
        if take is not None and (current is None or current != total):
            take = None
        rows.append(_NoteRow(GrowthTask(key, data["description"], current, total), goto, take, done is not None))
    chapter_claim = _match(frame, "growth_note_take", (335, 449, 473, 505), .96)
    return _Notes(chapter, close, tuple(rows), chapter_claim)


def _rice_guide_route(session):
    from farm_harvest import _confirmed_empty
    from farm_native_raster import find_sprite

    frame, vision = session.last_frame, session.vision
    selected = vision._selected_plot(frame)
    if selected is None:
        return None
    controls = []
    for seed, x in (("wheat", 390), ("rice", 480), ("soy", 570)):
        hit = find_sprite(frame, f"seed_{seed}", (x-38, 416, x+39, 491),
                          (.56, .60, .625, .65, .675, .70, .75, .80), .82, opacity=210)
        if hit is None or hypot(hit[1][0]-x, hit[1][1]-452) > 7:
            return None
        controls.append(hit[1])
    x, y = selected
    _, empty, _ = vision._plots(frame, "seed")
    sides = [p for p in empty if 43 < abs(p[0]-x) < 64 and 21 < p[1]-y < 35]
    if len(sides) != 2 or (sides[0][0]-x) * (sides[1][0]-x) >= 0:
        return None
    dx = round(sum(abs(p[0]-x) for p in sides)/2)
    dy = round(sum(p[1]-y for p in sides)/2)
    route = tuple((x+step*dx, y+row*dy) for step, row in ((0, 0), (1, 1), (0, 2), (-1, 3), (-2, 2), (-1, 1)))
    for index in (0, 1, 3, 4, 5):
        if _confirmed_empty(frame, (), route[index], seed_tool=True) is None:
            return None
    # 指示箭头遮住中央土格的下半部分。实拍上半部分仍需符合裸土色。
    midx, midy = route[2]
    exposed = cv2.cvtColor(frame[midy-17:midy-7, midx-12:midx+13], cv2.COLOR_BGR2HSV)
    soil = cv2.inRange(exposed, (15, 126, 161), (23, 185, 219))
    if np.count_nonzero(soil) < .92 * soil.size:
        return None
    return controls[1], route


def visible_growth_task(guide, level, *, chapter=None):
    if guide.kind != "task" or not guide.text or guide.stage == "build_mill":
        return None
    text = "".join(guide.text.split())
    progress = _PROGRESS.search(text)
    body = text[:progress.start()] if progress else text
    if body.startswith("播种"):
        body = "种植" + body[2:]
    identity = identify_task(body, level=level, chapter=chapter)
    if identity is None:
        return None
    current, total = tuple(map(int, progress.groups())) if progress else (guide.done, guide.total)
    row = task_requirement(identity)
    conditions = row["conditions_all"]
    required = conditions[0]["count"] if len(conditions) == 1 and not row["conditions_any"] else None
    if total is not None and (current is None or not 0 <= current <= total or required is not None and total != required):
        return None
    return GrowthTask(identity, body, current, total)


def _map(session, view, map_probe):
    return view.screen == "map" or (view.screen == "unknown" and map_probe is not None and map_probe(session, view))


def _now_task(session, view, level, chapter):
    return visible_growth_task(inspect_beginner(session.last_frame, view, vision=session.vision), level, chapter=chapter)


def _field(session, view, map_probe, *, crop="wheat", action=None):
    from farm_telemetry import checkpoint, record_action

    account = getattr(session, "telemetry_account", None)
    progress = getattr(session, "growth_progress", None)
    tracked = bool(account) and progress is not None and getattr(progress, "account", None) == account
    before = session.last_frame if tracked else None
    since = checkpoint(session) if tracked else None
    view, receipt = run_beginner_field(session, view, crop=crop, action=action, map_probe=map_probe)
    if tracked and receipt.action in ("sow", "harvest") and (receipt.planned or receipt.touched):
        # 新号连收可以包含不同作物。没有逐格品种回执时，账本保留混合收获状态。
        item = crop if receipt.action == "sow" else "mixed"
        record_action(session, receipt.action, item=item, quantity=receipt.confirmed or None, unit="plots",
                      before=before, after=session.last_frame, since=since,
                      reason="partial_growth_receipt" if 0 < receipt.confirmed < receipt.touched else None,
                      evidence={"planned": receipt.planned, "touched": receipt.touched, "reason": receipt.reason})
    return view, receipt


def _field_status(result, prefix):
    if result.confirmed:
        return f"{prefix}_{result.action}_confirmed"
    if result.action:
        return f"{prefix}_{result.action}_pending"
    return "idle"


@dataclass(frozen=True)
class _Mill:
    close: tuple[int, int]
    flour: tuple[int, int] | None
    open_boxes: tuple[tuple[int, int], ...]
    producing: bool
    output: tuple[int, int] | None


def _mill_panel(frame):
    from farm_native_raster import find_sprite
    from farm_workshop import _matches
    from farm_workshop_supply import _icon, _recipe_name

    if _match(frame, "mill_panel_title", (421, 173, 540, 221), .93) is None:
        return None
    close = _matches(frame, "close", (709, 134, 905, 199), .94)
    if not close:
        return None
    flour = [point for x in (434, 526) if _recipe_name(_icon(frame, point := (x, 435))) == "面粉"]
    open_boxes = _matches(frame, "empty_box", (228, 246, 828, 329), .94, multiple=True)
    bounds = (235, 87, 713, 148)
    scales = (.45, .50, .54, .58, .62, .66, .70, .74, .80, .85, .92)
    output = find_sprite(frame, "inventory_item_20201", bounds, scales, .92, opacity=170)
    other = find_sprite(frame, "inventory_item_20202", bounds, scales, .80, opacity=170) if output else None
    selected = output[1] if output and (other is None or output[0] - other[0] >= .09) else None
    return _Mill(close[0][1], flour[0] if len(flour) == 1 else None, tuple(sorted(pt for _, pt in open_boxes)),
                 _match(frame, "mill_producing", (215, 197, 345, 252), .93) is not None, selected)


def _close_mill(session, panel, map_probe):
    session.tap(panel.close)
    return session.expect(lambda view: _map(session, view, map_probe), "退出磨坊后未核实本人地图。", timeout=3.5)


def _mill_stock(session, panel):
    from farm_growth_build import _inspect_until
    from farm_workshop_materials import read_ingredients, visible_recipe_detail

    detail = panel.flour
    ingredient_id, required = recipe_candidates(_FLOUR)[0]["ingredients"][0]
    if ingredient_id != 10001 or visible_recipe_detail(session.last_frame, detail):
        return None, None
    session.tap(detail)
    _, held = _inspect_until(session, lambda _: (
        (amount,) if _mill_panel(session.last_frame) is not None and (
            amount := read_ingredients(session.last_frame, detail, {"小麦": required}).get("小麦")) is not None
        else None), timeout=2.0)
    # 已确认当前还是磨坊配方详情时，使用通用磨坊详情验证过的留白关闭。
    if _mill_panel(session.last_frame) is not None and visible_recipe_detail(session.last_frame, detail):
        session.tap((480, 227))
    _, clean = _inspect_until(session, lambda _: _mill_panel(session.last_frame)
                              if not visible_recipe_detail(session.last_frame, detail) else None, timeout=2.0)
    return clean, (held[0] >= required if held is not None else None)


def _run_flour(session, view, map_probe):
    from farm_growth_build import _inspect_until, _mill
    from farm_workshop import workshop_shortage

    entrance = _mill(session)
    if entrance is None:
        return view, "task_mill_not_visible"
    session.tap(entrance)

    def entered(_):
        if _mill_panel(session.last_frame) is not None:
            return "panel", None
        if _mill(session) is not None and (
            point := _match(session.last_frame, "mill_button", (388, 104, 489, 181), .94)
        ) is not None:
            return "selected", point
        return None

    view, entry = _inspect_until(session, entered)
    if entry is None:
        return view, "task_mill_not_verified"
    if entry[0] == "selected":
        session.tap(entry[1])
        view, panel = _inspect_until(session, lambda _: _mill_panel(session.last_frame))
    else:
        panel = _mill_panel(session.last_frame)
    if panel is None:
        return view, "task_mill_not_verified"
    if inspect_beginner(session.last_frame, view, vision=session.vision).kind in ("tutorial", "guide_unverified"):
        return view, "defer_guide"

    if panel.output:
        session.tap(panel.output)
        view, after = _inspect_until(session, lambda _: seen if (
            seen := _mill_panel(session.last_frame)) is not None and seen.output is None else None, timeout=2.5)
        if after is not None and view.screen != "full":
            session.log("四时册历所需面粉已从磨坊取餐盘收取，任务进度等地图复核。")
            return _close_mill(session, after, map_probe), "task_flour_collected"
        return view, "task_flour_receipt_pending"

    if panel.producing:
        return _close_mill(session, panel, map_probe), "task_flour_wait"
    if not panel.open_boxes or panel.flour is None:
        return _close_mill(session, panel, map_probe), "task_flour_queue_unverified"
    clean, stocked = _mill_stock(session, panel)
    if clean is None:
        return session.inspect(), "task_flour_inputs_pending"
    if not stocked or not clean.open_boxes or clean.flour is None:
        return _close_mill(session, clean, map_probe), "task_flour_inputs_pending"
    session.drag(clean.flour, (clean.open_boxes[0],))

    def queued(_):
        if point := workshop_shortage(session.last_frame):
            return "shortage", point
        current = _mill_panel(session.last_frame)
        if current is not None and current.producing and len(current.open_boxes) < len(clean.open_boxes):
            return "accepted", current
        return None

    view, result = _inspect_until(session, queued, timeout=2.8)
    if result is None:
        after = _mill_panel(session.last_frame)
        return (_close_mill(session, after, map_probe) if after is not None else view), "task_flour_receipt_pending"
    kind, control = result
    if kind == "shortage":
        session.tap(control)
        view, after = _inspect_until(session, lambda _: _mill_panel(session.last_frame))
        return (_close_mill(session, after, map_probe) if after is not None else view), "task_flour_inputs_pending"
    session.log("已核实磨坊加入一批任务面粉。")
    return _close_mill(session, control, map_probe), "task_flour_queued"


def _build_task(session, view, plan, map_probe, progress):
    from farm_growth_build import _WHITELIST, inspect_growth_build, run_growth_build

    if plan.action == "inspect_place_field":
        target, identity, max_cost = "field", 1001, getattr(session, "growth_field_price_cap", 0)
    elif plan.item_id in (2001, 2004):
        identity = plan.item_id
        target = "mill" if identity == 2004 else "cutter"
        if target not in _WHITELIST:
            return view, "task_build_receipt_needed"
        max_cost = next((amount for currency, amount in unlock_requirement("building", identity)["price_items"]
                         if currency == 40001), 0)
    elif plan.action == "inspect_orchard":
        return view, "task_orchard_receipt_needed"
    else:
        return view, "task_build_receipt_needed"
    view, result = run_growth_build(session, view, target=target, max_cost=max_cost, map_probe=map_probe)
    if result.confirmed and progress is not None:
        progress.observe_unlock("building", identity, "placed", costs=[[40001, result.cost]],
                                evidence=_evidence(session.last_frame))
    if result.status == "blocked":
        card = inspect_growth_build(session)
        if card.page in ("catalog", "placement") and card.close_at:
            session.tap(card.close_at)
            view = session.expect(lambda current: _map(session, current, map_probe)
                                  or inspect_growth_notes(session.last_frame) is not None,
                                  "取消建造后未核实本人地图或札记。", timeout=4)
    return view, f"task_{target}_{result.status}"


def _evidence(frame):
    return f"frame-sha256:{sha256(frame.tobytes()).hexdigest()}" if frame is not None else None


def _close_notes(session, note, map_probe):
    session.tap(note.close)
    return session.expect(lambda view: _map(session, view, map_probe), "关闭屯田札记后未核实本人地图。", timeout=3.5)


def _note_facility(session, view, task, target, *, progress, map_probe):
    from farm_growth_facility import run_growth_facility

    view, result = run_growth_facility(session, view, target=target, remaining=task.total - task.current,
                                       max_cost=500 if target == "chicken_slots" else None,
                                       map_probe=map_probe)
    retries = getattr(session, "growth_facility_retry", {})
    session.growth_facility_retry = retries
    retries[task.task_id] = result.next_check or monotonic() + (_WAIT_SECONDS if not result.confirmed else 2.)
    if result.status == "receipt_pending":
        session.growth_facility_pending = task, target
    if result.confirmed and target == "chicken_slots" and progress is not None:
        progress.observe_unlock("chicken_slots", 1002, "unlocked", costs=[[40001, result.cost]],
                                evidence=_evidence(session.last_frame))
    if result.missing:
        needs = {name for name, _ in result.missing}
        crop = "rice" if "水稻" in needs else "wheat" if "小麦" in needs else None
        if crop is not None:
            session.growth_upstream_crop = crop
            if _map(session, view, map_probe):
                view, field = _field(session, view, map_probe, crop=crop)
                if field.confirmed:
                    return view, _field_status(field, "note_upstream")
    elif result.confirmed or result.status == "queued":
        session.growth_upstream_crop = None
    return view, f"note_{target}_{result.status}"


def resume_growth_facility(session, view, *, map_probe, progress=None):
    """非扣费回执失败后关闭已核实的设施，改用札记核对任务进度。"""
    pending = getattr(session, "growth_facility_pending", None)
    if pending is None:
        return None
    task, target = pending
    from farm_growth_facility import _chicken_panel, _close, _cutter_panel, run_growth_facility

    if target == "chicken_slots":
        if getattr(session, "_growth_slot_receipt", None) is None:
            session.growth_facility_pending = None
            return None
        view, result = run_growth_facility(session, view, target=target, remaining=task.total - task.current,
                                           max_cost=500, map_probe=map_probe)
        if result.confirmed and progress is not None:
            progress.observe_unlock("chicken_slots", 1002, "unlocked", costs=[[40001, result.cost]],
                                    evidence=_evidence(session.last_frame))
        if getattr(session, "_growth_slot_receipt", None) is None:
            session.growth_facility_pending = None
            session.growth_note_scan_at = 0.
        return view, f"note_{target}_{result.status}"
    if _map(session, view, map_probe) or inspect_growth_notes(session.last_frame) is not None:
        session.growth_facility_pending = None
        session.growth_note_scan_at = 0.
        return view, "note_facility_recheck_progress"
    panel = _cutter_panel(session) if target == "chicken_feed" else _chicken_panel(session)
    if panel is not None:
        view = _close(session, view, panel, map_probe)
        if _map(session, view, map_probe):
            session.growth_facility_pending = None
            session.growth_note_scan_at = 0.
    return view, "note_facility_recheck_progress" if session.growth_facility_pending is None else "note_facility_wait_view"


def _run_note_panel(session, view, note, progress, level, map_probe):
    from farm_growth_build import _inspect_until

    if note.chapter is None:
        return _close_notes(session, note, map_probe), "note_chapter_unread"
    if getattr(session, "growth_chapter", None) != note.chapter:
        session.growth_chapter = note.chapter
        if progress is not None:
            progress.observe_unlock("chapter", note.chapter, "unlocked", evidence=_evidence(session.last_frame))
    for _ in range(3):
        ready = next((row for row in note.rows if row.claim and row.task.current == row.task.total), None)
        if ready is None:
            break
        task = ready.task
        started = getattr(session, "_growth_note_claim_attempt", None)
        if started is not None and started[0] == task.task_id and monotonic() < started[1]:
            return _close_notes(session, note, map_probe), "note_claim_wait"
        session._growth_note_claim_attempt = (task.task_id, monotonic() + 60)
        session.tap(ready.claim)

        def claimed(_):
            current = inspect_growth_notes(session.last_frame)
            if current is None or current.chapter != note.chapter or not (current.rows or current.chapter_claim):
                return None
            row = next((row for row in current.rows if row.task.task_id == task.task_id), None)
            return current if row is None or row.completed else None

        view, new = _inspect_until(session, claimed, timeout=3.)
        if new is None:
            remaining = inspect_growth_notes(session.last_frame)
            return (_close_notes(session, remaining, map_probe) if remaining else view), "note_claim_receipt_pending"
        if progress is not None:
            progress.observe_task(task.task_id, "claimed", current=task.current, target=task.total,
                                  evidence=_evidence(session.last_frame))
        session.log(f"屯田札记已核实领取：{task.text}。")
        note = new
    if note.chapter_claim:
        recent = getattr(session, "_growth_chapter_claim_attempt", None)
        if recent is not None and recent[0] == note.chapter and monotonic() < recent[1]:
            return _close_notes(session, note, map_probe), "note_chapter_claim_wait"
        next_chapter = _config()["chapters"][str(note.chapter)]["next_chapter"]
        session._growth_chapter_claim_attempt = (note.chapter, monotonic() + 60)
        session.tap(note.chapter_claim)
        session.log(f"已点击屯田札记第{note.chapter}章的亮色奖励键，等待界面核实。")
        def chapter_changes(current):
            after = inspect_growth_notes(session.last_frame)
            if next_chapter and after is not None and after.chapter == next_chapter:
                return next_chapter
            return "map" if _map(session, current, map_probe) else None

        view, changed = _inspect_until(session, chapter_changes)
        if changed:
            if type(changed) is int:
                session.growth_chapter = changed
                if progress is not None:
                    progress.observe_unlock("chapter", changed, "unlocked", evidence=_evidence(session.last_frame))
            return view, "note_chapter_reward_confirmed"
        return view, "note_chapter_reward_receipt_pending"

    plans = tuple((row, beginner_plan(level, task_id=row.task.task_id, current=row.task.current))
                  for row in note.rows if row.goto and row.task.current is not None)
    for row, plan in plans:
        task = row.task
        if progress is not None:
            progress.observe_task(task.task_id, "seen", current=task.current, target=task.total,
                                  evidence=_evidence(session.last_frame))
        if plan.action == "sow" and plan.item_id == 10002 and task.current == 0 and task.total == 6:
            session.tap(row.goto)
            view, route = _inspect_until(session, lambda _: _rice_guide_route(session), timeout=3.)
            if route is None:
                return view, "note_rice_tool_not_verified"
            origin, path = route
            session.drag_plots(origin, path, continuous=True)

            def receipt(_):
                current = inspect_growth_notes(session.last_frame)
                if current and (seen := next((line.task for line in current.rows if line.task.task_id == task.task_id), None)):
                    if seen.current is not None and seen.current > task.current:
                        return current, seen
                return None

            view, result = _inspect_until(session, receipt, timeout=4.)
            if result is None:
                return view, "note_rice_receipt_pending"
            after, observed = result
            finished = observed.current == observed.total
            if progress is not None:
                progress.observe_task(task.task_id, "ready" if finished else "seen", current=observed.current,
                                      target=observed.total, evidence=_evidence(session.last_frame))
            session.log(f"屯田札记水稻任务实拍从{task.current}/{task.total}变为{observed.current}/{observed.total}。")
            return _close_notes(session, after, map_probe), "note_rice_confirmed" if finished else "note_rice_partial"
        if plan.action in ("inspect_place_field", "inspect_build") and plan.item_id in (1001, 2001, 2004):
            session.tap(row.goto)
            from farm_growth_build import inspect_growth_build

            view, found = _inspect_until(session, lambda _: "catalog" if inspect_growth_build(session).page == "catalog" else None)
            if found:
                view, status = _build_task(session, view, plan, map_probe, progress)
                if (status == "task_field_confirmed" and plan.quantity is not None and plan.quantity >= 2
                        and inspect_growth_build(session).page == "field_placement"):
                    return _build_task(session, view, plan, map_probe, progress)
                return view, status
            return view, "note_build_catalog_not_verified"
        target = _FACILITY_TASKS.get(task.task_id)
        if (target is not None and task.current < task.total and monotonic() >=
                getattr(session, "growth_facility_retry", {}).get(task.task_id, 0.)):
            session.tap(row.goto)
            session.wait(.36)
            view = session.inspect()
            return _note_facility(session, view, task, target, progress=progress, map_probe=map_probe)
    return _close_notes(session, note, map_probe), "note_no_available_task"


def run_growth_task(session, view, guide, progress, level, *, map_probe):
    """在确认是本人地图时，执行一笔真实任务或可用耕作。"""
    if guide.kind not in ("none", "task") or guide.stage == "build_mill":
        return view, "defer_guide"
    from farm_growth_build import _inspect_until

    if inspect_growth_notes(session.last_frame) is not None:
        view, note = _inspect_until(session, lambda _: inspect_growth_notes(session.last_frame))
        session.growth_note_scan_at = monotonic() + _WAIT_SECONDS
        return _run_note_panel(session, view, note, progress, level, map_probe) if note else (view, "note_unstable")
    if not _map(session, view, map_probe):
        return view, "not_map"
    if (_note_start(session.last_frame) and level is not None and level >= 3
            and monotonic() >= getattr(session, "growth_note_scan_at", 0.)):
        view, target = _inspect_until(session, lambda current: _note_start(session.last_frame)
                                      if _map(session, current, map_probe) else None)
        if target is not None:
            session.growth_note_scan_at = monotonic() + _WAIT_SECONDS
            session.tap(target)
            view, note = _inspect_until(session, lambda _: inspect_growth_notes(session.last_frame))
            return _run_note_panel(session, view, note, progress, level, map_probe) if note else (view, "note_open_unverified")
    chapter = getattr(session, "growth_chapter", None)
    task = visible_growth_task(guide, level, chapter=chapter)
    if task is not None:
        session.wait(.16)
        view = session.inspect()
        if not _map(session, view, map_probe) or _now_task(session, view, level, chapter) != task:
            return view, "task_changed"
        if progress is not None:
            seen = "ready" if task.total is not None and task.current == task.total else "seen"
            progress.observe_task(task.task_id, seen, current=task.current, target=task.total,
                                  evidence=_evidence(session.last_frame))
    plan = beginner_plan(level, task_id=task.task_id if task else None, current=task.current if task else None)
    if plan.action == "sow" and (crop := _CROPS.get(plan.item_id)) is not None:
        view, result = _field(session, view, map_probe, crop=crop, action="sow")
        if result.action is None:
            view, result = _field(session, view, map_probe, action="harvest")
        return view, _field_status(result, "task")
    if plan.action in ("inspect_build", "inspect_place_field", "inspect_orchard"):
        return _build_task(session, view, plan, map_probe, progress)
    if plan.action == "produce" and plan.item_id == _FLOUR:
        now = monotonic()
        if now >= getattr(session, "growth_flour_retry_at", 0.):
            view, status = _run_flour(session, view, map_probe)
            delay = recipe_candidates(_FLOUR)[0]["duration"] if status == "task_flour_queued" else _WAIT_SECONDS
            session.growth_flour_retry_at = monotonic() + delay
            return view, status
    if plan.action == "inspect_claim":
        return view, "wait_for_claimable_banner"
    if getattr(session, "four_field_layout", False):
        return view, "no_matching_task"
    if plan.action in ("inspect_level", "gain_experience", "harvest", "produce"):
        from farm_four_field_policy import growth_primary_crop

        crop = getattr(session, "growth_upstream_crop", None) or growth_primary_crop(session, level)
        view, result = _field(session, view, map_probe, crop=crop)
        return view, _field_status(result, "experience")
    return view, "no_matching_task"
