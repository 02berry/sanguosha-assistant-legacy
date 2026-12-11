"""普通田固定视角的连续手势、世界格对账和实机调试计时。"""

from collections import defaultdict, deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from math import hypot
from time import monotonic, time

import cv2
import numpy as np

from farm_camera import viewport_transform


@dataclass
class PlotAttempt:
    action: str
    crop: str
    started: float = field(default_factory=monotonic)
    timing_ms: dict = field(default_factory=lambda: defaultdict(int))
    planned: tuple = ()
    path: tuple = ()
    fixed_order: tuple = ()
    fixed_variant: str = ""
    baseline_eligible: tuple = ()
    screen_path: tuple = ()
    tool_world_to_screen: list | None = None
    touched: tuple = ()
    confirmed: tuple = ()
    known_failed: tuple = ()
    effect_seen: tuple = ()
    pose: str = ""
    reason: str = ""
    tempo: str = ""
    elapsed_ms: int | None = None
    cross_screen: bool = False
    seed_crop_blocked: bool = False
    popup_interruption: str | None = None
    edge: dict = field(default_factory=dict)
    telemetry_reason: str | None = None

    @contextmanager
    def measure(self, name):
        started = monotonic()
        try:
            yield
        finally:
            self.add(name, monotonic() - started)

    def add(self, name, seconds):
        self.timing_ms[name] += seconds * 1000

    def finish(self, session):
        from farm_field_trace import save_evidence, trace

        self.elapsed_ms = round((monotonic() - self.started) * 1000)
        session.last_plot_operation = self
        history = getattr(session, "plot_history", None)
        if history is not None:
            history.append(self)
        touched = set(self.touched) & set(self.planned)
        if self.popup_interruption and touched - set(self.confirmed) and not self.reason:
            self.reason = "游戏弹窗中断操作，未确认田格留给原区域复查"
        if self.planned and getattr(session, "world_ledger", None) is not None:
            from farm_world_ledger import for_session
            from farm_wheat_debuff import wheat_growth_seconds

            ledger = for_session(session)
            ready_at = time() + wheat_growth_seconds(session) if self.action == "sow" and self.crop == "wheat" else None
            ledger.record_operation(self.action, self.planned, touched, self.confirmed,
                                    crop=self.crop if self.action == "sow" else None,
                                    known_failed=self.known_failed, effect_seen=self.effect_seen,
                                    elapsed=self.elapsed_ms / 1000, ready_at=ready_at)
        if self.planned:
            trace(session, "gesture", field=getattr(session, "active_field", None),
                  patch=getattr(session, "field_patch_id", None),
                  action=self.action, crop=self.crop, planned=self.planned, path=self.path,
                  touched=self.touched, confirmed=self.confirmed, known_failed=self.known_failed,
                  effect_seen=self.effect_seen, path_unreached=sorted(set(self.planned) - touched),
                  receipt_unconfirmed=sorted(touched - set(self.confirmed) - set(self.known_failed)),
                  fixed_order=self.fixed_order, fixed_variant=self.fixed_variant, baseline_eligible=self.baseline_eligible,
                  screen_path=self.screen_path, tool_world_to_screen=self.tool_world_to_screen,
                  timing_ms={name: round(value) for name, value in self.timing_ms.items()},
                  reason=self.reason, pose=self.pose, elapsed_ms=self.elapsed_ms, cross_screen=self.cross_screen,
                  tempo=self.tempo, edge=self.edge, popup_interruption=self.popup_interruption)
            session.log(
                f"田格{self.action} {self.crop}，计划{len(self.planned)}、"
                + (f"一键回执候选{len(touched)}、" if self.tempo == "一键" else
                   f"手势经过{len(set(self.touched))}、范围内经过{len(touched)}、")
                + f"确认{len(self.confirmed)}、"
                + f"{'核实未成功' if self.tempo == '一键' else '扫过未成功'}{len(self.known_failed)}、"
                f"目视变化待复核{len(self.effect_seen)}、耗时{self.elapsed_ms}毫秒。"
                + (f" {self.reason}" if self.reason else "")
            )
            frames = getattr(self, "proof_frames", {})
            if frames and (len(self.confirmed) < len(self.planned) or self.cross_screen or not
                           getattr(session, "field_gesture_example_saved", False)):
                sequence = getattr(session, "field_gesture_sequence", 0) + 1
                session.field_gesture_sequence = sequence
                session.field_gesture_example_saved = True
                prefix = f"gesture_{sequence:03}_{self.action}_{self.crop}"
                for name, frame in frames.items():
                    save_evidence(session, f"{prefix}_{name}", frame)


@contextmanager
def observe_operation(session, action, crop, *, before=None):
    from farm_telemetry import checkpoint, record_action

    attempt = PlotAttempt(action, crop)
    before = getattr(session, "last_frame", None) if before is None else before
    started_clean = checkpoint(session, before)
    evidence = getattr(session, "plot_evidence", None)
    sampler = getattr(session, "v23_sampler", None)
    retain_frames = evidence is None and (sampler is not None or getattr(session, "v22_field_evidence_dir", None) is not None)
    if retain_frames:
        attempt.proof_frames = {"01_before": before}
        session.plot_evidence = attempt.proof_frames.__setitem__
    session.current_plot_operation = attempt
    try:
        yield attempt
    except Exception as error:
        attempt.reason = attempt.reason or str(error)
        raise
    finally:
        session.current_plot_operation = None
        if retain_frames:
            session.plot_evidence = evidence
        if sampler is not None:
            sampler.action_frames(attempt, before, session.last_frame, getattr(session, "active_field", None))
        attempt.finish(session)
        reached = set(attempt.touched) & set(attempt.planned)
        if reached or attempt.confirmed:
            from farm_field_layout import regions

            large = set(getattr(session, "field_large_plots", ()))
            if not large:
                large = {site for region in regions() for site in region.large_plots}
            receipts = set(attempt.confirmed)
            specified_land = receipts or reached
            land = "golden" if specified_land <= large else ("mixed" if specified_land & large else "ordinary")
            attributed = receipts == reached and land != "mixed"
            record_action(
                session, action, item=crop, land_type=land, unit="plots",
                quantity=len(receipts) if receipts else None,
                before=before, after=session.last_frame, since=started_clean,
                confidence="verified" if attributed else ("partial" if receipts else "pending"),
                reason=attempt.telemetry_reason or (None if attributed else "unverified_plot_effect"),
                evidence={"reached": sorted(reached), "confirmed": sorted(receipts),
                          "failed": attempt.known_failed, "effect_seen": attempt.effect_seen,
                          "elapsed_ms": attempt.elapsed_ms, "cross_screen": attempt.cross_screen,
                          "reason": attempt.reason or None},
            )


def pick_site(atlas, pose, sites, screen, tolerance=15):
    world = atlas.to_world((screen,), pose)[0]
    site = min(sites, key=lambda point: hypot(point[0] - world[0], point[1] - world[1]), default=None)
    return site if site is not None and hypot(site[0] - world[0], site[1] - world[1]) <= tolerance else None


def reproject(session, atlas, old_frame, new_frame, world_to_old, *, anchor=None,
              scale_bounds=(.56, 1.94)):
    """地标独立配准优先，前后图像配准作补充。工具打开时，两者都必须落到同一黄框。"""
    operation = getattr(session, "current_plot_operation", None)
    started = monotonic()

    def anchored(matrix):
        if anchor is None:
            return matrix
        site, selected = anchor
        if hypot(*(matrix @ (*site, 1) - selected)) > 17:
            return None
        # 黄框是本次按下的格。坐标微调只平移，保存由地图提供的缩放比例。
        result = matrix.copy()
        result[:, 2] += selected - result @ (*site, 1)
        return result

    matrix, source = None, ""
    try:
        located = atlas.locate(new_frame)
        if located is not None:
            matrix = anchored(cv2.invertAffineTransform(located))
            if matrix is not None:
                source = "固定地标"
        if matrix is None and old_frame is not None and world_to_old is not None:
            relative = viewport_transform(old_frame, new_frame, scale_bounds=scale_bounds)
            if relative is not None:
                matrix = anchored(relative @ np.vstack((world_to_old, (0., 0., 1.))))
                if matrix is not None:
                    source = "前后画面配准"
    finally:
        if operation is not None:
            operation.add("camera_calibration", monotonic() - started)
    return matrix, source


_RECEIPT_SAMPLES = np.array(((240, 220, 1), (480, 270, 1), (720, 330, 1))).T


def _stationary_view(old, new):
    """无格号推断，仅核对视口中分布开的可见背景是否原位。"""
    columns, rows, agrees = set(), set(), 0
    for y in (91, 146, 207, 263, 319, 375, 408):
        for x in (27, 124, 221, 318, 415, 512, 609, 706, 803, 890):
            if x < 344 and y < 209:
                continue
            before = old[y:y+35, x:x+60]
            after = new[y:y+35, x:x+60]
            # 黄褐土和绿草灰度接近，同时使用三个通道确认田缘纹理，纯色区域无效。
            if (np.max(before.std(axis=(0, 1))) < 9 or
                    np.mean(np.max(np.abs(np.diff(before.astype(np.int16), axis=1)), axis=2) >= 10) < .027):
                continue
            change = cv2.absdiff(before, after)
            if float(np.mean(change)) <= 2.7 and np.mean(change.max(axis=2) <= 6) >= .84:
                columns.add(x)
                rows.add(y)
                agrees += 1
    return agrees >= 5 and len(columns) >= 3 and len(rows) >= 2


def fixed_field_background_matches(before, after, projection, sites):
    """用正在作业田区以外的静止地景核对工具收起前后的镜头。"""
    if before.shape != (540, 960, 3) or after.shape != before.shape:
        return False
    background = np.zeros(before.shape[:2], bool)
    background[63:398, 15:946] = True
    for site in sites:
        x, y = map(round, projection @ (*site, 1))
        background[max(0, y - 50):y + 30, max(0, x - 53):x + 54] = False

    def witness(mask, height, width, *, fine=False):
        agrees, textured = [], 0
        for y in range(65 if fine else 67, 367 if fine else 355, height + 1):
            for x in range(16, 906 if fine else 900, width + (1 if fine else 4)):
                block = np.s_[y:y + height, x:x + width]
                if not np.all(mask[block]):
                    continue
                reference = before[block]
                if np.max(reference.std(axis=(0, 1))) < (5 if fine else 3.8):
                    continue
                values = reference.astype(np.int16)
                edge = [np.mean(np.max(np.abs(np.diff(values, axis=axis)), axis=2) >= (9 if fine else 7))
                        for axis in (0, 1)]
                if min(edge) < (.018 if fine else .014):
                    continue
                textured += 1
                change = cv2.absdiff(reference, after[block])
                if np.mean(change) < (1.65 if fine else 1.7) and np.mean(change.max(axis=2) > 6) < (.08 if fine else .10):
                    agrees.append((x, y))
        return agrees, textured

    broad = background.copy()
    broad[:205, :341] = False
    agrees, textured = witness(broad, 39, 48)
    if (len(agrees) >= max(4, .75 * textured) and len({x for x, _ in agrees}) >= 2
            and len({y for _, y in agrees}) >= 3):
        return True

    # 任务条附近露出的围栏较窄。排除实际界面范围，用横跨两侧的小地景共同核对。
    background[:88, :312] = False
    background[82:135, :210] = False
    background[142:196, :351] = False
    agrees, textured = witness(background, 23, 25, fine=True)
    return (len(agrees) >= max(8, .84 * textured)
            and sum(x < 380 for x, _ in agrees) >= 2
            and sum(x > 600 for x, _ in agrees) >= 2
            and len({y for _, y in agrees}) >= 3)


def receipt_projection(session, atlas, frame, references, *, sites=()):
    """回执必须能对到本次工具、操作前或最后一次校准镜头。"""
    with session.current_plot_operation.measure("receipt_registration"):
        registered = atlas.locate(frame)
        absolute = cv2.invertAffineTransform(registered) if registered is not None else None
        for old, matrix in references:
            if matrix is None:
                continue
            if old is not None and (_stationary_view(old, frame)
                                    or sites and fixed_field_background_matches(old, frame, matrix, sites)):
                return matrix
            sample = cv2.invertAffineTransform(matrix) @ _RECEIPT_SAMPLES
            world = np.vstack((sample, (1., 1., 1.)))
            if absolute is not None and np.max(np.linalg.norm(
                (absolute - matrix) @ world, axis=0,
            )) <= 16:
                return absolute
            # 边缘镜头或工具关闭后的动画会改变画面尺度。用真实图像的相对变换保留地块身份。
            relative = viewport_transform(old, frame, scale_bounds=(.62, 1.62))
            if relative is None:
                continue
            fallback = relative @ np.vstack((matrix, (0., 0., 1.)))
            if absolute is not None and np.max(np.linalg.norm(
                (absolute - fallback) @ world, axis=0,
            )) <= 17:
                return absolute
            if absolute is None:
                return fallback
        return None


def stable_receipts(session, view, touched, read, *, timeout=2.35, save_prefix="03_settled"):
    """整笔使用同两帧核实土块。单帧动画、看不到以及明确残留各留自己的状态。"""
    confirmed, effects = set(), set()
    previous_ok, previous_failed, failed = set(), set(), set()
    first_frame = last_frame = None
    last_timestamp = 0.0
    since = monotonic()

    def inspect(current):
        nonlocal previous_ok, previous_failed, failed, first_frame, last_frame, last_timestamp
        if current.screen == "full":
            return True
        if current.screen != "map":
            previous_ok, previous_failed, failed = set(), set(), set()
            return False
        now = monotonic()
        frame = session.last_frame
        if frame is last_frame or now - last_timestamp < .09:
            return len(confirmed) == len(touched)
        last_timestamp, last_frame = now, frame
        pair = read(current, touched - confirmed)
        if pair is None:
            previous_ok, previous_failed, failed = set(), set(), set()
            return False
        ok, remain, change = pair
        if first_frame is None:
            first_frame = frame
        confirmed.update(previous_ok & ok)
        effects.update(ok | change)
        failed = previous_failed & remain - confirmed
        previous_ok, previous_failed = ok, remain
        return len(confirmed) == len(touched) or (
            now - since >= .65 and len(confirmed | failed) == len(touched)
        )

    if not inspect(view):
        try:
            view = session.expect(inspect, "收后尚未核实本笔目标的稳定画面。", timeout=timeout, delay=.14)
        except RuntimeError:
            view = session.inspect()
            inspect(view)
    save = getattr(session, "plot_evidence", None)
    if save is not None and first_frame is not None:
        save(save_prefix + "_a", first_frame)
        if last_frame is not first_frame:
            save(save_prefix + "_b", last_frame)
    return view, confirmed, failed, effects - confirmed - failed


def lattice_projection(anchor, goals, observed, nominal_scale, *, scale_bounds=(.65, 1.58)):
    """种子栏缺地标时，用黄框固定平移，两条斜轴的裸土只用于确定比例。"""
    site, selected = anchor
    if len(goals) < 6 or len(observed) < 6:
        return None
    world = np.array(sorted(set(goals) - {site}), dtype=float) - site
    pixels = np.array(observed, dtype=float) - selected
    pixels = pixels[np.linalg.norm(pixels, axis=1) > 16]
    if len(pixels) < 5:
        return None
    basis = np.array(((1., .5), (-1., .5)), dtype=float)
    fitted = []
    lower, upper = scale_bounds
    for relative in np.linspace(lower, upper, round((upper - lower) * 100) + 1):
        scale = nominal_scale * relative
        screen = world * scale + selected
        x, y = screen.T
        usable = ((x > 63) & (x < 899) & (y > 100) & (y < 382) & ~((x < 341) & (y < 209)))
        if np.count_nonzero(usable) < 6:
            continue
        distances = np.linalg.norm(world[usable, None, :] * scale - pixels[None, :, :], axis=2)
        closest = np.min(distances, axis=1)
        matches = closest <= 10.0
        if np.count_nonzero(matches) < max(6, .55 * len(closest)):
            continue
        vectors = world[usable][matches]
        # 两条独立斜轴必须都有间隔，避免单行图样误配到邻行。
        if min(np.ptp(vectors @ basis, axis=0)) < 47:
            continue
        error = float(np.median(closest[matches]))
        if error > 5.6:
            continue
        fitted.append((int(np.count_nonzero(matches)), error, scale))
    if not fitted:
        return None
    fitted.sort(key=lambda value: (-value[0], value[1]))
    hits, error, scale = fitted[0]
    if any(abs(other_scale / scale - 1) > .045 and other_hits >= hits - 1 and other_error < error + 2.3
           for other_hits, other_error, other_scale in fitted[1:]):
        return None
    return np.array(((scale, 0., selected[0] - site[0] * scale),
                     (0., scale, selected[1] - site[1] * scale)))


def tool_point(point):
    x, y = point
    return 59 <= x <= 902 and 98 <= y <= 382 and not (x < 340 and y <= 207)


def safe_screen(sites, matrix, *, centered_rows=False):
    def permitted(point):
        if centered_rows:
            # 经实机中心开工具后，任务条隐藏。这是已验证的内侧作业区。
            x, y = point
            return 128 <= x <= 835 and 111 <= y <= 413
        return tool_point(point)

    return {site: point for site in sites if permitted(point := tuple(map(round, matrix @ (*site, 1))))}


def golden_ring_projection(sites, anchor, selected, nominal_scale, spacing, evidence):
    """用黄框及分布在两条斜轴的实拍田格核实黄金田工具镜头。"""
    if len(sites) != 13 or anchor not in sites:
        return None
    scales = (41.5 / spacing, 54 / spacing, nominal_scale)
    ranked = []
    for scale in scales:
        if any(abs(scale - used) <= .025 for _, used, _ in ranked):
            continue
        matrix = np.array(((scale, 0., selected[0] - anchor[0] * scale),
                           (0., scale, selected[1] - anchor[1] * scale)))
        visible = safe_screen(sites, matrix, centered_rows=True)
        matches = [site for site, point in visible.items() if site != anchor and evidence(site, point)]
        if len(matches) < 6:
            continue
        axes = np.asarray(matches) @ np.array(((1., -1.), (2., 2.)))
        if np.min(np.ptp(axes, axis=0)) >= 44:
            ranked.append((len(matches), scale, matrix))
    if not ranked:
        return None
    ranked.sort(key=lambda candidate: candidate[0], reverse=True)
    hits, scale, matrix = ranked[0]
    if any(hits - count <= 1 and abs(scale / other - 1) > .045 for count, other, _ in ranked[1:]):
        return None
    return matrix


def field_route(display, start, goals, *, spacing, horizontal=False):
    """按斜行排序目标，两行之间只走本区格子的最短相邻路径。"""
    if start not in display:
        return ()
    graph = {}
    sites = sorted(display)
    for site in sites:
        edges = []
        for nearby in sites:
            dx, dy = nearby[0] - site[0], nearby[1] - site[1]
            diagonal = .73 * spacing <= abs(dx) <= 1.26 * spacing and abs(abs(dy) - abs(dx) * .50) <= 5
            same_row = horizontal and 1.88 * spacing <= abs(dx) <= 2.12 * spacing and abs(dy) <= 2
            if diagonal or same_row:
                edges.append(nearby)
        graph[site] = tuple(edges)
    trees = {}

    def connect(source, target):
        explored = trees.get(source)
        if explored is None:
            explored = trees[source] = {source: None}
            queue = deque((source,))
            while queue:
                here = queue.popleft()
                for nearby in graph[here]:
                    if nearby not in explored:
                        explored[nearby] = here
                        queue.append(nearby)
        if target not in explored:
            return ()
        points = []
        while target != source:
            points.append(target)
            target = explored[target]
        return tuple(reversed(points))

    goals = set(goals) & set(display)
    best, best_score = (start,), (int(start in goals), -1)
    for axis in ((0,) if horizontal else (-1, 1)):
        rows = defaultdict(list)
        for site in goals:
            row = round((site[1] - start[1] + axis * (site[0] - start[0]) * .5) /
                        (spacing if axis else spacing / 2))
            rows[row].append(site)
        for across in (-1, 1):
            ordered = sorted(rows, reverse=across < 0) if horizontal else sorted(
                rows, key=lambda row: (row * across < 0, abs(row)))
            for forward in (-1, 1):
                path, visited = [start], {start}
                for order, row in enumerate(ordered):
                    direction = forward if order % 2 == 0 else -forward
                    for target in sorted(rows[row], key=lambda point: (direction * point[0], point[1])):
                        if target in visited:
                            continue
                        next_sites = connect(path[-1], target)
                        path.extend(next_sites)
                        visited.update(next_sites)
                score = len(visited & goals), -len(path)
                if score > best_score:
                    best, best_score = tuple(path), score
    return best


def mixed_field_route(display, start, sites):
    """已登记顺序为黄金格加外侧方环；从实际选中落点开始连续扫田。"""
    if start not in display:
        return ()
    ring = tuple(site for site in sites[1:] if site in display)
    if start == sites[0]:
        return start, *ring
    if start not in ring:
        return (start,)
    index = ring.index(start)
    return (*ring[index:], *ring[:index], *((sites[0],) if sites[0] in display else ()))


def sites_from_screen(atlas, pose, sites, screen_points, *, tolerance=15):
    selected = (pick_site(atlas, pose, sites, point, tolerance) for point in screen_points)
    return tuple(dict.fromkeys(site for site in selected if site is not None))


def take_route(session, attempt, origin, route, projection, *, edge=None):
    attempt.path = route
    cursor = tuple(projection[site] for site in route)
    count, extra, frames = 0, (), {}

    def continue_held(last, landed):
        nonlocal extra, frames
        with attempt.measure("edge_probe"):
            extra, frames = edge(last, tuple(route[:len(landed)]))

    session.last_plot_landed = []
    try:
        with attempt.measure("gesture"):
            landed = session.drag_plots(origin, cursor, continuous=True, while_held=continue_held if edge else None)
            count = len(landed)
    finally:
        count = max(count, len(session.last_plot_landed))
        attempt.path = (*route, *extra)
        if attempt.fixed_order:
            attempt.screen_path = tuple(tuple(map(int, point)) for point in (origin, *cursor[:count]))
        attempt.touched = tuple(dict.fromkeys((*route[:count], *extra)))
        attempt.cross_screen = bool(extra)
    if frames:
        save = getattr(session, "plot_evidence", None)
        for name, frame in frames.items():
            if save is not None:
                save(name, frame)
    return set(attempt.touched) & set(attempt.planned)

